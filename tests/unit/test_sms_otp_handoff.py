"""Unit tests for zero-LLM portal OTP entry and signed Twilio inbound SMS webhook."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from service_seeker.app import create_app
from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.portal.driver import (
    PortalChannelDriver,
    _PortalRuntime,
    extract_otp_code,
    is_allowed_login_host,
    is_credential_or_otp_field,
    is_high_risk_mutating_action,
    submit_otp_code,
)
from service_seeker.channels.sms_webhook import (
    create_sms_webhook_router,
    normalize_phone_number,
)
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager


class _FakeDriver(ChannelDriver):
    channel_type = ChannelType.PORTAL

    def __init__(self, channel: ChannelType = ChannelType.PORTAL) -> None:
        self.channel_type = channel
        self.received_instructions: list[tuple[str, str]] = []
        self.started_briefs: list[CaseBrief] = []

    async def start_session(self, session: ManagedSession) -> None:
        self.started_briefs.append(session.brief)
        session.awaiting_otp = True
        session.status.pending_question = "2FA / OTP verification required on secure.example.com"
        session.set_state(SessionState.NEEDS_USER_INPUT, detail="2FA / OTP verification required")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        self.received_instructions.append((session.status.session_id, instruction))
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "Ended") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason)


def test_extract_otp_code_variants() -> None:
    assert extract_otp_code("296118") == "296118"
    assert extract_otp_code("code is 296118") == "296118"
    assert extract_otp_code("AGL 296-118") == "296118"
    assert extract_otp_code("OTP: 296 118") == "296118"
    assert extract_otp_code("1234") == "1234"
    assert extract_otp_code("Please cancel my account") is None
    assert extract_otp_code("Call 0412345678") is None


def test_normalize_phone_number() -> None:
    assert normalize_phone_number("0412 345 678") == "+61412345678"
    assert normalize_phone_number("+61 412-345-678") == "+61412345678"
    assert normalize_phone_number("61412345678") == "+61412345678"
    assert normalize_phone_number("+1 (555) 123-4567") == "+15551234567"


@pytest.mark.asyncio
async def test_submit_otp_code_single_input_and_handoff_resume() -> None:
    filled_values: list[str] = []
    submitted = False

    class _FakeLocator:
        def __init__(self, selector: str) -> None:
            self._selector = selector

        @property
        def first(self) -> _FakeLocator:
            return self

        async def count(self) -> int:
            if "maxlength='1'" in self._selector:
                return 0
            if "one-time-code" in self._selector:
                return 0 if submitted else 1
            if "data-ss-otp-submit" in self._selector:
                return 1
            return 0

        async def is_visible(self) -> bool:
            return await self.count() > 0

        async def is_enabled(self) -> bool:
            return await self.count() > 0

        async def fill(self, value: str) -> None:
            filled_values.append(value)

        async def click(self, timeout: int = 4000) -> None:
            nonlocal submitted
            submitted = True

    class _FakePage:
        @property
        def url(self) -> str:
            return (
                "https://myaccount.example.com/overview"
                if submitted
                else "https://secure.example.com/u/mfa-sms-challenge"
            )

        def locator(self, selector: str) -> _FakeLocator:
            return _FakeLocator(selector)

        async def evaluate(self, script: str) -> Any:
            if "data-ss-otp-submit" in script:
                return {"label": "Continue", "cx": 100, "cy": 200}
            return "Account overview" if submitted else "Enter your 6-digit verification code"

        async def wait_for_timeout(self, ms: int) -> None:
            return None

    page = _FakePage()
    # Fail-closed when expected_origin_url is omitted
    assert await submit_otp_code(page, "296118") is False
    ok = await submit_otp_code(page, "296118", expected_origin_url="https://secure.example.com")
    assert ok is True
    assert filled_values == ["296118"]

    # Also test _run_human_handoff resuming via OTP instruction without needing noVNC
    submitted = False
    filled_values.clear()
    settings = Settings(
        webchat_handoff_enabled=False,
        webchat_handoff_timeout_secs=5.0,
    )
    driver = PortalChannelDriver(settings=settings, notifier=AsyncMock())
    brief = CaseBrief(
        channel="portal",
        target="https://myaccount.example.com/overview",
        company_name="Example Energy",
        routing_goal="Check balance",
        resolution_goal="Verify balance",
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    runtime = _PortalRuntime(display="")

    async def _feed_otp() -> None:
        await asyncio.sleep(0.05)
        await runtime.instruction_queue.put("296118")

    feeder = asyncio.create_task(_feed_otp())
    resumed = await driver._run_human_handoff(
        session,
        runtime,
        reason="2FA / OTP verification required on secure.example.com",
        page=page,
    )
    await feeder
    assert resumed is True
    assert filled_values == ["296118"]
    assert session.status.state == SessionState.IN_CONVERSATION
    assert any(a.action_type == "portal_otp_submitted" for a in session.status.actions)
    # Ensure the raw OTP code is never stored in session actions
    assert all("296118" not in a.detail for a in session.status.actions)


def test_twilio_inbound_sms_webhook_signature_and_routing(tmp_path: Any) -> None:
    auth_token = "test_twilio_auth_token_12345"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        twilio_account_sid="AC_TEST_ACCOUNT_SID",
        twilio_auth_token=auth_token,
        twilio_phone_number="+61485000000",
        notify_sms_to="+61412345678",
        public_base_url=public_base,
        allow_unauthenticated_http=True,
        scheduler_state_file="",
        missions_state_file=str(tmp_path / "missions.json"),
        cases_state_file=str(tmp_path / "cases.json"),
    )
    mgr = SessionManager(settings=settings)
    fake_driver = _FakeDriver()
    mgr.register_driver(fake_driver)

    app = create_app(settings=settings, session_manager=mgr)
    client = TestClient(app)
    validator = RequestValidator(auth_token)
    webhook_url = f"{public_base}/twilio/sms"

    # 1. Missing/invalid signature -> 403
    resp = client.post(
        "/twilio/sms",
        data={
            "AccountSid": settings.twilio_account_sid,
            "To": settings.twilio_phone_number,
            "From": "+61412345678",
            "Body": "296118",
        },
        headers={"X-Twilio-Signature": "invalid"},
    )
    assert resp.status_code == 403

    # 1b. Valid signature, wrong AccountSid -> 403
    wrong_sid_params = {
        "AccountSid": "AC_WRONG_ACCOUNT_SID",
        "To": settings.twilio_phone_number,
        "From": "+61412345678",
        "Body": "status",
    }
    wrong_sid_sig = validator.compute_signature(webhook_url, wrong_sid_params)
    resp = client.post(
        "/twilio/sms", data=wrong_sid_params, headers={"X-Twilio-Signature": wrong_sid_sig}
    )
    assert resp.status_code == 403

    # 1c. Valid signature, wrong To number -> 403
    wrong_to_params = {
        "AccountSid": settings.twilio_account_sid,
        "To": "+61499000000",
        "From": "+61412345678",
        "Body": "status",
    }
    wrong_to_sig = validator.compute_signature(webhook_url, wrong_to_params)
    resp = client.post(
        "/twilio/sms", data=wrong_to_params, headers={"X-Twilio-Signature": wrong_to_sig}
    )
    assert resp.status_code == 403

    # 2. Valid signature, 'status' command with no active sessions
    params = {
        "AccountSid": settings.twilio_account_sid,
        "To": settings.twilio_phone_number,
        "From": "+61412345678",
        "Body": "status",
    }
    sig = validator.compute_signature(webhook_url, params)
    resp = client.post("/twilio/sms", data=params, headers={"X-Twilio-Signature": sig})
    assert resp.status_code == 200
    assert "No active missions, sessions, or scheduled jobs" in resp.text

    # 3. Valid signature, unauthorized sender -> silently ignored (empty TwiML)
    s1 = asyncio.run(
        mgr.create_and_start_session(
            CaseBrief(
                channel="portal",
                target="https://myaccount.example.com/overview",
                company_name="Example Energy",
                routing_goal="Check",
                resolution_goal="Check",
                notify_mode="none",
            )
        )
    )
    bad_params = {
        "AccountSid": settings.twilio_account_sid,
        "To": settings.twilio_phone_number,
        "From": "+61499999999",
        "Body": "296118",
    }
    bad_sig = validator.compute_signature(webhook_url, bad_params)
    resp = client.post("/twilio/sms", data=bad_params, headers={"X-Twilio-Signature": bad_sig})
    assert resp.status_code == 200
    assert "<Message>" not in resp.text
    assert fake_driver.received_instructions == []

    # 4. Valid signature, verified owner (AU 04xx format) -> routed to waiting session
    au_params = {
        "AccountSid": settings.twilio_account_sid,
        "To": settings.twilio_phone_number,
        "From": "0412345678",
        "Body": "296118",
    }
    au_sig = validator.compute_signature(webhook_url, au_params)
    resp = client.post("/twilio/sms", data=au_params, headers={"X-Twilio-Signature": au_sig})
    assert resp.status_code == 200
    assert "Example Energy" in resp.text
    assert fake_driver.received_instructions == [(s1.status.session_id, "296118")]

    # 5. Multiple waiting sessions -> company name prefix disambiguates
    s2 = asyncio.run(
        mgr.create_and_start_session(
            CaseBrief(
                channel="portal",
                target="https://portal.telco.example.com",
                company_name="TelcoCo",
                routing_goal="Check",
                resolution_goal="Check",
                notify_mode="none",
            )
        )
    )
    s2.status.updated_at = datetime.now(UTC) + timedelta(seconds=5)
    target_params = {
        "AccountSid": settings.twilio_account_sid,
        "To": settings.twilio_phone_number,
        "From": "+61412345678",
        "Body": "Example Energy 654321",
    }
    target_sig = validator.compute_signature(webhook_url, target_params)
    resp = client.post(
        "/twilio/sms",
        data=target_params,
        headers={"X-Twilio-Signature": target_sig},
    )
    assert resp.status_code == 200
    assert "Example Energy" in resp.text
    assert fake_driver.received_instructions[-1] == (s1.status.session_id, "Example Energy 654321")


def test_twilio_inbound_sms_new_requests_and_commands() -> None:
    from fastapi import FastAPI

    auth_token = "test_twilio_auth_token_999"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        twilio_auth_token=auth_token,
        notify_sms_to="+61412345678",
        public_base_url=public_base,
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings)
    portal_driver = _FakeDriver(ChannelType.PORTAL)
    voice_driver = _FakeDriver(ChannelType.VOICE)
    mgr.register_driver(portal_driver)
    mgr.register_driver(voice_driver)

    async def _fake_planner(body: str, _settings: Settings) -> dict[str, Any]:
        if "balance" in body.lower():
            return {
                "company_name": "Example Energy",
                "channel": "portal",
                "target": "https://myaccount.example.com/overview",
                "routing_goal": "Sign in to portal",
                "resolution_goal": "Check current electricity balance",
                "scheduled_for": "",
                "risk_level": "low",
                "proposed_plan": "Check your Example Energy balance via portal.",
            }
        return {
            "company_name": "TelcoCo",
            "channel": "voice",
            "target": "+61299990000",
            "routing_goal": "Reach NBN support",
            "resolution_goal": "Report NBN dropout",
            "scheduled_for": "",
            "risk_level": "needs_confirmation",
            "proposed_plan": "Call TelcoCo about your NBN dropout.",
        }

    app = FastAPI()
    app.include_router(
        create_sms_webhook_router(
            session_manager=mgr,
            settings=settings,
            plan_sms_fn=_fake_planner,
        )
    )
    client = TestClient(app)
    validator = RequestValidator(auth_token)
    webhook_url = f"{public_base}/twilio/sms"

    def _send(body: str) -> Any:
        p = {"From": "+61412345678", "Body": body}
        s = validator.compute_signature(webhook_url, p)
        return client.post("/twilio/sms", data=p, headers={"X-Twilio-Signature": s})

    # 1. Low-risk portal check auto-starts immediately
    r1 = _send("Check my Example Energy balance")
    assert r1.status_code == 200
    assert "On it" in r1.text
    assert len(portal_driver.started_briefs) == 1

    # 2. While Example Energy is waiting on 2FA, prose 'Call TelcoCo...' is NOT swallowed as OTP;
    #    it plans a voice call and asks for GO confirmation instead of auto-dialling!
    r2 = _send("Call TelcoCo about my NBN dropout")
    assert r2.status_code == 200
    assert "Reply GO to confirm" in r2.text
    assert len(voice_driver.started_briefs) == 0

    # 3. 'status' shows both the active portal session and the pending voice confirmation
    r3 = _send("status")
    assert r3.status_code == 200
    assert "Example Energy" in r3.text
    assert "Awaiting GO: TelcoCo" in r3.text

    # 4. 'GO' confirms and starts the voice session
    r4 = _send("GO")
    assert r4.status_code == 200
    assert "On it" in r4.text
    assert len(voice_driver.started_briefs) == 1

    # 5. 'cancel TelcoCo' cancels the voice session
    r5 = _send("cancel TelcoCo")
    assert r5.status_code == 200
    assert "Cancelled active TelcoCo" in r5.text


def test_sms_hardening_cancel_ttl_dedupe_and_otp_redaction() -> None:
    from fastapi import FastAPI

    auth_token = "test_twilio_auth_token_hardening"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        twilio_auth_token=auth_token,
        notify_sms_to="+61412345678",
        public_base_url=public_base,
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings)
    portal_driver = _FakeDriver(ChannelType.PORTAL)
    voice_driver = _FakeDriver(ChannelType.VOICE)
    mgr.register_driver(portal_driver)
    mgr.register_driver(voice_driver)

    async def _fake_planner(body: str, _settings: Settings) -> dict[str, Any]:
        if "telstra" in body.lower():
            return {
                "company_name": "Telstra",
                "channel": "voice",
                "target": "+61299990001",
                "routing_goal": "Cancel mobile plan",
                "resolution_goal": "Cancel mobile plan",
                "scheduled_for": "",
                "risk_level": "needs_confirmation",
                "proposed_plan": "Call Telstra to cancel your mobile plan.",
            }
        return {
            "company_name": "BadTarget",
            "channel": "portal",
            "target": "http://127.0.0.1:8765/internal",
            "routing_goal": "Check",
            "resolution_goal": "Check",
            "scheduled_for": "",
            "risk_level": "low",
            "proposed_plan": "Check internal URL.",
        }

    app = FastAPI()
    app.include_router(
        create_sms_webhook_router(
            session_manager=mgr,
            settings=settings,
            plan_sms_fn=_fake_planner,
            pending_ttl=timedelta(seconds=0),
        )
    )
    client = TestClient(app)
    validator = RequestValidator(auth_token)
    webhook_url = f"{public_base}/twilio/sms"

    def _send(body: str, sid: str = "") -> Any:
        p = {"From": "+61412345678", "Body": body}
        if sid:
            p["MessageSid"] = sid
        s = validator.compute_signature(webhook_url, p)
        return client.post("/twilio/sms", data=p, headers={"X-Twilio-Signature": s})

    # 1. 'Cancel my Telstra plan' is NOT hijacked as a local cancel command
    r1 = _send("Cancel my Telstra plan", sid="SM_DUP_1")
    assert r1.status_code == 200
    assert "Reply GO to confirm" in r1.text

    # 2. Duplicate MessageSid is silently ignored
    r_dup = _send("Cancel my Telstra plan", sid="SM_DUP_1")
    assert r_dup.status_code == 200
    assert "<Message>" not in r_dup.text

    # 3. Expired pending plan (TTL=0s) cannot be executed by stale 'GO'
    r_go = _send("GO", sid="SM_GO_1")
    assert r_go.status_code == 200
    assert "No pending request" in r_go.text
    assert len(voice_driver.started_briefs) == 0

    # 4. Localhost/non-HTTPS target is rejected instead of auto-started
    r_bad = _send("Check internal", sid="SM_BAD_1")
    assert r_bad.status_code == 200
    assert "Need a valid target URL" in r_bad.text
    assert len(portal_driver.started_briefs) == 0

    # 5. OTP code delivered via SessionManager.send_instruction is redacted in actions
    s1 = asyncio.run(
        mgr.create_and_start_session(
            CaseBrief(
                channel="portal",
                target="https://myaccount.example.com/overview",
                company_name="Example Energy",
                routing_goal="Check",
                resolution_goal="Check",
                notify_mode="none",
            )
        )
    )
    asyncio.run(mgr.send_instruction(s1.status.session_id, "884422"))
    assert all("884422" not in a.detail for a in s1.status.actions)
    assert any(a.detail == "<redacted OTP>" for a in s1.status.actions)


def test_origin_check_mutating_guards_and_handoff_redaction() -> None:
    # Origin check allows same registrable domain and known SSO IdPs, blocks third-party hosts
    assert is_allowed_login_host(
        "https://secure.agl.com.au/u/login/password",
        "https://myaccount.agl.com.au/overview",
    )
    assert is_allowed_login_host(
        "https://tenant.au.auth0.com/u/login",
        "https://myaccount.example.com/overview",
    )
    assert not is_allowed_login_host(
        "https://evil-phish.example.net/login",
        "https://myaccount.agl.com.au/overview",
    )

    # Read-only mutating guard covers Pay/Send/Approve/Update/Book/Buy/Unsubscribe
    for label in ("Pay", "Send", "Approve", "Update", "Book", "Buy", "Unsubscribe"):
        assert is_high_risk_mutating_action(label, []) is True
    # Word-boundary allow matching + multi-verb labels ('Update and Pay' requires BOTH allowed)
    assert is_high_risk_mutating_action("Update and Pay", ["update"]) is True
    assert is_high_risk_mutating_action("Update and Pay", ["update", "pay"]) is False
    assert is_high_risk_mutating_action("Pay", ["payment history"]) is True
    assert is_credential_or_otp_field({"label": "Enter code", "type": "text"}) is True
    assert is_allowed_login_host("https://secure.agl.com.au/u/login", "") is False

    # list_sessions redacts handoff tokens from pending_question
    mgr = SessionManager(settings=Settings(allow_unauthenticated_http=True))
    s = ManagedSession(
        brief=CaseBrief(
            channel="portal",
            target="https://myaccount.example.com/overview",
            company_name="Example",
            routing_goal="Check",
            resolution_goal="Check",
            notify_mode="none",
        )
    )
    s.status.pending_question = (
        "2FA required\nLive browser handoff: https://example.com/service-seeker/handoff/SECRET123/"
    )
    mgr._sessions[s.status.session_id] = s
    listed = mgr.list_sessions()
    assert len(listed) == 1
    assert "SECRET123" not in (listed[0].pending_question or "")
    assert "/handoff/<redacted>/" in (listed[0].pending_question or "")


@pytest.mark.asyncio
async def test_otp_routing_prefers_otp_session_and_caps_retries() -> None:
    from service_seeker.channels.sms_webhook import _select_waiting_session

    mgr = SessionManager(settings=Settings(allow_unauthenticated_http=True))
    s_otp = ManagedSession(
        brief=CaseBrief(
            channel="portal",
            target="https://myaccount.example.com/overview",
            company_name="EnergyCo",
            routing_goal="Check",
            resolution_goal="Check",
            notify_mode="none",
        )
    )
    s_otp.awaiting_otp = True
    s_otp.set_state(SessionState.NEEDS_USER_INPUT, detail="2FA required")

    s_chat = ManagedSession(
        brief=CaseBrief(
            channel="webchat",
            target="https://chat.other.example.com",
            company_name="OtherCo",
            routing_goal="Ask",
            resolution_goal="Ask",
            notify_mode="none",
        )
    )
    s_chat.set_state(SessionState.NEEDS_USER_INPUT, detail="Which plan do you prefer?")
    s_chat.status.updated_at = datetime.now(UTC) + timedelta(seconds=10)

    mgr._sessions[s_otp.status.session_id] = s_otp
    mgr._sessions[s_chat.status.session_id] = s_chat

    # Bare 6-digit code MUST go to the OTP-waiting session even though webchat is newer
    picked = _select_waiting_session(mgr, "445566")
    assert picked is not None
    assert picked.status.session_id == s_otp.status.session_id

    # OTP retry cap stops after 3 failed attempts
    class _AlwaysFailPage:
        url = "https://secure.example.com/u/mfa-sms-challenge"

        def locator(self, _sel: str) -> Any:
            class _Loc:
                first = self

                async def count(self) -> int:
                    return 0

            return _Loc()

        async def evaluate(self, _script: str) -> Any:
            return "Enter verification code"

        async def wait_for_timeout(self, _ms: int) -> None:
            return None

    driver = PortalChannelDriver(
        settings=Settings(webchat_handoff_enabled=False, webchat_handoff_timeout_secs=5.0),
        notifier=AsyncMock(),
    )
    runtime = _PortalRuntime(display="")
    # Put a stale code before waiting to prove it gets drained instead of burning an attempt
    await runtime.instruction_queue.put("000000")

    async def _feed_bad_codes() -> None:
        await asyncio.sleep(0.05)
        for code in ("111111", "222222", "333333"):
            await runtime.instruction_queue.put(code)
            await asyncio.sleep(0.02)

    feeder = asyncio.create_task(_feed_bad_codes())
    resumed = await driver._run_human_handoff(
        s_otp,
        runtime,
        reason="2FA / OTP verification required",
        page=_AlwaysFailPage(),
    )
    await feeder
    assert resumed is False
    assert s_otp.otp_attempts == 3
    assert any(a.action_type == "portal_otp_attempts_exceeded" for a in s_otp.status.actions)
    assert s_otp.awaiting_otp is False

    # A second _run_human_handoff call on the same session must immediately refuse (counter persists)
    resumed_again = await driver._run_human_handoff(
        s_otp,
        runtime,
        reason="2FA / OTP verification required",
        page=_AlwaysFailPage(),
    )
    assert resumed_again is False
    assert s_otp.otp_attempts == 3


@pytest.mark.asyncio
async def test_capture_snapshot_retries_on_navigation_context_destroyed() -> None:
    calls = 0

    class _FlakyNavPage:
        async def evaluate(self, _script: str) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError(
                    "Page.evaluate: Execution context was destroyed, most likely because of a navigation"
                )
            return {
                "url": "https://myaccount.example.com/overview",
                "title": "Overview",
                "text": "Balance $0.00",
                "controls": [],
            }

        async def wait_for_load_state(self, _state: str, timeout: int = 5000) -> None:
            return None

        async def wait_for_timeout(self, _ms: int) -> None:
            return None

    driver = PortalChannelDriver(settings=Settings(allow_unauthenticated_http=True))
    runtime = _PortalRuntime()
    snap = await driver._capture_snapshot(_FlakyNavPage(), runtime)
    assert calls == 2
    assert "Balance $0.00" in snap


def test_normalize_sms_text_gsm7_and_1200_cap() -> None:
    from service_seeker.core.notifier import normalize_sms_text

    # Curly quotes, em-dash, ellipsis, and NBSP normalize to GSM-7 ASCII
    raw = "Next milestone \u201cWe\u2019ve got it\u201d \u2014 ETA\u00a0soon\u2026"
    assert normalize_sms_text(raw) == 'Next milestone "We\'ve got it" - ETA soon...'

    # A 600-char status update is no longer truncated at 315 chars
    medium = "A" * 600
    assert normalize_sms_text(medium) == medium

    # Over 1200 chars is capped cleanly with ellipsis
    long_msg = "B" * 1500
    capped = normalize_sms_text(long_msg)
    assert len(capped) == 1200
    assert capped.endswith("...")
