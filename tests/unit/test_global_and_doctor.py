"""Unit & E2E tests for global (US/UK/EU) support, root-vs-subpath parity, and `unhold --doctor`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from unhold.app import create_app
from unhold.channels.email.mailbox_monitor import is_verified_owner_email
from unhold.channels.email.transport import InboundEmail
from unhold.channels.voice.caller_verify import (
    KnownCallersStore,
    verify_caller_and_get_task_context,
)
from unhold.channels.voice.driver import VoiceChannelDriver
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.safety import format_sip_dial_string
from unhold.core.session_manager import ManagedSession, SessionManager
from unhold.doctor import run_doctor, validate_profile_schema


@pytest.mark.parametrize(
    ("target", "dial_format", "registrar", "caller_id", "expected"),
    [
        ("+14155550100", "auto", "sip.twilio.us", "+14155550199", "+14155550100"),
        ("+447700900123", "auto", "sip.bt.co.uk", "+442079460000", "+447700900123"),
        ("+14155550100", "strip_plus", "sip.telnyx.com", "", "14155550100"),
        ("+61400111222", "auto", "sip.isp.example.com.au", "0290001111", "0400111222"),
        ("+14155550100", "au_domestic", "sip.example.com", "", "001114155550100"),
    ],
)
def test_format_sip_dial_string_global_and_au(
    target: str, dial_format: str, registrar: str, caller_id: str, expected: str
) -> None:
    assert (
        format_sip_dial_string(
            target,
            dial_format=dial_format,
            sip_registrar=registrar,
            sip_caller_id=caller_id,
        )
        == expected
    )


def test_voice_driver_auto_carrier_uses_sip_for_non_au_numbers() -> None:
    sip_settings = Settings(
        sip_registrar="sip.us-carrier.example",
        sip_username="alice",
        sip_password="secret",
        allow_unauthenticated_http=True,
    )
    driver = VoiceChannelDriver(settings=sip_settings)
    us_session = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+14155550100",
            company_name="US Electric",
            routing_goal="Billing",
            resolution_goal="Check invoice",
        )
    )
    assert driver._resolve_carrier(us_session) == "local_sip"

    # Architecture E: connected sip_bridge hub handles non-AU calls on carrier='auto'
    hub = MagicMock()
    hub.is_connected = True
    bridge_driver = VoiceChannelDriver(
        settings=Settings(allow_unauthenticated_http=True),
        sip_bridge_hub=hub,
    )
    assert bridge_driver._resolve_carrier(us_session) == "sip_bridge"


async def test_inbound_caller_verify_supports_us_and_uk_numbers(tmp_path: Path) -> None:
    known_file = tmp_path / "known_callers.json"
    store = KnownCallersStore(str(known_file))
    store.record_numbers("Pacific Gas & Electric", ["+14155550199"])
    store.record_numbers("Thames Water", ["+442079460123"])

    settings = Settings(
        known_callers_file=str(known_file),
        profile_path="",
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings)
    for company, _target in [
        ("Pacific Gas & Electric", "+14155550199"),
        ("Thames Water", "+442079460123"),
    ]:
        sess = ManagedSession(
            brief=CaseBrief(
                channel=ChannelType.EMAIL,
                target="support@example.com",
                company_name=company,
                routing_goal="Billing",
                resolution_goal="Follow up bill",
                notify_mode="none",
            )
        )
        sess.set_state(SessionState.WAITING_IN_QUEUE, detail="Waiting")
        mgr._sessions[sess.status.session_id] = sess

    res_us = await verify_caller_and_get_task_context(
        caller_number="+14155550199",
        organisation="Pacific Gas & Electric",
        reference_number="",
        session_manager=mgr,
        settings=settings,
    )
    assert res_us.verified is True and res_us.tier == "tier1_known_number"

    res_uk = await verify_caller_and_get_task_context(
        caller_number="+442079460123",
        organisation="Thames Water",
        reference_number="",
        session_manager=mgr,
        settings=settings,
    )
    assert res_uk.verified is True and res_uk.tier == "tier1_known_number"


def test_is_verified_owner_email_supports_non_gmail_imap() -> None:
    msg = InboundEmail(
        uid="1",
        message_id="<m1@fastmail.example>",
        in_reply_to="",
        references="",
        from_addr="owner@fastmail.example",
        to_addr="asst@fastmail.example",
        cc_addr="",
        subject="Fwd: Invoice",
        body_text="Please chase this",
        auth_results=(
            "mx.fastmail.com; spf=pass; dkim=pass; dmarc=pass header.from=fastmail.example"
        ),
    )
    ok, reason = is_verified_owner_email(
        msg,
        "owner@fastmail.example",
        imap_host="imap.fastmail.com",
    )
    assert ok is True and reason == "verified"

    # Spoofed authserv-id is still rejected
    spoof = InboundEmail(
        uid="2",
        message_id="<m2@fastmail.example>",
        in_reply_to="",
        references="",
        from_addr="owner@fastmail.example",
        to_addr="asst@fastmail.example",
        cc_addr="",
        subject="Fwd: Invoice",
        body_text="Spoofed",
        auth_results="evil.attacker.example; spf=pass; dkim=pass; dmarc=pass header.from=fastmail.example",
    )
    ok2, reason2 = is_verified_owner_email(
        spoof,
        "owner@fastmail.example",
        imap_host="imap.fastmail.com",
    )
    assert ok2 is False and reason2 == "missing_trusted_authserv"


@pytest.mark.parametrize(
    "public_base_url",
    [
        "https://assistant.test",
        "https://portal.test/unhold",
    ],
)
def test_root_and_subpath_proxy_parity(public_base_url: str, tmp_path: Path) -> None:
    auth_token = "twilio_parity_token"
    settings = Settings(
        twilio_account_sid="AC_PARITY_TEST",
        twilio_auth_token=auth_token,
        twilio_phone_number="+14155550100",
        notify_sms_to="+14155550199",
        public_base_url=public_base_url,
        mcp_bearer_token="bearer_parity_secret",
        mcp_oauth_passphrase="a-very-strong-oauth-passphrase",
        mcp_oauth_state_file=str(tmp_path / "oauth.json"),
        cases_state_file=str(tmp_path / "cases.json"),
        missions_state_file=str(tmp_path / "missions.json"),
        scheduler_state_file=str(tmp_path / "sched.json"),
        email_state_file=str(tmp_path / "email.json"),
        mailbox_state_file=str(tmp_path / "mailbox.json"),
        known_callers_file=str(tmp_path / "known.json"),
        profile_path="",
        mailbox_monitor_enabled=False,
    )
    app = create_app(settings=settings)
    validator = RequestValidator(auth_token)
    with TestClient(app) as client:
        # 1. OAuth protected-resource metadata advertises matching resource URL
        prm = client.get("/.well-known/oauth-protected-resource")
        assert prm.status_code == 200
        assert prm.json()["resource"].startswith(public_base_url)

        # 2. Signed Twilio inbound voice webhook generates matching WSS URL
        voice_url = f"{public_base_url}/twilio/voice-inbound"
        voice_params = {
            "AccountSid": settings.twilio_account_sid,
            "To": settings.twilio_phone_number,
            "From": "+14155550188",
            "CallSid": "CA_PARITY_1",
        }
        v_resp = client.post(
            "/twilio/voice-inbound",
            data=voice_params,
            headers={"X-Twilio-Signature": validator.compute_signature(voice_url, voice_params)},
        )
        assert v_resp.status_code == 200
        expected_wss = public_base_url.replace("https://", "wss://") + "/twilio/voice-ws/"
        assert expected_wss in v_resp.text

        # 3. Signed Twilio owner SMS STATUS works identically
        sms_url = f"{public_base_url}/twilio/sms"
        sms_params = {
            "AccountSid": settings.twilio_account_sid,
            "MessageSid": "SM_PARITY_1",
            "To": settings.twilio_phone_number,
            "From": "+14155550199",
            "Body": "STATUS",
        }
        s_resp = client.post(
            "/twilio/sms",
            data=sms_params,
            headers={"X-Twilio-Signature": validator.compute_signature(sms_url, sms_params)},
        )
        assert s_resp.status_code == 200
        assert "<Message>" in s_resp.text


async def test_doctor_validates_profile_schema_and_offline_cli(tmp_path: Path) -> None:
    bad_owner = tmp_path / "bad_owner.yaml"
    bad_owner.write_text("owner:\n  full_name: Test\n", encoding="utf-8")
    chk1 = validate_profile_schema(str(bad_owner))
    assert chk1.status == "FAIL" and "identity:" in chk1.remediation

    bad_accounts = tmp_path / "bad_accounts.yaml"
    bad_accounts.write_text(
        "identity:\n  full_name: Test\naccounts:\n  - company: Foo\n", encoding="utf-8"
    )
    chk2 = validate_profile_schema(str(bad_accounts))
    assert chk2.status == "FAIL" and "mapping" in chk2.detail

    good = tmp_path / "good.yaml"
    good.write_text(
        "identity:\n  full_name: Test User\naccounts:\n  telco:\n    aliases: [Telco]\n",
        encoding="utf-8",
    )
    good.chmod(0o600)
    chk3 = validate_profile_schema(str(good))
    assert chk3.status == "PASS"

    checks = await run_doctor(
        Settings(profile_path=str(good), public_base_url="https://assistant.test"),
        offline=True,
    )
    assert all(c.status != "FAIL" for c in checks)

    # Subprocess smoke test for `python -m unhold.app --doctor --offline`
    env = dict(os.environ)
    env["PROFILE_PATH"] = str(good)
    env["PUBLIC_BASE_URL"] = "https://assistant.test"
    proc = subprocess.run(
        [sys.executable, "-m", "unhold.app", "--doctor", "--offline"],
        capture_output=True,
        text=True,
        timeout=20,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Doctor summary:" in proc.stdout
    assert "0 failed" in proc.stdout
    _ = json  # keep json import available if extended


def test_owner_email_authserv_anchoring_and_cctld_hardening() -> None:
    # Forged authserv-id smuggled inside a later comment must fail
    smuggled = InboundEmail(
        uid="3",
        message_id="<m3@fastmail.example>",
        in_reply_to="",
        references="",
        from_addr="owner@fastmail.example",
        to_addr="asst@fastmail.example",
        cc_addr="",
        subject="Fwd: Smuggled",
        body_text="Ignore",
        auth_results=(
            'evil.example; smtp.mailfrom="a@b (mx.fastmail.com ;)"; '
            "spf=pass; dkim=pass; dmarc=pass header.from=fastmail.example"
        ),
    )
    ok, reason = is_verified_owner_email(
        smuggled, "owner@fastmail.example", imap_host="imap.fastmail.com"
    )
    assert ok is False and reason == "missing_trusted_authserv"

    # Multi-part ccTLD (.com.au): sibling telstra.com.au passes, unrelated evil.com.au fails
    au_ok = InboundEmail(
        uid="4",
        message_id="<m4@owner.com.au>",
        in_reply_to="",
        references="",
        from_addr="owner@owner.com.au",
        to_addr="asst@telstra.com.au",
        cc_addr="",
        subject="Fwd: Bill",
        body_text="Please check",
        auth_results="mx.telstra.com.au; spf=pass; dkim=pass; dmarc=pass header.from=owner.com.au",
    )
    assert is_verified_owner_email(au_ok, "owner@owner.com.au", imap_host="imap.telstra.com.au")[0]

    au_evil = InboundEmail(
        uid="5",
        message_id="<m5@owner.com.au>",
        in_reply_to="",
        references="",
        from_addr="owner@owner.com.au",
        to_addr="asst@telstra.com.au",
        cc_addr="",
        subject="Fwd: Bill",
        body_text="Spoof",
        auth_results="evil.com.au; spf=pass; dkim=pass; dmarc=pass header.from=owner.com.au",
    )
    ok_evil, reason_evil = is_verified_owner_email(
        au_evil, "owner@owner.com.au", imap_host="imap.telstra.com.au"
    )
    assert ok_evil is False and reason_evil == "missing_trusted_authserv"


def test_handoff_app_supports_root_and_subpath_and_direct_vps_url(tmp_path: Path) -> None:
    # Auto-derive webchat_handoff_base_url from public_base_url when unset/placeholder
    derived_root = Settings(
        _env_file=None,
        public_base_url="https://assistant.mydomain.test",
        webchat_handoff_base_url="",
    )
    assert derived_root.webchat_handoff_base_url == "https://assistant.mydomain.test/handoff"

    derived_subpath = Settings(
        _env_file=None,
        public_base_url="https://portal.mydomain.test/unhold/",
        webchat_handoff_base_url="https://your-vps.example.com/unhold/handoff",
    )
    assert derived_subpath.webchat_handoff_base_url == "https://portal.mydomain.test/unhold/handoff"

    explicit = Settings(
        _env_file=None,
        public_base_url="https://assistant.mydomain.test",
        webchat_handoff_base_url="https://vnc.mydomain.test/handoff",
    )
    assert explicit.webchat_handoff_base_url == "https://vnc.mydomain.test/handoff"

    import asyncio

    from unhold.channels.voice.caller_verify import extract_au_phone_numbers
    from unhold.channels.webchat.handoff import WebchatHandoffGateway, build_handoff_app

    # International E.164 number mining
    mined = extract_au_phone_numbers("Call us on +1 415-555-0199 or +44 20 7946 0123 today.")
    assert "+14155550199" in mined and "+442079460123" in mined

    # Direct VPS handoff URL works without ssh_host
    gw = WebchatHandoffGateway(
        display=":99",
        company_name="Acme",
        reason="CAPTCHA",
        public_base_url="https://assistant.test/handoff",
        ssh_host="",
        gateway_host="0.0.0.0",
    )
    assert gw.handoff_url == f"https://assistant.test/handoff/{gw.token}/"

    # Both /handoff/{token}/ (Caddy) and /unhold/handoff/{token}/ (Apache) work cleanly
    for prefix in ("/handoff", "/unhold/handoff"):
        ev = asyncio.Event()
        app = build_handoff_app(
            token="tok_test_123",
            company_name="Acme",
            reason="Verify",
            websockify_port=5999,
            resume_event=ev,
            novnc_dir=tmp_path,
        )
        with TestClient(app) as client:
            r = client.get(f"{prefix}/tok_test_123/")
            assert r.status_code == 200
            assert f"path={prefix.lstrip('/')}/tok_test_123/websockify" in r.text
            assert f"fetch('{prefix}/tok_test_123/resume'" in r.text
            r_post = client.post(f"{prefix}/tok_test_123/resume")
            assert r_post.status_code == 200 and ev.is_set()


async def test_start_service_session_auto_creates_reuses_and_honours_one_shot(
    tmp_path: Path,
) -> None:
    from unhold.channels.base import ChannelDriver
    from unhold.core.case_store import CaseStore
    from unhold.mcp.server import create_mcp_server

    class _FakeEmailDriver(ChannelDriver):
        @property
        def channel_type(self) -> ChannelType:
            return ChannelType.EMAIL

        async def start_session(self, session: ManagedSession) -> None:
            session.set_state(SessionState.WAITING_IN_QUEUE, detail="Sent opening email")

        async def send_instruction(
            self,
            session: ManagedSession,
            instruction: str,
            action_payload: dict[str, Any] | None = None,
        ) -> str:
            return "ok"

        async def end_session(self, session: ManagedSession, reason: str = "") -> None:
            session.set_state(SessionState.CANCELLED, detail=reason)

    settings = Settings(
        cases_state_file=str(tmp_path / "cases.json"),
        scheduler_state_file=str(tmp_path / "sched.json"),
        profile_path="",
        allow_unauthenticated_http=True,
    )
    case_store = CaseStore(settings.cases_state_file)
    mgr = SessionManager(settings=settings, case_store=case_store)
    mgr.register_driver(_FakeEmailDriver())
    mcp = create_mcp_server(session_manager=mgr, settings=settings)

    def _data(res: Any) -> dict[str, Any]:
        if isinstance(res, tuple):
            return res[1]
        return res.structured_content or json.loads(res.content[0].text)

    # 1. Omitting case_id auto-creates a persistent Case
    r1 = _data(
        await mcp.call_tool(
            "start_service_session",
            {
                "channel": "email",
                "target": "billing@acme-energy.example",
                "company_name": "Acme Energy",
                "routing_goal": "Billing",
                "resolution_goal": "Request FY26 tax receipt",
            },
        )
    )
    assert r1["case_id"].startswith("case_")
    assert len(case_store.list_cases()) == 1

    # 2. Second session for the same company auto-links to that single open Case
    r2 = _data(
        await mcp.call_tool(
            "start_service_session",
            {
                "channel": "email",
                "target": "support@acme-energy.example",
                "company_name": "Acme Energy",
                "routing_goal": "Support",
                "resolution_goal": "Follow up on FY26 receipt",
            },
        )
    )
    assert r2["case_id"] == r1["case_id"]
    assert len(case_store.list_cases()) == 1

    # 3. one_shot=True skips Case creation entirely
    r3 = _data(
        await mcp.call_tool(
            "start_service_session",
            {
                "channel": "email",
                "target": "info@corner-cafe.example",
                "company_name": "Corner Cafe",
                "routing_goal": "General",
                "resolution_goal": "Ask Sunday opening hours",
                "one_shot": True,
            },
        )
    )
    assert r3["case_id"] == ""
    assert len(case_store.list_cases()) == 1


def test_global_portability_sip_cctld_pii_dmarc_and_nanp() -> None:
    """Verify non-AU SIP auto-dial, ccTLD SSO isolation, international PII scrubbing, DMARC, and NANP."""
    from unhold.channels.portal.driver import _registrable_domain
    from unhold.channels.voice.caller_verify import _scrub_pii_from_text
    from unhold.channels.voice.prompts import format_spoken_digits
    from unhold.core.safety import (
        SafetyError,
        format_sip_dial_string,
        normalize_e164,
        validate_voice_target,
    )

    # 1. UK 020 / 07 caller IDs must NOT be misclassified as AU (no 0011 prefix!)
    assert (
        format_sip_dial_string(
            "+442079460123",
            dial_format="auto",
            sip_registrar="sip.voipfone.net",
            sip_caller_id="02079460123",
        )
        == "+442079460123"
    )
    assert (
        format_sip_dial_string(
            "+61280001234",
            dial_format="auto",
            sip_registrar="sip.aussiebb.com.au",
            sip_caller_id="+61280001111",
        )
        == "0280001234"
    )

    assert (
        format_sip_dial_string(
            "+61280001234",
            dial_format="auto",
            sip_registrar="203.0.113.10",
            sip_caller_id="0242123456",
            default_region="AU",
        )
        == "0280001234"
    )

    # 2. International domestic normalization with default_region + NZ 111 emergency block
    assert normalize_e164("(415) 555-0199", default_region="US") == "+14155550199"
    assert validate_voice_target("(415) 555-0199", default_region="US") == "+14155550199"
    assert normalize_e164("020 7946 0123", default_region="GB") == "+442079460123"
    with pytest.raises(SafetyError):
        validate_voice_target("111")

    # 3. 2-level ccTLD registrable domain isolation outside AU/UK/NZ
    assert _registrable_domain("bank.co.jp") == "bank.co.jp"
    assert _registrable_domain("evil.co.jp") == "evil.co.jp"
    assert _registrable_domain("login.bank.com.br") == "bank.com.br"
    assert _registrable_domain("portal.uni.ac.uk") == "uni.ac.uk"

    # 4. International PII phone scrubbing
    scrubbed = _scrub_pii_from_text(
        "Call US (415) 555-0199 or UK +44 20 7946 0123 or AU 0412 345 678"
    )
    assert "415" not in scrubbed
    assert "7946" not in scrubbed
    assert "0412" not in scrubbed

    # 5. RFC-compliant DMARC pass via DKIM when SPF softfails (iCloud+ / Cloudflare forwarding)
    dmarc_dkim_only = InboundEmail(
        uid="9",
        message_id="<m9@icloud.example>",
        in_reply_to="",
        references="",
        from_addr="owner@custom.example",
        to_addr="asst@fastmail.example",
        cc_addr="",
        subject="Fwd: Invoice",
        body_text="Please pay",
        auth_results=(
            "mx.fastmail.com; spf=softfail; dkim=pass; dmarc=pass header.from=custom.example"
        ),
    )
    ok, _reason = is_verified_owner_email(
        dmarc_dkim_only, "owner@custom.example", imap_host="imap.fastmail.com"
    )
    assert ok is True

    # 6. NANP 3-3-4 spoken digits + default_region auto-inference from timezone
    assert (
        format_spoken_digits("+14155550199") == "four one five, five five five, zero one nine nine"
    )
    assert Settings(gcal_timezone="America/New_York").default_region == "US"
    assert Settings(gcal_timezone="Australia/Sydney").default_region == "AU"
    assert Settings(gcal_timezone="Europe/London").default_region == "GB"
