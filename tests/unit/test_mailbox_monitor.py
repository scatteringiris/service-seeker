"""Unit tests for MailboxMonitor: SPF/DKIM verification, adaptive polling, forward intake, & tidying."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.email.driver import (
    EmailChannelDriver,
    _EmailRuntime,
    compute_adaptive_poll_interval,
)
from service_seeker.channels.email.mailbox_monitor import (
    MailboxMonitor,
    classify_inbox_noise,
    is_verified_owner_email,
)
from service_seeker.channels.email.transport import InboundEmail
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.notifier import UserNotifier
from service_seeker.core.scheduler import SessionScheduler
from service_seeker.core.session_manager import ManagedSession, SessionManager


class _FakeTransport:
    def __init__(self, inbox: list[InboundEmail] | None = None) -> None:
        self.inbox: list[InboundEmail] = list(inbox or [])
        self.sent: list[dict[str, Any]] = []
        self.archived: list[tuple[list[str], str]] = []
        self._counter = 0

    async def send_email(
        self,
        *,
        to_addr: str,
        subject: str,
        body: str,
        cc_addr: str = "",
        in_reply_to: str = "",
        references: list[str] | None = None,
    ) -> str:
        self._counter += 1
        mid = f"<sent-{self._counter}@gmail.com>"
        self.sent.append(
            {
                "id": mid,
                "to": to_addr,
                "cc": cc_addr,
                "subject": subject,
                "body": body,
                "in_reply_to": in_reply_to,
                "references": list(references or []),
            }
        )
        return mid

    async def fetch_thread_replies(self, **_kwargs: Any) -> list[InboundEmail]:
        return []

    async def fetch_inbox_messages(
        self, *, limit: int = 50, unseen_only: bool = False
    ) -> list[InboundEmail]:
        return list(self.inbox[-limit:])

    async def archive_messages(
        self, uids: list[str], *, label: str = "ServiceSeeker/Archived"
    ) -> int:
        self.archived.append((list(uids), label))
        return len(uids)


class _StubChannelDriver(ChannelDriver):
    def __init__(self, channel: ChannelType) -> None:
        self._channel = channel
        self.started: list[ManagedSession] = []
        self.instructions: list[tuple[str, str]] = []

    @property
    def channel_type(self) -> ChannelType:
        return self._channel

    async def start_session(self, session: ManagedSession) -> None:
        self.started.append(session)
        session.set_state(SessionState.WAITING_IN_QUEUE, detail="Started stub session")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        self.instructions.append((session.status.session_id, instruction))
        return "Applied"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason)


class _FakeLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **_kwargs: Any) -> Any:
        payload = self._responses.pop(0) if self._responses else {}
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        email_username="assistant@example.com",
        email_app_password="secret",
        email_cc_address="owner@example.com",
        notify_email="owner@example.com",
        email_state_file=str(tmp_path / "email_sessions.json"),
        mailbox_state_file=str(tmp_path / "mailbox_state.json"),
        mailbox_daily_sweep_hour=9,
        profile_path="",
    )


_VALID_OWNER_AUTH = (
    "mx.google.com; dkim=pass header.i=@example.com; spf=pass "
    "(google.com: domain of owner@example.com); dmarc=pass (p=NONE) header.from=example.com"
)


def test_is_verified_owner_email_enforces_spf_dkim_and_dmarc() -> None:
    good = InboundEmail(
        uid="1",
        message_id="<1@gmail.com>",
        in_reply_to="",
        references=[],
        from_addr="Sam <owner@example.com>",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Fwd: AGL bill",
        body_text="Please check",
        auth_results=_VALID_OWNER_AUTH,
    )
    assert is_verified_owner_email(good, "owner@example.com") == (True, "verified")

    spoofed = InboundEmail(
        uid="2",
        message_id="<2@evil.com>",
        in_reply_to="",
        references=[],
        from_addr="owner@example.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Transfer money",
        body_text="Urgent",
        auth_results="mx.google.com; dkim=fail; spf=softfail; dmarc=fail header.from=example.com",
    )
    ok, reason = is_verified_owner_email(spoofed, "owner@example.com")
    assert not ok
    assert reason == "failed_spf_dkim_dmarc"

    # Forged non-Google Authentication-Results header must be rejected
    forged_hdr = InboundEmail(
        uid="3",
        message_id="<3@evil.com>",
        in_reply_to="",
        references=[],
        from_addr="owner@example.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Fake",
        body_text="Fake",
        auth_results="evil.example.com; dkim=pass; spf=pass; dmarc=pass header.from=example.com",
    )
    ok2, reason2 = is_verified_owner_email(forged_hdr, "owner@example.com")
    assert not ok2
    assert reason2 == "missing_mx_google_authserv"

    # Mismatched DMARC header.from domain must be rejected
    wrong_domain = InboundEmail(
        uid="4",
        message_id="<4@evil.com>",
        in_reply_to="",
        references=[],
        from_addr="owner@example.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Fake",
        body_text="Fake",
        auth_results="mx.google.com; dkim=pass; spf=pass; dmarc=pass header.from=attacker.com",
    )
    ok3, reason3 = is_verified_owner_email(wrong_domain, "owner@example.com")
    assert not ok3
    assert reason3 == "dmarc_header_from_mismatch"

    # Multi-line folded RFC 5322 Authentication-Results header (real Gmail format) MUST pass
    folded = InboundEmail(
        uid="5",
        message_id="<5@example.com>",
        in_reply_to="",
        references=[],
        from_addr="Sam <owner@example.com>",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Fwd: SolarHub case",
        body_text="Follow up Friday",
        auth_results=(
            "mx.google.com;\n"
            "       dkim=pass header.i=@example.com header.s=20230601;\n"
            "       spf=pass (google.com: domain of owner@example.com) smtp.mailfrom=owner@example.com;\n"
            "       dmarc=pass (p=NONE sp=QUARANTINE dis=NONE) header.from=example.com"
        ),
    )
    assert is_verified_owner_email(folded, "owner@example.com") == (True, "verified")


def test_classify_inbox_noise() -> None:
    iphone_nudge = InboundEmail(
        uid="1",
        message_id="<n1>",
        in_reply_to="",
        references=[],
        from_addr="no-reply@google.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Alex, finish setting up your Apple iPhone with Google",
        body_text="...",
    )
    assert classify_inbox_noise(iphone_nudge) == "routine_noise"

    sec_alert = InboundEmail(
        uid="2",
        message_id="<n2>",
        in_reply_to="",
        references=[],
        from_addr="no-reply@accounts.google.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Security alert",
        body_text="New sign-in",
    )
    assert classify_inbox_noise(sec_alert) == "security_alert"

    human = InboundEmail(
        uid="3",
        message_id="<n3>",
        in_reply_to="",
        references=[],
        from_addr="support@solaredge.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Modbus TCP enabled",
        body_text="Done!",
    )
    assert classify_inbox_noise(human) == "other"


def test_compute_adaptive_poll_interval() -> None:
    tz = timezone(timedelta(hours=11))
    now_biz = datetime(2026, 11, 25, 11, 0, tzinfo=tz)
    assert compute_adaptive_poll_interval(now_biz - timedelta(minutes=30), now=now_biz) == 300.0
    assert compute_adaptive_poll_interval(now_biz - timedelta(hours=5), now=now_biz) == 900.0
    assert compute_adaptive_poll_interval(now_biz - timedelta(hours=30), now=now_biz) == 3600.0

    now_night = datetime(2026, 11, 25, 22, 0, tzinfo=tz)
    assert compute_adaptive_poll_interval(now_night - timedelta(hours=5), now=now_night) == 3600.0


@pytest.mark.asyncio
async def test_mailbox_monitor_auto_starts_low_risk_forward(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    transport = _FakeTransport(
        inbox=[
            InboundEmail(
                uid="10",
                message_id="<fwd-1@gmail.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Fwd: Your AGL invoice",
                body_text="Alex please chat with AGL and ask why the supply charge went up.",
                raw_body_text="Alex please chat with AGL and ask why the supply charge went up.\n---------- Forwarded message ---------\nFrom: noreply@agl.com.au\nInvoice #12345",
                auth_results=_VALID_OWNER_AUTH,
            )
        ]
    )
    llm = _FakeLLM(
        [
            {
                "company_name": "AGL",
                "channel": "webchat",
                "target": "https://www.agl.com.au/help-and-support/contact-us",
                "routing_goal": "Reach AGL billing support",
                "resolution_goal": "Find out why the supply charge increased on invoice #12345",
                "context_facts": {"invoice_number": "12345"},
                "allowed_decisions": [],
                "must_ask_user_for": ["Approving any payment or plan change"],
                "risk_level": "low",
                "proposed_plan": "Open AGL webchat and ask why the supply charge increased on invoice #12345.",
                "clarifying_questions": [],
            }
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier)
    webchat_stub = _StubChannelDriver(ChannelType.WEBCHAT)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    sm.register_driver(webchat_stub)
    sm.register_driver(email_driver)

    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
        llm_client=llm,
    )
    res = await monitor.run_sweep(archive_noise=True, notify_digest=True)

    assert len(res["owner_forwards_started"]) == 1
    assert res["owner_forwards_started"][0]["company_name"] == "AGL"
    assert res["owner_forwards_started"][0]["channel"] == "webchat"
    assert len(webchat_stub.started) == 1
    assert any("On it!" in s["body"] for s in transport.sent)
    assert (["10"], "ServiceSeeker/Handled") in transport.archived


@pytest.mark.asyncio
async def test_mailbox_monitor_confirms_high_risk_forward_then_launches_on_go(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    fwd = InboundEmail(
        uid="20",
        message_id="<fwd-cancel@gmail.com>",
        in_reply_to="",
        references=[],
        from_addr="owner@example.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Fwd: Renewal notice",
        body_text="Should we cancel this?",
        raw_body_text="Should we cancel this?\nFrom: support@example.com.au",
        auth_results=_VALID_OWNER_AUTH,
    )
    transport = _FakeTransport(inbox=[fwd])
    llm = _FakeLLM(
        [
            {
                "company_name": "Example Co",
                "channel": "email",
                "target": "support@example.com.au",
                "routing_goal": "Contact Example Co billing",
                "resolution_goal": "Cancel the auto-renewal and get confirmation",
                "context_facts": {},
                "allowed_decisions": [],
                "must_ask_user_for": ["Cancelling service"],
                "risk_level": "needs_confirmation",
                "proposed_plan": "Email support@example.com.au to cancel your renewal.",
                "clarifying_questions": ["Confirm you want me to cancel the renewal?"],
            }
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier)
    email_stub = _StubChannelDriver(ChannelType.EMAIL)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    sm.register_driver(email_stub)

    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
        llm_client=llm,
    )
    res1 = await monitor.run_sweep(archive_noise=True, notify_digest=True)
    assert len(res1["owner_forwards_pending"]) == 1
    assert len(email_stub.started) == 0
    confirm_id = transport.sent[-1]["id"]
    assert "Reply 'go'" in transport.sent[-1]["body"]
    assert "support@example.com.au" in transport.sent[-1]["body"]
    assert "Example Co" in transport.sent[-1]["body"]

    # Now Sam replies "go"
    transport.inbox = [
        InboundEmail(
            uid="21",
            message_id="<go-reply@gmail.com>",
            in_reply_to=confirm_id,
            references=["<fwd-cancel@gmail.com>", confirm_id],
            from_addr="owner@example.com",
            to_addr="assistant@example.com",
            cc_addr="",
            subject="Re: Fwd: Renewal notice",
            body_text="go",
            auth_results=_VALID_OWNER_AUTH,
        )
    ]
    res2 = await monitor.run_sweep(archive_noise=True, notify_digest=True)
    assert len(res2["owner_forwards_started"]) == 1
    assert len(email_stub.started) == 1
    assert "starting now" in transport.sent[-1]["body"].lower()


@pytest.mark.asyncio
async def test_mailbox_monitor_cc_reply_spoof_and_noise_housekeeping(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    transport = _FakeTransport(
        inbox=[
            # 1. Owner CC'd Alex on active SolarEdge thread -> log only, no duplicate session
            InboundEmail(
                uid="31",
                message_id="<cam-cc@gmail.com>",
                in_reply_to="<solaredge-1@gmail.com>",
                references=["<solaredge-1@gmail.com>"],
                from_addr="owner@example.com",
                to_addr="support@installer.com.au",
                cc_addr="assistant@example.com",
                subject="Re: Request to remotely enable Modbus TCP on SolarEdge inverter",
                body_text="Thanks, please go ahead.",
                auth_results=_VALID_OWNER_AUTH,
            ),
            # 2. Spoofed owner email -> reject and alert
            InboundEmail(
                uid="32",
                message_id="<spoof@bad.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Wire money now",
                body_text="Do it",
                auth_results="mx.google.com; dkim=none; spf=fail",
            ),
            # 3. Routine Google noise -> archive silently
            InboundEmail(
                uid="33",
                message_id="<noise@google.com>",
                in_reply_to="",
                references=[],
                from_addr="no-reply@google.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Alex, finish setting up your Apple iPhone with Google",
                body_text="Setup",
            ),
            # 4. Security alert -> include in digest & archive to Notified
            InboundEmail(
                uid="34",
                message_id="<sec@accounts.google.com>",
                in_reply_to="",
                references=[],
                from_addr="no-reply@accounts.google.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Security alert",
                body_text="New sign-in detected",
            ),
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    sm.register_driver(email_driver)

    # Seed active SolarEdge session
    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="support@installer.com.au",
        company_name="SolarEdge Installer",
        routing_goal="Enable Modbus TCP",
        resolution_goal="Get Modbus TCP enabled",
    )
    session = ManagedSession(brief)
    session.set_state(SessionState.WAITING_IN_QUEUE, detail="Waiting")
    session.driver_context["email_runtime"] = _EmailRuntime(
        subject="Request to remotely enable Modbus TCP on SolarEdge inverter",
        thread_message_ids=["<solaredge-1@gmail.com>"],
        seen_message_ids=["<solaredge-1@gmail.com>"],
    )
    sm._sessions[session.status.session_id] = session

    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
    )
    res = await monitor.run_sweep(archive_noise=True, notify_digest=True)

    assert res["owner_cc_logged"] == 1
    assert res["spoofed_rejected"] == 1
    assert res["archived_noise"] == 1
    assert len(res["attention_items"]) == 2  # spoofed + security alert
    assert any("[Service] Inbox Needs Attention" in s["subject"] for s in transport.sent)
    assert (["33"], "ServiceSeeker/Archived") in transport.archived
    assert (["32", "34"], "ServiceSeeker/Notified") in transport.archived
    # SolarEdge CC email (#31) was NOT archived because the session is still active
    all_archived_uids = [u for uids, _ in transport.archived for u in uids]
    assert "31" not in all_archived_uids


@pytest.mark.asyncio
async def test_mailbox_monitor_schedules_deferred_forward_and_cancels_on_reply(
    tmp_path: Path,
) -> None:
    settings = Settings(
        email_username="assistant@example.com",
        email_app_password="secret",
        email_cc_address="owner@example.com",
        notify_email="owner@example.com",
        email_state_file=str(tmp_path / "email_sessions.json"),
        mailbox_state_file=str(tmp_path / "mailbox_state.json"),
        scheduler_state_file=str(tmp_path / "scheduled_sessions.json"),
        mailbox_daily_sweep_hour=9,
        profile_path="",
    )
    future_dt = (datetime.now().astimezone() + timedelta(days=2)).replace(
        hour=9, minute=0, second=0, microsecond=0
    )
    transport = _FakeTransport(
        inbox=[
            InboundEmail(
                uid="40",
                message_id="<fwd-solarhub@gmail.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Fwd: SolarHub Case #SH-9921 Opened",
                body_text="Follow up in 2 days at 9am if they haven't enabled Modbus TCP yet.",
                raw_body_text="Follow up in 2 days at 9am if they haven't enabled Modbus TCP yet.\n---------- Forwarded message ---------\nFrom: support@solarhub.net.au\nCase #SH-9921 opened.",
                auth_results=_VALID_OWNER_AUTH,
            )
        ]
    )
    llm = _FakeLLM(
        [
            {
                "company_name": "SolarHub",
                "channel": "email",
                "target": "support@solarhub.net.au",
                "routing_goal": "Follow up on SolarHub Case #SH-9921",
                "resolution_goal": "Confirm Modbus TCP has been enabled on SolarEdge inverter under Case #SH-9921",
                "context_facts": {"case_number": "SH-9921"},
                "allowed_decisions": [],
                "must_ask_user_for": [],
                "scheduled_for": future_dt.isoformat(),
                "risk_level": "low",
                "proposed_plan": "Email support@solarhub.net.au in 2 days at 9am to follow up on Case #SH-9921.",
                "clarifying_questions": [],
            }
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier)
    email_stub = _StubChannelDriver(ChannelType.EMAIL)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    sm.register_driver(email_stub)
    scheduler = SessionScheduler(session_manager=sm, settings=settings, notifier=notifier)

    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        scheduler=scheduler,
        settings=settings,
        transport=transport,
        llm_client=llm,
    )
    res1 = await monitor.run_sweep(archive_noise=True, notify_digest=True)

    assert len(res1["owner_forwards_scheduled"]) == 1
    assert len(res1["owner_forwards_started"]) == 0
    assert len(email_stub.started) == 0
    job_id = res1["owner_forwards_scheduled"][0]["job_id"]
    assert len(scheduler.list_jobs(include_completed=False)) == 1
    confirm_id = transport.sent[-1]["id"]
    assert "Scheduled!" in transport.sent[-1]["body"]

    # Sam replies "cancel" before the job fires -> cancels the scheduled job
    transport.inbox = [
        InboundEmail(
            uid="41",
            message_id="<cancel-solarhub@gmail.com>",
            in_reply_to=confirm_id,
            references=["<fwd-solarhub@gmail.com>", confirm_id],
            from_addr="owner@example.com",
            to_addr="assistant@example.com",
            cc_addr="",
            subject="Re: Fwd: SolarHub Case #SH-9921 Opened",
            body_text="cancel, they already enabled it!",
            auth_results=_VALID_OWNER_AUTH,
        )
    ]
    res2 = await monitor.run_sweep(archive_noise=True, notify_digest=True)
    assert res2["scheduled_jobs_cancelled"] == [job_id]
    assert len(scheduler.list_jobs(include_completed=False)) == 0
    assert "Cancelled the scheduled follow-up" in transport.sent[-1]["body"]


@pytest.mark.asyncio
async def test_owner_forward_fyi_logs_to_matching_case_without_starting_session(
    tmp_path: Path,
) -> None:
    from service_seeker.core.case_store import CaseStatus, CaseStore

    settings = _make_settings(tmp_path)
    case_store = CaseStore(tmp_path / "cases.json")
    vero_case = case_store.create_case(
        company_name="Vero Insurance",
        title="Workmanship repair follow-up",
        overall_goal="Get update on Capital SMART inspection photos",
        references={"claim_number": "CLM-554433"},
    )

    transport = _FakeTransport(
        inbox=[
            InboundEmail(
                uid="50",
                message_id="<fwd-vero-fyi@gmail.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Fwd: Claim CLM-554433 Update",
                body_text=(
                    "FYI, please log this to the Vero case.\n\n"
                    "---------- Forwarded message ---------\n"
                    "From: claims@vero.com.au\n"
                    "Hi Sam, we received the photos from Capital SMART and the assessor "
                    "will review by Friday."
                ),
                auth_results=_VALID_OWNER_AUTH,
            )
        ]
    )
    llm = _FakeLLM(
        [
            {
                "intent": "log_to_case",
                "case_id": vero_case.case_id,
                "case_summary": (
                    "Vero confirmed receipt of Capital SMART inspection photos for CLM-554433; "
                    "assessor reviewing by Friday."
                ),
                "case_next_action": "Wait for assessor outcome on Friday.",
                "case_status": "waiting_on_provider",
                "company_name": "Vero Insurance",
                "channel": "email",
                "target": "",
                "routing_goal": "",
                "resolution_goal": "",
                "context_facts": {},
                "allowed_decisions": [],
                "must_ask_user_for": [],
                "scheduled_for": "",
                "risk_level": "low",
                "proposed_plan": "Log update to Vero case.",
                "clarifying_questions": [],
            }
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier, case_store=case_store)
    email_stub = _StubChannelDriver(ChannelType.EMAIL)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    sm.register_driver(email_stub)

    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
        llm_client=llm,
    )
    res = await monitor.run_sweep(archive_noise=True, notify_digest=True)

    assert len(res["owner_forwards_logged"]) == 1
    assert res["owner_forwards_logged"][0]["case_id"] == vero_case.case_id
    assert len(res["owner_forwards_started"]) == 0
    assert len(res["owner_forwards_scheduled"]) == 0
    assert len(email_stub.started) == 0

    updated = case_store.get_case(vero_case.case_id)
    assert updated.status == CaseStatus.WAITING_ON_PROVIDER
    assert updated.next_action == "Wait for assessor outcome on Friday."
    assert any(
        ev.event_type == "inbound_email"
        and ev.direction == "inbound"
        and ev.metadata.get("forwarded_by_owner") is True
        and not ev.metadata.get("unverified")
        and "CLM-554433" in ev.summary
        for ev in updated.timeline
    )
    assert f"Logged to case {vero_case.case_id}" in transport.sent[-1]["body"]
    assert (["50"], "ServiceSeeker/Handled") in transport.archived


@pytest.mark.asyncio
async def test_owner_forward_fyi_fallback_matches_by_reference_and_resolves(
    tmp_path: Path,
) -> None:
    from service_seeker.core.case_store import CaseStatus, CaseStore

    settings = _make_settings(tmp_path)
    case_store = CaseStore(tmp_path / "cases.json")
    vero_case = case_store.create_case(
        company_name="Vero Insurance",
        title="Workmanship repair follow-up",
        overall_goal="Get update on claim",
        references={"claim_number": "CLM-554433"},
    )

    transport = _FakeTransport(
        inbox=[
            InboundEmail(
                uid="51",
                message_id="<fwd-vero-close@gmail.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Fwd: Claim CLM-554433 Approved",
                body_text=(
                    "Log this and close the case, all sorted!\n\n"
                    "---------- Forwarded message ---------\n"
                    "Your rework for claim CLM-554433 is approved."
                ),
                auth_results=_VALID_OWNER_AUTH,
            )
        ]
    )
    llm = _FakeLLM(
        [
            {
                "intent": "log_to_case",
                "case_id": "",
                "case_summary": "Vero approved rework for claim CLM-554433.",
                "case_next_action": "",
                "case_status": "resolved",
                "company_name": "Vero",
                "channel": "email",
                "target": "",
                "routing_goal": "",
                "resolution_goal": "",
                "context_facts": {},
                "allowed_decisions": [],
                "must_ask_user_for": [],
                "scheduled_for": "",
                "risk_level": "low",
                "proposed_plan": "Log and close case.",
                "clarifying_questions": [],
            }
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier, case_store=case_store)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
        llm_client=llm,
    )
    res = await monitor.run_sweep(archive_noise=True, notify_digest=True)
    assert len(res["owner_forwards_logged"]) == 1
    assert res["owner_forwards_logged"][0]["status"] == "resolved"
    assert case_store.get_case(vero_case.case_id).status == CaseStatus.RESOLVED


@pytest.mark.asyncio
async def test_owner_forward_fyi_unmatched_case_replies_cleanly(tmp_path: Path) -> None:
    from service_seeker.core.case_store import CaseStore

    settings = _make_settings(tmp_path)
    case_store = CaseStore(tmp_path / "cases.json")

    transport = _FakeTransport(
        inbox=[
            InboundEmail(
                uid="52",
                message_id="<fwd-unmatched@gmail.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Fwd: Random Receipt",
                body_text="FYI log to case",
                auth_results=_VALID_OWNER_AUTH,
            )
        ]
    )
    llm = _FakeLLM(
        [
            {
                "intent": "log_to_case",
                "case_id": "",
                "case_summary": "Receipt forwarded.",
                "case_next_action": "",
                "case_status": "",
                "company_name": "Unknown Co",
                "channel": "email",
                "target": "",
                "routing_goal": "",
                "resolution_goal": "",
                "context_facts": {},
                "allowed_decisions": [],
                "must_ask_user_for": [],
                "scheduled_for": "",
                "risk_level": "low",
                "proposed_plan": "",
                "clarifying_questions": [],
            }
        ]
    )

    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier, case_store=case_store)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
        llm_client=llm,
    )
    res = await monitor.run_sweep(archive_noise=True, notify_digest=True)
    assert res["owner_forwards_logged"] == []
    assert res["owner_forwards_started"] == []
    assert "couldn't match it to an open case" in transport.sent[-1]["body"]
    assert (["52"], "ServiceSeeker/Handled") in transport.archived


@pytest.mark.asyncio
async def test_owner_reply_all_with_assistant_in_to_and_vendor_in_cc_does_not_double_email(
    tmp_path: Path,
) -> None:
    """Reply All on assistant's own email puts assistant in To: and vendor in Cc: -> log only."""
    settings = _make_settings(tmp_path)
    transport = _FakeTransport(inbox=[])
    notifier = UserNotifier(settings, email_transport=transport)
    sm = SessionManager(settings=settings, notifier=notifier)
    email_driver = EmailChannelDriver(
        settings=settings, transport=transport, enable_background_polling=False
    )
    sm.register_driver(email_driver)

    session = ManagedSession(
        CaseBrief(
            session_id="em_reply_all",
            channel=ChannelType.EMAIL,
            target="vendor@example.com",
            company_name="Example Vendor",
            routing_goal="Quote",
            resolution_goal="Get quote",
        )
    )
    session.driver_context["email_runtime"] = _EmailRuntime(
        messages=[],
        subject="Quote request",
        thread_message_ids=["<open-msg@example.com>"],
        seen_message_ids=["<open-msg@example.com>"],
    )
    session.set_state(SessionState.WAITING_IN_QUEUE)
    sm._sessions[session.status.session_id] = session

    # Owner hits Reply All on assistant's email: To=assistant, Cc=vendor
    transport.inbox = [
        InboundEmail(
            uid="60",
            message_id="<owner-reply-all@example.com>",
            in_reply_to="<open-msg@example.com>",
            references=["<open-msg@example.com>"],
            from_addr="owner@example.com",
            to_addr="assistant@example.com",
            cc_addr="vendor@example.com",
            subject="Re: Quote request",
            body_text="Hi team, just following up directly!",
            auth_results=_VALID_OWNER_AUTH,
        )
    ]

    monitor = MailboxMonitor(
        session_manager=sm,
        email_driver=email_driver,
        notifier=notifier,
        settings=settings,
        transport=transport,
    )
    res = await monitor.run_sweep(archive_noise=True, notify_digest=True)
    assert res["owner_cc_logged"] == 1
    assert res["owner_instructions_applied"] == 0
    assert transport.sent == []


@pytest.mark.asyncio
async def test_fastapi_lifespan_starts_and_stops_mailbox_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from service_seeker.app import create_app

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    settings = Settings(
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
        email_username="assistant@example.com",
        email_app_password="app-password",
        email_state_file=str(tmp_path / "email_sessions.json"),
        mailbox_state_file=str(tmp_path / "mailbox_state.json"),
        scheduler_state_file=str(tmp_path / "sched.json"),
        cases_state_file=str(tmp_path / "cases.json"),
        missions_state_file=str(tmp_path / "missions.json"),
        profile_path="",
        mailbox_monitor_enabled=True,
    )
    app = create_app(settings=settings)
    monitor = app.state.mailbox_monitor
    assert monitor is not None
    # Simulate synchronous create_app() before Uvicorn starts the event loop
    await monitor.stop()
    assert monitor._task is None

    async with app.router.lifespan_context(app):
        assert monitor._task is not None
        assert not monitor._task.done()

    assert monitor._task is None


def test_restore_persisted_email_sessions_wires_state_change_observer(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    sm1 = SessionManager(settings=settings)
    driver1 = EmailChannelDriver(settings=settings, enable_background_polling=False)
    sm1.register_driver(driver1)
    sess = ManagedSession(
        CaseBrief(
            session_id="restored_em_1",
            channel=ChannelType.EMAIL,
            target="vendor@example.com",
            company_name="Example Co",
            routing_goal="Quote",
            resolution_goal="Get quote",
        )
    )
    rt = _EmailRuntime(messages=[], subject="Quote", thread_message_ids=["<m1@example.com>"])
    driver1._persist_session(sess, rt)

    # Reload into a fresh SessionManager (simulating daemon restart)
    sm2 = SessionManager(settings=settings)
    driver2 = EmailChannelDriver(settings=settings, enable_background_polling=False)
    observed: list[tuple[str, SessionState]] = []
    sm2.add_state_observer(lambda s, _old, new: observed.append((s.status.session_id, new)))
    count = driver2.restore_persisted_sessions(sm2)
    assert count == 1

    reloaded = sm2.get_session("restored_em_1")
    reloaded.set_state(SessionState.RESOLVED, detail="Replied after restart")
    assert observed == [("restored_em_1", SessionState.RESOLVED)]
