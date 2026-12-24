"""Hermetic $0 E2E tests for `mode='case_followup'` autonomous multi-channel Case Autopilot.

Verifies:
1. Attaching a `case_followup` mission via MCP (`start_mission`) to an existing `ServiceCase`,
   scheduling a voice follow-up with business-hours clamping via `SessionScheduler`, reacting to
   an inbound email event via `CaseStore` observer (cancelling the stale scheduled job and
   launching an immediate follow-up), and completing once the goal is achieved.
2. Code-level known-target allowlist guardrail: proposing an unknown third-party target pauses in
   `AWAITING_OWNER` until owner replies `GO`.
3. Cancelling a `case_followup` mission cancels its pending scheduled job while keeping the
   underlying `ServiceCase` open.
4. Enforcing `max_attempts` budget (transitions cleanly to `EXHAUSTED`).
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from unhold.core.case_store import CaseEvent, CaseStatus, CaseStore
from unhold.core.mission import (
    Mission,
    MissionRunner,
    MissionStatus,
    MissionStore,
    _clamp_to_business_hours,
)
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.scheduler import SessionScheduler
from unhold.core.session_manager import (
    ManagedSession,
    SessionManager,
    extract_contact_hours_from_text,
)
from unhold.mcp.server import create_mcp_server

from .conftest import make_e2e_settings


class _StubChannelDriver:
    """Minimal in-memory channel driver that records launched briefs and lets tests resolve them."""

    def __init__(self, channel: ChannelType) -> None:
        self.channel_type = channel
        self.started_sessions: list[ManagedSession] = []

    async def start_session(self, session: ManagedSession) -> None:
        session.set_state(SessionState.IN_CONVERSATION, detail="Stub session active")
        self.started_sessions.append(session)

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        action_payload: dict[str, Any] | None = None,
    ) -> None:
        return

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason or "Ended")


async def _call_tool(mcp: Any, name: str, args: dict[str, Any]) -> Any:
    res = await mcp.call_tool(name, args)
    blocks = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
    if isinstance(blocks, list) and blocks:
        text = getattr(blocks[0], "text", None)
        if isinstance(text, str):
            return json.loads(text)
    return res


def test_clamp_to_business_hours_rolls_weekends_and_after_hours_to_next_weekday_morning() -> None:
    """Saturday night and late Friday voice calls must roll forward to Monday 09:30 local time."""
    tz = ZoneInfo("Australia/Sydney")
    # Saturday 2026-12-26 22:00 AEDT -> Monday 2026-12-28 09:30 AEDT
    sat_night = datetime(2026, 12, 26, 22, 0, tzinfo=tz)
    clamped = _clamp_to_business_hours(sat_night, "Australia/Sydney").astimezone(tz)
    assert clamped.weekday() == 0  # Monday
    assert (clamped.hour, clamped.minute) == (9, 30)

    # Tuesday 11:15 AEDT stays unchanged
    tue_midday = datetime(2026, 12, 29, 11, 15, tzinfo=tz)
    clamped_tue = _clamp_to_business_hours(tue_midday, "Australia/Sydney").astimezone(tz)
    assert clamped_tue == tue_midday


@pytest.mark.asyncio
async def test_case_followup_dynamic_scheduling_inbound_reply_and_completion_e2e(
    tmp_path: Path,
) -> None:
    """Full lifecycle: attach -> schedule voice -> inbound email wakes planner -> email -> complete."""
    settings = make_e2e_settings(tmp_path, gcal_timezone="Australia/Sydney")
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    email_driver = _StubChannelDriver(ChannelType.EMAIL)
    voice_driver = _StubChannelDriver(ChannelType.VOICE)
    sm.register_driver(email_driver)
    sm.register_driver(voice_driver)
    scheduler = SessionScheduler(session_manager=sm, settings=settings)
    notifier = AsyncMock()

    case = case_store.create_case(
        company_name="Acme Insurance",
        title="Bonnet Paint Warranty (Claim CLM-555123)",
        overall_goal="Confirm full bonnet respray booking date with repairer.",
        references={
            "claim_number": "CLM-555123",
            "insurer_email": "claims@acme.example",
            "repairer_phone": "(02) 7258 4077",
        },
    )

    # Scripted planner decisions across the 3 triggers
    # 1. Attach -> schedule voice call to known repairer on a weekend night (gets clamped!)
    # 2. Inbound email reply -> immediately email claims@acme.example to confirm dates
    # 3. Email session resolves -> complete mission!
    future_sat = (datetime.now(UTC) + timedelta(days=3)).replace(
        hour=12, minute=0, second=0, microsecond=0
    )
    plans = [
        {
            "action": "schedule_contact",
            "channel": "voice",
            "company_name": "Metro Smash Repairs",
            "target": "+61272584077",
            "run_at_iso": future_sat.isoformat(),
            "routing_goal": "Speak to booking coordinator",
            "resolution_goal": "Confirm bonnet respray drop-off date for CLM-555123",
            "reason": "Insurer confirmed repairer will contact us; schedule conditional check-in.",
        },
        {
            "action": "schedule_contact",
            "channel": "email",
            "company_name": "Acme Insurance",
            "target": "claims@acme.example",
            "run_at_iso": "",
            "routing_goal": "Claims team",
            "resolution_goal": "Reply confirming 12 Jan drop-off and courtesy car",
            "reason": "Provider replied by email asking for drop-off confirmation.",
        },
        {
            "action": "complete",
            "summary": "Bonnet respray booked for 12 Jan with courtesy car confirmed.",
        },
    ]
    triggers_seen: list[str] = []

    async def _scripted_planner(_mission: Mission, _case: Any, trigger: str) -> dict[str, Any]:
        triggers_seen.append(trigger)
        return plans.pop(0)

    mission_store = MissionStore(settings.missions_state_file)
    runner = MissionRunner(
        mission_store=mission_store,
        session_manager=sm,
        case_store=case_store,
        scheduler=scheduler,
        notifier=notifier,
        settings=settings,
        planner_override=_scripted_planner,
    )
    mcp = create_mcp_server(
        session_manager=sm,
        settings=settings,
        scheduler=scheduler,
        mission_runner=runner,
    )

    # 1. Attach case_followup mission via MCP start_mission
    started = await _call_tool(
        mcp,
        "start_mission",
        {
            "mode": "case_followup",
            "case_id": case.case_id,
            "preferred_channels": ["email", "voice"],
            "max_attempts": 5,
        },
    )
    mid = started["mission_id"]
    assert started["mode"] == "case_followup"
    assert started["case_id"] == case.case_id
    assert started["status"] == "active"
    assert started["attempts_made"] == 1
    first_job_id = started["active_scheduled_job_id"]
    assert first_job_id
    job = scheduler._jobs[first_job_id]
    assert job.only_if_no_reply_since is not None
    assert job.skip_if_case_resolved is True
    # Scheduled voice call must be within Mon-Fri 08:30-17:00 AEDT
    local_run = job.scheduled_for.astimezone(ZoneInfo("Australia/Sydney"))
    assert local_run.weekday() < 5
    assert 8 <= local_run.hour < 17

    # 2. Inbound email reply arrives on the Case -> wakes MissionRunner via CaseStore observer!
    case_store.record_event(
        case.case_id,
        CaseEvent(
            event_type="inbound_email",
            channel="email",
            direction="inbound",
            summary="Acme Insurance approved full bonnet respray; please confirm 12 Jan drop-off.",
        ),
    )
    for _ in range(50):
        if len(email_driver.started_sessions) == 1:
            break
        await asyncio.sleep(0.02)
    assert len(email_driver.started_sessions) == 1
    assert email_driver.started_sessions[0].brief.target == "claims@acme.example"
    # Old scheduled repairer call was cancelled automatically
    assert scheduler._jobs[first_job_id].status == "cancelled"
    m_mid = mission_store.get_mission(mid)
    assert m_mid.attempts_made == 2
    assert m_mid.active_scheduled_job_id == ""

    # 3. Email session resolves -> wakes MissionRunner via SessionManager observer -> completes!
    email_sess = email_driver.started_sessions[0]
    email_sess.status.outcome_summary = "Confirmed 12 Jan drop-off and courtesy car with Acme."
    email_sess.set_state(SessionState.RESOLVED, detail="Booking confirmed")
    for _ in range(50):
        if mission_store.get_mission(mid).status == MissionStatus.COMPLETED:
            break
        await asyncio.sleep(0.02)
    final_m = mission_store.get_mission(mid)
    assert final_m.status == MissionStatus.COMPLETED
    assert len(triggers_seen) == 3
    notifier.send_sms.assert_awaited()


@pytest.mark.asyncio
async def test_case_followup_unknown_third_party_target_gated_for_owner_go_approval_e2e(
    tmp_path: Path,
) -> None:
    """Proposing a new target not on the Case must pause in AWAITING_OWNER until GO."""
    settings = make_e2e_settings(tmp_path)
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    email_driver = _StubChannelDriver(ChannelType.EMAIL)
    sm.register_driver(email_driver)
    notifier = AsyncMock()

    case = case_store.create_case(
        company_name="Acme Insurance",
        title="Claim Dispute",
        overall_goal="Resolve claim dispute",
        references={"insurer_email": "claims@acme.example"},
    )

    async def _propose_new_third_party(_m: Mission, _c: Any, _t: str) -> dict[str, Any]:
        return {
            "action": "schedule_contact",
            "channel": "email",
            "company_name": "Financial Ombudsman",
            "target": "complaints@ombudsman.example",
            "run_at_iso": "",
            "routing_goal": "External dispute escalation",
            "resolution_goal": "Lodge formal complaint",
            "reason": "Insurer unresponsive for 30 days.",
        }

    runner = MissionRunner(
        mission_store=MissionStore(settings.missions_state_file),
        session_manager=sm,
        case_store=case_store,
        notifier=notifier,
        settings=settings,
        planner_override=_propose_new_third_party,
    )
    m = await runner.start_mission(
        Mission(
            title="Dispute Autopilot",
            goal="Resolve claim dispute",
            mode="case_followup",
            case_id=case.case_id,
        )
    )
    # Must NOT have emailed the unknown third party yet!
    assert m.status == MissionStatus.AWAITING_OWNER
    assert len(email_driver.started_sessions) == 0
    assert m.pending_proposed_action.get("target") == "complaints@ombudsman.example"

    # Owner replies GO -> approves target and launches immediately!
    approved = await runner.handle_owner_decision(m.mission_id, "go", note="GO escalate")
    assert approved.status == MissionStatus.ACTIVE
    assert len(email_driver.started_sessions) == 1
    assert email_driver.started_sessions[0].brief.target == "complaints@ombudsman.example"
    assert "complaints@ombudsman.example" in approved.context_facts.get("approved_targets", "")


@pytest.mark.asyncio
async def test_case_followup_cancel_stops_scheduled_job_but_leaves_case_open_e2e(
    tmp_path: Path,
) -> None:
    """Cancelling a case_followup mission cancels its scheduled job while leaving the Case open."""
    settings = make_e2e_settings(tmp_path)
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    scheduler = SessionScheduler(session_manager=sm, settings=settings)

    case = case_store.create_case(
        company_name="Acme Energy",
        title="Solar Feed-In Tariff",
        overall_goal="Confirm solar tariff adjustment",
        references={"support_email": "support@acmeenergy.example"},
    )

    future_ts = (datetime.now(UTC) + timedelta(days=2)).isoformat()

    async def _schedule_email(_m: Mission, _c: Any, _t: str) -> dict[str, Any]:
        return {
            "action": "schedule_contact",
            "channel": "email",
            "company_name": "Acme Energy",
            "target": "support@acmeenergy.example",
            "run_at_iso": future_ts,
            "routing_goal": "Billing",
            "resolution_goal": "Follow up solar tariff adjustment",
            "reason": "Check back in 2 days.",
        }

    runner = MissionRunner(
        mission_store=MissionStore(settings.missions_state_file),
        session_manager=sm,
        case_store=case_store,
        scheduler=scheduler,
        settings=settings,
        planner_override=_schedule_email,
    )
    m = await runner.start_mission(
        Mission(
            title="Solar Tariff Autopilot",
            goal="Confirm solar tariff adjustment",
            mode="case_followup",
            case_id=case.case_id,
        )
    )
    job_id = m.active_scheduled_job_id
    assert job_id and scheduler._jobs[job_id].status == "pending"

    cancelled = await runner.handle_owner_decision(
        m.mission_id, "cancel", note="Stopping autopilot"
    )
    assert cancelled.status == MissionStatus.CANCELLED
    assert cancelled.active_scheduled_job_id == ""
    assert scheduler._jobs[job_id].status == "cancelled"
    # Underlying Case stays OPEN!
    assert case_store.get_case(case.case_id).status == CaseStatus.OPEN


@pytest.mark.asyncio
async def test_case_followup_respects_max_attempts_budget_e2e(tmp_path: Path) -> None:
    """Once attempts_made reaches max_attempts, Mission transitions cleanly to EXHAUSTED."""
    settings = make_e2e_settings(tmp_path)
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    email_driver = _StubChannelDriver(ChannelType.EMAIL)
    sm.register_driver(email_driver)

    case = case_store.create_case(
        company_name="Acme Telco",
        title="NBN Credit",
        overall_goal="Get $50 outage credit",
        references={"support_email": "support@acmetelco.example"},
    )

    async def _always_email(_m: Mission, _c: Any, _t: str) -> dict[str, Any]:
        return {
            "action": "schedule_contact",
            "channel": "email",
            "company_name": "Acme Telco",
            "target": "support@acmetelco.example",
            "run_at_iso": "",
            "routing_goal": "Support",
            "resolution_goal": "Follow up credit",
            "reason": "Retry contact.",
        }

    runner = MissionRunner(
        mission_store=MissionStore(settings.missions_state_file),
        session_manager=sm,
        case_store=case_store,
        settings=settings,
        planner_override=_always_email,
    )
    m = await runner.start_mission(
        Mission(
            title="NBN Credit Autopilot",
            goal="Get $50 outage credit",
            mode="case_followup",
            case_id=case.case_id,
            max_attempts=1,
        )
    )
    assert m.attempts_made == 1
    assert len(email_driver.started_sessions) == 1

    # First session fails -> planner wants another attempt -> blocked by max_attempts=1 -> EXHAUSTED!
    email_driver.started_sessions[0].set_state(SessionState.FAILED, detail="No reply")
    for _ in range(50):
        if runner.store.get_mission(m.mission_id).status == MissionStatus.EXHAUSTED:
            break
        await asyncio.sleep(0.02)
    assert runner.store.get_mission(m.mission_id).status == MissionStatus.EXHAUSTED
    assert len(email_driver.started_sessions) == 1


@pytest.mark.asyncio
async def test_case_followup_honours_extended_published_contact_hours_for_voice_e2e(
    tmp_path: Path,
) -> None:
    """When within_published_hours=True, evening/weekend voice calls are not clamped to Mon 09:30."""
    settings = make_e2e_settings(tmp_path, gcal_timezone="Australia/Sydney")
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    scheduler = SessionScheduler(session_manager=sm, settings=settings)

    case = case_store.create_case(
        company_name="Acme Broadband",
        title="NBN Dropout",
        overall_goal="Log NBN dropout fault",
        references={
            "support_phone": "1300 880 905",
            "published_hours": "7 days 8:00 AM - midnight AEDT",
        },
    )

    tz = ZoneInfo("Australia/Sydney")
    # Pick the next Saturday 20:00 AEDT
    now_local = datetime.now(tz)
    days_to_sat = (5 - now_local.weekday()) % 7 or 7
    sat_evening = (now_local + timedelta(days=days_to_sat)).replace(
        hour=20, minute=0, second=0, microsecond=0
    )

    async def _schedule_extended(_m: Mission, _c: Any, _t: str) -> dict[str, Any]:
        return {
            "action": "schedule_contact",
            "channel": "voice",
            "company_name": "Acme Broadband",
            "target": "+611300880905",
            "run_at_iso": sat_evening.isoformat(),
            "within_published_hours": True,
            "routing_goal": "Technical support",
            "resolution_goal": "Log NBN dropout fault",
            "reason": "Published support hours are 8am-midnight 7 days.",
        }

    runner = MissionRunner(
        mission_store=MissionStore(settings.missions_state_file),
        session_manager=sm,
        case_store=case_store,
        scheduler=scheduler,
        settings=settings,
        planner_override=_schedule_extended,
    )
    m = await runner.start_mission(
        Mission(
            title="NBN Fault Autopilot",
            goal="Log NBN dropout fault",
            mode="case_followup",
            case_id=case.case_id,
        )
    )
    job = scheduler._jobs[m.active_scheduled_job_id]
    scheduled_local = job.scheduled_for.astimezone(tz)
    assert scheduled_local.weekday() == 5  # Saturday preserved!
    assert (scheduled_local.hour, scheduled_local.minute) == (20, 0)


@pytest.mark.asyncio
async def test_extract_contact_hours_and_auto_save_on_session_completion_e2e(
    tmp_path: Path,
) -> None:
    """Closed-office IVR/summary hours are auto-extracted and saved onto CaseStore."""
    assert (
        extract_contact_hours_from_text(
            "Thank you for calling. Our office hours are Monday to Friday 8am to 6pm AEST. Goodbye."
        )
        == "Monday to Friday 8am to 6pm AEST"
    )
    assert (
        extract_contact_hours_from_text("Support is available 24/7 for urgent outages.")
        == "24/7 for urgent outages"
    )
    assert extract_contact_hours_from_text("We are open to discussing your claim offer.") == ""

    settings = make_e2e_settings(tmp_path)
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    voice_driver = _StubChannelDriver(ChannelType.VOICE)
    sm.register_driver(voice_driver)

    case = case_store.create_case(
        company_name="Acme Insurance",
        title="Windscreen Claim",
        overall_goal="Check windscreen claim",
    )
    sess = await sm.create_and_start_session(
        CaseBrief(
            case_id=case.case_id,
            channel=ChannelType.VOICE,
            target="+61272584077",
            company_name="Acme Insurance",
            routing_goal="Claims",
            resolution_goal="Check windscreen claim",
        )
    )
    sess.add_transcript(
        "remote_automation",
        "You have called outside operating hours. Our contact hours are Mon-Sat 7:30am to 8:00pm AEST.",
    )
    sess.status.outcome_summary = "Reached closed-office IVR recording."
    sess.set_state(SessionState.FAILED, detail="Office closed")

    updated = case_store.get_case(case.case_id)
    assert updated.references.get("contact_hours") == "Mon-Sat 7:30am to 8:00pm AEST"


@pytest.mark.asyncio
async def test_case_followup_on_demand_hours_lookup_caches_and_reuses_e2e(
    tmp_path: Path,
) -> None:
    """Extended-hours call triggers one web lookup, caches contact_hours, and reuses it."""
    settings = make_e2e_settings(tmp_path, gcal_timezone="Australia/Sydney")
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    scheduler = SessionScheduler(session_manager=sm, settings=settings)

    case = case_store.create_case(
        company_name="Acme Broadband",
        title="NBN Speed Drop",
        overall_goal="Restore NBN speed",
        references={"support_phone": "1300 880 905"},
    )

    tz = ZoneInfo("Australia/Sydney")
    now_local = datetime.now(tz)
    days_to_sat = (5 - now_local.weekday()) % 7 or 7
    sat_evening = (now_local + timedelta(days=days_to_sat)).replace(
        hour=20, minute=0, second=0, microsecond=0
    )
    sun_evening = sat_evening + timedelta(days=1)

    lookup_calls: list[tuple[str, str]] = []

    async def _fake_hours_lookup(company: str, tz_name: str) -> str:
        lookup_calls.append((company, tz_name))
        return "7 days 8am-midnight AEDT"

    schedule_times = [sat_evening.isoformat(), sun_evening.isoformat()]

    async def _schedule_extended(_m: Mission, _c: Any, _t: str) -> dict[str, Any]:
        return {
            "action": "schedule_contact",
            "channel": "voice",
            "company_name": "Acme Broadband",
            "target": "+611300880905",
            "run_at_iso": schedule_times.pop(0),
            "within_published_hours": True,
            "routing_goal": "Tech support",
            "resolution_goal": "Restore NBN speed",
            "reason": "Support operates evenings and weekends.",
        }

    runner = MissionRunner(
        mission_store=MissionStore(settings.missions_state_file),
        session_manager=sm,
        case_store=case_store,
        scheduler=scheduler,
        settings=settings,
        planner_override=_schedule_extended,
        hours_lookup_override=_fake_hours_lookup,
    )
    m = await runner.start_mission(
        Mission(
            title="NBN Speed Autopilot",
            goal="Restore NBN speed",
            mode="case_followup",
            case_id=case.case_id,
        )
    )
    assert len(lookup_calls) == 1
    assert (
        case_store.get_case(case.case_id).references["contact_hours"] == "7 days 8am-midnight AEDT"
    )
    job1 = scheduler._jobs[m.active_scheduled_job_id]
    assert job1.scheduled_for.astimezone(tz).weekday() == 5

    # Second extended-hours call reuses cached contact_hours with 0 extra lookups!
    case_store.record_event(
        case.case_id,
        CaseEvent(
            event_type="inbound_email",
            channel="email",
            direction="inbound",
            summary="Please call us back tomorrow evening to run a line test.",
        ),
    )
    for _ in range(50):
        if runner.store.get_mission(m.mission_id).attempts_made == 2:
            break
        await asyncio.sleep(0.02)
    m2 = runner.store.get_mission(m.mission_id)
    assert m2.attempts_made == 2
    assert len(lookup_calls) == 1  # Zero extra web lookups!
    assert scheduler._jobs[m2.active_scheduled_job_id].scheduled_for.astimezone(tz).weekday() == 6


@pytest.mark.asyncio
async def test_case_followup_unverified_extended_hours_fails_safe_to_business_hours_e2e(
    tmp_path: Path,
) -> None:
    """If within_published_hours=True cannot be verified (UNKNOWN), fail safe to Mon 09:30."""
    settings = make_e2e_settings(tmp_path, gcal_timezone="Australia/Sydney")
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    scheduler = SessionScheduler(session_manager=sm, settings=settings)

    case = case_store.create_case(
        company_name="Local Plumbing Co",
        title="Invoice Query",
        overall_goal="Clarify invoice",
        references={"phone": "(02) 7258 4077"},
    )

    tz = ZoneInfo("Australia/Sydney")
    now_local = datetime.now(tz)
    days_to_sat = (5 - now_local.weekday()) % 7 or 7
    sat_evening = (now_local + timedelta(days=days_to_sat)).replace(
        hour=21, minute=0, second=0, microsecond=0
    )

    async def _unknown_hours(_company: str, _tz_name: str) -> str:
        return "UNKNOWN"

    async def _schedule_unverified(_m: Mission, _c: Any, _t: str) -> dict[str, Any]:
        return {
            "action": "schedule_contact",
            "channel": "voice",
            "company_name": "Local Plumbing Co",
            "target": "+61272584077",
            "run_at_iso": sat_evening.isoformat(),
            "within_published_hours": True,
            "routing_goal": "Accounts",
            "resolution_goal": "Clarify invoice",
            "reason": "Try Saturday night.",
        }

    runner = MissionRunner(
        mission_store=MissionStore(settings.missions_state_file),
        session_manager=sm,
        case_store=case_store,
        scheduler=scheduler,
        settings=settings,
        planner_override=_schedule_unverified,
        hours_lookup_override=_unknown_hours,
    )
    m = await runner.start_mission(
        Mission(
            title="Invoice Autopilot",
            goal="Clarify invoice",
            mode="case_followup",
            case_id=case.case_id,
        )
    )
    job = scheduler._jobs[m.active_scheduled_job_id]
    scheduled_local = job.scheduled_for.astimezone(tz)
    assert scheduled_local.weekday() == 0  # Clamped to Monday!
    assert (scheduled_local.hour, scheduled_local.minute) == (9, 30)
    assert "contact_hours" not in case_store.get_case(case.case_id).references
