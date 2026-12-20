"""E2E tests for SessionScheduler serialization, voice FIFO queue, and conditional follow-ups."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from service_seeker.app import create_app
from service_seeker.channels.base import ChannelDriver
from service_seeker.core.case_store import CaseEvent
from service_seeker.core.models import CaseBrief, ChannelType, SessionState, utc_now
from service_seeker.core.session_manager import ManagedSession

from .conftest import make_e2e_settings


class _RecordingDriver(ChannelDriver):
    """Test driver that records start order and completes on a controllable gate."""

    def __init__(self, channel: ChannelType) -> None:
        self._channel = channel
        self.started: list[ManagedSession] = []
        self.release_events: dict[str, asyncio.Event] = {}

    @property
    def channel_type(self) -> ChannelType:
        return self._channel

    async def start_session(self, session: ManagedSession) -> None:
        self.started.append(session)
        session.set_state(SessionState.IN_CONVERSATION, detail="Started in E2E")
        ev = asyncio.Event()
        self.release_events[session.status.session_id] = ev

    async def send_instruction(self, session: ManagedSession, instruction: str, **_kwargs) -> str:
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason)


@pytest.mark.asyncio
async def test_scheduler_serializes_voice_runs_email_in_parallel_and_honours_conditional_reply(
    tmp_path: Path,
) -> None:
    """Verify voice serialization, parallel email, inbound-voice non-blocking, and conditional skips."""
    settings = make_e2e_settings(tmp_path)
    app = create_app(settings=settings)
    sm = app.state.session_manager
    monitor = app.state.mailbox_monitor
    assert monitor is not None
    scheduler = monitor._scheduler
    assert scheduler is not None
    scheduler._voice_cooldown_secs = 0.0

    voice_drv = _RecordingDriver(ChannelType.VOICE)
    email_drv = _RecordingDriver(ChannelType.EMAIL)
    sm.register_driver(voice_drv)
    sm.register_driver(email_drv)

    # Active inbound receptionist call (driver_context["inbound"] = True) must NOT block outbound voice!
    inbound_sess = ManagedSession(
        CaseBrief(
            session_id="inbound_live_1",
            channel=ChannelType.VOICE,
            target="+61400000111",
            company_name="Inbound Caller",
            routing_goal="Inbound",
            resolution_goal="Take message",
        )
    )
    inbound_sess.driver_context["inbound"] = True
    inbound_sess.set_state(SessionState.IN_CONVERSATION, detail="Inbound call active")
    sm._sessions[inbound_sess.status.session_id] = inbound_sess

    case_note_only = sm.case_store.create_case(
        company_name="Vero Insurance",
        title="Claim follow-up",
        overall_goal="Get claim outcome",
    )
    case_replied = sm.case_store.create_case(
        company_name="Arlo",
        title="Refund follow-up",
        overall_goal="Confirm refund",
    )

    due_now = datetime.now().astimezone() + timedelta(milliseconds=80)
    since = utc_now()

    # 1. Conditional voice job on case_note_only (followed by an internal owner_note -> MUST FIRE!)
    job_v1 = scheduler.schedule(
        brief=CaseBrief(
            case_id=case_note_only.case_id,
            channel=ChannelType.VOICE,
            target="+61299990001",
            company_name="Vero Insurance",
            routing_goal="Claims",
            resolution_goal="Follow up claim",
        ),
        scheduled_for=due_now,
        only_if_no_reply_since=since,
    )
    sm.case_store.update_case(case_note_only.case_id, note="Scheduled conditional call")

    # 2. Second voice job due at the same time -> must wait until job_v1 finishes
    job_v2 = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+61299990002",
            company_name="Telstra",
            routing_goal="Billing",
            resolution_goal="Check bill",
        ),
        scheduled_for=due_now,
    )

    # 3. Email job due at the same time -> MUST run in parallel with voice!
    job_e1 = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.EMAIL,
            target="support@solarco.example.com",
            company_name="Solar Co",
            routing_goal="Support",
            resolution_goal="Ask status",
        ),
        scheduled_for=due_now,
    )

    # 4. Conditional voice job on case_replied (owner forwarded provider FYI email -> MUST SKIP!)
    job_skip = scheduler.schedule(
        brief=CaseBrief(
            case_id=case_replied.case_id,
            channel=ChannelType.VOICE,
            target="+61299990003",
            company_name="Arlo",
            routing_goal="Support",
            resolution_goal="Check refund",
        ),
        scheduled_for=due_now,
        only_if_no_reply_since=since,
    )
    sm.case_store.record_event(
        case_replied.case_id,
        CaseEvent(
            event_type="inbound_email",
            channel="email",
            direction="inbound",
            summary="Arlo confirmed refund processed.",
            metadata={"forwarded_by_owner": True},
        ),
    )

    async with app.router.lifespan_context(app):
        # Wait for first voice call + parallel email job to launch
        for _ in range(40):
            if len(voice_drv.started) >= 1 and len(email_drv.started) >= 1:
                break
            await asyncio.sleep(0.05)

        assert len(voice_drv.started) == 1, "Only one outbound voice call may run at a time"
        assert voice_drv.started[0].brief.company_name == "Vero Insurance"
        assert len(email_drv.started) == 1, "Email job must run in parallel with voice call"

        # Complete the first voice call -> second voice call should automatically launch
        voice_drv.started[0].set_state(SessionState.RESOLVED, detail="Done")
        for _ in range(40):
            if len(voice_drv.started) >= 2:
                break
            await asyncio.sleep(0.05)

        assert len(voice_drv.started) == 2
        assert voice_drv.started[1].brief.company_name == "Telstra"

        # Complete second voice call so job_skip (Arlo) is evaluated and skipped
        voice_drv.started[1].set_state(SessionState.RESOLVED, detail="Done")
        for _ in range(40):
            all_jobs = {j.job_id: j for j in scheduler.list_jobs(include_completed=True)}
            if all_jobs[job_skip.job_id].status == "skipped":
                break
            await asyncio.sleep(0.05)

        assert all_jobs[job_v1.job_id].status == "completed"
        assert all_jobs[job_v2.job_id].status == "completed"
        assert all_jobs[job_e1.job_id].status in ("running", "launched", "completed")
        assert all_jobs[job_skip.job_id].status == "skipped"
        assert len(voice_drv.started) == 2, "Skipped Arlo job must never dial"
