"""Unit tests for per-resource concurrency queueing in SessionScheduler."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from service_seeker.channels.base import ChannelDriver
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState, utc_now
from service_seeker.core.scheduler import SessionScheduler
from service_seeker.core.session_manager import ManagedSession, SessionManager


class _HoldingDriver(ChannelDriver):
    """Stub driver that keeps sessions active until tests explicitly resolve them."""

    def __init__(self, channel: ChannelType) -> None:
        self._channel = channel
        self.sessions: list[ManagedSession] = []

    @property
    def channel_type(self) -> ChannelType:
        return self._channel

    async def start_session(self, session: ManagedSession) -> None:
        self.sessions.append(session)
        session.set_state(SessionState.IN_CONVERSATION, detail="Active")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason)


@pytest.mark.asyncio
async def test_same_time_voice_jobs_serialize_while_email_and_webform_run_in_parallel(
    tmp_path: Path,
) -> None:
    settings = Settings(
        scheduler_state_file=str(tmp_path / "sched.json"),
        cases_state_file=str(tmp_path / "cases.json"),
        profile_path="",
        webchat_allow_local_http=True,
    )
    mgr = SessionManager(settings=settings)
    voice_drv = _HoldingDriver(ChannelType.VOICE)
    email_drv = _HoldingDriver(ChannelType.EMAIL)
    webform_drv = _HoldingDriver(ChannelType.WEBFORM)
    mgr.register_driver(voice_drv)
    mgr.register_driver(email_drv)
    mgr.register_driver(webform_drv)

    scheduler = SessionScheduler(
        session_manager=mgr,
        settings=settings,
        overdue_grace_secs=0.2,  # Very short grace window to prove deferred job is NOT marked missed!
        voice_cooldown_secs=0.05,
    )
    due_now = utc_now() + timedelta(milliseconds=50)

    # Schedule TWO voice calls + ONE email + ONE webform for the exact same time!
    v1 = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+61290001111",
            company_name="Voice Co 1",
            routing_goal="Claims",
            resolution_goal="Call 1",
            notify_mode="none",
        ),
        scheduled_for=due_now,
    )
    v2 = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+61290002222",
            company_name="Voice Co 2",
            routing_goal="Claims",
            resolution_goal="Call 2",
            notify_mode="none",
        ),
        scheduled_for=due_now,
    )
    e1 = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.EMAIL,
            target="support@example.com",
            company_name="Email Co",
            routing_goal="Support",
            resolution_goal="Send email",
            notify_mode="none",
        ),
        scheduled_for=due_now,
    )
    w1 = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.WEBFORM,
            target="https://example.com/quote",
            company_name="Webform Co",
            routing_goal="Quote",
            resolution_goal="Submit form",
            notify_mode="none",
        ),
        scheduled_for=due_now,
    )

    # Wait briefly for initial due jobs to launch
    for _ in range(30):
        await asyncio.sleep(0.02)
        if (
            len(voice_drv.sessions) == 1
            and len(email_drv.sessions) == 1
            and len(webform_drv.sessions) == 1
        ):
            break

    # Voice 1, Email 1, and Webform 1 ALL started in parallel; Voice 2 is cleanly deferred!
    assert len(voice_drv.sessions) == 1
    assert voice_drv.sessions[0].brief.company_name == "Voice Co 1"
    assert len(email_drv.sessions) == 1
    assert len(webform_drv.sessions) == 1
    assert scheduler.get_job(v1.job_id).status == "running"
    assert scheduler.get_job(v2.job_id).status == "pending"
    assert scheduler.get_job(e1.job_id).status == "running"
    assert scheduler.get_job(w1.job_id).status == "running"

    # Wait longer than overdue_grace_secs (0.2s) while Voice 1 is active — Voice 2 must NOT be marked missed!
    await asyncio.sleep(0.3)
    assert scheduler.get_job(v2.job_id).status == "pending"

    # Finish Voice 1 -> Voice 2 automatically launches right after cooldown!
    voice_drv.sessions[0].status.outcome_summary = "Call 1 done"
    voice_drv.sessions[0].set_state(SessionState.RESOLVED, detail="Done")

    for _ in range(40):
        await asyncio.sleep(0.02)
        if len(voice_drv.sessions) == 2:
            break

    assert len(voice_drv.sessions) == 2
    assert voice_drv.sessions[1].brief.company_name == "Voice Co 2"
    assert scheduler.get_job(v1.job_id).status == "completed"
    assert scheduler.get_job(v2.job_id).status == "running"
    await scheduler.stop()


@pytest.mark.asyncio
async def test_same_time_portal_and_webchat_jobs_serialize_for_shared_browser_profile(
    tmp_path: Path,
) -> None:
    settings = Settings(
        scheduler_state_file=str(tmp_path / "sched.json"),
        cases_state_file=str(tmp_path / "cases.json"),
        profile_path="",
        webchat_allow_local_http=True,
    )
    mgr = SessionManager(settings=settings)
    portal_drv = _HoldingDriver(ChannelType.PORTAL)
    webchat_drv = _HoldingDriver(ChannelType.WEBCHAT)
    mgr.register_driver(portal_drv)
    mgr.register_driver(webchat_drv)

    scheduler = SessionScheduler(session_manager=mgr, settings=settings, voice_cooldown_secs=0.01)
    due_now = utc_now() + timedelta(milliseconds=30)

    scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.PORTAL,
            target="https://portal.example.com",
            company_name="Portal Co",
            routing_goal="Check bill",
            resolution_goal="Check bill",
            notify_mode="none",
        ),
        scheduled_for=due_now,
    )
    wc_job = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.WEBCHAT,
            target="https://chat.example.com",
            company_name="Chat Co",
            routing_goal="Ask rep",
            resolution_goal="Ask rep",
            notify_mode="none",
        ),
        scheduled_for=due_now,
    )

    for _ in range(30):
        await asyncio.sleep(0.02)
        if len(portal_drv.sessions) == 1:
            break
    await asyncio.sleep(0.08)
    assert len(portal_drv.sessions) == 1
    assert len(webchat_drv.sessions) == 0
    assert scheduler.get_job(wc_job.job_id).status == "pending"

    # Finish portal session -> webchat job immediately fires!
    portal_drv.sessions[0].set_state(SessionState.RESOLVED, detail="Done")
    for _ in range(30):
        await asyncio.sleep(0.02)
        if len(webchat_drv.sessions) == 1:
            break
    assert len(webchat_drv.sessions) == 1
    assert scheduler.get_job(wc_job.job_id).status == "running"
    await scheduler.stop()
