"""Unit tests for the persistent event-driven SessionScheduler and UserNotifier."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from service_seeker.channels.base import ChannelDriver
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState, utc_now
from service_seeker.core.notifier import UserNotifier
from service_seeker.core.scheduler import SessionScheduler, parse_scheduled_time
from service_seeker.core.session_manager import ManagedSession, SessionManager


class _FakeVoiceDriver(ChannelDriver):
    def __init__(self) -> None:
        self.started_sessions: list[ManagedSession] = []

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.VOICE

    async def start_session(self, session: ManagedSession) -> None:
        self.started_sessions.append(session)
        session.set_state(SessionState.IN_CONVERSATION, detail="Connected")

    async def send_instruction(
        self, session: ManagedSession, instruction: str, *, action_payload: dict | None = None
    ) -> str:
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason)


class TestUserNotifier:
    @pytest.mark.asyncio
    async def test_auto_mode_routes_completed_to_email_and_urgent_to_sms_plus_email(self) -> None:
        email_transport = SimpleNamespace(send_email=AsyncMock(return_value="<msg1@test>"))
        twilio_client = SimpleNamespace(messages=SimpleNamespace(create=MagicMock()))
        settings = Settings(
            notify_enabled=True,
            notify_email="owner@example.com",
            notify_sms_to="+61401000000",
            twilio_phone_number="+61400000100",
            profile_path="",
        )
        notifier = UserNotifier(
            settings,
            email_transport=email_transport,
            twilio_client=twilio_client,
        )

        # 1. Routine completion -> Email only, no SMS
        s_ok = ManagedSession(
            CaseBrief(
                target="+61280001234",
                company_name="Telstra",
                routing_goal="Billing",
                resolution_goal="Check bill",
            )
        )
        s_ok.status.outcome_summary = "Confirmed $79/month, ref #4419."
        s_ok.set_state(SessionState.RESOLVED, detail="Done")

        em, sm = await notifier.notify_session(s_ok, event="completed")
        assert (em, sm) == (True, False)
        email_transport.send_email.assert_awaited_once()
        twilio_client.messages.create.assert_not_called()

        # Deduplication: second call for same (session_id, event) is a no-op
        assert await notifier.notify_session(s_ok, event="completed") == (False, False)

        # 2. Follow-up needed -> SMS + Email
        s_fu = ManagedSession(
            CaseBrief(
                target="+61280001234",
                company_name="Qantas",
                routing_goal="Platinum Desk",
                resolution_goal="Release seats",
            )
        )
        s_fu.status.pending_question = "Call back with ref Q7K9M2 to pay $1,180.40."
        em2, sm2 = await notifier.notify_session(s_fu, event="needs_followup")
        assert (em2, sm2) == (True, True)
        twilio_client.messages.create.assert_called_once()
        call_kwargs = twilio_client.messages.create.call_args.kwargs
        assert call_kwargs["from_"] == "+61400000100"
        assert call_kwargs["to"] == "+61401000000"
        assert "Qantas" in call_kwargs["body"]

    @pytest.mark.asyncio
    async def test_session_manager_auto_notifies_on_state_transition(self) -> None:
        email_transport = SimpleNamespace(send_email=AsyncMock(return_value="<msg2@test>"))
        twilio_client = SimpleNamespace(messages=SimpleNamespace(create=MagicMock()))
        settings = Settings(
            notify_enabled=True,
            notify_email="owner@example.com",
            notify_sms_to="+61401000000",
            twilio_phone_number="+61400000100",
            profile_path="",
        )
        notifier = UserNotifier(
            settings,
            email_transport=email_transport,
            twilio_client=twilio_client,
        )
        sm = SessionManager(settings=settings, notifier=notifier)
        sm.register_driver(_FakeVoiceDriver())

        brief = CaseBrief(
            target="+61280001234",
            company_name="Optus",
            routing_goal="Support",
            resolution_goal="Check roaming",
        )
        session = await sm.create_and_start_session(brief)
        session.status.outcome_summary = "Roaming is $5/day."
        session.set_state(SessionState.RESOLVED, detail="Done")
        await asyncio.sleep(0.05)

        email_transport.send_email.assert_awaited_once()
        twilio_client.messages.create.assert_not_called()


class TestSessionScheduler:
    @pytest.mark.asyncio
    async def test_schedule_persists_fires_and_cancels(self, tmp_path: Path) -> None:
        state_file = tmp_path / "scheduled_sessions.json"
        settings = Settings(
            scheduler_state_file=str(state_file),
            notify_enabled=False,
            profile_path="",
        )
        sm = SessionManager(settings=settings)
        driver = _FakeVoiceDriver()
        sm.register_driver(driver)

        scheduler = SessionScheduler(session_manager=sm, settings=settings)
        try:
            brief_soon = CaseBrief(
                target="+61280001234",
                company_name="Qantas",
                routing_goal="Platinum",
                resolution_goal="Release seats",
            )
            brief_later = CaseBrief(
                target="+61280001235",
                company_name="Telstra",
                routing_goal="Billing",
                resolution_goal="Check fee",
            )
            job1 = scheduler.schedule(
                brief=brief_soon,
                scheduled_for=utc_now() + timedelta(milliseconds=80),
            )
            job2 = scheduler.schedule(
                brief=brief_later,
                scheduled_for=utc_now() + timedelta(hours=2),
            )
            assert state_file.is_file()
            scheduler.cancel(job2.job_id)
            assert scheduler.get_job(job2.job_id).status == "cancelled"

            await asyncio.sleep(0.25)
            assert len(driver.started_sessions) == 1
            assert driver.started_sessions[0].brief.company_name == "Qantas"
            assert scheduler.get_job(job1.job_id).session_id is not None
            assert scheduler.get_job(job1.job_id).status == "running"

            # Completing the session syncs terminal status & outcome back to scheduled_sessions.json
            driver.started_sessions[0].status.outcome_summary = "Booked QF1 PNR Q7K9M2."
            driver.started_sessions[0].set_state(SessionState.RESOLVED, detail="Done")
            await asyncio.sleep(0.1)
            assert scheduler.get_job(job1.job_id).status == "completed"
            assert scheduler.get_job(job1.job_id).outcome_summary == "Booked QF1 PNR Q7K9M2."
        finally:
            await scheduler.stop()

    @pytest.mark.asyncio
    async def test_overdue_stale_job_marked_missed_and_notifies(self, tmp_path: Path) -> None:
        state_file = tmp_path / "scheduled_sessions.json"
        settings = Settings(
            scheduler_state_file=str(state_file),
            notify_enabled=True,
            notify_email="owner@example.com",
            notify_sms_to="+61401000000",
            twilio_phone_number="+61400000100",
            profile_path="",
        )
        email_transport = SimpleNamespace(send_email=AsyncMock(return_value="<msg3@test>"))
        twilio_client = SimpleNamespace(messages=SimpleNamespace(create=MagicMock()))
        notifier = UserNotifier(
            settings,
            email_transport=email_transport,
            twilio_client=twilio_client,
        )
        sm = SessionManager(settings=settings, notifier=notifier)
        sm.register_driver(_FakeVoiceDriver())

        scheduler = SessionScheduler(
            session_manager=sm,
            settings=settings,
            notifier=notifier,
            overdue_grace_secs=60.0,
        )
        try:
            brief = CaseBrief(
                target="+61280001234",
                company_name="ATO",
                routing_goal="Support",
                resolution_goal="Check refund",
            )
            job = scheduler.schedule(
                brief=brief,
                scheduled_for=utc_now() - timedelta(minutes=30),
            )
            await asyncio.sleep(0.1)
            assert scheduler.get_job(job.job_id).status == "missed"
            twilio_client.messages.create.assert_called_once()
            email_transport.send_email.assert_awaited_once()
        finally:
            await scheduler.stop()

    def test_parse_scheduled_time_requires_timezone(self) -> None:
        dt = parse_scheduled_time("2026-11-24T09:05:00+11:00")
        assert dt.tzinfo is not None
        assert dt.hour == 22  # 09:05 +11:00 -> 22:05 UTC previous day
        with pytest.raises(ValueError, match="timezone"):
            parse_scheduled_time("2026-11-24T09:05:00")
