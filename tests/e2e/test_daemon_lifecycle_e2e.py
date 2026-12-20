"""E2E tests for real FastAPI `create_app()` lifespan startup, shutdown, and restart recovery."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest

from service_seeker.app import create_app
from service_seeker.channels.email.driver import EmailChannelDriver, _EmailRuntime
from service_seeker.core.mission import (
    CandidateStatus,
    Mission,
    MissionCandidate,
    MissionStatus,
)
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession

from .conftest import make_e2e_settings


@pytest.mark.asyncio
async def test_daemon_lifespan_starts_background_loops_and_recovers_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boot create_app(), persist live state, shut down, reboot, and verify full recovery."""
    # Allow MailboxMonitor.ensure_started() to run as it does in systemd (not skipped by pytest env)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    settings = make_e2e_settings(tmp_path)

    # --- Boot 1: verify lifespan starts MailboxMonitor, Scheduler, and MissionRunner ---
    app1 = create_app(settings=settings)
    monitor1 = app1.state.mailbox_monitor
    assert monitor1 is not None
    scheduler1 = monitor1._scheduler
    assert scheduler1 is not None
    runner1 = app1.state.mission_runner
    sm1 = app1.state.session_manager
    email_drv1 = sm1._drivers[ChannelType.EMAIL]
    assert isinstance(email_drv1, EmailChannelDriver)

    # Simulate synchronous create_app() before Uvicorn starts the event loop
    await monitor1.stop()
    await scheduler1.stop()

    async with app1.router.lifespan_context(app1):
        assert monitor1._task is not None and not monitor1._task.done()
        assert scheduler1._runner_task is not None and not scheduler1._runner_task.done()

        # Verify /health works over ASGI
        transport = httpx.ASGITransport(app=app1)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "ok"

        # 1. Persist an active email session linked to a Case
        case = sm1.case_store.create_case(
            company_name="Solar Co",
            title="Inverter warranty",
            overall_goal="Get inverter warranty replacement",
        )
        email_sess = ManagedSession(
            CaseBrief(
                session_id="e2e_persist_email_1",
                case_id=case.case_id,
                channel=ChannelType.EMAIL,
                target="support@solarco.example.com",
                company_name="Solar Co",
                routing_goal="Warranty",
                resolution_goal="Confirm replacement",
            ),
            on_state_change=sm1._handle_session_state_change,
        )
        email_sess.set_state(SessionState.WAITING_IN_QUEUE, detail="Sent opening email")
        rt = _EmailRuntime(
            messages=[],
            subject="Inverter warranty",
            thread_message_ids=["<solar-1@example.com>"],
        )
        sm1._sessions[email_sess.status.session_id] = email_sess
        email_drv1._persist_session(email_sess, rt)

        # 2. Schedule a future job
        future_at = datetime.now().astimezone() + timedelta(hours=3)
        job = scheduler1.schedule(
            brief=CaseBrief(
                case_id=case.case_id,
                channel=ChannelType.VOICE,
                target="+61299998888",
                company_name="Solar Co",
                routing_goal="Warranty",
                resolution_goal="Follow up warranty",
            ),
            scheduled_for=future_at,
        )

        # 3. Persist an ACTIVE mission with an AWAITING_REPLY candidate
        mission = Mission(
            title="Termite inspection",
            goal="Book termite inspection",
            status=MissionStatus.ACTIVE,
            wait_before_escalate_hours=12.0,
            candidates=[
                MissionCandidate(
                    company_name="Pest Pros",
                    email="info@pestpros.example.com",
                    status=CandidateStatus.AWAITING_REPLY,
                    active_session_id="e2e_persist_email_1",
                )
            ],
        )
        runner1.store.save_mission(mission)

    # Lifespan shutdown must cleanly stop background tasks
    assert monitor1._task is None
    assert scheduler1._runner_task is None or scheduler1._runner_task.done()

    # --- Boot 2: fresh create_app() against the same service-seeker state dir ---
    app2 = create_app(settings=settings)
    monitor2 = app2.state.mailbox_monitor
    assert monitor2 is not None
    scheduler2 = monitor2._scheduler
    assert scheduler2 is not None
    runner2 = app2.state.mission_runner
    sm2 = app2.state.session_manager

    await monitor2.stop()
    await scheduler2.stop()

    async with app2.router.lifespan_context(app2):
        # 1. Background loops restarted
        assert monitor2._task is not None and not monitor2._task.done()
        assert scheduler2._runner_task is not None and not scheduler2._runner_task.done()

        # 2. Restored email session has on_state_change observer wired to CaseStore & MissionRunner
        restored = sm2.get_session("e2e_persist_email_1")
        assert restored.status.state == SessionState.WAITING_IN_QUEUE
        observed: list[tuple[str, SessionState]] = []
        sm2.add_state_observer(lambda s, _o, n: observed.append((s.status.session_id, n)))
        restored.set_state(SessionState.RESOLVED, detail="Warranty approved")
        assert observed == [("e2e_persist_email_1", SessionState.RESOLVED)]

        # 3. Scheduled job survived restart
        jobs = scheduler2.list_jobs(include_completed=False)
        assert any(j.job_id == job.job_id for j in jobs)

        # 4. Mission escalation timer was re-armed by MissionRunner.ensure_started()
        assert any(
            k.startswith(f"{mission.mission_id}:") and not t.done()
            for k, t in runner2._escalation_tasks.items()
        )
        # Cancel escalation task cleanly before exit
        runner2._cancel_escalation_timers(mission.mission_id)
