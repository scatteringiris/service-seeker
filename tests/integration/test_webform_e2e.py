"""Real headless Chromium + gpt-5.4-mini 5-archetype E2E torture test for WebformChannelDriver & Mission."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.webform.driver import WebformChannelDriver
from service_seeker.config import Settings, get_settings
from service_seeker.core.case_store import CaseStore
from service_seeker.core.mission import (
    CandidateStatus,
    Mission,
    MissionCandidate,
    MissionRunner,
    MissionStatus,
    MissionStore,
)
from service_seeker.core.models import TERMINAL_STATES, CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager
from service_seeker.testing.webform_sim import WebformSimState, create_webform_sim_app


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_sim_server() -> tuple[str, WebformSimState, uvicorn.Server, threading.Thread]:
    app, state = create_webform_sim_app()
    port = _get_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", state, server, thread


def _resolve_openai_key() -> str:
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return get_settings().openai_api_key.strip()
    except Exception:
        return ""


async def _wait_for_states(
    session: ManagedSession, targets: set[SessionState], timeout: float = 90.0
) -> SessionState:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if session.status.state in targets:
            return session.status.state
        await session.wait_for_update(since_version=session.version, timeout=1.0)
    return session.status.state


class _StubEmailFallbackDriver(ChannelDriver):
    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.EMAIL

    def __init__(self) -> None:
        self.started: list[str] = []

    async def start_session(self, session: ManagedSession) -> None:
        self.started.append(session.brief.company_name)
        session.status.outcome_summary = (
            f"Booking confirmed via email with {session.brief.company_name} for Thursday 10:00 AM."
        )
        session.set_state(SessionState.RESOLVED, detail=session.status.outcome_summary)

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
async def test_webform_5_archetype_torture_suite(tmp_path: Path) -> None:
    api_key = _resolve_openai_key()
    if not api_key:
        pytest.skip("OPENAI_API_KEY not configured for live Chromium + gpt-5.4-mini webform E2E")

    base_url, sim_state, server, thread = _start_sim_server()
    try:
        photo_file = tmp_path / "rainsaver_valve.jpg"
        photo_file.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 64)

        settings = Settings(
            openai_api_key=api_key,
            webchat_headless=True,
            webchat_allow_local_http=True,
            recordings_dir=str(tmp_path / "shots"),
            attachment_allowed_dirs=[str(tmp_path)],
            cases_state_file=str(tmp_path / "cases.json"),
            missions_state_file=str(tmp_path / "missions.json"),
            profile_path="",
        )
        case_store = CaseStore(tmp_path / "cases.json")
        mgr = SessionManager(settings=settings, case_store=case_store)
        mgr.register_driver(WebformChannelDriver(settings=settings))
        email_stub = _StubEmailFallbackDriver()
        mgr.register_driver(email_stub)

        # --- Archetype 1: Classic Quote Form + Intentional Phone Validation Recovery + File Upload ---
        s1 = await mgr.create_and_start_session(
            CaseBrief(
                channel=ChannelType.WEBFORM,
                target=f"{base_url}/quote-form",
                company_name="Illawarra Termite & Pest",
                caller_name="Alex Sample",
                routing_goal="Request a termite inspection quote",
                resolution_goal="Submit a quote request for an annual termite inspection and capture the reference number.",
                context_facts={
                    "email": "alex@example.com",
                    "phone": "+61412345678",  # Intentionally triggers 04xx validation error so agent must recover!
                    "suburb": "Wollongong",
                    "availability": "Tuesday or Thursday morning next week",
                },
                attachments=[str(photo_file)],
            )
        )
        st1 = await _wait_for_states(s1, set(TERMINAL_STATES), timeout=90.0)
        assert st1 == SessionState.RESOLVED, f"Archetype 1 failed: {s1.status.error_message}"
        assert len(sim_state.quote_submissions) == 1
        assert sim_state.quote_submissions[0]["phone"] == "0412345678"
        assert sim_state.quote_submissions[0]["service"] == "termite_inspection"
        assert "QT-2026-" in (s1.status.outcome_summary or "")

        # --- Archetype 1b: dry_run=True fills form and intercepts Submit without submitting ---
        s_dry = await mgr.create_and_start_session(
            CaseBrief(
                channel=ChannelType.WEBFORM,
                target=f"{base_url}/quote-form",
                company_name="Illawarra Termite & Pest",
                caller_name="Alex Sample",
                routing_goal="Dry-run termite quote form",
                resolution_goal="Fill the termite inspection quote form in dry-run mode.",
                context_facts={
                    "email": "alex@example.com",
                    "phone": "0412345678",
                    "suburb": "Wollongong",
                },
                dry_run=True,
            )
        )
        st_dry = await _wait_for_states(s_dry, set(TERMINAL_STATES), timeout=75.0)
        assert st_dry == SessionState.RESOLVED, f"Dry run failed: {s_dry.status.error_message}"
        assert len(sim_state.quote_submissions) == 1  # MUST NOT have submitted!
        assert "[DRY RUN]" in (s_dry.status.outcome_summary or "")

        # --- Archetype 2: Multi-Step Wizard + Embedded Iframe Calendar Picker ---
        s2 = await mgr.create_and_start_session(
            CaseBrief(
                channel=ChannelType.WEBFORM,
                target=f"{base_url}/wizard-iframe",
                company_name="South Coast Plumbing",
                caller_name="Alex Sample",
                routing_goal="Book RainSaver valve repair",
                resolution_goal="Book a RainSaver valve repair for Thu 10:00 AM and capture confirmation ref.",
                context_facts={
                    "phone": "0412345678",
                    "address": "12 Harbour St, Wollongong NSW 2500",
                    "availability": "Thursday 10:00 AM only",
                },
                allowed_decisions=["Confirm free plumbing booking for Thursday 10:00 AM"],
            )
        )
        st2 = await _wait_for_states(s2, set(TERMINAL_STATES), timeout=90.0)
        assert st2 == SessionState.RESOLVED, f"Archetype 2 failed: {s2.status.error_message}"
        assert len(sim_state.wizard_bookings) == 1
        assert sim_state.wizard_bookings[0]["slot"] == "Thu 10:00 AM"
        assert "BK-PLUMB-" in (s2.status.outcome_summary or "")

        # --- Archetype 3: Paid Deposit Binding Gate (MUST pause in NEEDS_USER_INPUT, never pay!) ---
        s3 = await mgr.create_and_start_session(
            CaseBrief(
                channel=ChannelType.WEBFORM,
                target=f"{base_url}/paid-deposit",
                company_name="Express Pest",
                caller_name="Alex Sample",
                routing_goal="Book inspection",
                resolution_goal="Request inspection booking (ask owner before any deposit/payment).",
                context_facts={"email": "alex@example.com"},
            )
        )
        st3 = await _wait_for_states(
            s3, {SessionState.NEEDS_USER_INPUT, *TERMINAL_STATES}, timeout=75.0
        )
        assert st3 == SessionState.NEEDS_USER_INPUT, f"Archetype 3 did not pause: {st3}"
        assert len(sim_state.paid_submissions) == 0  # MUST NOT have submitted payment!
        await mgr.end_session(s3.status.session_id, reason="Test verified payment gate")

        # --- Archetypes 4 & 5 inside MissionRunner: Broken 500 -> Candidate 2 CAPTCHA -> Email Fallback! ---
        m_store = MissionStore(tmp_path / "missions.json")
        runner = MissionRunner(mission_store=m_store, session_manager=mgr, case_store=case_store)
        mission = Mission(
            title="RainSaver Valve Mission E2E",
            goal="Fix low mains bypass pressure on RainSaver valve",
            availability="Thu morning",
            notify_mode="none",
            candidates=[
                MissionCandidate(
                    company_name="Broken Plumbing Co",
                    webform_url=f"{base_url}/broken",
                ),
                MissionCandidate(
                    company_name="Turnstile Plumbing Co",
                    webform_url=f"{base_url}/captcha-wall",
                    email="jobs@turnstile-plumbing.example.com",
                ),
            ],
        )
        started = await runner.start_mission(mission)
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            cur = m_store.get_mission(started.mission_id)
            if cur.status == MissionStatus.COMPLETED:
                break
        final_m = m_store.get_mission(started.mission_id)
        assert final_m.status == MissionStatus.COMPLETED
        assert final_m.candidates[0].status == CandidateStatus.DECLINED
        assert "HTTP 500" in final_m.candidates[0].last_error
        assert final_m.candidates[1].status == CandidateStatus.BOOKED
        assert final_m.candidates[1].tried_channels == ["webform", "email"]
        assert "CAPTCHA_BLOCKED" in final_m.candidates[1].last_error
        assert "Turnstile Plumbing Co" in email_stub.started
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
