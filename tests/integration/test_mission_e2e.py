"""Comprehensive live E2E test suite for Missions + WebformChannelDriver on gpt-6.2-sol.

Exercises:
1. Full MCP tools (start_mission / get_mission / list_missions / update_mission) over FastMCP
2. Real headless Chromium + real gpt-6.2-sol Vision/DOM + JSON outcome classifier
3. Paid-deposit webform pause -> signed owner SMS 'GO' -> single-use approval -> confirmed booking
4. Non-binding quote form -> gpt-6.2-sol 'awaiting_reply' -> escalation timer -> fallback channel
5. parallel_quotes mode -> sibling session teardown on completion
6. Simulated daemon restart recovery of stale in-memory session IDs
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.sms_webhook import create_sms_webhook_router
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
from service_seeker.core.models import ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager
from service_seeker.mcp.server import create_mcp_server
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


def _parse_mcp_result(raw: Any) -> Any:
    if hasattr(raw, "structuredContent") and raw.structuredContent is not None:
        sc = raw.structuredContent
        if isinstance(sc, dict) and "result" in sc:
            return sc["result"]
        return sc
    if hasattr(raw, "content") and raw.content:
        if len(raw.content) == 1:
            return json.loads(raw.content[0].text)
        return [json.loads(c.text) for c in raw.content]
    if isinstance(raw, tuple):
        raw = raw[0]
    if isinstance(raw, list) and raw and hasattr(raw[0], "text"):
        return json.loads(raw[0].text)
    if isinstance(raw, dict):
        return raw
    return raw


class _StubEmailDriver(ChannelDriver):
    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.EMAIL

    def __init__(self, *, hold_in_queue: bool = False) -> None:
        self.started: list[str] = []
        self.cancelled: list[str] = []
        self._hold = hold_in_queue

    async def start_session(self, session: ManagedSession) -> None:
        self.started.append(session.brief.company_name)
        if self._hold:
            session.set_state(SessionState.WAITING_IN_QUEUE, detail="Waiting for email reply")
        else:
            session.status.outcome_summary = (
                f"Booking confirmed via email with {session.brief.company_name} for Thu 10:00 AM."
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
        self.cancelled.append(session.brief.company_name)
        session.set_state(SessionState.CANCELLED, detail=reason)


@pytest.mark.asyncio
async def test_mission_mcp_paid_gate_sms_go_and_escalation_on_gpt62_sol(tmp_path: Path) -> None:
    """Live E2E on gpt-6.2-sol: MCP start_mission -> paid webform gate -> SMS GO -> booking;
    plus quote form -> gpt-6.2-sol awaiting_reply -> escalation timer -> email fallback."""
    api_key = _resolve_openai_key()
    if not api_key:
        pytest.skip("OPENAI_API_KEY not configured for live gpt-6.2-sol Mission E2E")

    base_url, sim_state, server, thread = _start_sim_server()
    try:
        auth_token = "test_twilio_auth_token_e2e"
        public_base = "https://portal.example.com/service-seeker"
        settings = Settings(
            openai_api_key=api_key,
            mission_model="gpt-6.2-sol",
            webchat_model="gpt-6.2-sol",
            webchat_headless=True,
            webchat_allow_local_http=True,
            recordings_dir=str(tmp_path / "shots"),
            cases_state_file=str(tmp_path / "cases.json"),
            missions_state_file=str(tmp_path / "missions.json"),
            scheduler_state_file="",
            email_state_file="",
            profile_path="",
            mailbox_monitor_enabled=False,
            twilio_account_sid="AC_E2E_123",
            twilio_auth_token=auth_token,
            twilio_phone_number="+61400999888",
            notify_sms_to="+61411222333",
            public_base_url=public_base,
        )
        case_store = CaseStore(tmp_path / "cases.json")
        mgr = SessionManager(settings=settings, case_store=case_store)
        mgr.register_driver(WebformChannelDriver(settings=settings))
        email_stub = _StubEmailDriver()
        mgr.register_driver(email_stub)

        notifier = AsyncMock()
        notifier.send_sms = AsyncMock(return_value=True)
        notifier.send_email = AsyncMock(return_value=True)

        m_store = MissionStore(tmp_path / "missions.json")
        runner = MissionRunner(
            mission_store=m_store,
            session_manager=mgr,
            case_store=case_store,
            notifier=notifier,
            settings=settings,
        )
        mcp = create_mcp_server(
            session_manager=mgr,
            settings=settings,
            notifier=notifier,
            mission_runner=runner,
        )

        # --- E2E 1: MCP start_mission -> Paid deposit webform pauses -> Owner SMS 'GO' -> Confirmed! ---
        raw_start = await mcp.call_tool(
            "start_mission",
            {
                "title": "Termite Inspection Paid Gate E2E",
                "goal": "Book an annual termite inspection at Express Pest.",
                "availability": "Thursday 10am",
                "caller_name": "Alex Sample",
                "context_facts": {"email": "alex@example.com"},
                "notify_mode": "sms",
                "candidates": [
                    {
                        "company_name": "Express Pest",
                        "webform_url": f"{base_url}/paid-deposit",
                    }
                ],
            },
        )
        started = _parse_mcp_result(raw_start)
        mission_id = started["mission_id"]

        # Wait until Mission pauses in AWAITING_OWNER at the $85 deposit gate
        deadline = time.monotonic() + 75.0
        while time.monotonic() < deadline:
            cur = m_store.get_mission(mission_id)
            if cur.status == MissionStatus.AWAITING_OWNER:
                break
            await asyncio.sleep(0.3)

        cur = m_store.get_mission(mission_id)
        assert cur.status == MissionStatus.AWAITING_OWNER, (
            f"Expected AWAITING_OWNER, got {cur.status}"
        )
        assert len(sim_state.paid_submissions) == 0  # MUST NOT have paid yet!
        assert notifier.send_sms.await_count >= 1

        # Verify get_mission & list_missions via MCP
        listed = _parse_mcp_result(await mcp.call_tool("list_missions", {"active_only": True}))
        listed_items = listed if isinstance(listed, list) else [listed]
        assert any(m["mission_id"] == mission_id for m in listed_items)

        # Owner replies 'GO' via signed Twilio SMS webhook
        app = FastAPI()
        app.include_router(
            create_sms_webhook_router(
                session_manager=mgr,
                settings=settings,
                mission_runner=runner,
            )
        )
        client = TestClient(app)
        go_params = {
            "AccountSid": "AC_E2E_123",
            "To": "+61400999888",
            "From": "+61411222333",
            "Body": "go",
            "MessageSid": "SM_E2E_GO_1",
        }
        sig = RequestValidator(auth_token).compute_signature(f"{public_base}/twilio/sms", go_params)
        r_go = client.post("/twilio/sms", data=go_params, headers={"X-Twilio-Signature": sig})
        assert r_go.status_code == 200
        assert "Approved" in r_go.text

        # Wait for Chromium to click through after GO and gpt-6.2-sol to classify 'booked'
        deadline = time.monotonic() + 75.0
        while time.monotonic() < deadline:
            cur = m_store.get_mission(mission_id)
            if cur.status == MissionStatus.COMPLETED:
                break
            await asyncio.sleep(0.3)

        done_m = _parse_mcp_result(await mcp.call_tool("get_mission", {"mission_id": mission_id}))
        assert done_m["status"] == "completed", f"Mission did not complete: {done_m}"
        assert len(sim_state.paid_submissions) == 1  # Paid ONLY after owner GO!
        assert done_m["candidates"][0]["status"] == "booked"

        # --- E2E 2: Non-binding Quote Form -> gpt-6.2-sol 'awaiting_reply' -> Escalation Timer -> Email! ---
        raw_q = await mcp.call_tool(
            "start_mission",
            {
                "title": "Termite Quote Escalation E2E",
                "goal": "Get a quote and book an annual termite inspection.",
                "availability": "Tue or Thu morning",
                "caller_name": "Alex Sample",
                "context_facts": {
                    "email": "alex@example.com",
                    "phone": "0412345678",
                    "suburb": "Wollongong",
                },
                "wait_before_escalate_hours": 0.0005,  # ~1.8 seconds for E2E escalation test
                "notify_mode": "none",
                "candidates": [
                    {
                        "company_name": "Illawarra Termite & Pest",
                        "webform_url": f"{base_url}/quote-form",
                        "email": "quotes@illawarratermite.example.com",
                    }
                ],
            },
        )
        q_mid = _parse_mcp_result(raw_q)["mission_id"]

        # Wait for quote form submission -> awaiting_reply -> 1.8s timer -> email fallback -> booked!
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            cur_q = m_store.get_mission(q_mid)
            if cur_q.status == MissionStatus.COMPLETED:
                break
            await asyncio.sleep(0.3)

        final_q = m_store.get_mission(q_mid)
        assert final_q.status == MissionStatus.COMPLETED, f"Escalation did not finish: {final_q}"
        assert len(sim_state.quote_submissions) == 1
        assert final_q.candidates[0].tried_channels == ["webform", "email"]
        assert any(ev.event_type == "escalation_timeout" for ev in final_q.timeline)
        assert "Illawarra Termite & Pest" in email_stub.started
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.mark.asyncio
async def test_mission_parallel_sibling_teardown_and_restart_recovery(tmp_path: Path) -> None:
    """Fast ($0) E2E for parallel_quotes sibling teardown and simulated daemon restart recovery."""
    cases_file = tmp_path / "cases.json"
    missions_file = tmp_path / "missions.json"
    settings = Settings(
        cases_state_file=str(cases_file),
        missions_state_file=str(missions_file),
        profile_path="",
        openai_api_key="",
    )
    case_store = CaseStore(cases_file)
    mgr = SessionManager(settings=settings, case_store=case_store)
    holding_email = _StubEmailDriver(hold_in_queue=True)
    mgr.register_driver(holding_email)

    m_store = MissionStore(missions_file)
    runner = MissionRunner(
        mission_store=m_store, session_manager=mgr, case_store=case_store, settings=settings
    )

    # Start 2 candidates in parallel_quotes mode (both stay in WAITING_IN_QUEUE)
    m = await runner.start_mission(
        Mission(
            title="Parallel Plumbing Quotes",
            goal="Fix RainSaver valve",
            mode="parallel_quotes",
            preferred_channels=["email"],
            notify_mode="none",
            candidates=[
                MissionCandidate(company_name="Plumber A", email="a@example.com"),
                MissionCandidate(company_name="Plumber B", email="b@example.com"),
            ],
        )
    )
    await asyncio.sleep(0.05)
    assert len(holding_email.started) == 2

    # Resolve Plumber A -> Plumber B's in-flight session MUST be torn down automatically!
    sid_a = m.candidates[0].active_session_id
    sess_a = mgr.get_session(sid_a)
    sess_a.status.outcome_summary = "Booked Plumber A for Thu 10am."
    sess_a.set_state(SessionState.RESOLVED, detail="Booked")

    for _ in range(25):
        await asyncio.sleep(0.02)
        cur = m_store.get_mission(m.mission_id)
        if cur.status == MissionStatus.COMPLETED:
            break

    final = m_store.get_mission(m.mission_id)
    assert final.status == MissionStatus.COMPLETED
    assert final.candidates[0].status == CandidateStatus.BOOKED
    assert final.candidates[1].status == CandidateStatus.SKIPPED
    assert "Plumber B" in holding_email.cancelled

    # --- Simulated Daemon Restart Recovery ---
    m2 = await runner.start_mission(
        Mission(
            title="Restart Recovery Mission",
            goal="Inspect valve",
            preferred_channels=["email"],
            notify_mode="none",
            candidates=[MissionCandidate(company_name="Plumber C", email="c@example.com")],
        )
    )
    assert m2.candidates[0].active_session_id != ""

    # Fresh SessionManager (empty in-memory sessions, simulating process restart) + new MissionRunner
    fresh_mgr = SessionManager(settings=settings, case_store=case_store)
    MissionRunner(
        mission_store=m_store, session_manager=fresh_mgr, case_store=case_store, settings=settings
    )
    recovered = m_store.get_mission(m2.mission_id)
    assert recovered.candidates[0].active_session_id == ""
    assert any(ev.event_type == "restart_recovered" for ev in recovered.timeline)
