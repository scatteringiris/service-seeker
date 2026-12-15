"""Fast unit tests ($0) for MissionStore, MissionRunner, SMS driver, and GO/NEXT SMS commands."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.sms_driver import SmsChannelDriver
from service_seeker.channels.sms_webhook import create_sms_webhook_router
from service_seeker.config import Settings
from service_seeker.core.case_store import CaseStore
from service_seeker.core.mission import (
    CandidateStatus,
    Mission,
    MissionCandidate,
    MissionRunner,
    MissionStatus,
    MissionStore,
)
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.safety import SafetyError
from service_seeker.core.session_manager import ManagedSession, SessionManager


class _ControllableDriver(ChannelDriver):
    """Stub driver that records starts and lets tests drive state transitions."""

    def __init__(self, channel_type: ChannelType, behavior: dict[str, str] | None = None) -> None:
        self._channel_type = channel_type
        self.behavior = (
            behavior or {}
        )  # company_name -> "fail" | "decline" | "needs_input" | "resolve"
        self.started: list[ManagedSession] = []
        self.instructions: list[tuple[str, str]] = []

    @property
    def channel_type(self) -> ChannelType:
        return self._channel_type

    async def start_session(self, session: ManagedSession) -> None:
        self.started.append(session)
        action = self.behavior.get(session.brief.company_name, "resolve")
        if action == "fail":
            session.status.error_message = "CAPTCHA_BLOCKED: turnstile wall"
            session.set_state(SessionState.FAILED, detail=session.status.error_message)
        elif action == "decline":
            session.status.error_message = "Provider declined: we don't service RainSaver valves."
            session.set_state(SessionState.FAILED, detail=session.status.error_message)
        elif action == "needs_input":
            session.status.pending_question = (
                "Quoted $140 call-out + $110/hr for Thu 10am. Approve?"
            )
            session.set_state(SessionState.NEEDS_USER_INPUT, detail=session.status.pending_question)
        elif action == "resolve":
            session.status.outcome_summary = (
                f"Booked with {session.brief.company_name} for Thu 10am."
            )
            session.set_state(SessionState.RESOLVED, detail=session.status.outcome_summary)

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        self.instructions.append((session.status.session_id, instruction))
        if (action_payload or {}).get("approve_binding") or instruction.strip().lower() == "go":
            session.status.outcome_summary = f"Confirmed booking with {session.brief.company_name}!"
            session.set_state(SessionState.RESOLVED, detail=session.status.outcome_summary)
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.set_state(SessionState.CANCELLED, detail=reason)


@pytest.mark.asyncio
async def test_mission_channel_and_provider_fallback_with_isolated_cases(tmp_path: Path) -> None:
    cases_file = tmp_path / "cases.json"
    missions_file = tmp_path / "missions.json"
    settings = Settings(
        cases_state_file=str(cases_file),
        missions_state_file=str(missions_file),
        profile_path="",
        webchat_allow_local_http=True,
    )
    case_store = CaseStore(cases_file)
    mgr = SessionManager(settings=settings, case_store=case_store)

    # Candidate 1: webform hits CAPTCHA -> falls back to email -> provider declines RainSaver valves!
    # Candidate 2: webform succeeds -> Mission completes!
    wf_driver = _ControllableDriver(
        ChannelType.WEBFORM,
        behavior={
            "Alpha Plumbing": "fail",
            "Beta Rainwater Plumbing": "resolve",
        },
    )
    email_driver = _ControllableDriver(
        ChannelType.EMAIL,
        behavior={"Alpha Plumbing": "decline"},
    )
    mgr.register_driver(wf_driver)
    mgr.register_driver(email_driver)

    notifier = AsyncMock()
    notifier.send_sms = AsyncMock(return_value=True)
    notifier.send_email = AsyncMock(return_value=True)

    store = MissionStore(missions_file)
    runner = MissionRunner(
        mission_store=store,
        session_manager=mgr,
        case_store=case_store,
        notifier=notifier,
    )
    mission = Mission(
        title="RainSaver Valve Repair",
        goal="Inspect and fix low mains bypass pressure on RainSaver valve",
        availability="Thu 9am-12pm",
        candidates=[
            MissionCandidate(
                company_name="Alpha Plumbing",
                webform_url="https://alpha.example.com/book",
                email="bookings@alpha.example.com",
                phone="+61400111222",
            ),
            MissionCandidate(
                company_name="Beta Rainwater Plumbing",
                webform_url="https://beta.example.com/book",
                email="hello@beta.example.com",
            ),
        ],
    )
    started = await runner.start_mission(mission)
    # Give background event tasks a moment to complete the fallback chain
    for _ in range(20):
        await asyncio.sleep(0.02)
        cur = store.get_mission(started.mission_id)
        if cur.status == MissionStatus.COMPLETED:
            break

    final = store.get_mission(started.mission_id)
    assert final.status == MissionStatus.COMPLETED
    # Candidate 1 tried webform -> fell back to email -> declined (did NOT waste voice call after explicit decline)
    c1, c2 = final.candidates
    assert c1.status == CandidateStatus.DECLINED
    assert c1.tried_channels == ["webform", "email"]
    assert c2.status == CandidateStatus.BOOKED
    assert c2.tried_channels == ["webform"]
    # Strict per-candidate isolated ServiceCases!
    assert c1.case_id and c2.case_id and c1.case_id != c2.case_id


@pytest.mark.asyncio
async def test_mission_sms_owner_next_and_go_flow(tmp_path: Path) -> None:
    cases_file = tmp_path / "cases.json"
    missions_file = tmp_path / "missions.json"
    auth_token = "test_twilio_auth_token_123456"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        cases_state_file=str(cases_file),
        missions_state_file=str(missions_file),
        twilio_account_sid="AC123",
        twilio_auth_token=auth_token,
        twilio_phone_number="+61400999888",
        notify_sms_to="+61411222333",
        public_base_url=public_base,
        profile_path="",
        webchat_allow_local_http=True,
    )
    case_store = CaseStore(cases_file)
    mgr = SessionManager(settings=settings, case_store=case_store)
    wf_driver = _ControllableDriver(
        ChannelType.WEBFORM,
        behavior={
            "Expensive Pest": "needs_input",
            "Fair Price Pest": "needs_input",
        },
    )
    mgr.register_driver(wf_driver)
    store = MissionStore(missions_file)
    runner = MissionRunner(mission_store=store, session_manager=mgr, case_store=case_store)

    mission = Mission(
        title="Termite Inspection",
        goal="Book annual termite inspection",
        availability="Tue morning",
        notify_mode="none",
        candidates=[
            MissionCandidate(
                company_name="Expensive Pest", webform_url="https://exp.example.com/book"
            ),
            MissionCandidate(
                company_name="Fair Price Pest", webform_url="https://fair.example.com/book"
            ),
        ],
    )
    started = await runner.start_mission(mission)
    for _ in range(20):
        await asyncio.sleep(0.02)
        if store.get_mission(started.mission_id).status == MissionStatus.AWAITING_OWNER:
            break
    assert store.get_mission(started.mission_id).status == MissionStatus.AWAITING_OWNER

    # Build signed Twilio SMS webhook router wired to mission_runner
    app = FastAPI()
    app.include_router(
        create_sms_webhook_router(
            session_manager=mgr,
            settings=settings,
            mission_runner=runner,
        )
    )
    client = TestClient(app)

    def _send_owner_sms(body: str, sid: str) -> Any:
        params = {
            "AccountSid": "AC123",
            "To": "+61400999888",
            "From": "+61411222333",
            "Body": body,
            "MessageSid": sid,
        }
        sig = RequestValidator(auth_token).compute_signature(f"{public_base}/twilio/sms", params)
        return client.post("/twilio/sms", data=params, headers={"X-Twilio-Signature": sig})

    # Owner replies NEXT (case-insensitive) -> skips Expensive Pest and advances to Fair Price Pest!
    r_help = _send_owner_sms("Help?", "SM_MSN_HELP")
    assert r_help.status_code == 200
    assert "status | go" in r_help.text

    r_status = _send_owner_sms("STATUS", "SM_MSN_STATUS")
    assert r_status.status_code == 200
    assert "Termite Inspection" in r_status.text

    r_next = _send_owner_sms("next", "SM_MSN_1")
    assert r_next.status_code == 200
    assert "Fair Price Pest" in r_next.text
    for _ in range(20):
        await asyncio.sleep(0.02)
        cur = store.get_mission(started.mission_id)
        if (
            cur.status == MissionStatus.AWAITING_OWNER
            and cur.candidates[1].status == CandidateStatus.QUOTED
        ):
            break
    cur = store.get_mission(started.mission_id)
    assert cur.candidates[0].status == CandidateStatus.SKIPPED
    assert cur.candidates[1].status == CandidateStatus.QUOTED

    # Owner replies GO -> approves Fair Price Pest and completes the mission!
    r_go = _send_owner_sms("GO", "SM_MSN_2")
    assert r_go.status_code == 200
    assert "Approved" in r_go.text
    for _ in range(20):
        await asyncio.sleep(0.02)
        if store.get_mission(started.mission_id).status == MissionStatus.COMPLETED:
            break
    done = store.get_mission(started.mission_id)
    assert done.status == MissionStatus.COMPLETED
    assert done.candidates[1].status == CandidateStatus.BOOKED


@pytest.mark.asyncio
async def test_sms_driver_enforces_safety_and_5_message_cap() -> None:
    settings = Settings(twilio_phone_number="+61400999888", profile_path="")
    driver = SmsChannelDriver(settings=settings)
    driver._send_twilio_sms_sync = lambda to_e164, body: "SM_FAKE_1"  # type: ignore[method-assign]
    mgr = SessionManager(settings=settings)
    mgr.register_driver(driver)

    # Emergency number rejected
    with pytest.raises(SafetyError):
        await mgr.create_and_start_session(
            CaseBrief(
                channel=ChannelType.SMS,
                target="000",
                company_name="Bad",
                routing_goal="Test",
                resolution_goal="Test",
            )
        )

    sess = await mgr.create_and_start_session(
        CaseBrief(
            channel=ChannelType.SMS,
            target="+61412345678",
            company_name="Local Tradie",
            routing_goal="Book plumber",
            resolution_goal="Can you inspect a RainSaver valve this week?",
            context_facts={"availability": "Thu morning"},
        )
    )
    assert sess.status.state == SessionState.WAITING_IN_QUEUE
    for i in range(4):
        await mgr.send_instruction(sess.status.session_id, f"Follow up {i}")
    # 6th message blocked by hard cap
    with pytest.raises(ValueError, match="cap"):
        await mgr.send_instruction(sess.status.session_id, "One too many")

    # STOP opt-out permanently blocks future SMS to that recipient
    driver.mark_opted_out("+61412345678")
    with pytest.raises(ValueError, match="opted out"):
        await mgr.create_and_start_session(
            CaseBrief(
                channel=ChannelType.SMS,
                target="+61412345678",
                company_name="Local Tradie",
                routing_goal="Book",
                resolution_goal="Book",
            )
        )


@pytest.mark.asyncio
async def test_mission_flagship_model_caps_and_sms_stop_optout(tmp_path: Path) -> None:
    assert Settings(profile_path="").mission_model == "gpt-6.2-sol"

    cases_file = tmp_path / "cases.json"
    missions_file = tmp_path / "missions.json"
    auth_token = "test_twilio_auth_token_999"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        cases_state_file=str(cases_file),
        missions_state_file=str(missions_file),
        twilio_account_sid="AC999",
        twilio_auth_token=auth_token,
        twilio_phone_number="+61400999888",
        notify_sms_to="+61411222333",
        public_base_url=public_base,
        profile_path="",
        openai_api_key="",
    )
    case_store = CaseStore(cases_file)
    mgr = SessionManager(settings=settings, case_store=case_store)
    sms_driver = SmsChannelDriver(settings=settings)
    sms_driver._send_twilio_sms_sync = lambda to_e164, body: "SM_OUT_1"  # type: ignore[method-assign]
    mgr.register_driver(sms_driver)

    store = MissionStore(missions_file)
    runner = MissionRunner(
        mission_store=store, session_manager=mgr, case_store=case_store, settings=settings
    )

    # >10 candidates rejected by hard cap
    with pytest.raises(ValueError, match="at most 10"):
        await runner.start_mission(
            Mission(
                title="Too Many",
                goal="Test cap",
                candidates=[
                    MissionCandidate(company_name=f"Co {i}", sms_number=f"+614000000{i:02d}")
                    for i in range(11)
                ],
            )
        )

    # Tradie replies STOP -> opts out, fails Candidate 1, automatically advances to Candidate 2!
    m = await runner.start_mission(
        Mission(
            title="RainSaver SMS Mission",
            goal="Fix RainSaver valve",
            preferred_channels=["sms"],
            notify_mode="none",
            candidates=[
                MissionCandidate(company_name="Tradie One", sms_number="+61412000111"),
                MissionCandidate(company_name="Tradie Two", sms_number="+61412000222"),
            ],
        )
    )
    app = FastAPI()
    app.include_router(
        create_sms_webhook_router(session_manager=mgr, settings=settings, mission_runner=runner)
    )
    client = TestClient(app)
    stop_params = {
        "AccountSid": "AC999",
        "To": "+61400999888",
        "From": "+61412000111",
        "Body": "STOP",
        "MessageSid": "SM_STOP_1",
    }
    sig = RequestValidator(auth_token).compute_signature(f"{public_base}/twilio/sms", stop_params)
    resp = client.post("/twilio/sms", data=stop_params, headers={"X-Twilio-Signature": sig})
    assert resp.status_code == 200
    assert sms_driver.is_opted_out("+61412000111")

    for _ in range(20):
        await asyncio.sleep(0.02)
        cur = store.get_mission(m.mission_id)
        if cur.candidates[1].status in (
            CandidateStatus.IN_PROGRESS,
            CandidateStatus.AWAITING_REPLY,
        ):
            break
    cur = store.get_mission(m.mission_id)
    assert cur.candidates[0].status == CandidateStatus.DECLINED
    assert cur.candidates[1].status == CandidateStatus.AWAITING_REPLY
