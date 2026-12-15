"""Focused regression tests for the post-616b61f security and concurrency review fixes."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from service_seeker.channels.sms_driver import SmsChannelDriver
from service_seeker.channels.sms_webhook import _STOP_OPTOUT_RE
from service_seeker.config import Settings
from service_seeker.core.calendar import GoogleCalendarClient
from service_seeker.core.llm_compat import _convert_messages_to_responses_input
from service_seeker.core.mission import (
    CandidateStatus,
    Mission,
    MissionCandidate,
    MissionRunner,
    MissionStatus,
    MissionStore,
)
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.oauth import OAuthStateStore, _client_ip
from service_seeker.core.safety import SafetyError, validate_attachment_paths
from service_seeker.core.scheduler import SessionScheduler
from service_seeker.core.session_manager import ManagedSession, SessionManager


@pytest.mark.asyncio
async def test_calendar_concurrent_token_refresh_does_not_deadlock(tmp_path: Path) -> None:
    token_file = tmp_path / "gcal_token.json"
    token_file.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "expired",
                "expires_at": 1.0,
            }
        ),
        encoding="utf-8",
    )
    refresh_calls = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal refresh_calls
        refresh_calls += 1
        await asyncio.sleep(0.05)
        return httpx.Response(200, json={"access_token": "fresh_tok", "expires_in": 3600})

    settings = Settings(gcal_token_file=str(token_file))
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        cal = GoogleCalendarClient(settings=settings, http_client=http)
        tokens = await asyncio.wait_for(
            asyncio.gather(*(cal._get_access_token(http) for _ in range(5))),
            timeout=2.0,
        )
    assert tokens == ["fresh_tok"] * 5
    assert refresh_calls == 1


@pytest.mark.asyncio
async def test_calendar_strips_private_available_labels_and_ignores_transparent_events(
    tmp_path: Path,
) -> None:
    token_file = tmp_path / "gcal_token.json"
    token_file.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "access_token": "valid_tok",
                "expires_at": 9999999999.0,
            }
        ),
        encoding="utf-8",
    )
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).replace(
        hour=1, minute=0, second=0, microsecond=0
    )
    items = [
        {
            "id": "e1",
            "summary": "Available: Private Medical Appt",
            "start": {"dateTime": tomorrow.isoformat()},
            "end": {"dateTime": (tomorrow + timedelta(hours=2)).isoformat()},
        },
        {
            "id": "e2",
            "summary": "All-day transparent reminder",
            "transparency": "transparent",
            "start": {"dateTime": tomorrow.isoformat()},
            "end": {"dateTime": (tomorrow + timedelta(hours=8)).isoformat()},
        },
        {
            "id": "e3",
            "summary": "Declined meeting",
            "attendees": [{"self": True, "responseStatus": "declined"}],
            "start": {"dateTime": tomorrow.isoformat()},
            "end": {"dateTime": (tomorrow + timedelta(hours=3)).isoformat()},
        },
    ]

    async def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": items})

    settings = Settings(gcal_token_file=str(token_file), gcal_freebusy_calendar_ids=[])
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        cal = GoogleCalendarClient(settings=settings, http_client=http)
        events = await cal.list_events(days_ahead=3)
        assert events[1]["is_busy"] is False
        assert events[2]["is_busy"] is False

        avail = await cal.get_availability(days_ahead=3, topic="plumber")
        assert "Private Medical Appt" not in avail["availability_summary"]
        for slot in avail["explicit_windows"]:
            assert "Private Medical Appt" not in slot["label"]


def test_attachment_denylist_blocks_google_client_secret_pattern(tmp_path: Path) -> None:
    secret_file = tmp_path / "client_secret_12345.apps.googleusercontent.com.json"
    secret_file.write_text("{}", encoding="utf-8")
    with pytest.raises(SafetyError):
        validate_attachment_paths([str(secret_file)], allowed_dirs=[str(tmp_path)])


def test_scheduler_ignores_inbound_voice_session_with_inbound_flag(tmp_path: Path) -> None:
    settings = Settings(scheduler_state_file=str(tmp_path / "sched.json"))
    sm = SessionManager(settings=settings)
    inbound_sess = ManagedSession(
        CaseBrief(
            session_id="inb_1",
            channel=ChannelType.VOICE,
            target="+61412345678",
            company_name="Inbound Caller",
            routing_goal="Inbound",
            resolution_goal="Triage",
        )
    )
    inbound_sess.driver_context["inbound"] = True
    inbound_sess.set_state(SessionState.IN_CONVERSATION)
    sm._sessions["inb_1"] = inbound_sess

    sched = SessionScheduler(session_manager=sm, settings=settings)
    assert sched._is_bucket_busy("voice") is False


def test_llm_compat_preserves_developer_messages() -> None:
    instructions, items = _convert_messages_to_responses_input(
        [
            {"role": "system", "content": "System rules"},
            {"role": "user", "content": "Hello"},
            {"role": "developer", "content": "LIVE USER INSTRUCTION: Say yes"},
        ]
    )
    assert instructions == "System rules"
    assert any(
        it.get("role") == "developer" and "Say yes" in str(it.get("content")) for it in items
    )


def test_stop_optout_regex_does_not_false_positive_on_business_replies() -> None:
    assert _STOP_OPTOUT_RE.match("STOP")
    assert _STOP_OPTOUT_RE.match("  unsubscribe! ")
    assert _STOP_OPTOUT_RE.match("opt out")
    assert not _STOP_OPTOUT_RE.match("Stop valve needs replacing, can come Tuesday")
    assert not _STOP_OPTOUT_RE.match("Stop by tomorrow at 9am")


@pytest.mark.asyncio
async def test_sms_driver_go_approval_sends_natural_reply_and_clears_needs_input(
    tmp_path: Path,
) -> None:
    settings = Settings(
        safe_mode=False,
        assistant_name="Imogen Stanley",
        twilio_account_sid="AC_TEST",
        twilio_auth_token="tok",
        twilio_phone_number="+61485000000",
    )
    sent_bodies: list[str] = []
    driver = SmsChannelDriver(settings=settings)
    driver._send_twilio_sms_sync = lambda to, body: sent_bodies.append(body) or "SM_TEST"  # type: ignore[method-assign]

    sess = ManagedSession(
        CaseBrief(
            channel=ChannelType.SMS,
            target="+61412345678",
            company_name="Local Plumber",
            caller_name="Cam",
            routing_goal="Book plumber",
            resolution_goal="Book rainsaver valve check",
        )
    )
    sess.set_state(SessionState.NEEDS_USER_INPUT, detail="Quote $180")
    await driver.send_instruction(
        sess,
        "Owner replied GO via SMS",
        action_payload={"approve_binding": True},
    )
    assert len(sent_bodies) == 1
    assert "Owner replied GO via SMS" not in sent_bodies[0]
    assert "Cam" in sent_bodies[0]
    assert sess.status.state == SessionState.WAITING_IN_QUEUE


@pytest.mark.asyncio
async def test_mission_go_on_terminal_quote_session_completes_cleanly(tmp_path: Path) -> None:
    settings = Settings(
        safe_mode=False,
        missions_state_file=str(tmp_path / "missions.json"),
        cases_state_file=str(tmp_path / "cases.json"),
    )
    sm = SessionManager(settings=settings)
    store = MissionStore(tmp_path / "missions.json")
    runner = MissionRunner(session_manager=sm, mission_store=store, settings=settings)

    quote_sess = ManagedSession(
        CaseBrief(
            session_id="q_sess_1",
            channel=ChannelType.VOICE,
            target="+61412345678",
            company_name="Pest Co",
            routing_goal="Quote",
            resolution_goal="Get quote",
        )
    )
    quote_sess.status.outcome_summary = "Quoted $250 for Thursday 10am"
    quote_sess.set_state(SessionState.RESOLVED)
    sm._sessions["q_sess_1"] = quote_sess

    cand = MissionCandidate(
        company_name="Pest Co",
        status=CandidateStatus.QUOTED,
        active_session_id="q_sess_1",
        quote_summary="Quoted $250 for Thursday 10am",
    )
    mission = Mission(
        title="Termite check",
        goal="Book termite inspection",
        candidates=[cand],
        status=MissionStatus.AWAITING_OWNER,
        active_candidate_id=cand.candidate_id,
    )
    store.save_mission(mission)

    updated = await runner.handle_owner_decision(mission.mission_id, "go", note="GO")
    assert updated.status == MissionStatus.COMPLETED
    assert updated.active_candidate_id == cand.candidate_id


def test_oauth_client_ip_rejects_public_172_range_and_allows_valid_owner_under_global_noise(
    tmp_path: Path,
) -> None:
    req_public_172 = SimpleNamespace(
        client=SimpleNamespace(host="172.0.1.5"),
        headers={"x-forwarded-for": "1.2.3.4"},
    )
    assert _client_ip(req_public_172) == "172.0.1.5"  # type: ignore[arg-type]

    req_private_172 = SimpleNamespace(
        client=SimpleNamespace(host="172.18.0.2"),
        headers={"x-forwarded-for": "203.0.113.9"},
    )
    assert _client_ip(req_private_172) == "203.0.113.9"  # type: ignore[arg-type]

    store = OAuthStateStore(tmp_path / "oauth.json")
    for idx in range(35):
        store.check_and_record_passphrase_attempt(
            "wrong-passphrase-xxx", "correct-passphrase-1234", client_ip=f"198.51.100.{idx}"
        )
    ok, locked = store.check_and_record_passphrase_attempt(
        "correct-passphrase-1234", "correct-passphrase-1234", client_ip="203.0.113.50"
    )
    assert ok is True
    assert locked is False
