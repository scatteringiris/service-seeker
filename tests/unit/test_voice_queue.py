"""Unit and integration tests for outbound VoiceChannelDriver FIFO queuing and scheduler interplay."""

from __future__ import annotations

import asyncio
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.voice.driver import VoiceChannelDriver
from service_seeker.config import Settings
from service_seeker.core.models import (
    TERMINAL_STATES,
    CaseBrief,
    ChannelType,
    SessionState,
    utc_now,
)
from service_seeker.core.scheduler import SessionScheduler
from service_seeker.core.session_manager import ManagedSession, SessionManager


class FakeSipCall:
    """Controllable in-process Local SIP call double that tracks concurrency and teardown."""

    def __init__(
        self,
        *,
        session_id: str,
        target: str,
        ws_token: str,
        call_sid: str,
        settings: Settings,
        status_callback: Any,
        media_ws: Any,
        tracker: dict[str, Any],
        fail_on_targets: set[str] | None = None,
    ) -> None:
        self.session_id = session_id
        self.target = target
        self.call_sid = call_sid
        self._status_callback = status_callback
        self._media_ws = media_ws
        self._tracker = tracker
        self._fail_on_targets = fail_on_targets or set()
        self._done = asyncio.Event()

    async def run(self) -> None:
        if self.target in self._fail_on_targets:
            await self._status_callback(
                {"type": "call_status", "status": "failed", "detail": "Simulated SIP 503"}
            )
            await self._media_ws.close()
            return

        self._tracker["active"] += 1
        self._tracker["max_active"] = max(self._tracker["max_active"], self._tracker["active"])
        self._tracker["dial_order"].append(self.session_id)
        self._tracker["dial_times"][self.session_id] = time.monotonic()
        self._tracker["calls"][self.session_id] = self
        try:
            await self._status_callback(
                {"type": "call_status", "status": "answered", "detail": "SIP 200 OK"}
            )
            await self._done.wait()
        finally:
            self._tracker["active"] -= 1
            self._tracker["end_times"][self.session_id] = time.monotonic()
            await self._media_ws.close()

    async def hangup(self) -> None:
        self._done.set()

    async def send_dtmf(self, digits: str) -> None:
        pass


class FakeParallelDriver(ChannelDriver):
    """Non-voice driver that runs immediately in parallel with active voice calls."""

    def __init__(self, ch: ChannelType = ChannelType.EMAIL) -> None:
        self._ch = ch
        self.started: list[str] = []

    @property
    def channel_type(self) -> ChannelType:
        return self._ch

    async def start_session(self, session: ManagedSession) -> None:
        self.started.append(session.status.session_id)
        session.set_state(SessionState.WAITING_IN_QUEUE, detail="Sent email")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        if session.status.state not in TERMINAL_STATES:
            session.set_state(SessionState.CANCELLED, detail=reason)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        safe_mode=False,
        sip_username="testuser",
        sip_password="testpassword",
        sip_server="sip.example.test",
        scheduler_state_file=str(tmp_path / "scheduler.json"),
        profile_path="",
        notify_mode="none",
    )


def _make_brief(
    session_id: str,
    company: str = "Acme Co",
    target: str = "+611300123456",
    channel: ChannelType = ChannelType.VOICE,
) -> CaseBrief:
    return CaseBrief(
        session_id=session_id,
        channel=channel,
        target=target,
        company_name=company,
        routing_goal="Speak to support",
        resolution_goal="Check status",
    )


def _make_voice_driver(
    settings: Settings,
    tracker: dict[str, Any],
    *,
    cooldown: float = 0.05,
    fail_on_targets: set[str] | None = None,
) -> VoiceChannelDriver:
    async def _noop_pipeline(**kwargs: Any) -> None:
        return None

    def _factory(**kwargs: Any) -> FakeSipCall:
        return FakeSipCall(**kwargs, tracker=tracker, fail_on_targets=fail_on_targets)

    return VoiceChannelDriver(
        settings=settings,
        pipeline_runner=_noop_pipeline,
        sip_call_factory=_factory,
        voice_cooldown_secs=cooldown,
    )


def _new_tracker() -> dict[str, Any]:
    return {
        "active": 0,
        "max_active": 0,
        "dial_order": [],
        "dial_times": {},
        "end_times": {},
        "calls": {},
    }


async def _wait_until(predicate: Any, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("Condition not met within timeout")


@pytest.mark.asyncio
async def test_ad_hoc_second_voice_call_queues_and_dials_after_first_ends(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(settings, tracker, cooldown=0.05)
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)

    s1 = await sm.create_and_start_session(_make_brief("call_1", "Vero", "+611300888073"))
    await _wait_until(lambda: "call_1" in tracker["calls"])
    assert s1.status.state == SessionState.CONNECTING
    assert s1.status.provider_sid is not None
    assert driver.active_outbound_session_id == "call_1"

    # Ad-hoc 2nd call while Call 1 is live: must queue, NOT collide on Local SIP!
    s2 = await sm.create_and_start_session(_make_brief("call_2", "Arlo", "+611800619567"))
    assert s2.status.state == SessionState.INITIATING
    assert s2.driver_context.get("voice_queued") is True
    assert s2.driver_context.get("voice_queue_position") == 1
    assert s2.status.provider_sid is None
    assert driver.queued_session_ids == ["call_2"]
    assert tracker["dial_order"] == ["call_1"]
    assert any(a.action_type == "voice_queued" for a in s2.status.actions)

    # End Call 1 -> Call 2 must dequeue and dial cleanly after cooldown.
    await sm.end_session("call_1", reason="Finished")
    await _wait_until(lambda: "call_2" in tracker["calls"])
    assert s2.status.state == SessionState.CONNECTING
    assert s2.driver_context.get("voice_queued") is False
    assert s2.status.provider_sid is not None
    assert driver.active_outbound_session_id == "call_2"
    assert driver.queued_session_ids == []
    assert any(a.action_type == "voice_dequeued" for a in s2.status.actions)

    await sm.end_session("call_2", reason="Finished")
    await _wait_until(lambda: driver.active_outbound_session_id is None)
    assert tracker["dial_order"] == ["call_1", "call_2"]
    assert tracker["max_active"] == 1


@pytest.mark.asyncio
async def test_three_concurrent_gather_calls_strict_fifo_zero_race(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(settings, tracker, cooldown=0.03)
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)

    s1, s2, s3 = await asyncio.gather(
        sm.create_and_start_session(_make_brief("c1", "First", "+611300111111")),
        sm.create_and_start_session(_make_brief("c2", "Second", "+611300222222")),
        sm.create_and_start_session(_make_brief("c3", "Third", "+611300333333")),
    )
    await _wait_until(lambda: "c1" in tracker["calls"])
    assert driver.active_outbound_session_id == "c1"
    assert driver.queued_session_ids == ["c2", "c3"]
    assert s2.driver_context["voice_queue_position"] == 1
    assert s3.driver_context["voice_queue_position"] == 2

    # Natural completion (RESOLVED) of c1 triggers c2
    s1.set_state(SessionState.RESOLVED, detail="Done")
    await tracker["calls"]["c1"].hangup()
    await _wait_until(lambda: "c2" in tracker["calls"])
    assert driver.active_outbound_session_id == "c2"
    assert driver.queued_session_ids == ["c3"]
    assert s3.driver_context["voice_queue_position"] == 1

    # Natural completion of c2 triggers c3
    s2.set_state(SessionState.RESOLVED, detail="Done")
    await tracker["calls"]["c2"].hangup()
    await _wait_until(lambda: "c3" in tracker["calls"])
    assert driver.active_outbound_session_id == "c3"
    assert driver.queued_session_ids == []

    await sm.end_session("c3")
    await _wait_until(lambda: driver.active_outbound_session_id is None)
    assert tracker["dial_order"] == ["c1", "c2", "c3"]
    assert tracker["max_active"] == 1


@pytest.mark.asyncio
async def test_cancel_middle_queued_call_never_dials(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(settings, tracker, cooldown=0.03)
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)

    await sm.create_and_start_session(_make_brief("c1", "One", "+611300111111"))
    s2 = await sm.create_and_start_session(_make_brief("c2", "Two", "+611300222222"))
    s3 = await sm.create_and_start_session(_make_brief("c3", "Three", "+611300333333"))
    await _wait_until(lambda: "c1" in tracker["calls"])

    # Cancel c2 while it is queued
    await sm.end_session("c2", reason="Changed mind")
    assert s2.status.state == SessionState.CANCELLED
    assert driver.queued_session_ids == ["c3"]
    assert s3.driver_context["voice_queue_position"] == 1

    await sm.end_session("c1")
    await _wait_until(lambda: "c3" in tracker["calls"])
    await sm.end_session("c3")
    await _wait_until(lambda: driver.active_outbound_session_id is None)

    assert tracker["dial_order"] == ["c1", "c3"]
    assert "c2" not in tracker["calls"]
    assert tracker["max_active"] == 1


@pytest.mark.asyncio
async def test_cancel_queued_call_during_cooldown_never_dials(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(settings, tracker, cooldown=0.25)
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)

    await sm.create_and_start_session(_make_brief("c1", "One", "+611300111111"))
    s2 = await sm.create_and_start_session(_make_brief("c2", "Two", "+611300222222"))
    await _wait_until(lambda: "c1" in tracker["calls"])

    await sm.end_session("c1")
    # Cancel c2 mid-cooldown (after 50ms, well before 250ms cooldown expires)
    await asyncio.sleep(0.05)
    await sm.end_session("c2", reason="Cancel during cooldown")
    assert s2.status.state == SessionState.CANCELLED

    # Wait past cooldown to verify c2 is never dialed
    await asyncio.sleep(0.30)
    assert tracker["dial_order"] == ["c1"]
    assert "c2" not in tracker["calls"]


@pytest.mark.asyncio
async def test_post_call_cooldown_enforced_for_rapid_back_to_back_call(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(settings, tracker, cooldown=0.20)
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)

    await sm.create_and_start_session(_make_brief("c1", "One", "+611300111111"))
    await _wait_until(lambda: "c1" in tracker["calls"])
    await sm.end_session("c1")
    await _wait_until(lambda: driver.active_outbound_session_id is None)

    # Start c2 immediately after c1 finishes (inside 200ms cooldown)
    s2 = await sm.create_and_start_session(_make_brief("c2", "Two", "+611300222222"))
    assert s2.driver_context.get("voice_queued") is True

    await _wait_until(lambda: "c2" in tracker["calls"])
    gap = tracker["dial_times"]["c2"] - tracker["end_times"]["c1"]
    assert gap >= 0.16, f"Expected cooldown gap >= 0.16s, got {gap:.3f}s"

    await sm.end_session("c2")
    await _wait_until(lambda: driver.active_outbound_session_id is None)


@pytest.mark.asyncio
async def test_failed_queued_dial_does_not_stall_subsequent_calls(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(
        settings,
        tracker,
        cooldown=0.03,
        fail_on_targets={"+611300222222"},
    )
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)

    await sm.create_and_start_session(_make_brief("c1", "One", "+611300111111"))
    s2 = await sm.create_and_start_session(_make_brief("c2", "Broken", "+611300222222"))
    await sm.create_and_start_session(_make_brief("c3", "Three", "+611300333333"))
    await _wait_until(lambda: "c1" in tracker["calls"])

    await sm.end_session("c1")
    # c2 fails with SIP 503 -> c3 must still automatically dequeue and dial!
    await _wait_until(lambda: "c3" in tracker["calls"])
    assert s2.status.state == SessionState.FAILED
    assert tracker["dial_order"] == ["c1", "c3"]
    assert tracker["max_active"] == 1

    await sm.end_session("c3")
    await _wait_until(lambda: driver.active_outbound_session_id is None)


@pytest.mark.asyncio
async def test_scheduler_plus_adhoc_voice_plus_parallel_email_no_collision(
    tmp_path: Path,
) -> None:
    """Reproduce the Vero (scheduled) + Arlo (ad-hoc) + 2nd scheduled voice + parallel email case."""
    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    voice_driver = _make_voice_driver(settings, tracker, cooldown=0.05)
    email_driver = FakeParallelDriver(ChannelType.EMAIL)

    sm = SessionManager(settings=settings)
    sm.register_driver(voice_driver)
    sm.register_driver(email_driver)

    scheduler = SessionScheduler(
        session_manager=sm,
        settings=settings,
        voice_cooldown_secs=0.05,
    )
    try:
        due = utc_now() - timedelta(milliseconds=10)
        j_vero = scheduler.schedule(
            brief=_make_brief("vero_sched", "Vero", "+611300888073"),
            scheduled_for=due,
        )
        j_second = scheduler.schedule(
            brief=_make_brief("third_sched", "Optus", "+611300300937"),
            scheduled_for=due + timedelta(milliseconds=5),
        )
        scheduler.schedule(
            brief=_make_brief(
                "email_parallel", "Vero Email", "claims@vero.com.au", ChannelType.EMAIL
            ),
            scheduled_for=due,
        )

        # Wait for Vero scheduled call AND parallel email to start
        await _wait_until(lambda: "vero_sched" in tracker["calls"])
        await _wait_until(lambda: "email_parallel" in email_driver.started)
        assert j_vero.status == "running"
        assert j_second.status == "pending"  # Deferred by scheduler

        # Now fire an AD-HOC Arlo voice call while Vero is still live!
        s_arlo = await sm.create_and_start_session(
            _make_brief("arlo_adhoc", "Arlo", "+611800619567")
        )
        assert s_arlo.driver_context.get("voice_queued") is True
        assert tracker["max_active"] == 1

        # End Vero -> Ad-hoc Arlo dequeues next (while 2nd scheduled stays deferred!)
        await sm.end_session("vero_sched")
        await _wait_until(lambda: "arlo_adhoc" in tracker["calls"])
        assert j_second.status == "pending"
        assert tracker["max_active"] == 1

        # End Arlo -> 2nd scheduled call fires cleanly
        await sm.end_session("arlo_adhoc")
        await _wait_until(lambda: "third_sched" in tracker["calls"])
        assert j_second.status == "running"
        assert tracker["max_active"] == 1

        await sm.end_session("third_sched")
        await _wait_until(lambda: j_second.status == "cancelled")
        assert tracker["dial_order"] == ["vero_sched", "arlo_adhoc", "third_sched"]
        assert tracker["max_active"] == 1
    finally:
        await scheduler.stop()


@pytest.mark.asyncio
async def test_mcp_start_service_session_surfaces_queued_metadata(tmp_path: Path) -> None:
    import json

    from service_seeker.mcp.server import create_mcp_server

    settings = _make_settings(tmp_path)
    tracker = _new_tracker()
    driver = _make_voice_driver(settings, tracker, cooldown=0.03)
    sm = SessionManager(settings=settings)
    sm.register_driver(driver)
    mcp = create_mcp_server(session_manager=sm, settings=settings)

    def _decode(raw: Any) -> dict[str, Any]:
        if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
            return raw[1]
        if hasattr(raw, "structured_content") and isinstance(raw.structured_content, dict):
            return raw.structured_content
        if hasattr(raw, "content") and raw.content:
            return json.loads(raw.content[0].text)
        if isinstance(raw, list) and raw and hasattr(raw[0], "text"):
            return json.loads(raw[0].text)
        return dict(raw)

    r1 = _decode(
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "+611300888073",
                "company_name": "Vero",
                "routing_goal": "Claims",
                "resolution_goal": "Check claim",
            },
        )
    )
    assert r1["state"] == "connecting"
    assert r1.get("queued") is None
    assert r1["carrier"] == "local_sip"

    r2 = _decode(
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "+611800619567",
                "company_name": "Arlo",
                "routing_goal": "Support",
                "resolution_goal": "Check doorbell",
            },
        )
    )
    assert r2["state"] == "initiating"
    assert r2["queued"] is True
    assert r2["queue_position"] == 1
    assert r2["carrier"] == "local_sip"
    assert r2["provider_sid"] is None

    await sm.end_session(r1["session_id"])
    await _wait_until(lambda: r2["session_id"] in tracker["calls"])
    await sm.end_session(r2["session_id"])
    await _wait_until(lambda: driver.active_outbound_session_id is None)
    assert tracker["max_active"] == 1
