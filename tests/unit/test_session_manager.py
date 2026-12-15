"""Unit tests for ManagedSession, ChannelDriver integration, and SessionManager."""

import asyncio
from typing import Any

import pytest

from service_seeker.channels.base import ChannelDriver
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.safety import SafetyError
from service_seeker.core.session_manager import (
    ManagedSession,
    SessionManager,
    SessionNotFoundError,
    UnsupportedChannelError,
)


class FakeVoiceDriver(ChannelDriver):
    """In-memory test double for a voice ChannelDriver."""

    def __init__(self, *, fail_on_start: bool = False) -> None:
        self.fail_on_start = fail_on_start
        self.started_sessions: list[str] = []
        self.instructions: list[tuple[str, str, dict[str, Any] | None]] = []
        self.ended_reasons: list[tuple[str, str]] = []

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.VOICE

    async def start_session(self, session: ManagedSession) -> None:
        if self.fail_on_start:
            raise RuntimeError("Twilio API unreachable")
        self.started_sessions.append(session.status.session_id)
        session.status.provider_sid = "CA1234567890"
        session.set_state(SessionState.CONNECTING, detail="Dialing target")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        self.instructions.append((session.status.session_id, instruction, action_payload))
        return f"Accepted: {instruction}"

    async def end_session(
        self,
        session: ManagedSession,
        reason: str = "User requested termination",
    ) -> None:
        self.ended_reasons.append((session.status.session_id, reason))


def _make_brief(target: str = "+61 2 8000 1234", session_id: str = "sess12345678") -> CaseBrief:
    return CaseBrief(
        session_id=session_id,
        channel=ChannelType.VOICE,
        target=target,
        company_name="Acme Energy",
        routing_goal="Speak to billing",
        resolution_goal="Confirm final meter reading",
    )


async def test_session_manager_create_instruct_and_end() -> None:
    driver = FakeVoiceDriver()
    manager = SessionManager(settings=Settings())
    manager.register_driver(driver)

    session = await manager.create_and_start_session(_make_brief())
    assert session.status.target == "+61280001234"
    assert session.status.state == SessionState.CONNECTING
    assert session.status.provider_sid == "CA1234567890"
    assert len(session.ws_token) >= 24
    assert driver.started_sessions == ["sess12345678"]

    # Transition to NEEDS_USER_INPUT and inject instruction
    session.status.pending_question = "Approve $25 late fee waiver?"
    session.set_state(SessionState.NEEDS_USER_INPUT, detail="Waiting on user approval")

    reply = await manager.send_instruction(
        "sess12345678",
        "Yes, approve the waiver",
        action_payload={"approved": True},
    )
    assert reply == "Accepted: Yes, approve the waiver"
    assert session.status.pending_question is None
    assert driver.instructions[-1] == (
        "sess12345678",
        "Yes, approve the waiver",
        {"approved": True},
    )
    assert any(a.action_type == "instruction_injected" for a in session.status.actions)

    listed = manager.list_sessions()
    assert len(listed) == 1
    assert listed[0].session_id == "sess12345678"

    final_status = await manager.end_session("sess12345678", reason="Done testing")
    assert final_status.state == SessionState.CANCELLED
    assert driver.ended_reasons == [("sess12345678", "Done testing")]


async def test_session_manager_safety_and_error_handling() -> None:
    driver = FakeVoiceDriver()
    settings = Settings(safe_mode=True, safe_mode_allowed_numbers=["+61412345678"])
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    with pytest.raises(SafetyError):
        await manager.create_and_start_session(_make_brief(target="000"))

    with pytest.raises(SafetyError):
        await manager.create_and_start_session(_make_brief(target="+61280001234"))

    web_brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target="https://support.example.com",
        company_name="Example",
        routing_goal="Billing",
        resolution_goal="Refund",
    )
    with pytest.raises(UnsupportedChannelError):
        await manager.create_and_start_session(web_brief)

    with pytest.raises(SessionNotFoundError):
        manager.get_session("nonexistent")


async def test_session_manager_marks_failed_when_driver_raises() -> None:
    driver = FakeVoiceDriver(fail_on_start=True)
    manager = SessionManager(settings=Settings())
    manager.register_driver(driver)

    with pytest.raises(RuntimeError, match="Twilio API unreachable"):
        await manager.create_and_start_session(_make_brief(target="+61412345678"))

    failed = manager.get_session("sess12345678")
    assert failed.status.state == SessionState.FAILED
    assert failed.status.error_message == "Twilio API unreachable"


async def test_managed_session_queue_tracking_and_events() -> None:
    session = ManagedSession(_make_brief(target="+61412345678"))
    assert session.version == 0

    session.set_state(SessionState.WAITING_IN_QUEUE, detail="Entered hold queue")
    assert session.status.queue_started_at is not None
    await asyncio.sleep(0.02)
    session.set_state(SessionState.IN_CONVERSATION, detail="Human picked up")
    assert session.status.queue_started_at is None
    assert session.status.total_queue_seconds >= 0.01

    session.record_dtmf("1")
    session.record_dtmf("2#")
    assert session.status.dtmf_history == ["1", "2#"]

    session.record_hold_filtered("Your call is important to us.")
    assert session.status.hold_announcements_filtered == 1

    session.add_transcript("remote_human", "Hello, how can I help?", confidence=0.98)
    assert session.status.transcript[-1].metadata == {"confidence": 0.98}

    # Immediate return when since_version is stale
    current_ver = session.version
    stale_wait = await session.wait_for_update(timeout=1.0, since_version=current_ver - 1)
    assert stale_wait.state == SessionState.IN_CONVERSATION

    # Async wakeup on subsequent mutation
    async def trigger_update() -> None:
        await asyncio.sleep(0.01)
        session.set_state(SessionState.RESOLVED, detail="Issue resolved")

    task = asyncio.create_task(trigger_update())
    updated = await session.wait_for_update(timeout=1.0, since_version=current_ver)
    await task
    assert updated.state == SessionState.RESOLVED

    # Timeout returns snapshot cleanly without raising
    timed_out = await session.wait_for_update(timeout=0.02, since_version=session.version)
    assert timed_out.state == SessionState.RESOLVED


async def test_end_session_preserves_terminal_state() -> None:
    driver = FakeVoiceDriver()
    manager = SessionManager(settings=Settings())
    manager.register_driver(driver)

    session = await manager.create_and_start_session(_make_brief(target="+61412345678"))
    session.set_state(SessionState.RESOLVED, detail="Refund confirmed")

    final_status = await manager.end_session("sess12345678", reason="Cleanup")
    assert final_status.state == SessionState.RESOLVED
