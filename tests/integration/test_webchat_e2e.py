"""Real headless Chromium E2E integration tests against the local Webchat Contact Centre."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import uvicorn

from unhold.channels.webchat.driver import WebchatChannelDriver
from unhold.config import Settings
from unhold.core.models import TERMINAL_STATES, CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import SessionManager
from unhold.testing.webchat_sim import create_webchat_sim_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def webchat_sim_base_url() -> Iterator[str]:
    """Start the local FastAPI Webchat Contact Centre Simulator on an ephemeral port."""
    port = _find_free_port()
    app = create_webchat_sim_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started, "Webchat simulator failed to start"

    yield f"http://127.0.0.1:{port}"

    server.should_exit = True
    thread.join(timeout=5.0)


def _make_tool_call_response(calls: list[tuple[str, dict[str, Any]]]) -> Any:
    tool_calls = [
        SimpleNamespace(
            id=f"call_{idx}_{name}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for idx, (name, args) in enumerate(calls)
    ]
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tool_calls))]
    )


class _ScriptedWebchatLLM:
    """Deterministic OpenAI Chat Completions mock that reacts to real DOM events."""

    def __init__(self) -> None:
        self.call_count = 0
        self.seen_user_prompts: list[str] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    async def _create(self, *, messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
        self.call_count += 1
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = str(msg.get("content", ""))
                break
        self.seen_user_prompts.append(last_user)
        lower = last_user.lower()

        if "transfer to billing specialist" in lower:
            return _make_tool_call_response(
                [("click_quick_reply", {"label": "Transfer to Billing Specialist"})]
            )
        if "billing & refunds" in lower and "available quick replies" in lower:
            return _make_tool_call_response([("click_quick_reply", {"label": "Billing & Refunds"})])
        if "transferring you to a live billing specialist" in lower or "#3 in the queue" in lower:
            return _make_tool_call_response(
                [("enter_queue_wait", {"reason": "Waiting for billing specialist in queue"})]
            )
        if "this is sarah" in lower:
            return _make_tool_call_response(
                [
                    (
                        "send_chat_message",
                        {
                            "text": (
                                "Hi Sarah! I'm Alex's automated assistant. "
                                "Could you please refund the duplicate $49.00 charge on "
                                "account ACC-99102?"
                            )
                        },
                    )
                ]
            )
        if "hold on for just a moment" in lower:
            return _make_tool_call_response(
                [
                    ("send_chat_message", {"text": "No problem at all, take your time!"}),
                    ("enter_queue_wait", {"reason": "Sarah checking account"}),
                ]
            )
        if "ref-88421" in lower:
            return _make_tool_call_response(
                [
                    (
                        "send_chat_message",
                        {
                            "text": (
                                "Thank you so much Sarah! I've noted reference REF-88421. "
                                "Have a great day!"
                            )
                        },
                    ),
                    (
                        "complete_session",
                        {
                            "outcome": "resolved",
                            "summary": "Refund of $49.00 processed by Sarah. Reference: REF-88421.",
                        },
                    ),
                ]
            )

        return _make_tool_call_response(
            [("send_chat_message", {"text": "Thank you, please continue."})]
        )


@pytest.mark.asyncio
async def test_webchat_e2e_full_contact_centre_flow(webchat_sim_base_url: str) -> None:
    """Verify real Chromium iframe discovery, quick replies, $0 queue filtering, keepalive, and resolution."""
    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
    )
    scripted_llm = _ScriptedWebchatLLM()
    driver = WebchatChannelDriver(
        settings=settings,
        llm_client=scripted_llm,
        debounce_seconds=0.2,
    )
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat",
        company_name="Acme Corp",
        caller_name="Alex",
        routing_goal="Reach a Billing Specialist",
        resolution_goal="Get a refund for the duplicate $49.00 charge",
        context_facts={"account_number": "ACC-99102"},
        allowed_decisions=["Accept refund to original payment card"],
    )

    session = await manager.create_and_start_session(brief)

    deadline = asyncio.get_running_loop().time() + 25.0
    while (
        session.status.state not in TERMINAL_STATES and asyncio.get_running_loop().time() < deadline
    ):
        await session.wait_for_update(timeout=1.0, since_version=session.version)

    await manager.end_session(session.status.session_id, reason="Test cleanup")

    assert session.status.state == SessionState.RESOLVED, (
        f"Expected RESOLVED, got {session.status.state} (error={session.status.error_message}, "
        f"actions={[(a.action_type, a.detail) for a in session.status.actions]})"
    )
    assert session.status.outcome_summary is not None
    assert "REF-88421" in session.status.outcome_summary

    # Verify zero-token queue filtering & inactivity keep-alive worked without burning LLM calls
    assert session.status.hold_announcements_filtered >= 2, (
        f"Expected >= 2 filtered queue messages, got {session.status.hold_announcements_filtered}"
    )
    action_types = [a.action_type for a in session.status.actions]
    assert "widget_connected" in action_types
    assert "quick_reply_clicked" in action_types
    assert "inactivity_keepalive" in action_types

    # Verify the LLM was NEVER called on queue comfort updates or the inactivity prompt
    for prompt in scripted_llm.seen_user_prompts:
        assert "are you still there" not in prompt.lower()
        assert "#2 in the queue" not in prompt.lower()
        assert "#1 in the queue" not in prompt.lower()


@pytest.mark.asyncio
async def test_webchat_e2e_captcha_gate_pauses_without_bypass(
    webchat_sim_base_url: str,
) -> None:
    """Verify CAPTCHA/Turnstile pages immediately transition to NEEDS_USER_INPUT and never bypass."""
    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
    )
    scripted_llm = _ScriptedWebchatLLM()
    driver = WebchatChannelDriver(settings=settings, llm_client=scripted_llm)
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/captcha",
        company_name="Acme Corp",
        routing_goal="Open live chat",
        resolution_goal="Ask a billing question",
    )

    session = await manager.create_and_start_session(brief)

    deadline = asyncio.get_running_loop().time() + 15.0
    while (
        session.status.state != SessionState.NEEDS_USER_INPUT
        and session.status.state not in TERMINAL_STATES
        and asyncio.get_running_loop().time() < deadline
    ):
        await session.wait_for_update(timeout=1.0, since_version=session.version)

    assert session.status.state == SessionState.NEEDS_USER_INPUT
    assert session.status.pending_question is not None
    assert "never bypass CAPTCHAs" in session.status.pending_question
    assert scripted_llm.call_count == 0
    assert any(a.action_type == "captcha_blocked" for a in session.status.actions)

    await manager.end_session(session.status.session_id, reason="Test cleanup")
    assert session.status.state == SessionState.CANCELLED


@pytest.mark.asyncio
async def test_webchat_e2e_prechat_form_missing_fields_and_autofill(
    webchat_sim_base_url: str,
) -> None:
    """Verify pre-chat verification form pauses when fields are missing, and submits when present."""
    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
        profile_path="",
    )

    # 1. Missing email & DOB -> pauses cleanly in NEEDS_USER_INPUT
    driver_missing = WebchatChannelDriver(settings=settings, llm_client=_ScriptedWebchatLLM())
    manager_missing = SessionManager(settings=settings)
    manager_missing.register_driver(driver_missing)

    brief_missing = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/prechat",
        company_name="Acme Corp",
        caller_name="Alex",
        routing_goal="Billing",
        resolution_goal="Check refund",
    )
    sess_missing = await manager_missing.create_and_start_session(brief_missing)
    deadline = asyncio.get_running_loop().time() + 15.0
    while (
        sess_missing.status.state != SessionState.NEEDS_USER_INPUT
        and sess_missing.status.state not in TERMINAL_STATES
        and asyncio.get_running_loop().time() < deadline
    ):
        await sess_missing.wait_for_update(timeout=1.0, since_version=sess_missing.version)

    assert sess_missing.status.state == SessionState.NEEDS_USER_INPUT
    assert sess_missing.status.pending_question is not None
    assert "E-mail" in sess_missing.status.pending_question
    assert "Date of Birth" in sess_missing.status.pending_question
    await manager_missing.end_session(sess_missing.status.session_id, reason="Cleanup")

    # 2. All fields present -> auto-fills pre-chat form, submits, and stops before human
    driver_full = WebchatChannelDriver(
        settings=settings,
        llm_client=_ScriptedWebchatLLM(),
        debounce_seconds=0.2,
        stop_before_human=True,
    )
    manager_full = SessionManager(settings=settings)
    manager_full.register_driver(driver_full)

    brief_full = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/prechat",
        company_name="Acme Corp",
        caller_name="Alex",
        routing_goal="Reach Billing Specialist",
        resolution_goal="Check refund",
        context_facts={
            "full_name": "Alex Example",
            "email": "alex@example.com",
            "date_of_birth": "01/01/1990",
        },
    )
    sess_full = await manager_full.create_and_start_session(brief_full)
    deadline = asyncio.get_running_loop().time() + 25.0
    while (
        sess_full.status.state not in TERMINAL_STATES
        and asyncio.get_running_loop().time() < deadline
    ):
        await sess_full.wait_for_update(timeout=1.0, since_version=sess_full.version)

    await manager_full.end_session(sess_full.status.session_id, reason="Cleanup")
    action_types = [a.action_type for a in sess_full.status.actions]
    assert "prechat_form_submitted" in action_types
    assert "widget_connected" in action_types
    assert sess_full.status.state == SessionState.CANCELLED
    assert sess_full.status.outcome_summary is not None
    assert "stop_before_human" in sess_full.status.outcome_summary


@pytest.mark.asyncio
async def test_webchat_e2e_waf_access_denied_fails_fast(webchat_sim_base_url: str) -> None:
    """Verify Akamai/WAF Access Denied pages fail fast (<5s) and recommend voice."""
    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
        profile_path="",
    )
    driver = WebchatChannelDriver(
        settings=settings,
        llm_client=_ScriptedWebchatLLM(),
        widget_discovery_timeout=15.0,
    )
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/waf-blocked",
        company_name="Protected Corp",
        routing_goal="Support",
        resolution_goal="Ask question",
    )

    started = time.monotonic()
    session = await manager.create_and_start_session(brief)
    deadline = asyncio.get_running_loop().time() + 10.0
    while (
        session.status.state not in TERMINAL_STATES and asyncio.get_running_loop().time() < deadline
    ):
        await session.wait_for_update(timeout=0.5, since_version=session.version)

    elapsed = time.monotonic() - started
    await manager.end_session(session.status.session_id, reason="Cleanup")

    assert session.status.state == SessionState.FAILED
    assert elapsed < 8.0, f"Expected fast WAF failure, took {elapsed:.1f}s"
    assert session.status.error_message is not None
    assert "Access Denied" in session.status.error_message
    assert "channel='voice'" in session.status.error_message
    assert any(a.action_type == "waf_blocked" for a in session.status.actions)


@pytest.mark.asyncio
async def test_webchat_e2e_resumable_prechat_missing_fields(webchat_sim_base_url: str) -> None:
    """Verify NEEDS_USER_INPUT on pre-chat form keeps Chromium alive and resumes via send_instruction."""
    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
        profile_path="",
    )
    driver = WebchatChannelDriver(
        settings=settings,
        llm_client=_ScriptedWebchatLLM(),
        debounce_seconds=0.2,
    )
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/prechat",
        company_name="Acme Corp",
        caller_name="Alex",
        routing_goal="Reach Billing Specialist",
        resolution_goal="Get refund for duplicate charge",
    )
    session = await manager.create_and_start_session(brief)

    deadline = asyncio.get_running_loop().time() + 15.0
    while (
        session.status.state != SessionState.NEEDS_USER_INPUT
        and session.status.state not in TERMINAL_STATES
        and asyncio.get_running_loop().time() < deadline
    ):
        await session.wait_for_update(timeout=0.5, since_version=session.version)

    assert session.status.state == SessionState.NEEDS_USER_INPUT

    await manager.send_instruction(
        session.status.session_id,
        "email: alex@example.com\ndate_of_birth: 01/01/1990",
    )

    deadline2 = asyncio.get_running_loop().time() + 25.0
    while (
        session.status.state not in TERMINAL_STATES
        and asyncio.get_running_loop().time() < deadline2
    ):
        await session.wait_for_update(timeout=1.0, since_version=session.version)

    await manager.end_session(session.status.session_id, reason="Cleanup")
    action_types = [a.action_type for a in session.status.actions]
    assert "prechat_form_submitted" in action_types
    assert "widget_connected" in action_types
    assert session.status.state == SessionState.RESOLVED


@pytest.mark.asyncio
async def test_webchat_e2e_tricky_prechat_selectors_select_and_optional(
    webchat_sim_base_url: str,
) -> None:
    """Verify React-style ':r0:' IDs, <select> inputs, optional fields, and apostrophe submit buttons."""
    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
        profile_path="",
    )
    driver = WebchatChannelDriver(
        settings=settings,
        llm_client=_ScriptedWebchatLLM(),
        debounce_seconds=0.2,
        stop_before_human=True,
    )
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/prechat-tricky",
        company_name="Acme Corp",
        caller_name="Alex",
        routing_goal="Billing Support",
        resolution_goal="Check billing",
        context_facts={"email": "alex@example.com"},
    )
    session = await manager.create_and_start_session(brief)

    deadline = asyncio.get_running_loop().time() + 20.0
    while (
        session.status.state not in TERMINAL_STATES and asyncio.get_running_loop().time() < deadline
    ):
        await session.wait_for_update(timeout=1.0, since_version=session.version)

    await manager.end_session(session.status.session_id, reason="Cleanup")
    action_types = [a.action_type for a in session.status.actions]
    assert "prechat_form_submitted" in action_types
    assert "widget_connected" in action_types
    assert session.status.state == SessionState.CANCELLED


@pytest.mark.asyncio
async def test_webchat_e2e_streaming_repeated_messages_and_echo_suppression(
    webchat_sim_base_url: str,
) -> None:
    """Verify streaming bubbles settle, repeated 'Yes' turns are kept, and customer echoes are ignored."""

    class _StreamingScriptedLLM:
        def __init__(self) -> None:
            self.seen_prompts: list[str] = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, *, messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
            last_user = ""
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    last_user = str(msg.get("content", ""))
                    break
            self.seen_prompts.append(last_user)
            lower = last_user.lower()
            if "how can i help" in lower:
                return _make_tool_call_response([("send_chat_message", {"text": "Hi"})])
            if "ref-999" in lower:
                return _make_tool_call_response(
                    [("complete_session", {"outcome": "resolved", "summary": "REF-999"})]
                )
            return _make_tool_call_response([])

    settings = Settings(
        webchat_headless=True,
        webchat_handoff_enabled=False,
        webchat_allow_local_http=True,
        profile_path="",
    )
    llm = _StreamingScriptedLLM()
    driver = WebchatChannelDriver(
        settings=settings,
        llm_client=llm,
        debounce_seconds=0.15,
    )
    manager = SessionManager(settings=settings)
    manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=f"{webchat_sim_base_url}/sim/webchat/streaming",
        company_name="Acme Corp",
        caller_name="Alex",
        routing_goal="Chat",
        resolution_goal="Verify streaming",
    )
    session = await manager.create_and_start_session(brief)

    deadline = asyncio.get_running_loop().time() + 15.0
    while (
        session.status.state not in TERMINAL_STATES and asyncio.get_running_loop().time() < deadline
    ):
        await session.wait_for_update(timeout=0.5, since_version=session.version)

    await manager.end_session(session.status.session_id, reason="Cleanup")
    assert session.status.state == SessionState.RESOLVED

    remote_texts = [t.text for t in session.status.transcript if t.speaker.startswith("remote")]
    assert "Hello, how can I help?" in remote_texts
    assert "..." not in remote_texts
    assert "Hello" not in remote_texts
    assert "Hi" not in remote_texts  # customer echo suppressed
    yes_count = sum(txt.count("Yes") for txt in remote_texts)
    assert yes_count == 2, f"Expected both 'Yes' bubbles, got remote_texts={remote_texts}"
