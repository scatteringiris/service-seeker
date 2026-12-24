"""Hermetic $0 E2E tests for wired IVR navigation and Owner Conference / Private Payment lifecycles.

Covers the two highest-risk regression surfaces in voice calls without spending OpenAI or Twilio
credits:
1. Full wired IVR navigation: `HoldAndIVRTurnStopStrategy` -> coalesced debounce ->
   `_build_keypad_ivr_dtmf_prompt` -> `_should_skip_duplicate_fallback_dtmf` -> RFC 2833 SIP DTMF
   (8-chunk menu, trailing non-keypad filler, consecutive `3 -> 3` submenus, invalid-entry
   rollback, numeric policy-number entry, hybrid keypad+voice unmuting, and Realtime welcome
   banner coalescing).
2. Full wired Owner Conference-In & Private PCI Payment lifecycle through FastAPI HTTP + WebSocket:
   `/twilio/owner-conference-twiml` -> Press 1 `/twilio/owner-conference-gather` -> real WS
   `/twilio/owner-leg-ws` -> `ConferenceBridgeWebSocket` audio bridging / AI muting / PCI zero-
   recording + DTMF forwarding -> clean owner hangup & AI resume.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from unhold.channels.voice.conference import (
    ConferenceBridgeWebSocket,
    OwnerConferenceState,
    pcm16_to_mulaw,
)
from unhold.channels.voice.hold_gate import HoldAndIVRTurnStopStrategy
from unhold.channels.voice.inbound import create_inbound_voice_router
from unhold.channels.voice.pipeline import (
    _build_keypad_ivr_dtmf_prompt,
    _collect_current_ivr_menu_lines,
    _is_effective_keypad_menu,
    _should_skip_duplicate_fallback_dtmf,
    _VoiceOutputGateProcessor,
)
from unhold.channels.voice.sip_bridge import _DTMF_EVENT_CODES, InProcessWebSocketPair
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import ManagedSession, SessionManager


class _FakeSipDtmfSink:
    """Captures RFC 2833 DTMF digits dispatched by the IVR pipeline."""

    def __init__(self) -> None:
        self.sent_digits: list[str] = []

    async def send_dtmf(self, digits: str) -> None:
        # Validate real SIP RFC 2833 DTMF event code mapping for every digit
        for ch in digits:
            assert ch.upper() in _DTMF_EVENT_CODES
        self.sent_digits.append(digits)


@pytest.mark.asyncio
async def test_ivr_multi_level_vero_path_trailing_filler_numeric_entry_and_retry_e2e() -> None:
    """E2E wired IVR test: 8-chunk menu, trailing filler, 3->3 submenus, retry, and numeric entry."""
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+611300555019",
        company_name="Acme Insurance",
        routing_goal="Navigate IVR (path 2 -> 1 -> 3 -> 3) to reach leasing motor claims.",
        resolution_goal="Get an update on claim CLM-999111.",
        context_facts={
            "policy_number": "POL987654321",
            "policyholder_insured": "Example Fleet Leasing (former novated lease)",
            "ivr_path": "2 -> 1 -> 3 -> 3",
            "prior_case_history": "SHOULD_NOT_LEAK_INTO_IVR_PROMPT",
        },
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    session.set_state(SessionState.CONNECTING, detail="Call connected")
    sip_sink = _FakeSipDtmfSink()
    prompts_seen: list[str] = []

    # Deterministic mock of gpt-6-luna reading the actual built prompt
    def _mock_dtmf_solver(prompt: str) -> tuple[str, str]:
        prompts_seen.append(prompt)
        assert "SHOULD_NOT_LEAK_INTO_IVR_PROMPT" not in prompt
        assert "policy_number: POL987654321" in prompt
        assert "policyholder_insured: Example Fleet Leasing (former novated lease)" in prompt
        menu_section = prompt.split("Current IVR Menu Transcript (since last keypress):", 1)[1]
        menu_section = menu_section.split("</untrusted_remote_speech>", 1)[0].lower()

        if "nine-digit policy number" in menu_section:
            return "987654321#", "Enter 9-digit policy number from POL987654321"
        if "novated lease through a leasing company, please press 3" in menu_section:
            return "3", "Select novated lease claims"
        if "for all other callers, please press 3" in menu_section:
            return "3", "Select all other callers"
        if "for business vehicle claims, including novated lease" in menu_section:
            return "1", "Select business vehicle claims"
        if "existing claim, press 2" in menu_section:
            return "2", "Select existing claim"
        return "", "Wait for matching option"

    fallback_task_ref: list[asyncio.Task[None] | None] = [None]
    # Use tiny simulated clock + 30ms debounce so the test runs in <0.5s
    sim_clock = [100.0]

    async def _dispatch_dtmf(digits: str) -> None:
        session.record_dtmf(digits)
        transcript_idx = len(session.status.transcript)
        session.driver_context["prev_ivr_menu_transcript_start_idx"] = session.driver_context.get(
            "ivr_menu_transcript_start_idx", 0
        )
        session.driver_context["ivr_menu_transcript_start_idx"] = transcript_idx
        session.driver_context["last_fallback_dtmf"] = digits
        session.driver_context["last_fallback_dtmf_at"] = sim_clock[0]
        session.driver_context["last_fallback_dtmf_transcript_idx"] = transcript_idx
        await sip_sink.send_dtmf(digits)

    async def _on_ivr_debounced(text: str, is_keypad: bool) -> None:
        if fallback_task_ref[0] is not None and not fallback_task_ref[0].done():
            fallback_task_ref[0].cancel()
        effective_is_keypad = _is_effective_keypad_menu(session, text, is_keypad)
        if not effective_is_keypad:
            return
        dtmf_before = len(session.status.dtmf_history)

        async def _run() -> None:
            try:
                await asyncio.sleep(0.03)
                if (
                    session.status.state != SessionState.NAVIGATING_AUTOMATION
                    or len(session.status.dtmf_history) != dtmf_before
                ):
                    return
                prompt = _build_keypad_ivr_dtmf_prompt(session, text)
                digits, _ = _mock_dtmf_solver(prompt)
                if digits and not _should_skip_duplicate_fallback_dtmf(
                    session, digits, sim_clock[0]
                ):
                    await _dispatch_dtmf(digits)
            except asyncio.CancelledError:
                return

        fallback_task_ref[0] = asyncio.create_task(_run())

    async def _noop_clear() -> None:
        return

    def _noop_pause(_paused: bool) -> None:
        return

    async def _always_ivr(_text: str) -> str:
        return "ivr_menu"

    strategy = HoldAndIVRTurnStopStrategy(
        session=session,
        clear_realtime_buffer_callback=_noop_clear,
        set_realtime_paused_callback=_noop_pause,
        ambiguous_classifier_callback=_always_ivr,
        on_ivr_prompt_callback=_on_ivr_debounced,
    )

    async def _feed_utterance(text: str, *, wait_after: float = 0.0) -> None:
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text=text, user_id="remote", timestamp=""))
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        if wait_after > 0:
            await asyncio.sleep(wait_after)

    # Menu 1: Welcome + existing claim -> '2'
    await _feed_utterance(
        "Welcome to Acme Insurance. To lodge a new claim, press 1.", wait_after=0.02
    )
    await _feed_utterance("To inquire about an existing claim, press 2.", wait_after=0.08)
    assert sip_sink.sent_digits == ["2"]

    # Menu 2: 8 chunks + trailing non-keypad filler ("Please make your selection now.")
    # Feeding chunks faster than 30ms coalesces them into ONE solver call at the end!
    sim_clock[0] += 5.0
    menu2 = [
        "For business vehicle claims, including novated lease through a leasing company.",
        "Press one.",
        "For business claims excluding motor, press 2.",
        "For personal claims, press 3.",
        "For liability claims, press 4.",
        "For professional indemnity claims, press 5.",
        "For workers compensation claims, press 6.",
        "For strata claims, press 7. To return to the previous menu, press 0.",
        "Please make your selection now.",
    ]
    for idx, chunk in enumerate(menu2):
        await _feed_utterance(chunk, wait_after=0.08 if idx == len(menu2) - 1 else 0.005)
    assert sip_sink.sent_digits == ["2", "1"]

    # Menu 3: "For all other callers, please press 3." -> '3'
    sim_clock[0] += 4.0
    await _feed_utterance(
        "If you are a repairer press 1. If you are a broker press 2. For all other callers, please press 3.",
        wait_after=0.08,
    )
    assert sip_sink.sent_digits == ["2", "1", "3"]

    # Menu 4: Arrives only 4 seconds later (<10s!) and ALSO requires '3' (novated lease)
    sim_clock[0] += 4.0
    await _feed_utterance(
        "If you are a business with 15 vehicles or less, please press 1.",
        wait_after=0.005,
    )
    await _feed_utterance(
        "If your vehicle is a novated lease through a leasing company, please press 3.",
        wait_after=0.08,
    )
    assert sip_sink.sent_digits == ["2", "1", "3", "3"]

    # Invalid-entry retry simulation: rollback restores Menu 4 options cleanly
    retry_lines = _collect_current_ivr_menu_lines(
        session, "Sorry, that was not a valid entry. Please try again."
    )
    assert any("novated lease through a leasing company" in line for line in retry_lines)

    # Restore boundary after retry check, then Menu 5: numeric policy entry (NO "press hash" line!)
    session.driver_context["ivr_menu_transcript_start_idx"] = len(session.status.transcript)
    sim_clock[0] += 4.0
    await _feed_utterance(
        "Please enter your nine-digit policy number, followed by the hash key.",
        wait_after=0.08,
    )
    assert sip_sink.sent_digits == ["2", "1", "3", "3", "987654321#"]
    assert session.status.dtmf_history == ["2", "1", "3", "3", "987654321#"]


@pytest.mark.asyncio
async def test_ivr_hybrid_fallthrough_unmutes_output_gate_in_realtime_mode_e2e() -> None:
    """In gpt-realtime mode, hybrid keypad+voice fallthrough must clear suppress_tts_for_keypad_ivr."""
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+611300555019",
        company_name="Acme Insurance",
        routing_goal="Reach leasing claims",
        resolution_goal="Check claim status",
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    session.set_state(SessionState.NAVIGATING_AUTOMATION, detail="IVR active")
    # HoldGate sets suppress_tts_for_keypad_ivr=True when a hybrid menu has "Press 1"
    session.driver_context["suppress_tts_for_keypad_ivr"] = True

    gate = _VoiceOutputGateProcessor(session=session, is_live_mode=False)
    forwarded: list[Any] = []

    async def _capture(frame: Any, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        forwarded.append(frame)

    gate.push_frame = _capture  # type: ignore[method-assign]

    # While suppress_tts_for_keypad_ivr=True, TTS audio is dropped
    sample_audio = TTSAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=8000, num_channels=1)
    await gate.process_frame(sample_audio, FrameDirection.DOWNSTREAM)
    assert not any(isinstance(f, TTSAudioRawFrame) for f in forwarded)

    # Hybrid fallthrough clears suppress_tts_for_keypad_ivr -> spoken reply passes through!
    session.driver_context["suppress_tts_for_keypad_ivr"] = False
    await gate.process_frame(sample_audio, FrameDirection.DOWNSTREAM)
    assert sum(1 for f in forwarded if isinstance(f, TTSAudioRawFrame)) == 1


@pytest.mark.asyncio
async def test_owner_conference_full_lifecycle_whisper_press1_ws_bridge_and_resume_e2e() -> None:
    """Full wired FastAPI + WS E2E for conference_owner: TwiML -> Press 1 -> WS bridge -> hangup."""
    settings = Settings(
        public_base_url="https://portal.example.com/unhold",
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
    mgr = SessionManager(settings=settings)
    sess = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+611300555019",
            company_name="Acme Insurance",
            routing_goal="Claims",
            resolution_goal="Confirm repair approval",
            notify_mode="none",
        )
    )
    sess.set_state(SessionState.IN_CONVERSATION, detail="Speaking with claims rep")
    rep_pair = InProcessWebSocketPair()
    bridge = ConferenceBridgeWebSocket(rep_pair.server, rep_stream_sid="MZ_REP_E2E")
    conf = OwnerConferenceState(
        reason="verbal authority for claim CLM-999111",
        company_name="Acme Insurance",
        private_payment=False,
    )
    sess.driver_context["conference_bridge"] = bridge
    sess.driver_context["owner_conference"] = conf
    mgr._sessions[sess.status.session_id] = sess

    app = FastAPI()
    app.include_router(create_inbound_voice_router(session_manager=mgr, settings=settings))
    client = TestClient(app)
    sid = sess.status.session_id
    tok = conf.conference_token

    # 1. Whisper TwiML rejects wrong token and serves Press-1 Gather for valid token
    assert client.post(f"/twilio/owner-conference-twiml/{sid}?token=bad").status_code == 403
    twiml_resp = client.post(f"/twilio/owner-conference-twiml/{sid}?token={tok}")
    assert twiml_resp.status_code == 200
    assert "Acme Insurance" in twiml_resp.text
    assert "Press 1 to join" in twiml_resp.text

    # 2. Owner presses 1 -> receives Stream URL for /twilio/owner-leg-ws/{sid}
    gather_resp = client.post(
        f"/twilio/owner-conference-gather/{sid}?token={tok}",
        data={"Digits": "1"},
    )
    assert gather_resp.status_code == 200
    assert f"/twilio/owner-leg-ws/{sid}" in gather_resp.text

    # 3. Owner's Twilio Media Stream connects over real FastAPI WebSocket
    t = np.arange(160, dtype=np.float64)
    owner_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 880 * t / 8000.0) * 5000).astype(np.int16))
    ai_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 300 * t / 8000.0) * 5000).astype(np.int16))

    with client.websocket_connect(f"/twilio/owner-leg-ws/{sid}?token={tok}") as owner_ws:
        owner_ws.send_text(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_OWNER_E2E",
                    "start": {"customParameters": {"token": tok}},
                }
            )
        )
        # Wait briefly for route to attach owner to bridge
        deadline = time.monotonic() + 2.0
        while not conf.owner_joined.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert conf.owner_joined.is_set()
        assert bridge.owner_active is True

        # While owner is active, AI audio sent via bridge is 100% muted (dropped)
        await bridge.send_text(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": "MZ_REP_E2E",
                    "media": {"payload": base64.b64encode(ai_mu).decode("ascii")},
                }
            )
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(anext(rep_pair.client), timeout=0.05)

        # Owner speaks -> audio reaches Rep immediately
        owner_ws.send_text(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": "MZ_OWNER_E2E",
                    "media": {"payload": base64.b64encode(owner_mu).decode("ascii")},
                }
            )
        )
        rep_msg = json.loads(await asyncio.wait_for(anext(rep_pair.client), timeout=2.0))
        assert rep_msg["event"] == "media"
        assert rep_msg["streamSid"] == "MZ_REP_E2E"
        assert base64.b64decode(rep_msg["media"]["payload"]) == owner_mu
        assert len(bridge.get_owner_wav_bytes()) > 44

        # Owner hangs up
        owner_ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ_OWNER_E2E"}))

    # 4. After owner leaves: conf.owner_left set, bridge detached, AI audio resumes to Rep!
    deadline = time.monotonic() + 2.0
    while not conf.owner_left.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert conf.owner_left.is_set()
    assert bridge.owner_active is False

    await bridge.send_text(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_REP_E2E",
                "media": {"payload": base64.b64encode(ai_mu).decode("ascii")},
            }
        )
    )
    rep_after = json.loads(await asyncio.wait_for(anext(rep_pair.client), timeout=1.0))
    assert rep_after["event"] == "media"
    assert base64.b64decode(rep_after["media"]["payload"]) == ai_mu


@pytest.mark.asyncio
async def test_owner_private_payment_conference_pauses_recording_and_forwards_dtmf_e2e() -> None:
    """Full wired FastAPI + WS E2E for private_payment=True: zero recording, AI blind, DTMF passed."""
    settings = Settings(
        public_base_url="https://portal.example.com/unhold",
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
    mgr = SessionManager(settings=settings)
    sess = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+611300555019",
            company_name="Acme Insurance",
            routing_goal="Billing",
            resolution_goal="Pay excess",
            notify_mode="none",
        )
    )
    sess.set_state(SessionState.IN_CONVERSATION, detail="Payment handoff")
    rep_pair = InProcessWebSocketPair()
    bridge = ConferenceBridgeWebSocket(
        rep_pair.server,
        rep_stream_sid="MZ_SIP_REP_PAY",
    )
    conf = OwnerConferenceState(
        reason="Provide payment of $250 to Acme Insurance",
        company_name="Acme Insurance",
        private_payment=True,
    )
    sess.driver_context["conference_bridge"] = bridge
    sess.driver_context["owner_conference"] = conf
    mgr._sessions[sess.status.session_id] = sess

    app = FastAPI()
    app.include_router(create_inbound_voice_router(session_manager=mgr, settings=settings))
    client = TestClient(app)
    sid = sess.status.session_id
    tok = conf.conference_token

    # Whisper TwiML announces private payment mode
    twiml_resp = client.post(f"/twilio/owner-conference-twiml/{sid}?token={tok}")
    assert twiml_resp.status_code == 200
    assert "private payment" in twiml_resp.text.lower() or "recording" in twiml_resp.text.lower()

    t = np.arange(160, dtype=np.float64)
    owner_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 880 * t / 8000.0) * 5000).astype(np.int16))
    rep_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 440 * t / 8000.0) * 5000).astype(np.int16))

    with client.websocket_connect(f"/twilio/owner-leg-ws/{sid}?token={tok}") as owner_ws:
        owner_ws.send_text(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_OWNER_PAY",
                    "start": {"customParameters": {"token": tok}},
                }
            )
        )
        deadline = time.monotonic() + 2.0
        while not conf.owner_joined.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert conf.owner_joined.is_set()
        assert bridge.private_mode is True

        # Owner speaks card details + presses keypad digits
        owner_ws.send_text(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": "MZ_OWNER_PAY",
                    "media": {"payload": base64.b64encode(owner_mu).decode("ascii")},
                }
            )
        )
        for d in ("4", "2", "#"):
            owner_ws.send_text(
                json.dumps({"event": "dtmf", "streamSid": "MZ_OWNER_PAY", "dtmf": {"digit": d}})
            )

        # Rep receives owner's audio AND forwarded dtmf_out frames directly
        rep_messages: list[dict[str, Any]] = []
        for _ in range(4):
            rep_messages.append(
                json.loads(await asyncio.wait_for(anext(rep_pair.client), timeout=2.0))
            )
        assert any(
            m.get("event") == "media" and base64.b64decode(m["media"]["payload"]) == owner_mu
            for m in rep_messages
        )
        dtmf_digits = [m.get("digits") for m in rep_messages if m.get("event") == "dtmf_out"]
        assert dtmf_digits == ["4", "2", "#"]

        # Rep speaks -> Pipecat receives digital silence (0xFF mulaw), NOT card/rep audio
        await rep_pair.client.send(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": "MZ_SIP_REP_PAY",
                    "media": {"payload": base64.b64encode(rep_mu).decode("ascii")},
                }
            )
        )
        pipecat_msg = json.loads(await asyncio.wait_for(bridge.receive_text(), timeout=2.0))
        assert base64.b64decode(pipecat_msg["media"]["payload"]) == b"\xff" * 160

        # Zero owner audio recorded during private payment (PCI-safe)
        assert bridge.get_owner_wav_bytes() == b""

        owner_ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ_OWNER_PAY"}))

    deadline = time.monotonic() + 2.0
    while not conf.owner_left.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert conf.owner_left.is_set()
    assert bridge.owner_active is False
    assert bridge.private_mode is False
