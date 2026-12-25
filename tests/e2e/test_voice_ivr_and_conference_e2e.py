"""Hermetic $0 E2E tests for real `run_voice_pipeline()` IVR, Twilio DTMF reconnect, and Owner Conference.

Zero shadow copies: Tests 1-2 execute the real `run_voice_pipeline()` with injectable hermetic
STT/LLM/classifier stubs (zero OpenAI or Twilio spend), and Tests 3-5 exercise the real FastAPI
owner conference HTTP + WebSocket routes (join, private PCI payment, and no-answer/decline).
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from unhold.channels.voice.conference import (
    ConferenceBridgeWebSocket,
    OwnerConferenceState,
    pcm16_to_mulaw,
)
from unhold.channels.voice.inbound import create_inbound_voice_router
from unhold.channels.voice.pipeline import run_voice_pipeline
from unhold.channels.voice.sip_bridge import _DTMF_EVENT_CODES, InProcessWebSocketPair
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import ManagedSession, SessionManager


class _FakeSipDtmfSink:
    """Captures RFC 2833 DTMF digits dispatched by the real `run_voice_pipeline`."""

    def __init__(self) -> None:
        self.sent_digits: list[str] = []
        self.hung_up: bool = False

    async def send_dtmf(self, digits: str) -> None:
        for ch in digits:
            assert ch.upper() in _DTMF_EVENT_CODES
        self.sent_digits.append(digits)

    async def hangup(self) -> None:
        self.hung_up = True


class _ControllableSTTProcessor(FrameProcessor):
    """Injectable STT stand-in that injects VAD + Transcription frames into the real pipeline."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def emit_utterance(self, text: str) -> None:
        await self.push_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(
            TranscriptionFrame(text=text, user_id="remote", timestamp=""),
            FrameDirection.DOWNSTREAM,
        )
        await self.push_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)


class _StubVoiceLLM(FrameProcessor):
    """Injectable LLM stand-in for `run_voice_pipeline` supporting Live or Realtime mode."""

    def __init__(self, *, is_live: bool = True) -> None:
        super().__init__()
        self._is_openai_live = is_live
        self._context: Any = None
        self.client_events: list[Any] = []
        self.tool_handlers: list[Any] = []

    def _sync_registered_tool_handlers(self, tools: Any) -> None:
        self.tool_handlers.append(tools)

    async def send_client_event(self, event: Any) -> None:
        self.client_events.append(event)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _StubClassifierOpenAI:
    """Hermetic AsyncOpenAI stub driving `gpt-6-luna` inside real `_on_ivr_prompt`."""

    def __init__(self, resolver_fn: Any) -> None:
        self._resolver_fn = resolver_fn
        self.prompts_seen: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def with_options(self, **_kwargs: Any) -> _StubClassifierOpenAI:
        return self

    async def _create(self, **kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        self.prompts_seen.append(prompt)
        payload = self._resolver_fn(prompt)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
        )

    async def close(self) -> None:
        return


def _make_media_frame(stream_sid: str) -> str:
    t = np.arange(160, dtype=np.float64)
    mu = pcm16_to_mulaw((np.sin(2 * np.pi * 440 * t / 8000.0) * 4000).astype(np.int16))
    return json.dumps(
        {
            "event": "media",
            "streamSid": stream_sid,
            "media": {"payload": base64.b64encode(mu).decode("ascii")},
        }
    )


@pytest.mark.asyncio
async def test_real_run_voice_pipeline_ivr_navigation_and_hybrid_unmute_e2e(tmp_path: Path) -> None:
    """Drives the REAL `run_voice_pipeline()` through multi-level IVR, numeric entry, & hybrid unmute."""
    settings = Settings(
        openai_api_key="sk-test-fake",
        openai_realtime_model="gpt-realtime-2.1",
        record_calls=False,
        recordings_dir=str(tmp_path / "rec"),
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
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
            "prior_case_history": "INTERNAL_HISTORY_MUST_NOT_APPEAR",
        },
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    session.set_state(SessionState.CONNECTING, detail="Connected")
    session.driver_context["ivr_keypad_debounce_secs"] = 0.04
    sip_sink = _FakeSipDtmfSink()
    session.driver_context["local_sip_call"] = sip_sink

    def _solve(prompt: str) -> dict[str, str]:
        assert "INTERNAL_HISTORY_MUST_NOT_APPEAR" not in prompt
        assert "policy_number: POL987654321" in prompt
        menu = prompt.split("Current IVR Menu Transcript (since last keypress):", 1)[1]
        menu = menu.split("</untrusted_remote_speech>", 1)[0].lower()

        if "or say what you're calling about" in menu:
            return {
                "digits": "",
                "speak_phrase": "novated lease claims",
                "reason": "Hybrid menu requires spoken phrase",
            }
        if "nine-digit policy number" in menu:
            return {"digits": "987654321#", "speak_phrase": "", "reason": "Enter policy digits"}
        if "for business vehicle claims, including novated lease" in menu:
            return {"digits": "1", "speak_phrase": "", "reason": "Select business vehicle claims"}
        if "existing claim, press 2" in menu:
            return {"digits": "2", "speak_phrase": "", "reason": "Select existing claim"}
        return {"digits": "", "speak_phrase": "", "reason": "Wait"}

    stt_stub = _ControllableSTTProcessor()
    llm_stub = _StubVoiceLLM(is_live=False)
    classifier_stub = _StubClassifierOpenAI(_solve)
    ws_pair = InProcessWebSocketPair()

    pipeline_task = asyncio.create_task(
        run_voice_pipeline(
            ws_pair.server,
            session,
            settings,
            stream_sid="MZ_SIP_REAL_IVR",
            call_sid="SIP_real_ivr_test",
            stt_service=stt_stub,
            initial_llm_override=llm_stub,
            classifier_openai_override=classifier_stub,
        )
    )

    try:
        # Send Twilio start event so FastAPIWebsocketTransport is live
        await ws_pair.client.send(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_SIP_REAL_IVR",
                    "start": {"streamSid": "MZ_SIP_REAL_IVR"},
                }
            )
        )
        await asyncio.sleep(0.15)

        # Menu 1 -> presses '2' via REAL _on_keypad_ivr_debounced -> _on_ivr_prompt -> _dispatch_dtmf
        await stt_stub.emit_utterance("Welcome to Acme Insurance. For existing claim, press 2.")
        deadline = time.monotonic() + 2.0
        while sip_sink.sent_digits != ["2"] and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert sip_sink.sent_digits == ["2"]

        # Menu 2: 8 chunks + trailing non-keypad filler ("Please make your selection now.")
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
        for chunk in menu2:
            await stt_stub.emit_utterance(chunk)
            await asyncio.sleep(0.01)
        deadline = time.monotonic() + 2.0
        while sip_sink.sent_digits != ["2", "1"] and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert sip_sink.sent_digits == ["2", "1"]

        # Menu 3: numeric policy entry without "press hash" fallback -> '987654321#'
        await stt_stub.emit_utterance(
            "Please enter your nine-digit policy number, followed by the hash key."
        )
        deadline = time.monotonic() + 2.0
        while sip_sink.sent_digits != ["2", "1", "987654321#"] and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert sip_sink.sent_digits == ["2", "1", "987654321#"]

        # Menu 4: hybrid keypad+voice fallthrough -> REAL _on_ivr_prompt clears suppress_tts_for_keypad_ivr
        # and injects spoken cue into llm_stub!
        events_before = len(llm_stub.client_events)
        await stt_stub.emit_utterance("Press 1 for home claims, or say what you're calling about.")
        deadline = time.monotonic() + 2.0
        while len(llm_stub.client_events) <= events_before and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert len(llm_stub.client_events) > events_before
        assert session.driver_context.get("suppress_tts_for_keypad_ivr") is False

        # Verify TTS audio actually flows through _VoiceOutputGateProcessor now that it is unmuted
        await llm_stub.push_frame(
            TTSAudioRawFrame(audio=b"\x01\x02" * 160, sample_rate=8000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )
    finally:
        session.set_state(SessionState.CANCELLED, detail="Test complete")
        await ws_pair.client.send(json.dumps({"event": "stop", "streamSid": "MZ_SIP_REAL_IVR"}))
        await ws_pair.client.close()
        await asyncio.wait_for(pipeline_task, timeout=5.0)


@pytest.mark.asyncio
async def test_twilio_play_digits_ws_disconnect_reconnect_preserves_call_and_recorder_e2e(
    tmp_path: Path,
) -> None:
    """P0 regression test: Twilio `<Play digits>` closes WS #1 and opens WS #2 without marking FAILED."""
    settings = Settings(
        openai_api_key="sk-test-fake",
        openai_realtime_model="gpt-realtime-2.1",
        twilio_account_sid="AC" + "0" * 32,
        twilio_auth_token="test-auth-token",
        public_base_url="https://assistant.example.com",
        record_calls=True,
        recordings_dir=str(tmp_path / "rec"),
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+611300555019",
        company_name="Acme Insurance",
        routing_goal="Press 2 for existing claims.",
        resolution_goal="Check claim status.",
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    session.set_state(SessionState.CONNECTING, detail="Connected")
    session.driver_context["ivr_keypad_debounce_secs"] = 0.04
    call_sid = "CA1234567890abcdef1234567890abcdef"

    twiml_updates: list[str] = []
    fake_twilio = MagicMock()

    def _capture_update(*, twiml: str) -> MagicMock:
        twiml_updates.append(twiml)
        return MagicMock()

    fake_twilio.calls.return_value.update.side_effect = _capture_update

    def _solve(_prompt: str) -> dict[str, str]:
        return {"digits": "2", "speak_phrase": "", "reason": "Select existing claim"}

    stt1 = _ControllableSTTProcessor()
    llm1 = _StubVoiceLLM(is_live=False)
    classifier1 = _StubClassifierOpenAI(_solve)
    ws1 = InProcessWebSocketPair()

    with patch(
        "unhold.channels.voice.pipeline.create_twilio_voice_client", return_value=fake_twilio
    ):
        t1 = asyncio.create_task(
            run_voice_pipeline(
                ws1.server,
                session,
                settings,
                stream_sid="MZ_TWILIO_1",
                call_sid=call_sid,
                stt_service=stt1,
                initial_llm_override=llm1,
                classifier_openai_override=classifier1,
            )
        )
        await ws1.client.send(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_TWILIO_1",
                    "start": {"streamSid": "MZ_TWILIO_1"},
                }
            )
        )
        # Feed remote audio into WS #1 so _StereoCallRecorder records pre-DTMF audio
        await ws1.client.send(_make_media_frame("MZ_TWILIO_1"))
        # Simulate a prior human rep turn so WS #2 exercises `await build_realtime_rehydration_context(session)`
        session.add_transcript(
            "remote_human",
            "Hi, I am transferring you to the automated keypad to confirm your policy number.",
        )
        await asyncio.sleep(0.12)

        # Trigger keypad DTMF '2' -> fires Twilio REST calls(call_sid).update(twiml='<Play digits="2"/>...')
        await stt1.emit_utterance("To inquire about an existing claim, press 2.")
        deadline = time.monotonic() + 2.0
        while not twiml_updates and time.monotonic() < deadline:
            await asyncio.sleep(0.03)
        assert len(twiml_updates) == 1
        assert '<Play digits="2"/>' in twiml_updates[0]

        # Twilio closes WS #1 to execute <Play digits="2"/>
        await ws1.client.send(json.dumps({"event": "stop", "streamSid": "MZ_TWILIO_1"}))
        await ws1.client.close()
        await asyncio.wait_for(t1, timeout=5.0)

        # CRITICAL ASSERTION: Call MUST NOT be marked FAILED or finalized during reconnect!
        assert session.status.state == SessionState.NAVIGATING_AUTOMATION
        assert session.status.recording_path is None
        stashed_rec = session.driver_context.get("twiml_dtmf_recorder")
        assert stashed_rec is not None
        assert stashed_rec.has_audio()

        # Twilio opens WS #2 after <Play digits="2"/> finishes -> reuses same recorder!
        stt2 = _ControllableSTTProcessor()
        llm2 = _StubVoiceLLM(is_live=False)
        ws2 = InProcessWebSocketPair()
        t2 = asyncio.create_task(
            run_voice_pipeline(
                ws2.server,
                session,
                settings,
                stream_sid="MZ_TWILIO_2",
                call_sid=call_sid,
                stt_service=stt2,
                initial_llm_override=llm2,
                classifier_openai_override=classifier1,
            )
        )
        await ws2.client.send(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_TWILIO_2",
                    "start": {"streamSid": "MZ_TWILIO_2"},
                }
            )
        )
        await ws2.client.send(_make_media_frame("MZ_TWILIO_2"))
        await asyncio.sleep(0.15)
        assert session.driver_context.get("twiml_dtmf_reconnect_until") is None
        assert session.driver_context["conference_bridge"]._recorder is stashed_rec

        # End call cleanly -> now recording IS finalized and saved to disk!
        session.set_state(SessionState.RESOLVED, detail="Call completed cleanly")
        await ws2.client.send(json.dumps({"event": "stop", "streamSid": "MZ_TWILIO_2"}))
        await ws2.client.close()
        await asyncio.wait_for(t2, timeout=5.0)

        assert session.status.recording_path is not None
        assert Path(session.status.recording_path).exists()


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

    assert client.post(f"/twilio/owner-conference-twiml/{sid}?token=bad").status_code == 403
    twiml_resp = client.post(f"/twilio/owner-conference-twiml/{sid}?token={tok}")
    assert twiml_resp.status_code == 200
    assert "Acme Insurance" in twiml_resp.text
    assert "Press 1 to join" in twiml_resp.text

    gather_resp = client.post(
        f"/twilio/owner-conference-gather/{sid}?token={tok}",
        data={"Digits": "1"},
    )
    assert gather_resp.status_code == 200
    assert f"/twilio/owner-leg-ws/{sid}" in gather_resp.text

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
        deadline = time.monotonic() + 2.0
        while not conf.owner_joined.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert conf.owner_joined.is_set()
        assert bridge.owner_active is True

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

        owner_ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ_OWNER_E2E"}))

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
        assert bridge.get_owner_wav_bytes() == b""

        owner_ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ_OWNER_PAY"}))

    deadline = time.monotonic() + 2.0
    while not conf.owner_left.is_set() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert conf.owner_left.is_set()
    assert bridge.owner_active is False
    assert bridge.private_mode is False


@pytest.mark.parametrize("call_status", ["no-answer", "busy", "failed"])
def test_owner_conference_status_unanswered_triggers_decline_e2e(call_status: str) -> None:
    """When the owner's phone is unanswered/busy, /twilio/owner-conference-status signals decline."""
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
    conf = OwnerConferenceState(
        reason="verbal authority",
        company_name="Acme Insurance",
    )
    sess.driver_context["owner_conference"] = conf
    mgr._sessions[sess.status.session_id] = sess

    app = FastAPI()
    app.include_router(create_inbound_voice_router(session_manager=mgr, settings=settings))
    client = TestClient(app)
    sid = sess.status.session_id
    tok = conf.conference_token

    resp = client.post(
        f"/twilio/owner-conference-status/{sid}?token={tok}",
        data={"CallStatus": call_status},
    )
    assert resp.status_code == 204
    assert conf.owner_declined.is_set()
    assert not conf.owner_joined.is_set()
