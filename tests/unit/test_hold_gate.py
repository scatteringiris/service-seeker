"""Unit tests for HoldAndIVRTurnStopStrategy and VoiceChannelDriver / Webhooks."""

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    VADParamsUpdateFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_stop.base_user_turn_stop_strategy import UserTurnStoppedParams

from service_seeker.channels.voice.driver import VoiceChannelDriver
from service_seeker.channels.voice.hold_gate import HoldAndIVRTurnStopStrategy
from service_seeker.channels.voice.webhooks import create_voice_router
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager


def _make_session(state: SessionState = SessionState.WAITING_IN_QUEUE) -> ManagedSession:
    brief = CaseBrief(
        session_id="test_voice01",
        channel=ChannelType.VOICE,
        target="+61132200",
        company_name="Telstra",
        routing_goal="Reach NBN faults",
        resolution_goal="Book NBN technician",
    )
    session = ManagedSession(brief)
    session.set_state(state)
    return session


class _StrategyHarness:
    """Helper harness capturing callbacks and events from HoldAndIVRTurnStopStrategy."""

    def __init__(
        self,
        session: ManagedSession,
        *,
        stt_wait_timeout: float = 0.08,
        ambiguous_verdict: str | None = None,
    ) -> None:
        self.session = session
        self.buffer_clear_count = 0
        self.paused_states: list[bool] = []
        self.stopped_events: list[UserTurnStoppedParams] = []
        self.pushed_frames: list[Frame] = []
        self.stopped_event_signal = asyncio.Event()

        async def _clear_buffer() -> None:
            self.buffer_clear_count += 1

        def _set_paused(paused: bool) -> None:
            self.paused_states.append(paused)

        async def _ambiguous_classifier(_text: str) -> Any:
            return ambiguous_verdict or "human_agent"

        self.strategy = HoldAndIVRTurnStopStrategy(
            session=session,
            clear_realtime_buffer_callback=_clear_buffer,
            set_realtime_paused_callback=_set_paused,
            ambiguous_classifier_callback=_ambiguous_classifier if ambiguous_verdict else None,
            stt_wait_timeout=stt_wait_timeout,
        )

        @self.strategy.event_handler("on_user_turn_stopped")
        async def _on_stopped(
            _strategy: object,
            params: UserTurnStoppedParams,
        ) -> None:
            self.stopped_events.append(params)
            self.stopped_event_signal.set()

        @self.strategy.event_handler("on_push_frame")
        async def _on_push(
            _strategy: object,
            frame: Frame,
            _direction: object,
        ) -> None:
            self.pushed_frames.append(frame)


class TestHoldAndIVRTurnStopStrategy:
    """Tests for HoldAndIVRTurnStopStrategy optimistic buffer commit/clear across states."""

    @pytest.mark.asyncio
    async def test_waiting_in_queue_periodic_hold_announcement_clears_buffer_and_suppresses_s2s(
        self,
    ) -> None:
        session = _make_session(SessionState.WAITING_IN_QUEUE)
        harness = _StrategyHarness(session)

        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        assert harness.paused_states == [False]

        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Your call is important to us. Please continue to hold for the next available agent.",
                user_id="remote",
                timestamp="now",
            )
        )
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        assert harness.buffer_clear_count == 1
        assert harness.paused_states[-1] is True
        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is False
        assert session.status.state == SessionState.WAITING_IN_QUEUE
        assert session.status.hold_announcements_filtered == 1
        assert session.status.transcript[-1].speaker == "remote_automation"
        assert session.status.transcript[-1].metadata.get("filtered") is True

    @pytest.mark.asyncio
    async def test_waiting_in_queue_repeated_custom_promo_caught_by_tfidf_loop_detector(
        self,
    ) -> None:
        session = _make_session(SessionState.WAITING_IN_QUEUE)
        promo = "Did you know you can manage your energy usage anytime in the MyAcme mobile app?"
        # Prime the session loop detector with the first occurrence
        session.loop_detector.add_and_check(promo)

        harness = _StrategyHarness(session)
        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(
            TranscriptionFrame(text=promo, user_id="remote", timestamp="now")
        )
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        assert harness.buffer_clear_count == 1
        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is False
        assert session.status.hold_announcements_filtered == 1

    @pytest.mark.asyncio
    async def test_waiting_in_queue_empty_stt_transcript_music_burst_clears_buffer(
        self,
    ) -> None:
        session = _make_session(SessionState.WAITING_IN_QUEUE)
        harness = _StrategyHarness(session, stt_wait_timeout=0.04)

        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        assert harness.buffer_clear_count == 1
        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is False
        assert session.status.state == SessionState.WAITING_IN_QUEUE

    @pytest.mark.asyncio
    async def test_waiting_in_queue_live_human_greeting_commits_buffer_and_transitions_state(
        self,
    ) -> None:
        session = _make_session(SessionState.WAITING_IN_QUEUE)
        harness = _StrategyHarness(session)

        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Hello, thanks for waiting, this is Sarah, how can I help you today?",
                user_id="remote",
                timestamp="now",
            )
        )
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        # Must NOT clear the buffer!
        assert harness.buffer_clear_count == 0
        assert session.status.state == SessionState.IN_CONVERSATION
        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is True
        assert any(
            isinstance(f, VADParamsUpdateFrame) and f.params.stop_secs == 0.6
            for f in harness.pushed_frames
        )
        assert session.status.transcript[-1].speaker == "remote_human"

    @pytest.mark.asyncio
    async def test_in_conversation_immediate_zero_wait_pass_through(self) -> None:
        session = _make_session(SessionState.IN_CONVERSATION)
        harness = _StrategyHarness(session, stt_wait_timeout=2.0)

        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        # Even before TranscriptionFrame arrives, VADUserStoppedSpeakingFrame must trigger immediately
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        assert harness.stopped_event_signal.is_set()
        assert harness.buffer_clear_count == 0
        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is True

    @pytest.mark.asyncio
    async def test_navigating_automation_passes_ivr_menu_to_realtime_s2s(self) -> None:
        session = _make_session(SessionState.NAVIGATING_AUTOMATION)
        harness = _StrategyHarness(session)

        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Welcome to Telstra. For technical support, press 1. For billing, press 2.",
                user_id="remote",
                timestamp="now",
            )
        )
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        assert harness.buffer_clear_count == 0
        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is True
        assert session.status.state == SessionState.NAVIGATING_AUTOMATION
        assert session.status.transcript[-1].speaker == "remote_automation"

    def test_does_not_expose_writable_wait_for_transcript_attribute(self) -> None:
        session = _make_session(SessionState.WAITING_IN_QUEUE)
        harness = _StrategyHarness(session)
        assert not hasattr(harness.strategy, "wait_for_transcript")

    @pytest.mark.asyncio
    async def test_navigating_automation_conversational_ivr_does_not_false_pickup_human(
        self,
    ) -> None:
        # 1. Without classifier: agent already spoke in IVR, follow-up prompt stays NAVIGATING_AUTOMATION
        session = _make_session(SessionState.NAVIGATING_AUTOMATION)
        session.add_transcript("agent", "Billing support")
        harness = _StrategyHarness(session)

        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Please say your eight digit account number.",
                user_id="remote",
                timestamp="now",
            )
        )
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())
        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        assert session.status.state == SessionState.NAVIGATING_AUTOMATION
        assert session.status.transcript[-1].speaker == "remote_automation"

        # 2. With classifier returning "ivr_menu": also stays NAVIGATING_AUTOMATION
        session2 = _make_session(SessionState.NAVIGATING_AUTOMATION)
        session2.add_transcript("agent", "Billing support")
        harness2 = _StrategyHarness(session2, ambiguous_verdict="ivr_menu")

        await harness2.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness2.strategy.process_frame(
            TranscriptionFrame(
                text="Please say your eight digit account number.",
                user_id="remote",
                timestamp="now",
            )
        )
        await harness2.strategy.process_frame(VADUserStoppedSpeakingFrame())
        await asyncio.wait_for(harness2.stopped_event_signal.wait(), timeout=1.0)

        assert session2.status.state == SessionState.NAVIGATING_AUTOMATION
        assert session2.status.transcript[-1].speaker == "remote_automation"

    @pytest.mark.asyncio
    async def test_mid_call_hold_fast_ack_race_enters_queue_without_stale_flag(self) -> None:
        import time

        session = _make_session(SessionState.IN_CONVERSATION)
        harness = _StrategyHarness(session)

        # Human asks to hold, VAD stop arrives BEFORE TranscriptionFrame
        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())
        assert session.status.state == SessionState.IN_CONVERSATION

        # Agent finishes acknowledging BEFORE late TranscriptionFrame arrives
        session.driver_context["last_agent_turn_stopped_at"] = time.monotonic() + 0.001

        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Please hold on the line for a moment while I check.",
                user_id="remote",
                timestamp="now",
            )
        )
        assert session.status.state == SessionState.WAITING_IN_QUEUE
        assert harness.buffer_clear_count == 1
        assert "pending_hold_after_agent_ack_at" not in session.driver_context
        assert any(
            isinstance(f, VADParamsUpdateFrame) and f.params.stop_secs == 0.9
            for f in harness.pushed_frames
        )

        # When human returns later, must transition back to IN_CONVERSATION cleanly
        harness.stopped_event_signal.clear()
        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Hi again, thanks for holding! Your technician is booked.",
                user_id="remote",
                timestamp="now",
            )
        )
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())
        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)
        assert session.status.state == SessionState.IN_CONVERSATION

    @pytest.mark.asyncio
    async def test_interrupted_ivr_segment_transcript_preserved_without_premature_stop(
        self,
    ) -> None:
        session = _make_session(SessionState.NAVIGATING_AUTOMATION)
        harness = _StrategyHarness(session, stt_wait_timeout=1.0)

        # Segment 1 starts and stops, then Segment 2 starts before Whisper returns Segment 1
        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())
        await harness.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness.strategy.process_frame(VADUserStoppedSpeakingFrame())

        # Late Segment 1 transcript arrives first: must be recorded without stopping Segment 2
        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="The number you are calling from is 0255501234.",
                user_id="remote",
                timestamp="now",
            )
        )
        await asyncio.sleep(0.02)
        assert not harness.stopped_event_signal.is_set()
        assert [t.text for t in session.status.transcript] == [
            "The number you are calling from is 0255501234."
        ]

        # Segment 2 transcript arrives: closes Segment 2 and records it in order
        await harness.strategy.process_frame(
            TranscriptionFrame(
                text="Please select from one of the following options.",
                user_id="remote",
                timestamp="now",
            )
        )
        await asyncio.wait_for(harness.stopped_event_signal.wait(), timeout=1.0)

        assert len(harness.stopped_events) == 1
        assert harness.stopped_events[0].enable_user_speaking_frames is True
        assert [t.text for t in session.status.transcript] == [
            "The number you are calling from is 0255501234.",
            "Please select from one of the following options.",
        ]
        assert [t.speaker for t in session.status.transcript] == [
            "remote_automation",
            "remote_automation",
        ]

    @pytest.mark.asyncio
    async def test_waiting_in_queue_interrupted_human_greeting_carried_and_hold_filtered(
        self,
    ) -> None:
        # Part 1: Interrupted human greeting in queue is carried and combined with next segment
        session1 = _make_session(SessionState.WAITING_IN_QUEUE)
        harness1 = _StrategyHarness(session1, stt_wait_timeout=1.0)

        await harness1.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness1.strategy.process_frame(VADUserStoppedSpeakingFrame())
        await harness1.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness1.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await harness1.strategy.process_frame(
            TranscriptionFrame(
                text="Hello, thanks for holding, this is Sarah",
                user_id="remote",
                timestamp="now",
            )
        )
        await asyncio.sleep(0.02)
        assert not harness1.stopped_event_signal.is_set()

        await harness1.strategy.process_frame(
            TranscriptionFrame(
                text="How can I help?",
                user_id="remote",
                timestamp="now",
            )
        )
        await asyncio.wait_for(harness1.stopped_event_signal.wait(), timeout=1.0)

        assert session1.status.state == SessionState.IN_CONVERSATION
        assert harness1.stopped_events[0].enable_user_speaking_frames is True
        assert harness1.buffer_clear_count == 0
        assert session1.status.transcript[-1].speaker == "remote_human"
        assert (
            session1.status.transcript[-1].text
            == "Hello, thanks for holding, this is Sarah How can I help?"
        )

        # Part 2: Hold announcement interrupted in queue is filtered and NOT carried into Segment 2
        session2 = _make_session(SessionState.WAITING_IN_QUEUE)
        harness2 = _StrategyHarness(session2, stt_wait_timeout=1.0)

        await harness2.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness2.strategy.process_frame(VADUserStoppedSpeakingFrame())
        await harness2.strategy.process_frame(VADUserStartedSpeakingFrame())
        await harness2.strategy.process_frame(VADUserStoppedSpeakingFrame())

        await harness2.strategy.process_frame(
            TranscriptionFrame(
                text="Your call is important to us. Please continue to hold.",
                user_id="remote",
                timestamp="now",
            )
        )
        assert session2.status.hold_announcements_filtered == 1

        await harness2.strategy.process_frame(
            TranscriptionFrame(
                text="Hi there, this is Alex, how can I help?",
                user_id="remote",
                timestamp="now",
            )
        )
        await asyncio.wait_for(harness2.stopped_event_signal.wait(), timeout=1.0)

        assert session2.status.state == SessionState.IN_CONVERSATION
        assert session2.status.hold_announcements_filtered == 1
        assert session2.status.transcript[-1].speaker == "remote_human"
        assert session2.status.transcript[-1].text == "Hi there, this is Alex, how can I help?"
        assert "Your call is important to us" not in session2.status.transcript[-1].text


class TestVoiceChannelDriverAndWebhooks:
    """Tests for VoiceChannelDriver and FastAPI Twilio webhook endpoints."""

    @pytest.mark.asyncio
    async def test_driver_start_send_instruction_and_end_session(self) -> None:
        settings = Settings(
            twilio_account_sid="AC123",
            twilio_auth_token="secret",
            twilio_phone_number="+61299990000",
            public_base_url="https://your-vps.example.com/service-seeker",
            sip_username="",
            sip_password="",
        )
        mock_twilio = MagicMock()
        mock_call = MagicMock()
        mock_call.sid = "CA99887766"
        mock_twilio.calls.create.return_value = mock_call

        driver = VoiceChannelDriver(settings=settings, twilio_client=mock_twilio)
        manager = SessionManager(settings=settings)
        manager.register_driver(driver)

        brief = CaseBrief(
            session_id="call_abc123",
            channel=ChannelType.VOICE,
            target="+61132200",
            company_name="Telstra",
            routing_goal="Faults",
            resolution_goal="Book tech",
        )
        session = await manager.create_and_start_session(brief)

        assert session.status.state == SessionState.CONNECTING
        assert session.status.provider_sid == "CA99887766"
        mock_twilio.calls.create.assert_called_once()

        # Simulate active pipeline task
        queued_frames: list[Frame] = []

        class _FakeTask:
            async def queue_frame(self, frame: Frame) -> None:
                queued_frames.append(frame)

        session.driver_context["pipeline_task"] = _FakeTask()
        session.set_state(SessionState.NEEDS_USER_INPUT, detail="Approve $50 fee?")
        session.status.pending_question = "Approve $50 fee?"

        res = await manager.send_instruction(
            "call_abc123",
            "Yes, approve the $50 fee",
            action_payload={"press_dtmf": "1"},
        )
        assert "injected_developer_message" in res
        assert "dtmf:1" in res
        assert session.status.state == SessionState.IN_CONVERSATION
        assert session.status.pending_question is None
        assert len(queued_frames) == 2

        final_status = await manager.end_session("call_abc123", reason="Test finished")
        assert final_status.state == SessionState.CANCELLED

    def test_webhooks_twiml_status_callback_and_websocket(self) -> None:
        settings = Settings(
            public_base_url="https://your-vps.example.com/service-seeker",
            sip_username="",
            sip_password="",
        )
        manager = SessionManager(settings=settings)
        mock_twilio = MagicMock()
        mock_call = MagicMock()
        mock_call.sid = "CA112233"
        mock_twilio.calls.create.return_value = mock_call
        manager.register_driver(VoiceChannelDriver(settings=settings, twilio_client=mock_twilio))

        session = ManagedSession(
            CaseBrief(
                session_id="sess_wh01",
                channel=ChannelType.VOICE,
                target="+61132200",
                company_name="Telstra",
                routing_goal="Support",
                resolution_goal="Fix NBN",
            )
        )
        manager._sessions[session.brief.session_id] = session

        pipeline_calls: list[dict[str, Any]] = []

        async def _fake_pipeline_runner(**kwargs: Any) -> None:
            pipeline_calls.append(kwargs)

        app = FastAPI()
        app.include_router(
            create_voice_router(
                session_manager=manager,
                settings=settings,
                pipeline_runner=_fake_pipeline_runner,
            )
        )
        client = TestClient(app)

        # Invalid token -> 403
        bad_resp = client.post("/twiml/sess_wh01?token=wrong", data={"CallSid": "CA112233"})
        assert bad_resp.status_code == 403

        # Valid token -> TwiML XML
        ok_resp = client.post(
            f"/twiml/sess_wh01?token={session.ws_token}",
            data={"CallSid": "CA112233"},
        )
        assert ok_resp.status_code == 200
        assert "<Connect>" in ok_resp.text
        assert "wss://your-vps.example.com/service-seeker/ws/sess_wh01" in ok_resp.text

        # WebSocket handshake
        with client.websocket_connect("/ws/sess_wh01") as ws:
            ws.send_json({"event": "connected", "protocol": "Call", "version": "1.0.0"})
            ws.send_json(
                {
                    "event": "start",
                    "start": {
                        "streamSid": "MZ999",
                        "callSid": "CA112233",
                        "customParameters": {"token": session.ws_token},
                    },
                }
            )

        assert len(pipeline_calls) == 1
        assert pipeline_calls[0]["stream_sid"] == "MZ999"
        assert pipeline_calls[0]["call_sid"] == "CA112233"
        assert session.status.state == SessionState.NAVIGATING_AUTOMATION

        # Status callback
        cb_resp = client.post(
            f"/status-callback/sess_wh01?token={session.ws_token}",
            data={"CallStatus": "no-answer", "CallSid": "CA112233"},
        )
        assert cb_resp.status_code == 200
        assert session.status.state == SessionState.FAILED

    @pytest.mark.asyncio
    async def test_goertzel_dtmf_detector_and_test_cc_router(self) -> None:
        from pipecat.audio.dtmf.types import KeypadEntry
        from pipecat.audio.dtmf.utils import load_dtmf_audio

        from service_seeker.testing.contact_centre_sim import FRAME_BYTES_PCM16, detect_dtmf_in_pcm
        from service_seeker.testing.twilio_loopback_router import create_twilio_loopback_router

        pcm_2 = await load_dtmf_audio(KeypadEntry("2"), sample_rate=8000)
        detected = [
            detect_dtmf_in_pcm(pcm_2[i : i + FRAME_BYTES_PCM16])
            for i in range(0, len(pcm_2) - FRAME_BYTES_PCM16, FRAME_BYTES_PCM16)
        ]
        digits = [d[0] for d in detected if d is not None]
        assert "2" in digits

        app = FastAPI()
        app.include_router(create_twilio_loopback_router())
        client = TestClient(app)

        r1 = client.post("/test-cc/incoming", data={"CallSid": "CA_LOOP_1"})
        assert r1.status_code == 200
        assert '<Gather input="dtmf"' in r1.text

        r2 = client.post("/test-cc/ivr-choice", data={"CallSid": "CA_LOOP_1", "Digits": "2"})
        assert r2.status_code == 200
        assert "Please hold while we connect you" in r2.text

        r3 = client.post("/test-cc/human-pickup", data={"CallSid": "CA_LOOP_1"})
        assert r3.status_code == 200
        assert "this is Sarah from NBN technical support" in r3.text

        r4 = client.post(
            "/test-cc/human-reply",
            data={"CallSid": "CA_LOOP_1", "SpeechResult": "Checking ticket INC98765"},
        )
        assert r4.status_code == 200
        assert "NBN 4 4 5 5" in r4.text

        r5 = client.post(
            "/test-cc/human-goodbye",
            data={"CallSid": "CA_LOOP_1", "SpeechResult": "Thanks, confirmed NBN 4455, goodbye"},
        )
        assert r5.status_code == 200
        assert "<Hangup/>" in r5.text

        telem = client.get("/test-cc/telemetry").json()
        assert telem["digits_received"] == ["2"]
        assert len(telem["speech_results"]) == 2

    def test_websocket_rejects_bad_token_and_missing_start_and_completed_without_summary_fails(
        self,
    ) -> None:
        from starlette.websockets import WebSocketDisconnect

        settings = Settings(
            public_base_url="https://your-vps.example.com/service-seeker",
            sip_username="",
            sip_password="",
        )
        manager = SessionManager(settings=settings)
        session = ManagedSession(
            CaseBrief(
                session_id="sess_wh_sec",
                channel=ChannelType.VOICE,
                target="+61132200",
                company_name="Telstra",
                routing_goal="Support",
                resolution_goal="Fix NBN",
            )
        )
        session.set_state(SessionState.IN_CONVERSATION, detail="Human answered")
        manager._sessions[session.brief.session_id] = session

        pipeline_calls: list[dict[str, Any]] = []

        async def _fake_pipeline_runner(**kwargs: Any) -> None:
            pipeline_calls.append(kwargs)

        app = FastAPI()
        app.include_router(
            create_voice_router(
                session_manager=manager,
                settings=settings,
                pipeline_runner=_fake_pipeline_runner,
            )
        )
        client = TestClient(app)

        # Bad token -> rejected before pipeline runs
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/sess_wh_sec?token=wrong-token") as ws:
                ws.send_json({"event": "start", "start": {"streamSid": "MZ1"}})
                ws.receive_text()
        assert pipeline_calls == []

        # Valid token but never sends event=="start" -> rejected before pipeline runs
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/sess_wh_sec?token={session.ws_token}") as ws:
                for _ in range(5):
                    ws.send_json({"event": "connected"})
                ws.receive_text()
        assert pipeline_calls == []

        # Completed callback without outcome_summary must mark FAILED, not RESOLVED
        cb_resp = client.post(
            f"/status-callback/sess_wh_sec?token={session.ws_token}",
            data={"CallStatus": "completed", "CallSid": "CA999"},
        )
        assert cb_resp.status_code == 200
        assert session.status.state == SessionState.FAILED
        assert session.status.error_message is not None
