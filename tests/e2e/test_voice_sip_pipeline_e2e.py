"""Hermetic E2E tests for Local SIP -> InProcessMediaWebSocket -> Pipecat voice pipeline.

Exercises real UDP loopback SIP signaling + RTP media, `VoiceChannelDriver` Local SIP
orchestration, `SIP 180 Ringing` media pre-warming, `_OutputJitterBufferProcessor`,
`_AudioTapProcessor` / `_StereoCallRecorder`, SIP UDP NAT keepalive (`\\r\\n\\r\\n`),
remote `SIP BYE` teardown, and RTP-loss in-dialog `OPTIONS` -> `481` teardown without
external API or carrier calls.
"""

from __future__ import annotations

import asyncio
import math
import socket
import struct
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from service_seeker.channels.voice.driver import VoiceChannelDriver
from service_seeker.channels.voice.pipeline import (
    _AudioTapProcessor,
    _build_recording_stem,
    _OutputJitterBufferProcessor,
    _save_recorder_artifacts,
    _StereoCallRecorder,
)
from service_seeker.channels.voice.sip_bridge import (
    SipCallSession,
    build_rtp_packet,
    parse_sdp_remote_rtp,
    parse_sip_message,
    strip_rtp_header,
)
from service_seeker.core.models import (
    CaseBrief,
    ChannelType,
    SessionState,
)
from service_seeker.core.session_manager import ManagedSession, SessionManager

from .conftest import make_e2e_settings


def _generate_sine_pcm16(freq_hz: float, duration_secs: float, sample_rate: int = 8000) -> bytes:
    """Generate a 16-bit signed mono PCM sine wave."""
    n_samples = int(sample_rate * duration_secs)
    samples = [
        int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n_samples)
    ]
    return struct.pack(f"<{n_samples}h", *samples)


class _ResponderAudioProcessor(FrameProcessor):
    """Deterministic in-pipeline responder that speaks one TTS burst after hearing real remote audio."""

    def __init__(self, reply_pcm_8k: bytes, session: ManagedSession) -> None:
        super().__init__()
        self._reply_pcm = reply_pcm_8k
        self._session = session
        self._replied = False
        self.received_nonzero_audio = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InputAudioRawFrame):
            arr = np.frombuffer(frame.audio, dtype=np.int16)
            if arr.size > 0 and int(np.max(np.abs(arr))) > 200:
                self.received_nonzero_audio = True
                if not self._replied:
                    self._replied = True
                    self._session.set_state(
                        SessionState.IN_CONVERSATION,
                        detail="Far-end audio detected",
                    )
                    self._session.add_transcript("remote_human", "Hi, Acme Plumbing speaking.")
                    self._session.add_transcript("agent", "Hi, confirming our Tuesday booking.")
                    self._session.status.outcome_summary = (
                        "Tuesday booking confirmed with Acme Plumbing."
                    )
                    await self.push_frame(TTSStartedFrame())
                    # Push in 20ms chunks (320 bytes @ 8kHz PCM16) to exercise jitter buffer
                    for offset in range(0, len(self._reply_pcm), 320):
                        chunk = self._reply_pcm[offset : offset + 320]
                        await self.push_frame(
                            TTSAudioRawFrame(audio=chunk, sample_rate=8000, num_channels=1)
                        )
                    await self.push_frame(TTSStoppedFrame())
        await self.push_frame(frame, direction)


def _make_hermetic_pipeline_runner(
    *,
    pipeline_started: asyncio.Event,
    responder_holder: list[_ResponderAudioProcessor],
) -> Any:
    """Build a real Pipecat pipeline runner backed by `FastAPIWebsocketTransport` + jitter buffer."""

    async def _runner(
        *,
        websocket: Any,
        session: ManagedSession,
        settings: Any,
        stream_sid: str,
        call_sid: str,
    ) -> None:
        pipeline_started.set()
        recorder = _StereoCallRecorder(sample_rate=8000)
        serializer = TwilioFrameSerializer(
            stream_sid=stream_sid,
            call_sid=call_sid,
            params=TwilioFrameSerializer.InputParams(
                auto_hang_up=False,
            ),
        )
        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                serializer=serializer,
            ),
        )
        responder = _ResponderAudioProcessor(
            _generate_sine_pcm16(660.0, 0.24, sample_rate=8000),
            session,
        )
        responder_holder.append(responder)
        remote_tap = _AudioTapProcessor(recorder, side="remote")
        jitter_buf = _OutputJitterBufferProcessor(delay_ms=60.0)
        agent_tap = _AudioTapProcessor(recorder, side="agent")

        pipeline = Pipeline(
            [
                transport.input(),
                remote_tap,
                responder,
                jitter_buf,
                agent_tap,
                transport.output(),
            ]
        )
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=8000,
                audio_out_sample_rate=8000,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
            idle_timeout_secs=None,
        )

        @transport.event_handler("on_client_disconnected")
        async def _on_disconnect(_transport: Any, _client: Any) -> None:
            await task.cancel()

        runner = PipelineRunner(handle_sigint=False)
        try:
            await runner.run(task)
        finally:
            if recorder.has_audio() and settings.recordings_dir:
                _save_recorder_artifacts(
                    Path(settings.recordings_dir),
                    _build_recording_stem(session),
                    session.status,
                    recorder,
                )

    return _runner


@pytest.mark.asyncio
async def test_local_sip_ringing_prewarm_audio_bridge_and_remote_bye_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full Local SIP E2E: 180 Ringing pre-warm -> 200 OK -> bidirectional RTP -> CRLF keepalive -> remote BYE -> stereo WAV."""
    sbc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sbc_sock.bind(("127.0.0.1", 0))
    sbc_sock.setblocking(False)
    sbc_port = sbc_sock.getsockname()[1]

    rtp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rtp_sock.bind(("127.0.0.1", 0))
    rtp_sock.setblocking(False)
    rtp_port = rtp_sock.getsockname()[1]

    monkeypatch.setattr(SipCallSession, "SIP_KEEPALIVE_INTERVAL_SECS", 0.08)
    monkeypatch.setattr(SipCallSession, "RTP_INACTIVITY_PROBE_SECS", 5.0)

    settings = make_e2e_settings(
        tmp_path,
        sip_registrar="127.0.0.1",
        sip_port=sbc_port,
        sip_username="testuser",
        sip_password="secret",
        sip_caller_id="+61280001111",
    )
    pipeline_started = asyncio.Event()
    responder_holder: list[_ResponderAudioProcessor] = []
    driver = VoiceChannelDriver(
        settings=settings,
        pipeline_runner=_make_hermetic_pipeline_runner(
            pipeline_started=pipeline_started,
            responder_holder=responder_holder,
        ),
    )
    session_manager = SessionManager()
    session_manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name="Acme Plumbing",
        target="+61285038000",
        carrier="sip_bridge",
        caller_name="Alex Customer",
        routing_goal="Speak with reception",
        resolution_goal="Confirm Tuesday booking",
        disclose_ai=False,
    )

    loop = asyncio.get_running_loop()
    prewarm_observed_before_200 = False
    saw_keepalive = False
    saw_bye_200 = False
    outbound_rtp_packets_received = 0

    async def _mock_sbc_and_rtp() -> None:
        nonlocal prewarm_observed_before_200, saw_keepalive, saw_bye_200
        nonlocal outbound_rtp_packets_received

        raw_inv, client_addr = await loop.sock_recvfrom(sbc_sock, 4096)
        inv = parse_sip_message(raw_inv)
        assert inv.method == "INVITE"
        call_id = inv.header("call-id")
        client_rtp_ip, client_rtp_port, _ = parse_sdp_remote_rtp(inv.body)

        # 1. Send SIP 180 Ringing -> verify media pipeline pre-warms BEFORE 200 OK
        ring_180 = (
            "SIP/2.0 180 Ringing\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=e2esrv1\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, ring_180, client_addr)
        await asyncio.wait_for(pipeline_started.wait(), timeout=3.0)
        prewarm_observed_before_200 = True

        # 2. Send SIP 200 OK pointing RTP to our local mock RTP socket
        sdp = (
            "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\n"
            f"t=0 0\r\nm=audio {rtp_port} RTP/AVP 0 101\r\n"
            "a=rtpmap:0 PCMU/8000\r\na=rtpmap:101 telephone-event/8000\r\n"
        )
        ok_200 = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=e2esrv1\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            f"Contact: <sip:0285038000@127.0.0.1:{sbc_port}>\r\n"
            "Content-Type: application/sdp\r\n"
            f"Content-Length: {len(sdp)}\r\n\r\n{sdp}"
        ).encode()
        await loop.sock_sendto(sbc_sock, ok_200, client_addr)

        # Wait for ACK
        for _ in range(5):
            raw_ack, _ = await loop.sock_recvfrom(sbc_sock, 4096)
            if parse_sip_message(raw_ack).method == "ACK":
                break

        # 3. Stream 15 packets (300ms) of non-silent PCMU RTP into SipCallSession
        #    (0x10 encodes a strong non-zero μ-law amplitude)
        for i in range(15):
            pkt = build_rtp_packet(
                payload_type=0,
                seq=100 + i,
                timestamp=160 * i,
                ssrc=0x12345678,
                payload=bytes([0x10 if (j % 2 == 0) else 0x90 for j in range(160)]),
            )
            await loop.sock_sendto(rtp_sock, pkt, (client_rtp_ip, client_rtp_port))
            await asyncio.sleep(0.02)

        # 4. Collect outbound RTP packets from SipCallSession (after jitter buffer releases)
        deadline = loop.time() + 1.5
        while loop.time() < deadline and outbound_rtp_packets_received < 12:
            try:
                raw_rtp, _ = await asyncio.wait_for(
                    loop.sock_recvfrom(rtp_sock, 2048),
                    timeout=0.1,
                )
                parsed = strip_rtp_header(raw_rtp)
                if parsed is not None and parsed[0] == 0:
                    outbound_rtp_packets_received += 1
            except TimeoutError:
                pass

        # 5. Wait for at least one CRLF NAT keepalive on the SIP signaling socket
        ka_deadline = loop.time() + 1.0
        while loop.time() < ka_deadline:
            try:
                raw_ka, _ = await asyncio.wait_for(
                    loop.sock_recvfrom(sbc_sock, 4096),
                    timeout=0.15,
                )
                if raw_ka == b"\r\n\r\n":
                    saw_keepalive = True
                    break
            except TimeoutError:
                pass

        # 6. Send remote SIP BYE (far-end hangup) and expect 200 OK
        bye_req = (
            f"BYE sip:testuser@127.0.0.1:{client_addr[1]} SIP/2.0\r\n"
            f"Via: SIP/2.0/UDP 127.0.0.1:{sbc_port};branch=z9hG4bKbye1\r\n"
            "From: <sip:0285038000@127.0.0.1>;tag=e2esrv1\r\n"
            f"To: {inv.header('from')}\r\n"
            f"Call-ID: {call_id}\r\n"
            "CSeq: 2 BYE\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, bye_req, client_addr)

        bye_deadline = loop.time() + 1.5
        while loop.time() < bye_deadline:
            try:
                raw_resp, _ = await asyncio.wait_for(
                    loop.sock_recvfrom(sbc_sock, 4096),
                    timeout=0.2,
                )
                if not raw_resp.strip():
                    continue
                resp_msg = parse_sip_message(raw_resp)
                if resp_msg.is_response and resp_msg.status_code == 200:
                    saw_bye_200 = True
                    break
            except TimeoutError:
                pass

    try:
        sbc_task = asyncio.create_task(_mock_sbc_and_rtp())
        session = await session_manager.create_and_start_session(brief)

        await asyncio.wait_for(sbc_task, timeout=6.0)
        # Wait for VoiceChannelDriver + pipeline teardown (and WAV flush) to complete
        pipeline_task = session.driver_context.get("local_pipeline_task")
        if pipeline_task is not None:
            await asyncio.wait_for(pipeline_task, timeout=3.0)
        for _ in range(40):
            if session.status.state == SessionState.RESOLVED:
                break
            await asyncio.sleep(0.05)

        assert prewarm_observed_before_200 is True
        assert saw_keepalive is True
        assert saw_bye_200 is True
        assert outbound_rtp_packets_received >= 12
        assert responder_holder and responder_holder[0].received_nonzero_audio is True
        assert session.status.state == SessionState.RESOLVED

        # Verify stereo 8kHz WAV recording was written with non-zero audio on BOTH channels
        wav_files = list((tmp_path / "service-seeker" / "recordings").glob("*.wav"))
        assert len(wav_files) == 1
        with wave.open(str(wav_files[0]), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getframerate() == 8000
            frames = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)
        assert int(np.max(np.abs(frames[:, 0]))) > 200  # Left: remote RTP
        assert int(np.max(np.abs(frames[:, 1]))) > 200  # Right: jitter-buffered agent TTS
    finally:
        if driver._queue_watcher_task is not None and not driver._queue_watcher_task.done():
            driver._queue_watcher_task.cancel()
        sbc_sock.close()
        rtp_sock.close()


@pytest.mark.asyncio
async def test_local_sip_rtp_loss_options_481_teardown_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full Local SIP E2E: dropped BYE + dead RTP triggers in-dialog OPTIONS -> 481 -> clean session teardown."""
    sbc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sbc_sock.bind(("127.0.0.1", 0))
    sbc_sock.setblocking(False)
    sbc_port = sbc_sock.getsockname()[1]

    monkeypatch.setattr(SipCallSession, "SIP_KEEPALIVE_INTERVAL_SECS", 10.0)
    monkeypatch.setattr(SipCallSession, "RTP_INACTIVITY_PROBE_SECS", 0.15)
    monkeypatch.setattr(SipCallSession, "RTP_LIVENESS_TIMEOUT_SECS", 0.3)

    settings = make_e2e_settings(
        tmp_path,
        sip_registrar="127.0.0.1",
        sip_port=sbc_port,
        sip_username="testuser",
        sip_password="secret",
    )
    pipeline_started = asyncio.Event()
    responder_holder: list[_ResponderAudioProcessor] = []
    driver = VoiceChannelDriver(
        settings=settings,
        pipeline_runner=_make_hermetic_pipeline_runner(
            pipeline_started=pipeline_started,
            responder_holder=responder_holder,
        ),
    )
    session_manager = SessionManager()
    session_manager.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name="Silent Disconnect Co",
        target="+61285038001",
        carrier="sip_bridge",
        caller_name="Alex Customer",
        routing_goal="Speak with reception",
        resolution_goal="Check order status",
        disclose_ai=False,
    )

    loop = asyncio.get_running_loop()
    saw_options_probe = False

    async def _mock_sbc() -> None:
        nonlocal saw_options_probe
        raw_inv, client_addr = await loop.sock_recvfrom(sbc_sock, 4096)
        inv = parse_sip_message(raw_inv)
        call_id = inv.header("call-id")
        sdp = (
            "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\n"
            "t=0 0\r\nm=audio 40002 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"
        )
        ok_200 = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038001@127.0.0.1>;tag=e2esrv2\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            f"Contact: <sip:0285038001@127.0.0.1:{sbc_port}>\r\n"
            "Content-Type: application/sdp\r\n"
            f"Content-Length: {len(sdp)}\r\n\r\n{sdp}"
        ).encode()
        await loop.sock_sendto(sbc_sock, ok_200, client_addr)

        # Wait for ACK, then send NO RTP and NO BYE; reply 481 to the in-dialog OPTIONS probe
        for _ in range(10):
            raw, addr = await loop.sock_recvfrom(sbc_sock, 4096)
            if not raw.strip():
                continue
            msg = parse_sip_message(raw)
            if msg.method == "ACK":
                continue
            if msg.method == "OPTIONS":
                saw_options_probe = True
                resp_481 = (
                    "SIP/2.0 481 Call/Transaction Does Not Exist\r\n"
                    f"Via: {msg.header('via')}\r\n"
                    f"From: {msg.header('from')}\r\n"
                    f"To: {msg.header('to')}\r\n"
                    f"Call-ID: {call_id}\r\n"
                    f"CSeq: {msg.header('cseq')}\r\n"
                    "Content-Length: 0\r\n\r\n"
                ).encode()
                await loop.sock_sendto(sbc_sock, resp_481, addr)
                return

    try:
        sbc_task = asyncio.create_task(_mock_sbc())
        session = await session_manager.create_and_start_session(brief)

        await asyncio.wait_for(sbc_task, timeout=4.0)
        await asyncio.wait_for(pipeline_started.wait(), timeout=2.0)
        for _ in range(40):
            if session.status.state in (SessionState.RESOLVED, SessionState.FAILED):
                break
            await asyncio.sleep(0.05)

        assert saw_options_probe is True
        assert session.status.state in (SessionState.RESOLVED, SessionState.FAILED)
        assert any("481" in (a.detail or "") for a in session.status.actions) or "481" in (
            session.status.error_message or ""
        )
    finally:
        if driver._queue_watcher_task is not None and not driver._queue_watcher_task.done():
            driver._queue_watcher_task.cancel()
        sbc_sock.close()
