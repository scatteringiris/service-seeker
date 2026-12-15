"""Unit tests for always-on stereo WAV call recording and JSON transcript sidecars."""

import json
import wave

import numpy as np

from service_seeker.channels.voice.pipeline import (
    _StereoCallRecorder,
    _write_recording_files,
)
from service_seeker.core.models import CaseBrief
from service_seeker.core.session_manager import ManagedSession


def test_stereo_call_recorder_and_wav_export(tmp_path) -> None:
    recorder = _StereoCallRecorder(sample_rate=8000)
    remote_pcm = (np.ones(800, dtype=np.int16) * 1200).tobytes()
    agent_pcm = (np.ones(800, dtype=np.int16) * -2400).tobytes()
    recorder.add_remote(remote_pcm, 8000)
    recorder.add_agent(agent_pcm, 8000)

    assert recorder.has_audio()
    stereo = recorder.render_stereo_pcm()
    assert len(stereo) >= 800 * 4

    brief = CaseBrief(
        target="+61285038000",
        company_name="Sean Test IVR",
        routing_goal="Press 1",
        resolution_goal="Verify recording",
    )
    session = ManagedSession(brief)
    session.add_transcript("remote_automation", "Welcome to the test IVR.")

    wav_path = _write_recording_files(session, str(tmp_path), stereo, 8000, 2)
    assert wav_path is not None and wav_path.is_file()
    assert session.status.recording_path == str(wav_path)

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 8000
        assert wf.getnframes() >= 800
        raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
        assert int(np.max(np.abs(arr[:, 0]))) == 1200
        assert int(np.max(np.abs(arr[:, 1]))) == 2400

    json_path = wav_path.with_suffix(".json")
    assert json_path.is_file()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["recording_path"] == str(wav_path)
    assert saved["transcript"][0]["text"] == "Welcome to the test IVR."


def test_stereo_call_recorder_bursty_24khz_agent_chunks_never_overwrite() -> None:
    """OpenAI Realtime streams 24kHz TTS faster than real-time; chunks must append contiguously."""
    recorder = _StereoCallRecorder(sample_rate=8000)
    # 5 consecutive 0.5s bursts (12,000 samples @ 24kHz = 4,000 samples @ 8kHz each)
    for idx in range(1, 6):
        burst = (np.ones(12000, dtype=np.int16) * (idx * 1000)).tobytes()
        recorder.add_agent(burst, 24000)

    stereo = recorder.render_stereo_pcm()
    arr = np.frombuffer(stereo, dtype=np.int16).reshape(-1, 2)
    assert len(arr) == 5 * 4000
    for idx in range(1, 6):
        segment = arr[(idx - 1) * 4000 : idx * 4000, 1]
        assert int(segment[0]) == idx * 1000
        assert int(segment[-1]) == idx * 1000


async def test_hold_classifier_uses_gemini_decisions_and_falls_back(monkeypatch) -> None:
    from service_seeker.channels.voice import pipeline as pl

    called: dict[str, object] = {}

    async def _fake_decisions(
        text: str,
        *,
        api_key: str,
        model: str = "gemini-decision-1",
        resolution_goal: str = "",
        mid_call_hold: bool = False,
        timeout: float = 4.0,
    ) -> str:
        called["text"] = text
        called["model"] = model
        called["resolution_goal"] = resolution_goal
        called["mid_call_hold"] = mid_call_hold
        return "hold_announcement"

    monkeypatch.setattr(pl, "classify_ambiguous_utterance_with_decisions_api", _fake_decisions)
    verdict = await pl.classify_ambiguous_utterance_with_llm(
        "Did you know you can use our app?",
        api_key="",
        gemini_api_key="test-gemini-key",
        resolution_goal="Check roaming price",
        mid_call_hold=True,
    )
    assert verdict == "hold_announcement"
    assert called["model"] == "gemini-decision-1"
    assert called["resolution_goal"] == "Check roaming price"
    assert called["mid_call_hold"] is True

    # If Decisions API errors and no OpenAI key is set, fail open to human_agent
    async def _boom(*_args, **_kwargs) -> str:
        raise RuntimeError("network error")

    monkeypatch.setattr(pl, "classify_ambiguous_utterance_with_decisions_api", _boom)
    fallback_verdict = await pl.classify_ambiguous_utterance_with_llm(
        "Hello?",
        api_key="",
        gemini_api_key="test-gemini-key",
    )
    assert fallback_verdict == "human_agent"


def test_telstra_human_pickup_patterns_match_in_0ms() -> None:
    from service_seeker.core.loop_detector import classify_hold_utterance_heuristic

    assert (
        classify_hold_utterance_heuristic(
            "Welcome to Telstra. My name is Monita. How can I assist you?"
        )
        == "human_agent"
    )
    assert (
        classify_hold_utterance_heuristic(
            "Welcome to Dentram. My name is Mamata. How can I assist you?"
        )
        == "human_agent"
    )
    assert classify_hold_utterance_heuristic("Am I audible?") == "human_agent"


async def test_decisions_api_parses_verdicts_and_sends_context() -> None:
    import httpx

    from service_seeker.channels.voice.pipeline import (
        classify_ambiguous_utterance_with_decisions_api,
    )

    seen_requests: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append(
            {
                "api_key": request.headers.get("x-goog-api-key"),
                "body": body,
            }
        )
        choice = "hold_announcement"
        if "press 2" in body["input"].lower():
            choice = "ivr_menu"
        elif "hello" in body["input"].lower():
            choice = "human_agent"
        return httpx.Response(200, json={"answers": {"verdict": {"choice": choice}}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        v1 = await classify_ambiguous_utterance_with_decisions_api(
            "Download our mobile app today.",
            api_key="gem-test-key",
            resolution_goal="Check roaming price",
            mid_call_hold=True,
            http_client=client,
        )
        v2 = await classify_ambiguous_utterance_with_decisions_api(
            "Press 2 for support.",
            api_key="gem-test-key",
            http_client=client,
        )
        v3 = await classify_ambiguous_utterance_with_decisions_api(
            "Hello, can you hear me?",
            api_key="gem-test-key",
            http_client=client,
        )

    assert v1 == "hold_announcement"
    assert v2 == "ivr_menu"
    assert v3 == "human_agent"
    assert seen_requests[0]["api_key"] == "gem-test-key"
    first_input = str(seen_requests[0]["body"]["input"])  # type: ignore[index]
    assert "Check roaming price" in first_input
    assert "Mid-call hold" in first_input


async def test_hold_classifier_gemini_timeout_triggers_openai_fallback_and_closes_client(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    import httpx

    from service_seeker.channels.voice import pipeline as pl

    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Gemini timeout")

    closed_clients: list[bool] = []
    seen_kwargs: list[dict[str, object]] = []

    class _FakeAsyncOpenAI:
        def __init__(self, **_kwargs: object) -> None:
            pass

        async def __aenter__(self) -> "_FakeAsyncOpenAI":
            return self

        async def __aexit__(self, *_args: object) -> None:
            closed_clients.append(True)

        @property
        def chat(self) -> object:
            async def _create(**kwargs: object) -> object:
                seen_kwargs.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="hold_announcement"))]
                )

            return SimpleNamespace(completions=SimpleNamespace(create=_create))

    monkeypatch.setattr(pl, "AsyncOpenAI", _FakeAsyncOpenAI)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as http:
        verdict = await pl.classify_ambiguous_utterance_with_llm(
            "Enjoy these hit songs while you wait.",
            api_key="sk-test",
            model="gpt-5-nano",
            gemini_api_key="gem-key",
            http_client=http,
        )

    assert verdict == "hold_announcement"
    assert closed_clients == [True]
    assert seen_kwargs[0]["reasoning_effort"] == "minimal"


async def test_run_max_hold_watchdog_fails_session_on_queue_exceeded() -> None:
    import asyncio
    from datetime import timedelta

    from pipecat.frames.frames import EndFrame

    from service_seeker.channels.voice.pipeline import _run_max_hold_watchdog
    from service_seeker.core.models import SessionState, utc_now

    brief = CaseBrief(
        target="+611300123456",
        company_name="Example Telco",
        routing_goal="Support",
        resolution_goal="Check status",
        max_hold_minutes=1,
    )
    session = ManagedSession(brief)
    session.set_state(SessionState.WAITING_IN_QUEUE, detail="On hold")
    session.status.queue_started_at = utc_now() - timedelta(seconds=62)

    queued_frames: list[object] = []

    class _FakeTask:
        async def queue_frame(self, frame: object) -> None:
            queued_frames.append(frame)

    await asyncio.wait_for(
        _run_max_hold_watchdog(session, _FakeTask(), check_interval=0.01),  # type: ignore[arg-type]
        timeout=1.0,
    )
    assert session.status.state == SessionState.FAILED
    assert session.status.error_message is not None
    assert "max_hold_minutes" in session.status.error_message
    assert any(isinstance(frame, EndFrame) for frame in queued_frames)


async def test_voice_output_gate_processor_drops_audio_in_queue_and_passes_in_conversation() -> (
    None
):
    from pipecat.frames.frames import TTSAudioRawFrame
    from pipecat.processors.frame_processor import FrameDirection

    from service_seeker.channels.voice.pipeline import _VoiceOutputGateProcessor
    from service_seeker.core.models import SessionState

    session = ManagedSession(
        CaseBrief(
            target="+611300123456",
            company_name="Example Telco",
            routing_goal="Support",
            resolution_goal="Check status",
        )
    )
    gate = _VoiceOutputGateProcessor(session=session)
    pushed: list[object] = []

    async def _fake_push(
        frame: object, _direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        pushed.append(frame)

    gate.push_frame = _fake_push  # type: ignore[method-assign]
    audio_frame = TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=8000, num_channels=1)

    session.set_state(SessionState.WAITING_IN_QUEUE)
    await gate.process_frame(audio_frame, FrameDirection.DOWNSTREAM)
    assert pushed == []

    session.set_state(SessionState.IN_CONVERSATION)
    await gate.process_frame(audio_frame, FrameDirection.DOWNSTREAM)
    assert len(pushed) == 1


def test_stereo_call_recorder_write_stereo_wav_matches_render_and_sets_0600_perms(
    tmp_path,
) -> None:
    import stat

    from service_seeker.channels.voice.pipeline import _write_recorder_files

    recorder = _StereoCallRecorder(sample_rate=8000)
    remote_pcm = (np.arange(1200, dtype=np.int16) * 10).tobytes()
    agent_pcm = (np.arange(1600, dtype=np.int16) * -5).tobytes()
    recorder.add_remote(remote_pcm, 8000)
    recorder.add_agent(agent_pcm, 8000)

    expected_pcm = recorder.render_stereo_pcm()
    streamed_wav = tmp_path / "streamed.wav"
    written = recorder.write_stereo_wav(streamed_wav, block_secs=0.05)
    assert written == len(expected_pcm)
    with wave.open(str(streamed_wav), "rb") as wf:
        assert wf.readframes(wf.getnframes()) == expected_pcm
    assert stat.S_IMODE(streamed_wav.stat().st_mode) == 0o600

    rec_dir = tmp_path / "private_recs"
    session = ManagedSession(
        CaseBrief(
            target="+61285038000",
            company_name="Example Telco",
            routing_goal="Support",
            resolution_goal="Check line",
        )
    )
    saved_wav = _write_recorder_files(session, str(rec_dir), recorder)
    assert saved_wav is not None and saved_wav.is_file()
    saved_json = saved_wav.with_suffix(".json")
    assert saved_json.is_file()
    assert stat.S_IMODE(rec_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(saved_wav.stat().st_mode) == 0o600
    assert stat.S_IMODE(saved_json.stat().st_mode) == 0o600
