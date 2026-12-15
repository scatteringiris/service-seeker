"""Full-duplex OpenAI Realtime-vs-Realtime Call Centre Agent Simulator.

Drives a persona-prompted `gpt-realtime-2.1` WebSocket (native 8kHz G.711 μ-law
`audio/pcmu` in & out) bridged directly to `service_seeker`'s `run_voice_pipeline`
via `InProcessWebSocketPair`. Supports true full-duplex barge-in, realistic pauses,
initial queue holds, mid-call holds with hold music/announcements, warm transfers
to a second rep voice, and rep-initiated hangup.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pipecat.audio.g711 as g711
import websockets
from loguru import logger
from openai import AsyncOpenAI

from service_seeker.channels.voice.pipeline import run_voice_pipeline
from service_seeker.channels.voice.sip_bridge import InProcessWebSocketPair
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, SessionState
from service_seeker.core.session_manager import ManagedSession

SAMPLE_RATE_8K = 8000
CHUNK_BYTES_ULAW = 160  # 20ms @ 8kHz μ-law
SILENCE_ULAW_20MS = b"\xff" * CHUNK_BYTES_ULAW


@dataclass
class RepPersona:
    """Configuration for a simulated LLM call-centre representative."""

    id: str
    company_name: str
    rep_name: str
    system_prompt: str
    voice: str = "coral"
    opening_cue: str = ""
    initial_hold_secs: float = 0.0
    initial_hold_announcement: str = (
        "Thank you for calling. All of our representatives are currently assisting other "
        "customers. Please stay on the line and we will be with you shortly."
    )
    speed: float = 1.0
    max_duration_secs: float = 95.0
    model: str = "gpt-realtime"


@dataclass
class SimCallResult:
    """Structured outcome of a full-duplex simulated voice call."""

    persona_id: str
    state: str
    elapsed_secs: float
    outcome_summary: str
    recording_path: str | None
    max_overlap_secs: float
    total_overlap_secs: float
    actions: list[tuple[str, str]] = field(default_factory=list)
    transcript: list[tuple[str, str]] = field(default_factory=list)
    rep_tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def synthesize_hold_music_ulaw(duration_secs: float, *, sample_rate: int = SAMPLE_RATE_8K) -> bytes:
    """Generate gentle soft-chord hold music as 8kHz G.711 μ-law bytes."""
    n_samples = max(CHUNK_BYTES_ULAW, int(duration_secs * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    # Soft warm chord progression (C major -> Am -> F -> G) at low volume
    chords = [
        (261.63, 329.63, 392.00),
        (220.00, 261.63, 329.63),
        (174.61, 220.00, 261.63),
        (196.00, 246.94, 293.66),
    ]
    signal = np.zeros(n_samples, dtype=np.float64)
    chord_len = max(1, int(2.0 * sample_rate))
    for i in range(0, n_samples, chord_len):
        end = min(n_samples, i + chord_len)
        freqs = chords[(i // chord_len) % len(chords)]
        seg_t = t[i:end]
        env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 0.5 * (seg_t - seg_t[0]))
        chord_wave = sum(np.sin(2.0 * math.pi * f * seg_t) for f in freqs) / len(freqs)
        signal[i:end] = 1800.0 * env * chord_wave
    pcm = signal.clip(-32767, 32767).astype(np.int16).tobytes()
    return g711.pcm_to_ulaw(pcm)


async def _synthesize_announcement_ulaw(text: str, *, api_key: str, voice: str = "alloy") -> bytes:
    """Synthesize a recorded IVR/hold announcement into 8kHz G.711 μ-law."""
    client = AsyncOpenAI(api_key=api_key)
    try:
        resp = await client.audio.speech.create(
            model="gpt-4o-mini-tts",
            voice=voice,  # type: ignore[arg-type]
            input=text,
            response_format="pcm",
        )
        pcm_24k = np.frombuffer(resp.content, dtype=np.int16)
        usable = (len(pcm_24k) // 3) * 3
        pcm_8k = (
            pcm_24k[:usable]
            .astype(np.float64)
            .reshape(-1, 3)
            .mean(axis=1)
            .clip(-32768, 32767)
            .astype(np.int16)
            .tobytes()
        )
        return g711.pcm_to_ulaw(pcm_8k)
    finally:
        await client.close()


def _build_rep_tools() -> list[dict[str, Any]]:
    """Tool schema exposed to the simulated call-centre representative."""
    return [
        {
            "type": "function",
            "name": "put_caller_on_hold",
            "description": (
                "Place the caller on hold with hold music for a few seconds while you check "
                "something, after first telling them you are putting them on hold."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "integer",
                        "description": "Duration of the hold in seconds (between 5 and 15).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "What you are checking while the caller is on hold.",
                    },
                },
                "required": ["seconds", "reason"],
            },
        },
        {
            "type": "function",
            "name": "transfer_to_rep",
            "description": (
                "Warm-transfer the caller to a second representative in another department "
                "after telling the caller you are transferring them."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "new_rep_name": {"type": "string"},
                    "new_department": {"type": "string"},
                    "new_voice": {
                        "type": "string",
                        "description": "Voice name (e.g. 'ash', 'marin', 'coral', 'sage').",
                    },
                    "handoff_notes": {
                        "type": "string",
                        "description": "Context and resolution details for the new representative.",
                    },
                },
                "required": ["new_rep_name", "new_department", "handoff_notes"],
            },
        },
        {
            "type": "function",
            "name": "hang_up",
            "description": "End the phone call after both sides have said goodbye.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                },
                "required": ["reason"],
            },
        },
    ]


def _analyze_stereo_overlap(wav_path: str | None) -> tuple[float, float]:
    """Return (max_continuous_overlap_secs, total_overlap_secs) from a stereo 8kHz WAV."""
    if not wav_path or not Path(wav_path).exists():
        return (0.0, 0.0)
    with wave.open(wav_path, "rb") as wf:
        if wf.getnchannels() != 2:
            return (0.0, 0.0)
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
    win = int(sr * 0.1)
    n_win = len(samples) // win
    if n_win == 0:
        return (0.0, 0.0)
    trimmed = samples[: n_win * win].reshape(n_win, win, 2).astype(np.float32)
    both = (np.sqrt(np.mean(trimmed[:, :, 0] ** 2, axis=1)) > 450.0) & (
        np.sqrt(np.mean(trimmed[:, :, 1] ** 2, axis=1)) > 450.0
    )
    max_run, cur = 0, 0
    for flag in both:
        cur = cur + 1 if flag else 0
        max_run = max(max_run, cur)
    return (round(max_run * 0.1, 2), round(float(np.sum(both) * 0.1), 2))


class RealtimeRepSimulator:
    """Full-duplex OpenAI Realtime call-centre representative bridged to Twilio Media Streams."""

    def __init__(
        self,
        *,
        persona: RepPersona,
        api_key: str,
        stream_sid: str,
        call_sid: str,
    ) -> None:
        self.persona = persona
        self.api_key = api_key
        self.stream_sid = stream_sid
        self.call_sid = call_sid
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self._outbound_ulaw = bytearray()
        self._stop_event = asyncio.Event()
        self._on_hold = False
        self._rep_ws: Any = None
        self._current_voice = persona.voice
        self._current_instructions = persona.system_prompt
        self._pending_transfer: tuple[str, str, str] | None = None
        self._transfer_event = asyncio.Event()

    def _build_session_update(
        self,
        *,
        instructions: str,
        voice: str,
        turn_detection_enabled: bool,
    ) -> dict[str, Any]:
        td: dict[str, Any] | None = (
            {
                "type": "semantic_vad",
                "eagerness": "auto",
                "create_response": True,
                "interrupt_response": True,
            }
            if turn_detection_enabled
            else None
        )
        return {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": instructions,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcmu"},
                        "turn_detection": td,
                    },
                    "output": {
                        "format": {"type": "audio/pcmu"},
                        "voice": voice,
                        "speed": self.persona.speed,
                    },
                },
                "tools": _build_rep_tools(),
                "tool_choice": "auto",
            },
        }

    def _enqueue_ulaw(self, data: bytes) -> None:
        self._outbound_ulaw.extend(data)

    async def _drain_outbound(self, max_wait: float = 6.0) -> None:
        deadline = time.monotonic() + max_wait
        while len(self._outbound_ulaw) > 0 and time.monotonic() < deadline:
            if self._stop_event.is_set():
                return
            await asyncio.sleep(0.05)

    async def _play_hold_segment(self, seconds: float, announcement: str = "") -> None:
        """Play hold music + optional recorded announcement into the outbound μ-law stream."""
        self._on_hold = True
        try:
            music_pre = synthesize_hold_music_ulaw(max(1.5, seconds * 0.35))
            self._enqueue_ulaw(music_pre)
            if announcement:
                ann_ulaw = await _synthesize_announcement_ulaw(
                    announcement, api_key=self.api_key, voice="alloy"
                )
                self._enqueue_ulaw(ann_ulaw)
            rem = max(1.5, seconds - (len(music_pre) / SAMPLE_RATE_8K))
            if announcement:
                rem = max(1.5, seconds * 0.35)
            self._enqueue_ulaw(synthesize_hold_music_ulaw(rem))
            await self._drain_outbound(max_wait=seconds + 8.0)
        finally:
            self._on_hold = False

    async def _handle_tool_call(self, call_id: str, name: str, raw_args: str) -> None:
        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError:
            args = {}
        self.tool_calls.append((name, args))
        logger.info(f"[RepSim:{self.persona.id}] Tool call {name}({args})")

        if name == "put_caller_on_hold":
            secs = max(5, min(15, int(args.get("seconds", 8))))
            reason = str(args.get("reason", "checking account"))
            await self._drain_outbound(max_wait=5.0)
            if self._rep_ws is not None:
                await self._rep_ws.send(
                    json.dumps(
                        self._build_session_update(
                            instructions=self.persona.system_prompt,
                            voice=self._current_voice,
                            turn_detection_enabled=False,
                        )
                    )
                )
            await self._play_hold_segment(
                float(secs),
                announcement=(
                    "Thank you for holding. Your call is important to us, please stay on the line."
                ),
            )
            if self._rep_ws is not None and not self._stop_event.is_set():
                await self._rep_ws.send(json.dumps({"type": "input_audio_buffer.clear"}))
                await self._rep_ws.send(
                    json.dumps(
                        self._build_session_update(
                            instructions=self.persona.system_prompt,
                            voice=self._current_voice,
                            turn_detection_enabled=True,
                        )
                    )
                )
                await self._rep_ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.create",
                            "item": {
                                "type": "function_call_output",
                                "call_id": call_id,
                                "output": json.dumps(
                                    {
                                        "status": "returned_from_hold",
                                        "held_seconds": secs,
                                        "reason": reason,
                                    }
                                ),
                            },
                        }
                    )
                )
                await self._rep_ws.send(
                    json.dumps(
                        {
                            "type": "response.create",
                            "response": {"output_modalities": ["audio"]},
                        }
                    )
                )
            return

        if name == "transfer_to_rep":
            new_name = str(args.get("new_rep_name", "Marcus"))
            new_dept = str(args.get("new_department", "Specialist Team"))
            new_voice = str(args.get("new_voice", "ash"))
            handoff_notes = str(args.get("handoff_notes", ""))
            await self._drain_outbound(max_wait=5.0)
            if self._rep_ws is not None:
                with contextlib.suppress(Exception):
                    await self._rep_ws.send(
                        json.dumps(
                            self._build_session_update(
                                instructions=self._current_instructions,
                                voice=self._current_voice,
                                turn_detection_enabled=False,
                            )
                        )
                    )
            await self._play_hold_segment(
                6.0,
                announcement="Please hold while we transfer your call to a specialist.",
            )
            new_instructions = (
                f"You are {new_name}, a live customer service representative in {new_dept} at "
                f"{self.persona.company_name}. You have just picked up a warm transfer.\n"
                f"Handoff context: {handoff_notes}\n\n"
                f"Background persona & facts:\n{self.persona.system_prompt}\n\n"
                "Greet the caller warmly by introducing yourself as a NEW representative "
                f"({new_name} from {new_dept}) and help complete their request concisely. "
                "Do NOT transfer again."
            )
            opening_cue = (
                f"You are {new_name} in {new_dept} at {self.persona.company_name}. You have just "
                f"picked up a warm transfer from {self.persona.rep_name}. Greet the caller warmly "
                f"by name ({new_name}) and let them know you're ready to help."
            )
            self._pending_transfer = (new_instructions, new_voice, opening_cue)
            self._transfer_event.set()
            if self._rep_ws is not None:
                with contextlib.suppress(Exception):
                    await self._rep_ws.close()
            return

        if name == "hang_up":
            if self._rep_ws is not None:
                with contextlib.suppress(Exception):
                    await self._rep_ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "function_call_output",
                                    "call_id": call_id,
                                    "output": json.dumps({"status": "hanging_up"}),
                                },
                            }
                        )
                    )
            await self._drain_outbound(max_wait=4.0)
            await asyncio.sleep(0.5)
            self._stop_event.set()

    async def run(self, client_ws: Any) -> None:
        """Bridge `client_ws` (Twilio Media Stream side) to the simulated Realtime rep."""
        await client_ws.send(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": self.stream_sid,
                    "start": {"streamSid": self.stream_sid, "callSid": self.call_sid},
                }
            )
        )

        async def _pump_to_agent() -> None:
            loop = asyncio.get_running_loop()
            next_tick = loop.time()
            while not self._stop_event.is_set():
                if len(self._outbound_ulaw) >= CHUNK_BYTES_ULAW:
                    chunk = bytes(self._outbound_ulaw[:CHUNK_BYTES_ULAW])
                    del self._outbound_ulaw[:CHUNK_BYTES_ULAW]
                elif len(self._outbound_ulaw) > 0:
                    chunk = bytes(self._outbound_ulaw) + b"\xff" * (
                        CHUNK_BYTES_ULAW - len(self._outbound_ulaw)
                    )
                    self._outbound_ulaw.clear()
                else:
                    chunk = SILENCE_ULAW_20MS
                try:
                    await client_ws.send(
                        json.dumps(
                            {
                                "event": "media",
                                "streamSid": self.stream_sid,
                                "media": {"payload": base64.b64encode(chunk).decode("ascii")},
                            }
                        )
                    )
                except Exception:
                    self._stop_event.set()
                    return
                next_tick += 0.02
                delay = next_tick - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)

        async def _timeout_guard() -> None:
            await asyncio.sleep(self.persona.max_duration_secs)
            self._stop_event.set()

        pump_task = asyncio.create_task(_pump_to_agent())
        timeout_task = asyncio.create_task(_timeout_guard())
        inbound_ulaw = bytearray()

        async def _agent_to_rep() -> None:
            try:
                async for raw_msg in client_ws:
                    if self._stop_event.is_set():
                        break
                    try:
                        data = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue
                    if data.get("event") == "media" and not self._on_hold:
                        payload = data.get("media", {}).get("payload", "")
                        if payload:
                            inbound_ulaw.extend(base64.b64decode(payload))
                    elif data.get("event") == "stop":
                        self._stop_event.set()
                        break
            except Exception:
                self._stop_event.set()

        a2r_task = asyncio.create_task(_agent_to_rep())

        try:
            # Optional initial queue hold before rep picks up
            if self.persona.initial_hold_secs > 0:
                await self._play_hold_segment(
                    self.persona.initial_hold_secs,
                    announcement=self.persona.initial_hold_announcement,
                )
            if self._stop_event.is_set():
                return

            uri = f"wss://api.openai.com/v1/realtime?model={self.persona.model}"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            next_opening = self.persona.opening_cue or (
                f"You have just answered an incoming customer call to "
                f"{self.persona.company_name}. Greet the caller naturally as "
                f"{self.persona.rep_name} and ask how you can help."
            )

            while not self._stop_event.is_set():
                self._transfer_event.clear()
                if self._pending_transfer is not None:
                    self._current_instructions, self._current_voice, next_opening = (
                        self._pending_transfer
                    )
                    self._pending_transfer = None
                    inbound_ulaw.clear()

                async with websockets.connect(uri, additional_headers=headers) as rep_ws:
                    self._rep_ws = rep_ws
                    await rep_ws.send(
                        json.dumps(
                            self._build_session_update(
                                instructions=self._current_instructions,
                                voice=self._current_voice,
                                turn_detection_enabled=True,
                            )
                        )
                    )

                    await rep_ws.send(
                        json.dumps(
                            {
                                "type": "conversation.item.create",
                                "item": {
                                    "type": "message",
                                    "role": "user",
                                    "content": [{"type": "input_text", "text": next_opening}],
                                },
                            }
                        )
                    )
                    await rep_ws.send(
                        json.dumps(
                            {
                                "type": "response.create",
                                "response": {"output_modalities": ["audio"]},
                            }
                        )
                    )

                    async def _pump_to_rep(ws: Any = rep_ws) -> None:
                        """Feed continuous 20ms μ-law audio (with silence fill) so rep VAD triggers."""
                        loop = asyncio.get_running_loop()
                        next_tick = loop.time()
                        while not self._stop_event.is_set() and not self._transfer_event.is_set():
                            if not self._on_hold:
                                if len(inbound_ulaw) >= CHUNK_BYTES_ULAW:
                                    chunk = bytes(inbound_ulaw[:CHUNK_BYTES_ULAW])
                                    del inbound_ulaw[:CHUNK_BYTES_ULAW]
                                elif len(inbound_ulaw) > 0:
                                    chunk = bytes(inbound_ulaw) + b"\xff" * (
                                        CHUNK_BYTES_ULAW - len(inbound_ulaw)
                                    )
                                    inbound_ulaw.clear()
                                else:
                                    chunk = SILENCE_ULAW_20MS
                                try:
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "input_audio_buffer.append",
                                                "audio": base64.b64encode(chunk).decode("ascii"),
                                            }
                                        )
                                    )
                                except Exception:
                                    return
                            else:
                                inbound_ulaw.clear()
                            next_tick += 0.02
                            delay = next_tick - loop.time()
                            if delay > 0:
                                await asyncio.sleep(delay)

                    async def _rep_to_agent(ws: Any = rep_ws) -> None:
                        try:
                            async for raw_evt in ws:
                                if self._stop_event.is_set() or self._transfer_event.is_set():
                                    break
                                evt = json.loads(raw_evt)
                                etype = evt.get("type", "")
                                if etype == "response.output_audio.delta":
                                    delta_b64 = evt.get("delta", "")
                                    if delta_b64 and not self._on_hold:
                                        self._enqueue_ulaw(base64.b64decode(delta_b64))
                                elif etype == "input_audio_buffer.speech_started":
                                    if not self._on_hold:
                                        self._outbound_ulaw.clear()
                                elif etype == "response.function_call_arguments.done":
                                    asyncio.create_task(
                                        self._handle_tool_call(
                                            call_id=str(evt.get("call_id", "")),
                                            name=str(evt.get("name", "")),
                                            raw_args=str(evt.get("arguments", "{}")),
                                        )
                                    )
                                elif etype == "error":
                                    logger.warning(
                                        f"[RepSim:{self.persona.id}] Realtime error: {evt}"
                                    )
                        except Exception:
                            if not self._transfer_event.is_set():
                                self._stop_event.set()

                    p2r = asyncio.create_task(_pump_to_rep())
                    r2a = asyncio.create_task(_rep_to_agent())
                    stop_wait = asyncio.create_task(self._stop_event.wait())
                    xfer_wait = asyncio.create_task(self._transfer_event.wait())
                    await asyncio.wait({stop_wait, xfer_wait}, return_when=asyncio.FIRST_COMPLETED)
                    for t in (p2r, r2a, stop_wait, xfer_wait):
                        if not t.done():
                            t.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await t
                    self._rep_ws = None
                    if not self._transfer_event.is_set():
                        break
        finally:
            self._stop_event.set()
            for t in (a2r_task, pump_task, timeout_task):
                if not t.done():
                    t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t
            with contextlib.suppress(Exception):
                await client_ws.send(json.dumps({"event": "stop", "streamSid": self.stream_sid}))
            with contextlib.suppress(Exception):
                await client_ws.close()


async def run_simulated_call(
    *,
    persona: RepPersona,
    brief: CaseBrief,
    settings: Settings,
    initial_state: SessionState = SessionState.WAITING_IN_QUEUE,
    driver_context_overrides: dict[str, Any] | None = None,
) -> SimCallResult:
    """Run a full-duplex simulated call between `service-seeker` and `RealtimeRepSimulator`."""
    session = ManagedSession(brief)
    session.set_state(initial_state, f"Simulated call: {persona.id}")
    if driver_context_overrides:
        session.driver_context.update(driver_context_overrides)

    ws_pair = InProcessWebSocketPair()
    stream_sid = f"MZ_sim_{persona.id[:8]}"
    call_sid = f"CA_sim_{persona.id[:10]}"
    sim = RealtimeRepSimulator(
        persona=persona,
        api_key=settings.openai_api_key,
        stream_sid=stream_sid,
        call_sid=call_sid,
    )

    t0 = time.monotonic()

    async def _run_agent() -> None:
        try:
            await run_voice_pipeline(
                websocket=ws_pair.server,
                session=session,
                settings=settings,
                stream_sid=stream_sid,
                call_sid=call_sid,
            )
        finally:
            sim._stop_event.set()

    await asyncio.gather(_run_agent(), sim.run(ws_pair.client))
    elapsed = round(time.monotonic() - t0, 1)
    max_ov, tot_ov = _analyze_stereo_overlap(session.status.recording_path)

    return SimCallResult(
        persona_id=persona.id,
        state=session.status.state.value,
        elapsed_secs=elapsed,
        outcome_summary=session.status.outcome_summary or "",
        recording_path=session.status.recording_path,
        max_overlap_secs=max_ov,
        total_overlap_secs=tot_ov,
        actions=[(a.action_type, a.detail) for a in session.status.actions],
        transcript=[
            (t.speaker, t.text) for t in session.status.transcript if not t.metadata.get("filtered")
        ],
        rep_tool_calls=list(sim.tool_calls),
    )
