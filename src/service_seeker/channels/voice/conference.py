"""3-way local RTP/WebSocket conference bridge for bringing the owner onto a live call.

Architecture:
- Wraps the representative's WebSocket (local AussieBB SIP `InProcessServerWebSocket`,
  Twilio outbound `WebSocket`, or synthetic E2E) transparently with `ConferenceBridgeWebSocket`.
- When inactive (normal call): zero-overhead pass-through.
- When `conference_owner` is invoked:
  1. Dials the owner's mobile via Twilio from the assistant's Twilio number (`+61485...`).
  2. Plays a short private whisper + Press-1 `<Gather>` screen so voicemail can never be
     bridged into the rep's call and the owner knows who is on the line before joining.
  3. On Press-1, Twilio connects `/twilio/owner-leg-ws/{session_id}` into the bridge:
     - Rep <-> Owner audio flows bidirectionally with near-zero latency.
     - Imogen is 100% muted (both `_VoiceOutputGateProcessor` and bridge-level drop) and
       Realtime `turn_detection` is paused, while Whisper STT + Stereo Recorder capture both sides.
  4. When the owner hangs up, the bridge detaches cleanly (rep stays connected), transcribes
     the owner's audio track, injects the conference delta transcript into OpenAI Realtime,
     and hands control back to Imogen seamlessly.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import secrets
import time
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger
from openai import AsyncOpenAI
from starlette.websockets import WebSocketDisconnect, WebSocketState

from service_seeker.config import Settings

# Precomputed ITU-T G.711 mu-law -> linear PCM16 lookup table (256 entries)
_MULAW_DECODE_TABLE: np.ndarray | None = None


def _get_mulaw_decode_table() -> np.ndarray:
    global _MULAW_DECODE_TABLE
    if _MULAW_DECODE_TABLE is None:
        idx = np.arange(256, dtype=np.int32)
        u = ~idx & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        pcm = np.where(sign != 0, -sample, sample).astype(np.int16)
        _MULAW_DECODE_TABLE = pcm
    return _MULAW_DECODE_TABLE


def mulaw_to_pcm16(mulaw_bytes: bytes) -> np.ndarray:
    """Decode 8-bit G.711 mu-law bytes to int16 PCM array."""
    if not mulaw_bytes:
        return np.empty(0, dtype=np.int16)
    table = _get_mulaw_decode_table()
    arr = np.frombuffer(mulaw_bytes, dtype=np.uint8)
    return table[arr]


def pcm16_to_mulaw(pcm: np.ndarray) -> bytes:
    """Encode int16 PCM array to 8-bit G.711 mu-law bytes."""
    if pcm.size == 0:
        return b""
    samples = pcm.astype(np.int32)
    sign = np.where(samples < 0, 0x80, 0x00)
    mag = np.minimum(np.abs(samples), 32635) + 0x84

    # Find highest set bit position in [7..14]
    exp = np.zeros_like(mag)
    for bit in range(7, 15):
        exp = np.where(mag >= (1 << bit), bit - 7, exp)
    mantissa = (mag >> (exp + 3)) & 0x0F
    ulaw = (~(sign | (exp << 4) | mantissa)) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


def mix_mulaw_frames(frame_a: bytes, frame_b: bytes) -> bytes:
    """Mix two G.711 mu-law frames in linear PCM16 with int16 clipping."""
    if not frame_b:
        return frame_a
    if not frame_a:
        return frame_b
    a = mulaw_to_pcm16(frame_a).astype(np.int32)
    b = mulaw_to_pcm16(frame_b).astype(np.int32)
    n = max(len(a), len(b))
    out = np.zeros(n, dtype=np.int32)
    out[: len(a)] += a
    out[: len(b)] += b
    clipped = np.clip(out, -32768, 32767).astype(np.int16)
    return pcm16_to_mulaw(clipped)


@dataclass
class OwnerConferenceState:
    """Tracks an active or pending owner conference bridge on a voice session."""

    conference_token: str = field(default_factory=lambda: secrets.token_urlsafe(24))
    reason: str = ""
    company_name: str = ""
    private_payment: bool = False
    owner_call_sid: str = ""
    owner_joined: asyncio.Event = field(default_factory=asyncio.Event)
    owner_left: asyncio.Event = field(default_factory=asyncio.Event)
    owner_declined: asyncio.Event = field(default_factory=asyncio.Event)
    on_owner_joined: Callable[[], Awaitable[None]] | None = None
    on_owner_left: Callable[[str], Awaitable[None]] | None = None


_DTMF_FREQS: dict[str, tuple[float, float]] = {
    "1": (697.0, 1209.0),
    "2": (697.0, 1336.0),
    "3": (697.0, 1477.0),
    "A": (697.0, 1633.0),
    "4": (770.0, 1209.0),
    "5": (770.0, 1336.0),
    "6": (770.0, 1477.0),
    "B": (770.0, 1633.0),
    "7": (852.0, 1209.0),
    "8": (852.0, 1336.0),
    "9": (852.0, 1477.0),
    "C": (852.0, 1633.0),
    "*": (941.0, 1209.0),
    "0": (941.0, 1336.0),
    "#": (941.0, 1477.0),
    "D": (941.0, 1633.0),
}


def generate_dtmf_mulaw_frames(digit: str) -> list[bytes]:
    """Synthesize carrier-grade 8kHz G.711 mu-law in-band DTMF (120ms tone + 40ms silence)."""
    freqs = _DTMF_FREQS.get(digit.upper())
    if freqs is None:
        return []
    f_low, f_high = freqs
    sample_rate = 8000
    tone_samples = int(0.12 * sample_rate)
    silence_samples = int(0.04 * sample_rate)
    t = np.arange(tone_samples, dtype=np.float64) / sample_rate
    wave_sig = 0.5 * (np.sin(2.0 * np.pi * f_low * t) + np.sin(2.0 * np.pi * f_high * t))
    pcm = np.concatenate(
        [
            (wave_sig * 11000.0).astype(np.int16),
            np.zeros(silence_samples, dtype=np.int16),
        ]
    )
    mulaw = pcm16_to_mulaw(pcm)
    return [mulaw[i : i + 160] for i in range(0, len(mulaw), 160)]


def generate_au_ringback_frames() -> list[bytes]:
    """Generate one full 3.0s cycle of soft Australian ringback tone (20ms G.711 mu-law frames).

    AU cadence: 0.4s ON, 0.2s OFF, 0.4s ON, 2.0s OFF (400 Hz + 425 Hz at gentle volume).
    """
    sample_rate = 8000
    total_samples = int(3.0 * sample_rate)
    t = np.arange(total_samples, dtype=np.float64) / sample_rate
    tone = 0.5 * (np.sin(2.0 * np.pi * 400.0 * t) + np.sin(2.0 * np.pi * 425.0 * t))
    envelope = np.zeros(total_samples, dtype=np.float64)
    # 0.0-0.4s ON, 0.6-1.0s ON
    envelope[0 : int(0.4 * sample_rate)] = 1.0
    envelope[int(0.6 * sample_rate) : int(1.0 * sample_rate)] = 1.0
    pcm = (tone * envelope * 1800.0).astype(np.int16)
    mulaw = pcm16_to_mulaw(pcm)
    return [mulaw[i : i + 160] for i in range(0, len(mulaw), 160)]


_AU_RINGBACK_FRAMES: list[bytes] | None = None


def _get_au_ringback_frames() -> list[bytes]:
    global _AU_RINGBACK_FRAMES
    if _AU_RINGBACK_FRAMES is None:
        _AU_RINGBACK_FRAMES = generate_au_ringback_frames()
    return _AU_RINGBACK_FRAMES


class ConferenceBridgeWebSocket:
    """Transparent Twilio Media Streams WebSocket proxy supporting 3-way owner conferencing.

    Implements the FastAPI/Starlette WebSocket methods used by Pipecat's
    `FastAPIWebsocketTransport`.
    """

    _JITTER_PRIME_BYTES = 320  # 40ms pre-fill cushion at 8kHz mu-law
    _MAX_BUF_BYTES = 1600  # 200ms hard cap to avoid runaway drift

    def __init__(
        self,
        rep_ws: Any,
        *,
        rep_stream_sid: str,
        recorder: Any | None = None,
    ) -> None:
        self._rep_ws = rep_ws
        self._rep_stream_sid = rep_stream_sid
        self._recorder = recorder
        self._owner_ws: Any | None = None
        self._owner_stream_sid: str = ""
        self._owner_pump_task: asyncio.Task[None] | None = None
        self._ringback_task: asyncio.Task[None] | None = None
        self._owner_mulaw_buf = bytearray()
        self._owner_buf_primed: bool = False
        self._owner_pcm_log: list[np.ndarray] = []
        self._last_ai_media_mono: float = 0.0
        self._rep_send_lock = asyncio.Lock()
        self._owner_send_lock = asyncio.Lock()
        self.owner_active: bool = False
        self.private_mode: bool = False

    def start_ringback(self, *, delay_secs: float = 2.5) -> None:
        """Play a gentle AU ringback tone to the rep while waiting for the owner to pick up."""
        if self._ringback_task is not None and not self._ringback_task.done():
            return
        self._ringback_task = asyncio.create_task(self._ringback_loop(delay_secs=delay_secs))

    async def stop_ringback(self) -> None:
        """Stop the ringback tone immediately."""
        task = self._ringback_task
        self._ringback_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _ringback_loop(self, *, delay_secs: float = 2.5) -> None:
        try:
            if delay_secs > 0:
                await asyncio.sleep(delay_secs)
            frames = _get_au_ringback_frames()
            idx = 0
            while not self.owner_active:
                # Hold off ringback while Imogen is actively sending TTS audio so frames never interleave
                if (time.monotonic() - self._last_ai_media_mono) < 1.2:
                    await asyncio.sleep(0.05)
                    continue
                frame = frames[idx % len(frames)]
                idx += 1
                msg = json.dumps(
                    {
                        "event": "media",
                        "streamSid": self._rep_stream_sid,
                        "media": {"payload": base64.b64encode(frame).decode("ascii")},
                    }
                )
                async with self._rep_send_lock:
                    with contextlib.suppress(Exception):
                        await self._rep_ws.send_text(msg)
                if self._recorder is not None:
                    with contextlib.suppress(Exception):
                        self._recorder.add_agent(mulaw_to_pcm16(frame).tobytes(), 8000)
                await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            pass

    @property
    def client_state(self) -> WebSocketState:
        return getattr(self._rep_ws, "client_state", WebSocketState.CONNECTED)

    @property
    def application_state(self) -> WebSocketState:
        return getattr(self._rep_ws, "application_state", WebSocketState.CONNECTED)

    async def accept(self) -> None:
        await self._rep_ws.accept()

    async def attach_owner(
        self,
        owner_ws: Any,
        owner_stream_sid: str,
        *,
        on_disconnect: Callable[[], Awaitable[None]] | None = None,
        private_mode: bool = False,
    ) -> None:
        """Attach the owner's Twilio Media Stream WebSocket into the live 3-way mix."""
        await self.stop_ringback()
        self._owner_ws = owner_ws
        self._owner_stream_sid = owner_stream_sid
        self._owner_mulaw_buf.clear()
        self._owner_buf_primed = False
        self._owner_pcm_log.clear()
        self.private_mode = private_mode
        self.owner_active = True
        self._owner_pump_task = asyncio.create_task(
            self._pump_owner_to_rep(owner_ws, on_disconnect=on_disconnect)
        )

    async def _pump_owner_to_rep(
        self,
        owner_ws: Any,
        *,
        on_disconnect: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        try:
            while self.owner_active:
                msg = await owner_ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    data = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue
                event = data.get("event")
                if event == "stop":
                    break
                if event == "dtmf":
                    # Forward owner keypad presses (e.g. PCI phone payment IVR) silently
                    # to the rep leg without ever logging the digit.
                    digit = str((data.get("dtmf") or {}).get("digit") or "").strip().upper()
                    if digit and len(digit) == 1 and digit in _DTMF_FREQS:
                        # Local SIP bridge (`MZ_SIP_*` / InProcessServerWebSocket) consumes
                        # `dtmf_out` for RFC 2833; Twilio PSTN Media Streams require in-band
                        # mu-law `media` frames.
                        use_dtmf_out = self._rep_stream_sid.startswith("MZ_SIP_") or (
                            type(self._rep_ws).__name__ == "InProcessServerWebSocket"
                        )
                        if use_dtmf_out:
                            dtmf_fwd = json.dumps(
                                {
                                    "event": "dtmf_out",
                                    "streamSid": self._rep_stream_sid,
                                    "digits": digit,
                                }
                            )
                            async with self._rep_send_lock:
                                with contextlib.suppress(Exception):
                                    await self._rep_ws.send_text(dtmf_fwd)
                        else:
                            for frame in generate_dtmf_mulaw_frames(digit):
                                media_fwd = json.dumps(
                                    {
                                        "event": "media",
                                        "streamSid": self._rep_stream_sid,
                                        "media": {
                                            "payload": base64.b64encode(frame).decode("ascii")
                                        },
                                    }
                                )
                                async with self._rep_send_lock:
                                    with contextlib.suppress(Exception):
                                        await self._rep_ws.send_text(media_fwd)
                    continue
                if event == "media":
                    payload = (data.get("media") or {}).get("payload", "")
                    if not payload:
                        continue
                    if not self.private_mode:
                        try:
                            mulaw_bytes = base64.b64decode(payload)
                        except Exception:
                            continue
                        # 1. Buffer in byte-level FIFO with 40ms jitter cushion for smooth mixing
                        #    into Pipecat (Stereo Recorder + Whisper STT) & append to owner STT log
                        self._owner_mulaw_buf.extend(mulaw_bytes)
                        if len(self._owner_mulaw_buf) > self._MAX_BUF_BYTES:
                            del self._owner_mulaw_buf[
                                : len(self._owner_mulaw_buf) - self._MAX_BUF_BYTES
                            ]
                        if (
                            not self._owner_buf_primed
                            and len(self._owner_mulaw_buf) >= self._JITTER_PRIME_BYTES
                        ):
                            self._owner_buf_primed = True
                        self._owner_pcm_log.append(mulaw_to_pcm16(mulaw_bytes))
                    # 2. Forward directly to Rep's WebSocket immediately
                    fwd = json.dumps(
                        {
                            "event": "media",
                            "streamSid": self._rep_stream_sid,
                            "media": {"payload": payload},
                        }
                    )
                    async with self._rep_send_lock:
                        with contextlib.suppress(Exception):
                            await self._rep_ws.send_text(fwd)
        except Exception as exc:
            logger.debug(f"[Conference] Owner pump ended: {exc}")
        finally:
            self.owner_active = False
            self.private_mode = False
            self._owner_ws = None
            self._owner_stream_sid = ""
            if on_disconnect is not None:
                with contextlib.suppress(Exception):
                    await on_disconnect()

    async def detach_owner(self) -> None:
        """Detach the owner leg cleanly while keeping the representative leg alive."""
        await self.stop_ringback()
        self.owner_active = False
        self.private_mode = False
        owner_ws = self._owner_ws
        self._owner_ws = None
        self._owner_stream_sid = ""
        if self._owner_pump_task is not None and not self._owner_pump_task.done():
            self._owner_pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._owner_pump_task
        self._owner_pump_task = None
        if owner_ws is not None:
            with contextlib.suppress(Exception):
                await owner_ws.close(code=1000)

    def get_owner_wav_bytes(self) -> bytes:
        """Return an 8 kHz mono 16-bit WAV containing everything the owner said."""
        if not self._owner_pcm_log:
            return b""
        pcm = np.concatenate(self._owner_pcm_log)
        if pcm.size == 0 or int(np.max(np.abs(pcm))) < 120:
            return b""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()

    async def transcribe_owner_audio(
        self,
        *,
        openai_client: AsyncOpenAI,
        model: str = "gpt-4o-mini-transcribe",
        timeout: float = 10.0,
    ) -> str:
        """Transcribe the owner's recorded audio track from the conference."""
        wav_bytes = self.get_owner_wav_bytes()
        if not wav_bytes:
            return ""
        try:
            resp = await asyncio.wait_for(
                openai_client.audio.transcriptions.create(
                    model=model,
                    file=("owner_conference.wav", wav_bytes, "audio/wav"),
                ),
                timeout=timeout,
            )
            return str(getattr(resp, "text", "") or "").strip()
        except Exception as exc:
            logger.warning(f"[Conference] Owner audio transcription failed: {exc}")
            return ""

    async def receive(self) -> dict[str, Any]:
        msg = await self._rep_ws.receive()
        if not self.owner_active or msg.get("type") != "websocket.receive":
            return msg
        raw_text = msg.get("text")
        if not raw_text:
            return msg
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError:
            return msg
        if data.get("event") != "media":
            return msg
        payload = (data.get("media") or {}).get("payload", "")
        if not payload:
            return msg

        # 1. Forward Rep's raw audio immediately to Owner
        owner_ws = self._owner_ws
        if owner_ws is not None and self._owner_stream_sid:
            fwd = json.dumps(
                {
                    "event": "media",
                    "streamSid": self._owner_stream_sid,
                    "media": {"payload": payload},
                }
            )
            async with self._owner_send_lock:
                with contextlib.suppress(Exception):
                    await owner_ws.send_text(fwd)

        # 2. In PCI/private payment mode, feed pure mu-law silence to Pipecat so neither
        #    owner nor representative audio reaches LLMs, Whisper STT, or the WAV recording.
        if self.private_mode:
            try:
                need = len(base64.b64decode(payload))
            except Exception:
                need = 160
            data["media"]["payload"] = base64.b64encode(b"\xff" * max(1, need)).decode("ascii")
            return {"type": "websocket.receive", "text": json.dumps(data)}

        # 3. Mix Rep + Owner audio for Pipecat (Stereo Recorder + Whisper STT) via 40ms FIFO
        if self._owner_buf_primed and self._owner_mulaw_buf:
            try:
                rep_mulaw = base64.b64decode(payload)
                need = len(rep_mulaw)
                if len(self._owner_mulaw_buf) >= need:
                    owner_chunk = bytes(self._owner_mulaw_buf[:need])
                    del self._owner_mulaw_buf[:need]
                else:
                    owner_chunk = bytes(self._owner_mulaw_buf) + b"\xff" * (
                        need - len(self._owner_mulaw_buf)
                    )
                    self._owner_mulaw_buf.clear()
                    self._owner_buf_primed = False
                mixed = mix_mulaw_frames(rep_mulaw, owner_chunk)
                data["media"]["payload"] = base64.b64encode(mixed).decode("ascii")
                return {"type": "websocket.receive", "text": json.dumps(data)}
            except Exception:
                return msg
        return msg

    async def receive_text(self) -> str:
        msg = await self.receive()
        if msg.get("type") == "websocket.disconnect":
            raise WebSocketDisconnect(code=int(msg.get("code", 1000)))
        return str(msg.get("text", ""))

    async def iter_text(self) -> AsyncIterator[str]:
        while True:
            msg = await self.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"] is not None:
                yield str(msg["text"])

    async def send_text(self, data: str) -> None:
        # Belt-and-suspenders mute: never send Imogen's TTS media frames while owner is live
        if '"media"' in data:
            try:
                parsed = json.loads(data)
                if parsed.get("event") == "media":
                    if self.owner_active:
                        return
                    self._last_ai_media_mono = time.monotonic()
            except json.JSONDecodeError:
                pass
        async with self._rep_send_lock:
            await self._rep_ws.send_text(data)

    async def send_bytes(self, data: bytes) -> None:
        if self.owner_active:
            return
        async with self._rep_send_lock:
            await self._rep_ws.send_bytes(data)

    async def close(self, code: int = 1000) -> None:
        await self.detach_owner()
        await self._rep_ws.close(code=code)


async def dial_owner_via_twilio(
    *,
    settings: Settings,
    owner_phone: str,
    session_id: str,
    conference_token: str,
    timeout_secs: int = 25,
) -> str:
    """Place an outbound Twilio call to the owner's mobile with whisper + Press-1 screen."""
    from twilio.rest import Client as TwilioClient

    if not settings.twilio_account_sid or not settings.twilio_phone_number:
        raise RuntimeError("Twilio credentials and TWILIO_PHONE_NUMBER are required to dial owner.")

    if settings.twilio_api_key_sid and settings.twilio_api_key_secret:
        client = TwilioClient(
            settings.twilio_api_key_sid,
            settings.twilio_api_key_secret,
            settings.twilio_account_sid,
            region=settings.twilio_region or None,
            edge=settings.twilio_edge or None,
        )
    elif settings.twilio_auth_token:
        client = TwilioClient(
            settings.twilio_account_sid,
            settings.twilio_auth_token,
            region=settings.twilio_region or None,
            edge=settings.twilio_edge or None,
        )
    else:
        raise RuntimeError("No Twilio auth token or API key configured.")

    pub_base = settings.public_base_url.rstrip("/")
    twiml_url = f"{pub_base}/twilio/owner-conference-twiml/{session_id}?token={conference_token}"
    status_url = f"{pub_base}/twilio/owner-conference-status/{session_id}?token={conference_token}"

    def _create() -> str:
        call = client.calls.create(
            to=owner_phone,
            from_=settings.twilio_phone_number,
            url=twiml_url,
            method="POST",
            status_callback=status_url,
            status_callback_event=["completed", "busy", "no-answer", "failed", "canceled"],
            timeout=timeout_secs,
        )
        return str(call.sid)

    return await asyncio.to_thread(_create)


async def hangup_twilio_call(*, settings: Settings, call_sid: str) -> None:
    """Actively terminate a Twilio call leg (e.g. owner conference leg on timeout or rep hangup)."""
    if not call_sid or call_sid.startswith("CA_OWNER_SYNTHETIC") or not settings.twilio_account_sid:
        return
    from twilio.rest import Client as TwilioClient

    if settings.twilio_api_key_sid and settings.twilio_api_key_secret:
        client = TwilioClient(
            settings.twilio_api_key_sid,
            settings.twilio_api_key_secret,
            settings.twilio_account_sid,
            region=settings.twilio_region or None,
            edge=settings.twilio_edge or None,
        )
    elif settings.twilio_auth_token:
        client = TwilioClient(
            settings.twilio_account_sid,
            settings.twilio_auth_token,
            region=settings.twilio_region or None,
            edge=settings.twilio_edge or None,
        )
    else:
        return

    def _end() -> None:
        client.calls(call_sid).update(status="completed")

    try:
        await asyncio.to_thread(_end)
    except Exception as exc:
        logger.debug(f"[Conference] Twilio hangup for {call_sid} returned: {exc}")
