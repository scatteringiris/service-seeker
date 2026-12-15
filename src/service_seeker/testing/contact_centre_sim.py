"""Real-audio Twilio Media Stream Contact Centre Simulator with Goertzel DTMF detector."""

import asyncio
import base64
import io
import json
import math
import time
import wave
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pipecat.audio.g711 as g711
import websockets
from openai import AsyncOpenAI
from pipecat.audio.utils import create_file_resampler

SAMPLE_RATE_8K = 8000
FRAME_DURATION_SECS = 0.020
FRAME_BYTES_ULAW = 160  # 20ms at 8000 Hz, 1 byte per sample
FRAME_BYTES_PCM16 = 320  # 20ms at 8000 Hz, 2 bytes per sample

_SILENCE_PCM_320 = b"\x00" * FRAME_BYTES_PCM16
_SILENCE_ULAW_160 = g711.pcm_to_ulaw(_SILENCE_PCM_320)

_DTMF_ROWS: tuple[float, ...] = (697.0, 770.0, 852.0, 941.0)
_DTMF_COLS: tuple[float, ...] = (1209.0, 1336.0, 1477.0, 1633.0)
_DTMF_KEYPAD: dict[tuple[float, float], str] = {
    (697.0, 1209.0): "1",
    (697.0, 1336.0): "2",
    (697.0, 1477.0): "3",
    (697.0, 1633.0): "A",
    (770.0, 1209.0): "4",
    (770.0, 1336.0): "5",
    (770.0, 1477.0): "6",
    (770.0, 1633.0): "B",
    (852.0, 1209.0): "7",
    (852.0, 1336.0): "8",
    (852.0, 1477.0): "9",
    (852.0, 1633.0): "C",
    (941.0, 1209.0): "*",
    (941.0, 1336.0): "0",
    (941.0, 1477.0): "#",
    (941.0, 1633.0): "D",
}


@dataclass
class DetectedDTMF:
    """Physical DTMF tone detected via Goertzel frequency analysis on incoming 8kHz μ-law audio."""

    digit: str
    detected_at: float
    row_hz: float
    col_hz: float
    power_ratio: float


@dataclass
class BotAudioTurn:
    """A contiguous spoken audio response received from the service-seeker voice pipeline."""

    turn_index: int
    first_audio_at: float
    last_audio_at: float
    pcm_8k: bytes = field(repr=False)
    transcript: str = ""

    @property
    def duration_secs(self) -> float:
        """Return the duration of the spoken audio in seconds."""
        return len(self.pcm_8k) / (SAMPLE_RATE_8K * 2)


def goertzel_power(
    samples: np.ndarray, target_freq: float, sample_rate: int = SAMPLE_RATE_8K
) -> float:
    """Compute the Goertzel spectral power at `target_freq` for a 1-D float64 sample array."""
    n = len(samples)
    if n == 0:
        return 0.0
    omega = (2.0 * math.pi * target_freq) / sample_rate
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = float(x) + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(0.0, power / (n * n))


def detect_dtmf_in_pcm(
    pcm_bytes: bytes,
    sample_rate: int = SAMPLE_RATE_8K,
) -> tuple[str, float, float, float] | None:
    """Run Goertzel analysis on 16-bit PCM to detect physical ITU-T Q.23 DTMF dual tones.

    Returns:
        `(digit, row_hz, col_hz, power_ratio)` if a valid DTMF dual-tone is present, else `None`.
    """
    if len(pcm_bytes) < 160:
        return None
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64)
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms < 900.0:
        return None

    # Apply a Hann window to suppress spectral leakage
    windowed = samples * np.hanning(len(samples))
    total_energy = float(np.mean(windowed * windowed))
    if total_energy <= 1e-6:
        return None

    row_powers = [(freq, goertzel_power(windowed, freq, sample_rate)) for freq in _DTMF_ROWS]
    col_powers = [(freq, goertzel_power(windowed, freq, sample_rate)) for freq in _DTMF_COLS]

    row_powers.sort(key=lambda item: item[1], reverse=True)
    col_powers.sort(key=lambda item: item[1], reverse=True)

    best_row_freq, best_row_power = row_powers[0]
    second_row_power = row_powers[1][1]
    best_col_freq, best_col_power = col_powers[0]
    second_col_power = col_powers[1][1]

    if best_row_power < 3.5 * max(second_row_power, 1.0):
        return None
    if best_col_power < 3.5 * max(second_col_power, 1.0):
        return None

    # Check that the two dominant tones carry a large fraction of the total windowed energy
    dual_tone_ratio = (2.0 * (best_row_power + best_col_power)) / total_energy
    if dual_tone_ratio < 0.45:
        return None

    digit = _DTMF_KEYPAD.get((best_row_freq, best_col_freq))
    if digit is None:
        return None
    return digit, best_row_freq, best_col_freq, dual_tone_ratio


async def synthesize_tts_ulaw(
    text: str,
    *,
    api_key: str,
    voice: str = "nova",
    model: str = "tts-1",
) -> bytes:
    """Synthesize spoken audio with OpenAI TTS (24kHz PCM) and convert to 8kHz G.711 μ-law."""
    client = AsyncOpenAI(api_key=api_key)
    response = await client.audio.speech.create(
        model=model,
        voice=voice,  # type: ignore[arg-type]
        input=text,
        response_format="pcm",
    )
    pcm_24k = response.content
    resampler = create_file_resampler()
    pcm_8k = await resampler.resample(pcm_24k, 24000, SAMPLE_RATE_8K)
    return g711.pcm_to_ulaw(pcm_8k)


def generate_hold_music_ulaw(duration_secs: float = 3.0) -> bytes:
    """Generate soft instrumental hold-music chords in 8kHz G.711 μ-law."""
    n_samples = int(SAMPLE_RATE_8K * duration_secs)
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE_8K
    # Gentle low-amplitude ambient chord (C3 + G3) with slow tremolo
    envelope = 0.5 * (1.0 - np.cos(2.0 * math.pi * t / max(duration_secs, 0.1)))
    signal = envelope * (
        550.0 * np.sin(2.0 * math.pi * 130.81 * t) + 450.0 * np.sin(2.0 * math.pi * 196.00 * t)
    )
    pcm_int16 = np.clip(signal, -32767, 32767).astype(np.int16).tobytes()
    return g711.pcm_to_ulaw(pcm_int16)


def generate_silence_ulaw(duration_secs: float) -> bytes:
    """Generate 8kHz G.711 μ-law silence of `duration_secs`."""
    n_frames = max(1, int(round(duration_secs / FRAME_DURATION_SECS)))
    return _SILENCE_ULAW_160 * n_frames


def pcm_8k_to_wav_bytes(pcm_8k: bytes) -> bytes:
    """Wrap raw 8kHz 16-bit mono PCM bytes in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_8K)
        wf.writeframes(pcm_8k)
    return buf.getvalue()


async def transcribe_pcm_8k(
    pcm_8k: bytes,
    *,
    api_key: str,
    model: str = "gpt-transcribe",
) -> str:
    """Transcribe an 8kHz 16-bit mono PCM audio buffer using OpenAI STT."""
    if not pcm_8k:
        return ""
    wav_bytes = pcm_8k_to_wav_bytes(pcm_8k)
    client = AsyncOpenAI(api_key=api_key)
    audio_file = io.BytesIO(wav_bytes)
    audio_file.name = "bot_turn.wav"
    result = await client.audio.transcriptions.create(
        model=model,
        file=audio_file,
    )
    return (result.text or "").strip()


@dataclass
class _OutboundClip:
    ulaw_bytes: bytes
    label: str
    done_event: asyncio.Event = field(default_factory=asyncio.Event)
    finished_at: float = 0.0


class TwilioContactCentreSimulator:
    """Full-duplex Twilio Media Stream WebSocket simulator with Goertzel DTMF & speech capture."""

    def __init__(
        self,
        *,
        ws_url: str,
        ws_token: str,
        stream_sid: str = "MZ_E2E_SIM_001",
        call_sid: str = "CA_E2E_SIM_001",
    ) -> None:
        self.ws_url = ws_url
        self.ws_token = ws_token
        self.stream_sid = stream_sid
        self.call_sid = call_sid

        self.detected_dtmf: list[DetectedDTMF] = []
        self.bot_turns: list[BotAudioTurn] = []

        self._ws: Any = None
        self._closed = False
        self._clip_queue: asyncio.Queue[_OutboundClip] = asyncio.Queue()
        self._dtmf_event = asyncio.Event()
        self._bot_turn_event = asyncio.Event()
        self._tx_task: asyncio.Task[None] | None = None
        self._rx_task: asyncio.Task[None] | None = None

        # Active bot speech accumulation state
        self._active_bot_pcm = bytearray()
        self._active_bot_first_at: float = 0.0
        self._active_bot_last_at: float = 0.0
        self._call_start_monotonic: float = 0.0
        self._recorded_tx_pcm: bytearray = bytearray()
        self._recorded_rx_events: list[tuple[int, bytes]] = []  # (sample_offset, pcm_8k_bytes)

    async def connect(self) -> None:
        """Connect to `/ws/{session_id}` and send Twilio `connected` + `start` events."""
        self._ws = await websockets.connect(self.ws_url, ping_interval=20, ping_timeout=20)
        connected_msg = {
            "event": "connected",
            "protocol": "Call",
            "version": "1.0.0",
        }
        start_msg = {
            "event": "start",
            "sequenceNumber": "1",
            "start": {
                "streamSid": self.stream_sid,
                "accountSid": "AC_SIMULATOR",
                "callSid": self.call_sid,
                "tracks": ["inbound"],
                "customParameters": {
                    "token": self.ws_token,
                    "call_sid": self.call_sid,
                },
                "mediaFormat": {
                    "encoding": "audio/x-mulaw",
                    "sampleRate": SAMPLE_RATE_8K,
                    "channels": 1,
                },
            },
            "streamSid": self.stream_sid,
        }
        await self._ws.send(json.dumps(connected_msg))
        await self._ws.send(json.dumps(start_msg))

        self._call_start_monotonic = time.monotonic()
        self._tx_task = asyncio.create_task(self._tx_loop())
        self._rx_task = asyncio.create_task(self._rx_loop())

    def export_recording_wav(self, output_path: str) -> str:
        """Mix the simulator's TX (Contact Centre) and RX (Service Seeker Bot) tracks into a mono 8kHz WAV."""
        tx_samples = np.frombuffer(bytes(self._recorded_tx_pcm), dtype=np.int16).astype(np.int32)
        total_len = len(tx_samples)
        for offset, pcm_bytes in self._recorded_rx_events:
            rx_arr = np.frombuffer(pcm_bytes, dtype=np.int16)
            total_len = max(total_len, offset + len(rx_arr))

        mix = np.zeros(total_len, dtype=np.int32)
        if len(tx_samples) > 0:
            mix[: len(tx_samples)] += tx_samples
        for offset, pcm_bytes in self._recorded_rx_events:
            rx_arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.int32)
            end = offset + len(rx_arr)
            mix[offset:end] += rx_arr

        clipped = np.clip(mix, -32768, 32767).astype(np.int16)
        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE_8K)
            wf.writeframes(clipped.tobytes())
        return output_path

    async def close(self) -> None:
        """Stop background loops and close the WebSocket."""
        self._closed = True
        for task in (self._tx_task, self._rx_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass

    async def stream_ulaw(self, ulaw_bytes: bytes, *, label: str = "") -> float:
        """Queue an 8kHz μ-law audio clip for real-time 20ms streaming and return finish timestamp."""
        clip = _OutboundClip(ulaw_bytes=ulaw_bytes, label=label)
        await self._clip_queue.put(clip)
        await clip.done_event.wait()
        return clip.finished_at

    async def wait_for_dtmf(self, expected_digit: str, *, timeout: float = 15.0) -> DetectedDTMF:
        """Wait until the Goertzel detector identifies `expected_digit` in incoming audio."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for item in self.detected_dtmf:
                if item.digit == expected_digit:
                    return item
            self._dtmf_event.clear()
            remaining = max(0.05, deadline - time.monotonic())
            try:
                await asyncio.wait_for(self._dtmf_event.wait(), timeout=min(0.25, remaining))
            except TimeoutError:
                pass
        raise TimeoutError(
            f"Timed out after {timeout:.1f}s waiting for physical DTMF {expected_digit!r} "
            f"(detected so far: {[d.digit for d in self.detected_dtmf]})"
        )

    async def wait_for_bot_turn(
        self,
        *,
        min_turn_count: int,
        timeout: float = 20.0,
    ) -> BotAudioTurn:
        """Wait until `len(self.bot_turns) >= min_turn_count` and return the latest turn."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if len(self.bot_turns) >= min_turn_count:
                return self.bot_turns[min_turn_count - 1]
            self._bot_turn_event.clear()
            remaining = max(0.05, deadline - time.monotonic())
            try:
                await asyncio.wait_for(self._bot_turn_event.wait(), timeout=min(0.25, remaining))
            except TimeoutError:
                pass
        raise TimeoutError(
            f"Timed out after {timeout:.1f}s waiting for bot speech turn #{min_turn_count} "
            f"(current count: {len(self.bot_turns)})"
        )

    def _maybe_finalize_active_bot_turn(self, now: float, *, force: bool = False) -> None:
        if not self._active_bot_pcm:
            return
        if not force and (now - self._active_bot_last_at) < 0.75:
            return
        # Require at least 160ms of non-DTMF voice energy to count as a spoken bot turn
        if len(self._active_bot_pcm) >= SAMPLE_RATE_8K * 2 * 0.16:
            turn = BotAudioTurn(
                turn_index=len(self.bot_turns) + 1,
                first_audio_at=self._active_bot_first_at,
                last_audio_at=self._active_bot_last_at,
                pcm_8k=bytes(self._active_bot_pcm),
            )
            self.bot_turns.append(turn)
            self._bot_turn_event.set()
        self._active_bot_pcm.clear()
        self._active_bot_first_at = 0.0
        self._active_bot_last_at = 0.0

    async def _tx_loop(self) -> None:
        """Continuously transmit 20ms (160-byte) 8kHz μ-law media packets at 50 packets/sec."""
        seq = 2
        chunk_num = 1
        start_clock = time.monotonic()
        active_clip: _OutboundClip | None = None
        clip_offset = 0

        while not self._closed:
            if active_clip is None:
                try:
                    active_clip = self._clip_queue.get_nowait()
                    clip_offset = 0
                except asyncio.QueueEmpty:
                    active_clip = None

            if active_clip is not None:
                end_offset = clip_offset + FRAME_BYTES_ULAW
                frame_bytes = active_clip.ulaw_bytes[clip_offset:end_offset]
                if len(frame_bytes) < FRAME_BYTES_ULAW:
                    frame_bytes = frame_bytes + _SILENCE_ULAW_160[len(frame_bytes) :]
                clip_offset = end_offset
                if clip_offset >= len(active_clip.ulaw_bytes):
                    active_clip.finished_at = time.monotonic()
                    active_clip.done_event.set()
                    active_clip = None
            else:
                frame_bytes = _SILENCE_ULAW_160

            ts_ms = int((chunk_num - 1) * 20)
            self._recorded_tx_pcm.extend(g711.ulaw_to_pcm(frame_bytes))
            payload_b64 = base64.b64encode(frame_bytes).decode("ascii")
            media_msg = {
                "event": "media",
                "sequenceNumber": str(seq),
                "media": {
                    "track": "inbound",
                    "chunk": str(chunk_num),
                    "timestamp": str(ts_ms),
                    "payload": payload_b64,
                },
                "streamSid": self.stream_sid,
            }
            try:
                await self._ws.send(json.dumps(media_msg))
            except Exception:
                break

            # Also check if an active inbound bot turn has finished due to silence
            self._maybe_finalize_active_bot_turn(time.monotonic())

            seq += 1
            chunk_num += 1
            next_tick = start_clock + (chunk_num - 1) * FRAME_DURATION_SECS
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)

    async def _rx_loop(self) -> None:
        """Receive outbound media frames from service-seeker, running Goertzel DTMF + voice detection."""
        consecutive_dtmf_digit: str | None = None
        consecutive_dtmf_hits = 0
        last_recorded_dtmf: str | None = None
        dtmf_silence_frames = 0
        pcm_window = bytearray()

        while not self._closed:
            try:
                raw_msg = await asyncio.wait_for(self._ws.recv(), timeout=0.25)
            except TimeoutError:
                self._maybe_finalize_active_bot_turn(time.monotonic())
                continue
            except Exception:
                self._maybe_finalize_active_bot_turn(time.monotonic(), force=True)
                break

            now = time.monotonic()
            try:
                data = json.loads(raw_msg)
            except Exception:
                continue

            if data.get("event") != "media":
                continue

            payload_b64 = (data.get("media") or {}).get("payload") or ""
            if not payload_b64:
                continue

            ulaw_bytes = base64.b64decode(payload_b64)
            pcm_bytes = g711.ulaw_to_pcm(ulaw_bytes)
            if not pcm_bytes:
                continue

            if self._call_start_monotonic > 0:
                sample_offset = max(0, int((now - self._call_start_monotonic) * SAMPLE_RATE_8K))
                self._recorded_rx_events.append((sample_offset, pcm_bytes))

            # Process in 20ms (320-byte PCM16) slices for consistent Goertzel & RMS windows
            pcm_window.extend(pcm_bytes)
            while len(pcm_window) >= FRAME_BYTES_PCM16:
                slice_pcm = bytes(pcm_window[:FRAME_BYTES_PCM16])
                del pcm_window[:FRAME_BYTES_PCM16]

                dtmf_res = detect_dtmf_in_pcm(slice_pcm, SAMPLE_RATE_8K)
                if dtmf_res is not None:
                    digit, row_hz, col_hz, ratio = dtmf_res
                    dtmf_silence_frames = 0
                    if digit == consecutive_dtmf_digit:
                        consecutive_dtmf_hits += 1
                    else:
                        consecutive_dtmf_digit = digit
                        consecutive_dtmf_hits = 1

                    if consecutive_dtmf_hits >= 3 and last_recorded_dtmf != digit:
                        last_recorded_dtmf = digit
                        self.detected_dtmf.append(
                            DetectedDTMF(
                                digit=digit,
                                detected_at=now,
                                row_hz=row_hz,
                                col_hz=col_hz,
                                power_ratio=ratio,
                            )
                        )
                        self._dtmf_event.set()
                    continue

                dtmf_silence_frames += 1
                if dtmf_silence_frames >= 5:
                    consecutive_dtmf_digit = None
                    consecutive_dtmf_hits = 0
                    last_recorded_dtmf = None

                samples = np.frombuffer(slice_pcm, dtype=np.int16).astype(np.float64)
                rms = float(np.sqrt(np.mean(samples * samples)))
                if rms >= 350.0:
                    if not self._active_bot_pcm:
                        self._active_bot_first_at = now
                    self._active_bot_last_at = now
                    self._active_bot_pcm.extend(slice_pcm)
                elif self._active_bot_pcm and (now - self._active_bot_last_at) < 0.75:
                    # Keep brief intra-sentence pauses inside the same bot audio turn
                    self._active_bot_pcm.extend(slice_pcm)
                else:
                    self._maybe_finalize_active_bot_turn(now)
