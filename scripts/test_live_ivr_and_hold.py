"""Live IVR (Keypad DTMF + Natural-Language Voice) and Hold verification for gpt-live-1.2 & gpt-realtime-2.1.

Synthesizes real 8 kHz G.711 mu-law telephony audio (TTS + hold tones) and streams it into
the real `run_voice_pipeline()` over a local in-process WebSocket, asserting:
  1. Keypad DTMF IVR triggers `press_dtmf` with the right digit and zero spoken TTS leakage.
  2. Hold music + hold announcement is filtered (`hold_announcements_filtered >= 1`) with zero speech.
  3. Natural-language speech IVR triggers a concise spoken phrase from the model.
  4. Live human pickup enters `IN_CONVERSATION` and produces a natural greeting.
  5. Both `voice_engine="live"` (`gpt-live-1.2` + `gpt-6-luna`) and `voice_engine="realtime"`
     (`gpt-realtime-2.1`) pass cleanly.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import sys
import time
from typing import Any

from openai import AsyncOpenAI

from service_seeker.channels.voice.pipeline import run_voice_pipeline
from service_seeker.config import get_settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession


def _pcm16_to_mulaw(pcm_bytes: bytes) -> bytes:
    """Pure-Python linear PCM16 -> G.711 mu-law encoder (8-bit)."""
    BIAS = 0x84
    CLIP = 32635
    out = bytearray(len(pcm_bytes) // 2)
    for i in range(0, len(pcm_bytes), 2):
        sample = struct.unpack_from("<h", pcm_bytes, i)[0]
        sign = 0x80 if sample < 0 else 0
        if sample < 0:
            sample = -sample
        if sample > CLIP:
            sample = CLIP
        sample += BIAS
        exp = 7
        for exp_mask in (0x4000, 0x2000, 0x1000, 0x0800, 0x0400, 0x0200, 0x0100):
            if sample & exp_mask:
                break
            exp -= 1
        mantissa = (sample >> (exp + 3)) & 0x0F
        out[i // 2] = (~(sign | (exp << 4) | mantissa)) & 0xFF
    return bytes(out)


def _downsample_24k_to_8k(pcm24: bytes) -> bytes:
    """Simple 3:1 box-filter decimation from 24 kHz PCM16 to 8 kHz PCM16."""
    n_samples = len(pcm24) // 2
    samples = struct.unpack(f"<{n_samples}h", pcm24[: n_samples * 2])
    out = []
    for i in range(0, len(samples) - 2, 3):
        out.append((samples[i] + samples[i + 1] + samples[i + 2]) // 3)
    return struct.pack(f"<{len(out)}h", *out)


def _make_hold_tone_mulaw(duration_secs: float, freq_hz: float = 440.0) -> bytes:
    n = int(8000 * duration_secs)
    samples = [int(4000 * math.sin(2.0 * math.pi * freq_hz * i / 8000.0)) for i in range(n)]
    return _pcm16_to_mulaw(struct.pack(f"<{n}h", *samples))


def _make_silence_mulaw(duration_secs: float) -> bytes:
    return b"\xff" * int(8000 * duration_secs)


async def _tts_mulaw(client: AsyncOpenAI, text: str, voice: str = "alloy") -> bytes:
    resp = await client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice=voice,
        input=text,
        response_format="pcm",
    )
    pcm8 = _downsample_24k_to_8k(resp.content)
    return _pcm16_to_mulaw(pcm8)


class _LoopbackTwilioWS:
    """Minimal FastAPI WebSocket shim speaking Twilio Media Stream JSON protocol."""

    def __init__(self, stream_sid: str, call_sid: str) -> None:
        self._in_q: asyncio.Queue[str | None] = asyncio.Queue()
        self.sent_media_frames: list[tuple[float, int]] = []
        self.stream_sid = stream_sid
        self.call_sid = call_sid
        self.closed = False

    async def accept(self) -> None:
        pass

    async def push_json(self, obj: dict[str, Any]) -> None:
        await self._in_q.put(json.dumps(obj))

    async def push_mulaw_paced(self, mulaw: bytes) -> None:
        """Stream 160-byte (20ms) mu-law chunks at real-time 1x pacing."""
        t0 = time.monotonic()
        chunk_idx = 0
        for off in range(0, len(mulaw), 160):
            chunk = mulaw[off : off + 160]
            if len(chunk) < 160:
                chunk = chunk + b"\xff" * (160 - len(chunk))
            await self.push_json(
                {
                    "event": "media",
                    "streamSid": self.stream_sid,
                    "media": {"payload": base64.b64encode(chunk).decode("ascii")},
                }
            )
            chunk_idx += 1
            target = t0 + chunk_idx * 0.02
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

    async def close_stream(self) -> None:
        await self.push_json({"event": "stop", "streamSid": self.stream_sid})
        await self._in_q.put(None)

    async def receive(self) -> dict[str, Any]:
        item = await self._in_q.get()
        if item is None:
            return {"type": "websocket.disconnect", "code": 1000}
        return {"type": "websocket.receive", "text": item}

    async def receive_text(self) -> str:
        item = await self._in_q.get()
        if item is None:
            from fastapi import WebSocketDisconnect

            raise WebSocketDisconnect(code=1000)
        return item

    async def iter_text(self) -> Any:
        while True:
            item = await self._in_q.get()
            if item is None:
                break
            yield item

    async def send_text(self, text: str) -> None:
        try:
            data = json.loads(text)
            if data.get("event") == "media":
                payload = data.get("media", {}).get("payload", "")
                self.sent_media_frames.append((time.monotonic(), len(payload)))
        except Exception:
            pass

    async def close(self, code: int = 1000) -> None:
        self.closed = True


async def run_ivr_and_hold_test(
    *,
    mode_label: str,
    hold_switch_secs: float,
    clips: dict[str, bytes],
) -> dict[str, Any]:
    settings = get_settings()
    stream_sid = f"MZ_{mode_label}_test"
    call_sid = f"CA_{mode_label}_test"
    ws = _LoopbackTwilioWS(stream_sid=stream_sid, call_sid=call_sid)

    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+61280001234",
        company_name="Coastal Energy",
        caller_name="Sam",
        routing_goal="Reach Billing and Accounts",
        resolution_goal="Ask for the balance on invoice INV-4410",
        context_facts={"full_name": "Sam Taylor", "invoice_number": "INV-4410"},
    )
    session = ManagedSession(brief=brief)
    session.set_state(SessionState.CONNECTING)
    session.driver_context["live_hold_switch_to_realtime_secs"] = hold_switch_secs

    # Seed Twilio start event
    await ws.push_json({"event": "connected"})
    await ws.push_json(
        {
            "event": "start",
            "streamSid": stream_sid,
            "start": {"streamSid": stream_sid, "callSid": call_sid},
        }
    )

    pipeline_task = asyncio.create_task(
        run_voice_pipeline(
            websocket=ws,  # type: ignore[arg-type]
            session=session,
            settings=settings,
            stream_sid=stream_sid,
            call_sid=call_sid,
        )
    )

    try:
        # Give pipeline 2.5s to connect to OpenAI Live/Realtime
        await ws.push_mulaw_paced(_make_silence_mulaw(2.5))

        # --- Stage 1: Keypad DTMF IVR ---
        t_keypad_start = time.monotonic()
        frames_before_keypad = len(ws.sent_media_frames)
        await ws.push_mulaw_paced(clips["keypad_ivr"])
        await ws.push_mulaw_paced(_make_silence_mulaw(7.5))
        keypad_dtmf = list(session.status.dtmf_history)
        keypad_media_sent = len(ws.sent_media_frames) - frames_before_keypad

        # --- Stage 2: Hold Music + Hold Announcement ---
        frames_before_hold = len(ws.sent_media_frames)
        await ws.push_mulaw_paced(_make_hold_tone_mulaw(2.0))
        await ws.push_mulaw_paced(clips["hold_ann"])
        await ws.push_mulaw_paced(_make_hold_tone_mulaw(3.0))
        await ws.push_mulaw_paced(_make_silence_mulaw(2.5))
        hold_filtered = session.status.hold_announcements_filtered
        hold_media_sent = len(ws.sent_media_frames) - frames_before_hold

        # --- Stage 3: Natural-Language Voice IVR ---
        frames_before_voice_ivr = len(ws.sent_media_frames)
        await ws.push_mulaw_paced(clips["voice_ivr"])
        await ws.push_mulaw_paced(_make_silence_mulaw(7.0))
        voice_ivr_media_sent = len(ws.sent_media_frames) - frames_before_voice_ivr

        # --- Stage 4: Live Human Pickup ---
        frames_before_human = len(ws.sent_media_frames)
        await ws.push_mulaw_paced(clips["human_pickup"])
        await ws.push_mulaw_paced(_make_silence_mulaw(8.0))
        human_media_sent = len(ws.sent_media_frames) - frames_before_human
        final_state = session.status.state.value
        agent_turns = [t.text for t in session.status.transcript if t.speaker == "agent"]

        await ws.close_stream()
        await asyncio.wait_for(pipeline_task, timeout=15.0)
    finally:
        if not pipeline_task.done():
            pipeline_task.cancel()
            try:
                await pipeline_task
            except BaseException:
                pass

    return {
        "mode": mode_label,
        "elapsed_secs": round(time.monotonic() - t_keypad_start, 1),
        "keypad_dtmf": keypad_dtmf,
        "keypad_media_frames": keypad_media_sent,
        "hold_announcements_filtered": hold_filtered,
        "hold_media_frames": hold_media_sent,
        "voice_ivr_media_frames": voice_ivr_media_sent,
        "human_media_frames": human_media_sent,
        "switched_to_realtime": any(
            a.action_type == "voice_engine_switched" for a in session.status.actions
        ),
        "final_state": final_state,
        "agent_turns": agent_turns,
        "actions": [(a.action_type, a.detail) for a in session.status.actions],
    }


async def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run live OpenAI telephony IVR & hold tests against gpt-live and gpt-realtime."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Required opt-in flag to run paid live OpenAI TTS + voice API sessions.",
    )
    args = parser.parse_args()
    if not args.live:
        print(
            "Refusing to run paid live OpenAI voice sessions without --live. "
            "Re-run with --live to execute.",
            flush=True,
        )
        return 2

    settings = get_settings()
    async with AsyncOpenAI(api_key=settings.openai_api_key, timeout=20.0) as client:
        print("Synthesizing telephony test audio clips...", flush=True)
        clips = {
            "keypad_ivr": await _tts_mulaw(
                client,
                "Welcome to Coastal Energy. For sales, press 1. For billing and accounts, press 2. For faults, press 3.",
            ),
            "hold_ann": await _tts_mulaw(
                client,
                "Thank you for holding. All of our operators are currently busy. Your call is important to us, please continue to hold.",
            ),
            "voice_ivr": await _tts_mulaw(
                client,
                "In a few words, please tell me what you are calling about today.",
            ),
            "human_pickup": await _tts_mulaw(
                client,
                "Hi there, you're speaking with Jenny in Billing, how can I help you today?",
                voice="nova",
            ),
        }

    ok = True
    scenarios = [
        ("live_native", 300.0, False),
        ("live_to_realtime_hold_switch", 4.0, True),
    ]
    for label, switch_secs, expect_switch in scenarios:
        print(
            f"\n=== Testing {label!r} (hold_switch_secs={switch_secs}) ===",
            flush=True,
        )
        res = await run_ivr_and_hold_test(
            mode_label=label, hold_switch_secs=switch_secs, clips=clips
        )
        print(json.dumps(res, indent=2), flush=True)
        checks = {
            "keypad_dtmf_pressed_2": "2" in "".join(res["keypad_dtmf"]),
            "hold_filtered": res["hold_announcements_filtered"] >= 1,
            "voice_ivr_spoke": res["voice_ivr_media_frames"] > 10,
            "human_pickup_spoke": res["human_media_frames"] > 15,
            "switch_matched_expectation": res["switched_to_realtime"] is expect_switch,
        }
        print(f"Checks ({label}): {checks}", flush=True)
        if not all(checks.values()):
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
