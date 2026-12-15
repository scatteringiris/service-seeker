"""Replay clipped Left-channel human segments from the real Arlo call to verify UX fixes.

Clip 1 (`arlo_vince_pauses`, 500s-630s):
  - Verifies concise opening, proper `AUP one zero three, four three` spacing,
    natural 2-3 word wait acks or true silent `stay_silent()` (zero "I'll stay quiet
    while you check" narration), and zero meta-narration.

Clip 2 (`arlo_vince_still_looking`, 1888s-1962s):
  - Verifies concise follow-ups and that the agent does NOT say goodbye / hang up
    when Vince says "There should be a shipping label provided to you. I'm still looking for it."
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import re
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from service_seeker.channels.voice.pipeline import run_voice_pipeline
from service_seeker.channels.voice.sip_bridge import InProcessWebSocketPair
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession

ARLO_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-24_101808_arlo_1ffcf838ceaf.wav"
)

_ROBOTIC_SILENT_RE = re.compile(
    r"(?:stay quiet while|keep quiet while|listen for the next update|"
    r"let me think about the safest|let me respond carefully|"
    r"AUPone)",
    re.IGNORECASE,
)


def _clip_left_channel_ulaw(wav_path: Path, start_s: int, end_s: int) -> bytes:
    """Extract only the Left (human/remote) channel between start_s and end_s as 8kHz mu-law."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        total = wf.getnframes()
        start = min(total, start_s * sr)
        frames = min(total - start, (end_s - start_s) * sr)
        wf.setpos(start)
        raw = wf.readframes(frames)
    mono = audioop.tomono(raw, 2, 1, 0) if nch == 2 else raw
    return audioop.lin2ulaw(mono, 2)


def _max_overlap(wav_path: str | None) -> float:
    if not wav_path or not Path(wav_path).exists():
        return 0.0
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)
    win = int(sr * 0.1)
    n = len(arr) // win
    if n == 0:
        return 0.0
    t = arr[: n * win].reshape(n, win, 2).astype(np.float32)
    both = (np.sqrt(np.mean(t[:, :, 0] ** 2, axis=1)) > 450.0) & (
        np.sqrt(np.mean(t[:, :, 1] ** 2, axis=1)) > 450.0
    )
    max_run, cur = 0, 0
    for f in both:
        cur = cur + 1 if f else 0
        max_run = max(max_run, cur)
    return round(max_run * 0.1, 2)


async def run_clip(
    *,
    clip_id: str,
    start_s: int,
    end_s: int,
    settings: Settings,
    had_prior_human: bool = False,
) -> dict[str, Any]:
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name=f"Arlo ({clip_id})",
        target="+611800619567",
        caller_name="Sam",
        routing_goal="Reach a live agent for an existing order issue at Arlo AU.",
        resolution_goal=(
            "Order ORD54321 was requested to be cancelled at the weekend (case #10020034) "
            "but a dispatch notification was received on 23 Nov. Ask whether the shipment "
            "can be intercepted/cancelled; otherwise get return or refuse-on-delivery "
            "instructions, who pays freight, and timeframe. Get a full refund to the "
            "original payment method confirmed. Capture a reference number and the agent's name."
        ),
        context_facts={
            "full_name": "Sam Taylor",
            "email": "owner@example.com",
            "existing_case": "10020034",
            "order_number": "ORD54321",
        },
    )
    session = ManagedSession(brief)
    session.set_state(SessionState.WAITING_IN_QUEUE, f"Replay {clip_id}")
    if had_prior_human:
        session.driver_context["had_prior_human"] = True
        session.add_transcript(
            "remote_human", "Hi, thank you for calling Arlo support. This is Vince."
        )
        session.add_transcript(
            "agent",
            "Hi Vince, I'm Sam's automated digital assistant calling about order ORD54321, case 10020034.",
        )

    ulaw = _clip_left_channel_ulaw(ARLO_WAV, start_s, end_s)
    ws_pair = InProcessWebSocketPair()
    done_event = asyncio.Event()
    t0 = time.monotonic()

    async def run_pipe() -> None:
        try:
            await run_voice_pipeline(
                websocket=ws_pair.server,
                session=session,
                settings=settings,
                stream_sid=f"MZ_{clip_id[:8]}",
                call_sid=f"CA_{clip_id[:10]}",
            )
        finally:
            done_event.set()

    async def pump() -> None:
        await ws_pair.client.send(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": f"MZ_{clip_id[:8]}",
                    "start": {"streamSid": f"MZ_{clip_id[:8]}", "callSid": f"CA_{clip_id[:10]}"},
                }
            )
        )
        chunk_bytes = 160
        silence = b"\xff" * chunk_bytes
        loop = asyncio.get_running_loop()
        next_tick = loop.time()

        for off in range(0, len(ulaw), chunk_bytes):
            if done_event.is_set():
                break
            chunk = ulaw[off : off + chunk_bytes]
            if len(chunk) < chunk_bytes:
                chunk += b"\xff" * (chunk_bytes - len(chunk))
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": f"MZ_{clip_id[:8]}",
                        "media": {"payload": base64.b64encode(chunk).decode("ascii")},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

        for _ in range(int(8.0 / 0.02)):
            if done_event.is_set():
                break
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": f"MZ_{clip_id[:8]}",
                        "media": {"payload": base64.b64encode(silence).decode("ascii")},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

        if not done_event.is_set():
            await ws_pair.client.send(
                json.dumps({"event": "stop", "streamSid": f"MZ_{clip_id[:8]}"})
            )
            await ws_pair.client.close()

    async def drain() -> None:
        async for _ in ws_pair.client:
            pass

    await asyncio.gather(run_pipe(), pump(), drain())
    return {
        "id": clip_id,
        "elapsed": round(time.monotonic() - t0, 1),
        "state": session.status.state.value,
        "recording": session.status.recording_path,
        "max_overlap": _max_overlap(session.status.recording_path),
        "actions": [(a.action_type, a.detail) for a in session.status.actions],
        "transcript": [
            (t.speaker, t.text) for t in session.status.transcript if not t.metadata.get("filtered")
        ],
    }


async def main() -> None:
    settings = Settings()
    clips = [
        ("arlo_vince_pauses", 500, 625, False),
        ("arlo_vince_still_looking", 1888, 1962, True),
    ]
    for clip_id, start_s, end_s, had_prior in clips:
        res = await run_clip(
            clip_id=clip_id,
            start_s=start_s,
            end_s=end_s,
            settings=settings,
            had_prior_human=had_prior,
        )
        print(
            f"\n================ {clip_id} ({res['elapsed']}s | overlap={res['max_overlap']}s) ================"
        )
        print(f"RECORDING: {res['recording']}")
        agent_turns = [txt for spk, txt in res["transcript"] if spk == "agent"]
        bad = [txt for txt in agent_turns if _ROBOTIC_SILENT_RE.search(txt)]
        print(f"ROBOTIC/META/AUPone HITS: {len(bad)}")
        for b in bad:
            print(f"  !! {b}")
        stay_silents = [a for a in res["actions"] if a[0] == "stay_silent"]
        hangups = [a for a in res["actions"] if a[0] == "post_goodbye_hangup"]
        print(f"STAY_SILENT CALLS: {len(stay_silents)} | POST_GOODBYE_HANGUPS: {len(hangups)}")
        print("TRANSCRIPT:")
        for spk, txt in res["transcript"]:
            print(f"  [{spk}] {txt}")


if __name__ == "__main__":
    asyncio.run(main())
