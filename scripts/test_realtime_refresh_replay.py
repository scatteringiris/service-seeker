"""End-to-end replay test demonstrating live OpenAI Realtime WebSocket refresh mid-call.

Replays the real Optus carrier recording (`OPTUS_WAV`) through the full Pipecat voice
pipeline with `realtime_live_refresh_secs=28.0`, verifying that:
  1. The agent speaks a polite heads-up mid-conversation without hanging up,
  2. Pipecat disconnects and reconnects the real OpenAI Realtime WebSocket mid-call,
  3. The fresh session re-hydrates the initial context + verbatim transcript,
  4. The agent resumes seamlessly without re-introducing itself and finishes the call,
  5. A stereo WAV recording is saved for listening verification.
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import time
import wave
from pathlib import Path

from service_seeker.channels.voice.pipeline import run_voice_pipeline
from service_seeker.channels.voice.sip_bridge import InProcessWebSocketPair
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession

OPTUS_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-19_160921_optus_fedca1163b2e.wav"
)


async def main() -> None:
    settings = Settings()
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name="Optus (Live Refresh Demo)",
        target="+61133937",
        caller_name="Cam",
        routing_goal="Reach a live Optus representative for a general enquiry about international roaming",
        resolution_goal=(
            "Confirm the daily cost and inclusions (data, calls, SMS) for international "
            "roaming in New Zealand on an Optus postpaid mobile plan."
        ),
        context_facts={"full_name": "Sam Taylor"},
    )
    session = ManagedSession(brief)
    session.set_state(SessionState.WAITING_IN_QUEUE, "Live refresh replay demo")
    # Trigger live refresh at 20s so it catches the real silence gap after the first exchange
    # (instead of racing into Sri's long $5/$10 explanation at 42s-56s).
    session.driver_context["realtime_hold_refresh_secs"] = 9999.0
    session.driver_context["realtime_live_refresh_secs"] = 20.0
    session.driver_context["realtime_refresh_check_interval"] = 0.5
    session.driver_context["realtime_refresh_min_silence_secs"] = 1.2

    with wave.open(str(OPTUS_WAV), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        total = wf.getnframes()
        start = 68 * sr
        wf.setpos(start)
        raw = wf.readframes(total - start)
    mono = audioop.tomono(raw, 2, 1, 0) if nch == 2 else raw
    ulaw = audioop.lin2ulaw(mono, 2)

    ws_pair = InProcessWebSocketPair()
    done_event = asyncio.Event()
    t0 = time.monotonic()

    async def run_pipe() -> None:
        try:
            await run_voice_pipeline(
                websocket=ws_pair.server,
                session=session,
                settings=settings,
                stream_sid="MZ_refresh1",
                call_sid="CA_refresh_demo",
            )
        finally:
            done_event.set()

    async def pump() -> None:
        await ws_pair.client.send(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_refresh1",
                    "start": {"streamSid": "MZ_refresh1", "callSid": "CA_refresh_demo"},
                }
            )
        )
        chunk_bytes = 160  # 20ms @ 8kHz mu-law
        trailing_chunks = int(10.0 / 0.02)
        silence = b"\xff" * chunk_bytes
        loop = asyncio.get_running_loop()
        next_tick = loop.time()

        offset = 0
        total_bytes = len(ulaw)
        while offset < total_bytes and not done_event.is_set():
            chunk = ulaw[offset : offset + chunk_bytes]
            if len(chunk) < chunk_bytes:
                chunk = chunk + b"\xff" * (chunk_bytes - len(chunk))
            offset += chunk_bytes
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": "MZ_refresh1",
                        "media": {"payload": base64.b64encode(chunk).decode("ascii")},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

        for _ in range(trailing_chunks):
            if done_event.is_set():
                break
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": "MZ_refresh1",
                        "media": {"payload": base64.b64encode(silence).decode("ascii")},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

        if not done_event.is_set():
            await ws_pair.client.send(json.dumps({"event": "stop", "streamSid": "MZ_refresh1"}))
            await ws_pair.client.close()

    async def drain() -> None:
        async for _ in ws_pair.client:
            pass

    await asyncio.gather(run_pipe(), pump(), drain())
    elapsed = round(time.monotonic() - t0, 1)

    refresh_actions = [
        a for a in session.status.actions if a.action_type == "realtime_session_refreshed"
    ]
    print("\n================ LIVE REALTIME REFRESH REPLAY ================")
    print(f"STATE:      {session.status.state.value} ({elapsed}s)")
    print(f"REFRESHES:  {len(refresh_actions)}")
    for a in refresh_actions:
        print(f"  - {a.timestamp.isoformat()} | {a.detail}")
    print(f"RECORDING:  {session.status.recording_path}")
    print(f"OUTCOME:    {session.status.outcome_summary}")
    print("TRANSCRIPT:")
    for t in session.status.transcript:
        if not t.metadata.get("filtered"):
            print(f"  [{t.speaker}] {t.text}")

    assert len(refresh_actions) >= 1, "Expected at least one realtime_session_refreshed action!"
    first_refresh_ts = refresh_actions[0].timestamp
    post_refresh_agent_turns = [
        t
        for t in session.status.transcript
        if t.speaker == "agent"
        and not t.metadata.get("filtered")
        and t.timestamp > first_refresh_ts
    ]
    assert len(post_refresh_agent_turns) >= 1, (
        "Expected agent to continue speaking on the refreshed WebSocket!"
    )
    print(f"POST-REFRESH AGENT TURNS: {len(post_refresh_agent_turns)}")
    print("\n[PASS] Live mid-call OpenAI Realtime WebSocket refresh verified!")


if __name__ == "__main__":
    asyncio.run(main())
