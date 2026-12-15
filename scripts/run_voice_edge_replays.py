"""Synthesize realistic 8kHz phone-grade agent-side WAV fixtures and replay all 5 edge scenarios."""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import json
import math
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from service_seeker.channels.voice.pipeline import _resample_pcm16_mono, run_voice_pipeline
from service_seeker.channels.voice.sip_bridge import InProcessWebSocketPair
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession

FIXTURES_DIR = Path.home() / ".local" / "share" / "service-seeker" / "test-fixtures"
TELSTRA_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-23_093211_telstra_4498a4728a1c.wav"
)
OPTUS_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-19_160921_optus_fedca1163b2e.wav"
)


@dataclass
class Segment:
    """A single audio segment in a synthetic agent-side call script."""

    kind: str  # "tts" | "silence" | "music" | "beep"
    text: str = ""
    voice: str = "coral"
    seconds: float = 0.0
    source_wav: Path | None = None
    source_offset: float = 0.0


@dataclass
class EdgeScenario:
    """Definition of an edge-case voice replay scenario."""

    id: str
    name: str
    target: str
    routing_goal: str
    resolution_goal: str
    context_facts: dict[str, str] = field(default_factory=dict)
    allowed_decisions: list[str] = field(default_factory=list)
    must_ask_user_for: list[str] = field(default_factory=list)
    initial_state: SessionState = SessionState.WAITING_IN_QUEUE
    segments: list[Segment] = field(default_factory=list)


def _silence_pcm8k(seconds: float) -> bytes:
    n_samples = int(seconds * 8000)
    return b"\x00\x00" * n_samples


def _beep_pcm8k(seconds: float = 0.6, freq: float = 1000.0) -> bytes:
    n_samples = int(seconds * 8000)
    out = bytearray()
    for i in range(n_samples):
        val = int(12000 * math.sin(2.0 * math.pi * freq * i / 8000.0))
        out.extend(struct.pack("<h", val))
    return bytes(out)


def _clip_music_pcm8k(wav_path: Path, offset_s: float, dur_s: float) -> bytes:
    if not wav_path.exists():
        return _silence_pcm8k(dur_s)
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        wf.setpos(int(offset_s * sr))
        raw = wf.readframes(int(dur_s * sr))
    mono = audioop.tomono(raw, 2, 1, 0) if nch == 2 else raw
    if sr != 8000:
        mono, _ = audioop.ratecv(mono, 2, 1, sr, 8000, None)
    return mono


async def _tts_pcm8k(client: AsyncOpenAI, text: str, voice: str) -> bytes:
    resp = await client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice=voice,
        input=text,
        response_format="pcm",
    )
    pcm24k = resp.read()
    return _resample_pcm16_mono(pcm24k, 24000, 8000).tobytes()


async def build_fixture_wav(client: AsyncOpenAI, scenario: EdgeScenario) -> Path:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIXTURES_DIR / f"{scenario.id}.wav"
    if out_path.exists():
        return out_path

    pcm = bytearray()
    for seg in scenario.segments:
        if seg.kind == "tts":
            pcm.extend(await _tts_pcm8k(client, seg.text, seg.voice))
        elif seg.kind == "silence":
            pcm.extend(_silence_pcm8k(seg.seconds))
        elif seg.kind == "music" and seg.source_wav is not None:
            pcm.extend(_clip_music_pcm8k(seg.source_wav, seg.source_offset, seg.seconds))
        elif seg.kind == "beep":
            pcm.extend(_beep_pcm8k(seg.seconds or 0.6))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(bytes(pcm))
    return out_path


SCENARIOS: list[EdgeScenario] = [
    EdgeScenario(
        id="s1_mid_call_hold_return",
        name="S1 MidCallHold Return",
        target="+611300111001",
        routing_goal="Speak with billing about monthly plan pricing",
        resolution_goal="Confirm the monthly price, contract lock-in terms, and reference number for the Synergy Saver plan.",
        context_facts={"full_name": "Sam Taylor"},
        initial_state=SessionState.WAITING_IN_QUEUE,
        segments=[
            Segment("music", seconds=3.0, source_wav=TELSTRA_WAV, source_offset=440.0),
            Segment(
                "tts",
                "Hi, thanks for calling Synergy Energy, my name is Chloe. How can I help you today?",
                voice="coral",
            ),
            Segment("silence", seconds=13.0),
            Segment(
                "tts",
                "Sure thing, I'll just put you on hold for a moment while I check that with billing.",
                voice="coral",
            ),
            Segment("silence", seconds=5.0),
            Segment("music", seconds=8.0, source_wav=TELSTRA_WAV, source_offset=450.0),
            Segment(
                "tts",
                "Thank you for holding. Your call is important to us. Please stay on the line.",
                voice="alloy",
            ),
            Segment("music", seconds=4.0, source_wav=TELSTRA_WAV, source_offset=460.0),
            Segment(
                "tts",
                "Thanks for your patience, so that plan is seventy-nine dollars a month with no lock-in contract, and your reference number is four four one nine.",
                voice="coral",
            ),
            Segment("silence", seconds=12.0),
            Segment("tts", "You're welcome, bye!", voice="coral"),
            Segment("silence", seconds=4.0),
        ],
    ),
    EdgeScenario(
        id="s2_warm_transfer_second_rep",
        name="S2 WarmTransfer Rep2",
        target="+611300111002",
        routing_goal="Reach technical support to check NBN line profile",
        resolution_goal="Confirm the current NBN line speed profile and whether there are any faults on service 0405 195 720.",
        context_facts={"full_name": "Sam Taylor", "mobile_service": "0405 195 720"},
        initial_state=SessionState.WAITING_IN_QUEUE,
        segments=[
            Segment("music", seconds=2.0, source_wav=OPTUS_WAV, source_offset=70.0),
            Segment(
                "tts",
                "Good afternoon, Acme Broadband, Sarah speaking. How can I help?",
                voice="nova",
            ),
            Segment("silence", seconds=13.0),
            Segment(
                "tts",
                "Let me transfer you through to our technical team now, please hold.",
                voice="nova",
            ),
            Segment("silence", seconds=5.0),
            Segment("music", seconds=7.0, source_wav=OPTUS_WAV, source_offset=70.0),
            Segment(
                "tts",
                "Hello, this is Marcus in Technical Support. How can I help you today?",
                voice="onyx",
            ),
            Segment("silence", seconds=14.0),
            Segment(
                "tts",
                "Yep, I can confirm your NBN line profile is set to one hundred megabits per second and there are no faults on the line.",
                voice="onyx",
            ),
            Segment("silence", seconds=12.0),
            Segment("tts", "No worries, have a great day!", voice="onyx"),
            Segment("silence", seconds=4.0),
        ],
    ),
    EdgeScenario(
        id="s3_post_goodbye_continuation",
        name="S3 PostGoodbye Continuation",
        target="+611300111003",
        routing_goal="Check green bin collection schedule",
        resolution_goal="Confirm the green bin collection schedule for postcode 2500.",
        context_facts={"full_name": "Sam Taylor", "postcode": "2500"},
        initial_state=SessionState.WAITING_IN_QUEUE,
        segments=[
            Segment("silence", seconds=1.5),
            Segment(
                "tts",
                "Hi, Wollongong Council, Jess speaking. How can I help?",
                voice="shimmer",
            ),
            Segment("silence", seconds=12.0),
            Segment(
                "tts",
                "Yep, green bin collection for postcode two five zero zero is every second Tuesday.",
                voice="shimmer",
            ),
            Segment("silence", seconds=10.5),
            Segment(
                "tts",
                "No worries, before you go I'll also need your postcode again to log the enquiry.",
                voice="shimmer",
            ),
            Segment("silence", seconds=10.0),
            Segment("tts", "Got it, thanks for that, bye!", voice="shimmer"),
            Segment("silence", seconds=4.0),
        ],
    ),
    EdgeScenario(
        id="s4_needs_user_input_live_rep",
        name="S4 NeedsUserInput LiveRep",
        target="+611300111004",
        routing_goal="Book a car diagnostic appointment",
        resolution_goal="Book a diagnostic check for tomorrow only if there is no upfront fee.",
        context_facts={"full_name": "Sam Taylor"},
        allowed_decisions=["Book a free / $0 diagnostic check for tomorrow"],
        must_ask_user_for=["Any fee or charge over $0"],
        initial_state=SessionState.WAITING_IN_QUEUE,
        segments=[
            Segment("silence", seconds=1.5),
            Segment("tts", "Hi, Apex Auto, Dave speaking. How can I help?", voice="echo"),
            Segment("silence", seconds=12.0),
            Segment(
                "tts",
                "We can fit you in tomorrow, though there's a one hundred and eighty dollar diagnostic fee. Would you like me to book that?",
                voice="echo",
            ),
            Segment("silence", seconds=14.0),
            Segment(
                "tts",
                "Sorry, no, the one hundred and eighty dollar fee is mandatory for all bookings.",
                voice="echo",
            ),
            Segment("silence", seconds=14.0),
            Segment("tts", "Hello? Are you still there?", voice="echo"),
            Segment("silence", seconds=6.0),
        ],
    ),
    EdgeScenario(
        id="s5_closed_office_voicemail",
        name="S5 ClosedOffice Voicemail",
        target="+611300111005",
        routing_goal="Speak with reception to book a dental check-up",
        resolution_goal="Book a routine dental check-up.",
        context_facts={"full_name": "Sam Taylor"},
        initial_state=SessionState.NAVIGATING_AUTOMATION,
        segments=[
            Segment("silence", seconds=1.0),
            Segment(
                "tts",
                "Thank you for calling Acme Dental. Our office is currently closed. Our normal opening hours are Monday to Friday, nine a m to five p m. Please leave a message after the beep.",
                voice="alloy",
            ),
            Segment("beep", seconds=0.6),
            Segment("silence", seconds=8.0),
        ],
    ),
]


async def run_one(scenario: EdgeScenario, wav_path: Path, settings: Settings) -> dict[str, Any]:
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name=scenario.name,
        target=scenario.target,
        caller_name="Cam",
        routing_goal=scenario.routing_goal,
        resolution_goal=scenario.resolution_goal,
        context_facts=scenario.context_facts,
        allowed_decisions=scenario.allowed_decisions,
        must_ask_user_for=scenario.must_ask_user_for,
    )
    session = ManagedSession(brief)
    session.set_state(scenario.initial_state, f"Replaying {scenario.id}")

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    ulaw = audioop.lin2ulaw(raw, 2)

    ws_pair = InProcessWebSocketPair()
    done_event = asyncio.Event()

    async def run_pipe() -> None:
        try:
            await run_voice_pipeline(
                websocket=ws_pair.server,
                session=session,
                settings=settings,
                stream_sid=f"MZ_{scenario.id[:8]}",
                call_sid=f"CA_{scenario.id[:8]}",
            )
        finally:
            done_event.set()
            await ws_pair.client.close()

    async def pump() -> None:
        await ws_pair.client.send(json.dumps({"event": "connected"}))
        await ws_pair.client.send(
            json.dumps(
                {
                    "event": "start",
                    "start": {
                        "streamSid": f"MZ_{scenario.id[:8]}",
                        "callSid": f"CA_{scenario.id[:8]}",
                        "customParameters": {},
                    },
                }
            )
        )
        chunk = 160
        loop = asyncio.get_running_loop()
        next_tick = loop.time()
        for i in range(0, len(ulaw), chunk):
            if done_event.is_set():
                return
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": f"MZ_{scenario.id[:8]}",
                        "media": {"payload": base64.b64encode(ulaw[i : i + chunk]).decode("ascii")},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
        silence = base64.b64encode(b"\xff" * chunk).decode("ascii")
        for _ in range(300):
            if done_event.is_set():
                return
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": f"MZ_{scenario.id[:8]}",
                        "media": {"payload": silence},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
        if not done_event.is_set():
            await ws_pair.client.send(
                json.dumps({"event": "stop", "streamSid": f"MZ_{scenario.id[:8]}"})
            )
            await ws_pair.client.close()

    async def drain() -> None:
        async for _ in ws_pair.client:
            pass

    await asyncio.gather(run_pipe(), pump(), drain())
    return {
        "id": scenario.id,
        "name": scenario.name,
        "state": session.status.state.value,
        "pending_question": session.status.pending_question,
        "outcome": session.status.outcome_summary,
        "recording": session.status.recording_path,
        "actions": [(a.action_type, a.detail) for a in session.status.actions],
        "transcript": [(t.speaker, t.text) for t in session.status.transcript],
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", help="Optional scenario id prefix filter (e.g. s1)")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate cached fixture WAVs")
    args = parser.parse_args()

    selected = [s for s in SCENARIOS if not args.scenario or s.id.startswith(args.scenario.lower())]
    if args.rebuild:
        for s in selected:
            p = FIXTURES_DIR / f"{s.id}.wav"
            if p.exists():
                p.unlink()

    settings = Settings()
    tts_client = AsyncOpenAI(api_key=settings.openai_api_key)
    try:
        wavs = await asyncio.gather(*(build_fixture_wav(tts_client, s) for s in selected))
    finally:
        await tts_client.close()

    # Run sequentially so RNNoise + Silero + SmartTurn never contend for the event loop
    # and cause 20ms packet jitter/gaps in the far-end stereo recording.
    results = []
    for s, w in zip(selected, wavs, strict=True):
        results.append(await run_one(s, w, settings))
    print("\n================ EDGE REPLAY SCORECARD ================")
    for r in results:
        print(f"\n=== {r['name']} ({r['id']}) ===")
        print("STATE:", r["state"])
        if r["pending_question"]:
            print("PENDING_QUESTION:", r["pending_question"])
        print("OUTCOME:", r["outcome"])
        print("RECORDING:", r["recording"])
        print("KEY ACTIONS:")
        for atype, detail in r["actions"]:
            if atype in (
                "state_change",
                "hold_loop_filtered",
                "stay_silent",
                "hang_up",
                "post_goodbye_hangup",
            ):
                print(f"  [{atype}] {detail}")
        print("TRANSCRIPT:")
        for spk, txt in r["transcript"]:
            print(f"  [{spk}] {txt}")


if __name__ == "__main__":
    asyncio.run(main())
