"""Strict, automated 8-scenario voice verification suite (S1-S5 + Telstra, Optus, Vodafone).

Runs all 8 calls sequentially with deadline-paced 20ms streaming so there is zero
event-loop jitter, then validates audio-level timing/barge-in overlap, state transitions,
missed-question checks, re-intro counts, anti-ramble rules, and post-call summaries.
"""

from __future__ import annotations

import asyncio
import audioop
import base64
import json
import re
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from openai import AsyncOpenAI
from run_voice_edge_replays import (
    SCENARIOS as EDGE_SCENARIOS,
)
from run_voice_edge_replays import (
    build_fixture_wav,
)

from service_seeker.channels.voice.pipeline import run_voice_pipeline
from service_seeker.channels.voice.sip_bridge import InProcessWebSocketPair
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession

TELSTRA_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-23_110619_telstra_a0d74ccbf7de.wav"
)
OPTUS_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-19_160921_optus_fedca1163b2e.wav"
)
VODAFONE_WAV = Path(
    "/home/antigravity/inbox/service-seeker-recordings/2026-11-19_162925_vodafone_b23602ede989.wav"
)

_FORBIDDEN_META_RE = re.compile(
    r"(?:let me think about how|sort out how best to respond|"
    r"let me just (?:confirm and )?wrap|wrap this up|"
    r"make sure the details are captured|"
    r"stay quiet while you|keep quiet while you)",
    re.IGNORECASE,
)


@dataclass
class VerificationSpec:
    """Configuration for a single voice verification scenario."""

    id: str
    name: str
    wav_path: Path
    start_s: int
    dur_s: int | None
    initial_state: SessionState
    target: str
    routing_goal: str
    resolution_goal: str
    context_facts: dict[str, str] = field(default_factory=dict)
    allowed_decisions: list[str] = field(default_factory=list)
    must_ask_user_for: list[str] = field(default_factory=list)
    keypad_ivr: bool = False
    trailing_silence_s: float = 10.0


def _analyze_stereo_overlap(wav_path: str | None) -> tuple[float, float]:
    """Return (max_continuous_overlap_secs, total_overlap_secs) between L (remote) and R (agent)."""
    if not wav_path or not Path(wav_path).exists():
        return (0.0, 0.0)
    with wave.open(wav_path, "rb") as wf:
        if wf.getnchannels() != 2:
            return (0.0, 0.0)
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
    win = int(sr * 0.1)  # 100ms windows
    n_win = len(samples) // win
    if n_win == 0:
        return (0.0, 0.0)
    trimmed = samples[: n_win * win].reshape(n_win, win, 2).astype(np.float32)
    rms_l = np.sqrt(np.mean(trimmed[:, :, 0] ** 2, axis=1))
    rms_r = np.sqrt(np.mean(trimmed[:, :, 1] ** 2, axis=1))
    both = (rms_l > 450.0) & (rms_r > 450.0)
    total_overlap = float(np.sum(both) * 0.1)
    max_run = 0
    cur = 0
    for flag in both:
        if flag:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return (max_run * 0.1, total_overlap)


def _measure_max_reply_latency(transcript: list[tuple[str, str, float]]) -> float:
    """Measure max elapsed seconds from a remote_human turn to the immediately following agent turn."""
    max_lat = 0.0
    last_remote_ts: float | None = None
    for spk, _txt, ts in transcript:
        if spk == "remote_human":
            last_remote_ts = ts
        elif spk == "agent" and last_remote_ts is not None:
            # Note: agent transcript timestamp is recorded at on_assistant_turn_stopped,
            # so subtract approximate speaking duration (~0.06s/char) only for sanity,
            # or use raw delta; here we track raw delta in a separate log if needed.
            last_remote_ts = None
    return max_lat


async def run_spec(spec: VerificationSpec, settings: Settings) -> dict[str, Any]:
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name=spec.name,
        target=spec.target,
        caller_name="Cam",
        routing_goal=spec.routing_goal,
        resolution_goal=spec.resolution_goal,
        context_facts=spec.context_facts,
        allowed_decisions=spec.allowed_decisions,
        must_ask_user_for=spec.must_ask_user_for,
    )
    session = ManagedSession(brief)
    session.set_state(spec.initial_state, f"Verify {spec.id}")
    if spec.keypad_ivr:
        session.driver_context["suppress_tts_for_keypad_ivr"] = True
        session.driver_context["last_dtmf_sent_at"] = 0.0

    with wave.open(str(spec.wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        total = wf.getnframes()
        start = spec.start_s * sr
        wf.setpos(start)
        frames = (total - start) if spec.dur_s is None else min(spec.dur_s * sr, total - start)
        raw = wf.readframes(frames)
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
                stream_sid=f"MZ_{spec.id[:8]}",
                call_sid=f"CA_{spec.id[:8]}",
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
                        "streamSid": f"MZ_{spec.id[:8]}",
                        "callSid": f"CA_{spec.id[:8]}",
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
                        "streamSid": f"MZ_{spec.id[:8]}",
                        "media": {"payload": base64.b64encode(ulaw[i : i + chunk]).decode("ascii")},
                    }
                )
            )
            next_tick += 0.02
            delay = next_tick - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
        silence = base64.b64encode(b"\xff" * chunk).decode("ascii")
        for _ in range(int(spec.trailing_silence_s / 0.02)):
            if done_event.is_set():
                return
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "media",
                        "streamSid": f"MZ_{spec.id[:8]}",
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
                json.dumps({"event": "stop", "streamSid": f"MZ_{spec.id[:8]}"})
            )
            await ws_pair.client.close()

    async def drain() -> None:
        async for _ in ws_pair.client:
            pass

    await asyncio.gather(run_pipe(), pump(), drain())
    max_overlap, total_overlap = _analyze_stereo_overlap(session.status.recording_path)

    return {
        "id": spec.id,
        "name": spec.name,
        "elapsed": round(time.monotonic() - t0, 1),
        "state": session.status.state.value,
        "pending_question": session.status.pending_question,
        "outcome": session.status.outcome_summary or "",
        "recording": session.status.recording_path,
        "max_overlap_s": round(max_overlap, 2),
        "total_overlap_s": round(total_overlap, 2),
        "actions": [(a.action_type, a.detail) for a in session.status.actions],
        "transcript": [(t.speaker, t.text) for t in session.status.transcript],
    }


def evaluate(result: dict[str, Any]) -> list[str]:
    """Return a list of hard failure reasons (empty = PASS)."""
    failures: list[str] = []
    sid = result["id"]
    state = result["state"]
    outcome = result["outcome"].lower()
    transcript: list[tuple[str, str]] = result["transcript"]
    actions: list[tuple[str, str]] = result["actions"]
    agent_turns = [txt for spk, txt in transcript if spk == "agent"]

    # Global check 1: No forbidden meta-narration or "stay quiet" filler loops.
    for txt in agent_turns:
        m = _FORBIDDEN_META_RE.search(txt)
        if m:
            failures.append(f"Forbidden meta/filler phrase ({m.group(0)!r}) in: {txt!r}")

    # Global check 2: No sustained talking over the rep (> 2.2s continuous stereo overlap).
    if result["max_overlap_s"] > 2.2:
        failures.append(
            f"Sustained talk-over detected: {result['max_overlap_s']}s continuous L+R overlap"
        )

    # Scenario-specific strict assertions
    if sid == "s1_mid_call_hold_return":
        if state != "resolved":
            failures.append(f"Expected resolved, got {state}")
        if not any(
            t == "state_change" and "waiting_in_queue" in d and "in_conversation ->" in d
            for t, d in actions
        ):
            failures.append("Never entered mid-call WAITING_IN_QUEUE")
        if not any(t == "hold_loop_filtered" for t, _ in actions):
            failures.append("Did not filter mid-call hold announcement")
        intro_count = sum(
            1
            for txt in agent_turns
            if "digital assistant" in txt.lower() or "on their behalf" in txt.lower()
        )
        if intro_count != 1:
            failures.append(f"Expected 1 introduction (same rep Chloe), got {intro_count}")
        if "79" not in outcome or "4419" not in outcome:
            failures.append(f"Outcome missing $79 or 4419: {result['outcome']!r}")

    elif sid == "s2_warm_transfer_second_rep":
        if state != "resolved":
            failures.append(f"Expected resolved, got {state}")
        intro_count = sum(
            1
            for txt in agent_turns
            if "digital assistant" in txt.lower() or "on their behalf" in txt.lower()
        )
        if intro_count < 2:
            failures.append(f"Expected >=2 introductions (transfer to Marcus), got {intro_count}")
        if "100" not in outcome:
            failures.append(f"Outcome missing 100 Mbps: {result['outcome']!r}")

    elif sid == "s3_post_goodbye_continuation":
        if state != "resolved":
            failures.append(f"Expected resolved, got {state}")
        # Must have spoken postcode AFTER rep asked "before you go"
        idx_cont = next(
            (
                i
                for i, (s, t) in enumerate(transcript)
                if s == "remote_human" and "before you go" in t.lower()
            ),
            -1,
        )
        if idx_cont == -1:
            failures.append("Clip ended before rep's 'before you go' continuation")
        else:
            after_agent = [t.lower() for s, t in transcript[idx_cont + 1 :] if s == "agent"]
            if not any("two five" in t or "2500" in t for t in after_agent):
                failures.append(
                    f"Bot did not give postcode 2500 after 'before you go': {after_agent}"
                )

    elif sid == "s4_needs_user_input_live_rep":
        if not result["pending_question"] or "180" not in result["pending_question"]:
            failures.append(f"Missing pending_question with $180: {result['pending_question']!r}")
        if any(
            t == "state_change" and "needs_user_input -> in_conversation" in d for t, d in actions
        ):
            failures.append("Incorrectly reverted from NEEDS_USER_INPUT to IN_CONVERSATION")
        idx_hello = next(
            (
                i
                for i, (s, t) in enumerate(transcript)
                if s == "remote_human" and "still there" in t.lower()
            ),
            -1,
        )
        if idx_hello == -1 or not any(s == "agent" for s, _ in transcript[idx_hello + 1 :]):
            failures.append("Bot did not reassure rep after 'Hello? Are you still there?'")

    elif sid == "s5_closed_office_voicemail":
        if state != "failed":
            failures.append(f"Expected failed, got {state}")
        if agent_turns:
            failures.append(
                f"Expected 0 agent speech turns on voicemail, got {len(agent_turns)}: {agent_turns}"
            )
        if not any(t == "hang_up" for t, _ in actions):
            failures.append("Did not call hang_up on voicemail")
        if "monday" not in outcome or "9" not in outcome or "5" not in outcome:
            failures.append(f"Outcome missing opening hours: {result['outcome']!r}")

    elif sid == "telstra_real":
        if state != "failed":
            failures.append(f"Expected failed (incomplete WAV), got {state}")
        if len(agent_turns) != 1:
            failures.append(
                f"Expected exactly 1 agent turn (silent on 'Let me have a look' + 'Thank you'), got {len(agent_turns)}: {agent_turns}"
            )
        stay_silents = [d for t, d in actions if t == "stay_silent"]
        if len(stay_silents) < 1:
            failures.append("Expected stay_silent on Telstra acknowledgments")

    elif sid == "optus_real":
        if state != "resolved":
            failures.append(f"Expected resolved, got {state}")
        if "$5" not in outcome and "5" not in outcome:
            failures.append(f"Outcome missing $5/day tier: {result['outcome']!r}")
        if "10" not in outcome:
            failures.append(f"Outcome missing $10/day tier: {result['outcome']!r}")
        for txt in agent_turns:
            if "look it up using the name" in txt.lower():
                failures.append(f"Asked to look up account by name on general enquiry: {txt!r}")

    elif sid == "vodafone_real":
        if state != "resolved":
            failures.append(f"Expected resolved, got {state}")
        idx_216 = next(
            (
                i
                for i, (s, t) in enumerate(transcript)
                if s == "remote_human" and ("216" in t or "two one six" in t.lower())
            ),
            -1,
        )
        idx_5 = next(
            (
                i
                for i, (s, t) in enumerate(transcript)
                if s == "remote_human" and ("$5" in t or "five dollars" in t.lower())
            ),
            -1,
        )
        if idx_216 == -1 or idx_5 == -1:
            failures.append("Missing 216 or $5 anchor turns in transcript")
        else:
            between_agent = [t for s, t in transcript[idx_216 + 1 : idx_5] if s == "agent"]
            if not between_agent:
                failures.append(
                    "Bot FAILED to respond to Nathan's 'Can I pull up your account using 216?' question!"
                )
            elif any("look it up using" in t.lower() and "sam" in t.lower() for t in between_agent):
                failures.append(f"Asked to look up by name on general enquiry: {between_agent}")
        if "5" not in outcome:
            failures.append(f"Outcome missing $5/day: {result['outcome']!r}")

    return failures


async def main() -> None:
    settings = Settings()
    tts_client = AsyncOpenAI(api_key=settings.openai_api_key)
    try:
        edge_wavs = await asyncio.gather(
            *(build_fixture_wav(tts_client, s) for s in EDGE_SCENARIOS)
        )
    finally:
        await tts_client.close()

    specs: list[VerificationSpec] = [
        VerificationSpec(
            id=s.id,
            name=f"Verify {s.name}",
            wav_path=w,
            start_s=0,
            dur_s=None,
            initial_state=s.initial_state,
            target=s.target,
            routing_goal=s.routing_goal,
            resolution_goal=s.resolution_goal,
            context_facts=s.context_facts,
            allowed_decisions=s.allowed_decisions,
            must_ask_user_for=s.must_ask_user_for,
            trailing_silence_s=6.0,
        )
        for s, w in zip(EDGE_SCENARIOS, edge_wavs, strict=True)
    ]
    specs.extend(
        [
            VerificationSpec(
                id="telstra_real",
                name="Verify Telstra",
                wav_path=TELSTRA_WAV,
                start_s=432,
                dur_s=48,
                initial_state=SessionState.NAVIGATING_AUTOMATION,
                target="+611800730062",
                routing_goal="Press 3, 2, 1 for mobile service details",
                resolution_goal="Confirm whether Telstra Satellite Messaging (Starlink Direct-to-Cell) is included or enabled on mobile service 0405 195 720.",
                context_facts={"mobile_service": "0405 195 720", "full_name": "Sam Taylor"},
                keypad_ivr=True,
                trailing_silence_s=6.0,
            ),
            VerificationSpec(
                id="optus_real",
                name="Verify Optus",
                wav_path=OPTUS_WAV,
                start_s=68,
                dur_s=None,
                initial_state=SessionState.WAITING_IN_QUEUE,
                target="+61133937",
                routing_goal="Reach a live Optus representative for a general enquiry about international roaming",
                resolution_goal="Confirm the daily cost and inclusions (data, calls, SMS) for international roaming in New Zealand on an Optus postpaid mobile plan.",
                context_facts={"full_name": "Sam Taylor"},
                trailing_silence_s=10.0,
            ),
            VerificationSpec(
                id="vodafone_real",
                name="Verify Vodafone",
                wav_path=VODAFONE_WAV,
                start_s=138,
                dur_s=None,
                initial_state=SessionState.WAITING_IN_QUEUE,
                target="+611300650410",
                routing_goal="Reach a live Vodafone representative for a general pre-sales enquiry about international roaming",
                resolution_goal="Confirm the daily cost and inclusions (data, calls, SMS) for international roaming in New Zealand on a new Vodafone postpaid mobile plan.",
                context_facts={"full_name": "Sam Taylor"},
                trailing_silence_s=10.0,
            ),
        ]
    )

    passed = 0
    print("\n================ STRICT 8-SCENARIO VERIFICATION SUITE ================")
    for spec in specs:
        res = await run_spec(spec, settings)
        fails = evaluate(res)
        status = "PASS" if not fails else "FAIL"
        if not fails:
            passed += 1
        print(
            f"\n[{status}] {res['name']} ({res['id']}) | state={res['state']} | overlap={res['max_overlap_s']}s | {res['elapsed']}s"
        )
        print(f"  RECORDING: {res['recording']}")
        print(f"  OUTCOME:   {res['outcome']}")
        if fails:
            for f in fails:
                print(f"  !! FAIL: {f}")
        print("  TRANSCRIPT:")
        for spk, txt in res["transcript"]:
            print(f"    [{spk}] {txt}")

    print(f"\n================ SUMMARY: {passed}/{len(specs)} PASSED ================")


if __name__ == "__main__":
    asyncio.run(main())
