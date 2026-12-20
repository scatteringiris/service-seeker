"""Replay local chopped real-world PSTN Left-channel fixtures through `run_voice_pipeline`.

Fixtures live strictly outside the git repository (default:
`~/.local/share/service-seeker/replay_fixtures/manifest.json`) so real call audio
and personal details are never committed to version control.

Usage:
    .venv/bin/python scripts/replay_pstn_fixtures.py --live
    .venv/bin/python scripts/replay_pstn_fixtures.py --live --scenario dural_direct_pickup
"""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

from starlette.websockets import WebSocketState

from service_seeker.channels.voice.pipeline import run_voice_pipeline
from service_seeker.config import get_settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession


class _ReplayTwilioWS:
    """In-process Twilio Media Streams WebSocket for real PSTN WAV replay."""

    def __init__(self, stream_sid: str, call_sid: str) -> None:
        self.stream_sid = stream_sid
        self.call_sid = call_sid
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self._in_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.outbound_events: list[tuple[float, dict[str, Any]]] = []
        self._closed = False

    async def accept(self) -> None:
        return None

    async def push_json(self, payload: dict[str, Any]) -> None:
        await self._in_queue.put(json.dumps(payload))

    async def iter_text(self):
        while True:
            item = await self._in_queue.get()
            if item is None:
                break
            yield item

    async def receive(self) -> dict[str, Any]:
        item = await self._in_queue.get()
        if item is None:
            return {"type": "websocket.disconnect", "code": 1000}
        return {"type": "websocket.receive", "text": item}

    async def send_text(self, data: str) -> None:
        self.outbound_events.append((time.monotonic(), json.loads(data)))

    async def send_bytes(self, _data: bytes) -> None:
        return None

    async def close(self, code: int = 1000) -> None:
        if not self._closed:
            self._closed = True
            self.client_state = WebSocketState.DISCONNECTED
            await self._in_queue.put(None)


def _load_wav_mulaw_8k(wav_path: Path) -> bytes:
    """Read a mono or stereo WAV (extracting Left channel if stereo) as 8 kHz G.711 mu-law."""
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if ch == 2:
        raw = audioop.tomono(raw, sw, 1.0, 0.0)
    if sr != 8000:
        raw, _ = audioop.ratecv(raw, sw, 1, sr, 8000, None)
    if sw != 2:
        raw = audioop.lin2lin(raw, sw, 2)
    return audioop.lin2ulaw(raw, 2)


def _silence_mulaw(duration_secs: float) -> bytes:
    return audioop.lin2ulaw(b"\x00\x00" * int(8000 * duration_secs), 2)


async def _stream_mulaw(ws: _ReplayTwilioWS, ulaw: bytes) -> None:
    chunk_size = 160  # 20ms @ 8kHz
    t0 = time.monotonic()
    for idx in range(0, len(ulaw), chunk_size):
        chunk = ulaw[idx : idx + chunk_size]
        if len(chunk) < chunk_size:
            chunk = chunk + (b"\xff" * (chunk_size - len(chunk)))
        payload = base64.b64encode(chunk).decode("ascii")
        await ws.push_json(
            {
                "event": "media",
                "streamSid": ws.stream_sid,
                "media": {"payload": payload},
            }
        )
        target = t0 + ((idx // chunk_size) + 1) * 0.02
        delay = target - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)


def _non_silent_outbound_frames(
    events: list[tuple[float, dict[str, Any]]], t_start: float, t_end: float
) -> tuple[int, float | None]:
    """Count outbound audio frames above comfort-noise RMS and return first timestamp."""
    hits: list[float] = []
    for ts, ev in events:
        if t_start <= ts <= t_end and ev.get("event") == "media":
            raw = base64.b64decode(ev["media"]["payload"])
            pcm = audioop.ulaw2lin(raw, 2)
            if audioop.rms(pcm, 2) > 120:
                hits.append(ts)
    return len(hits), (hits[0] if hits else None)


async def run_fixture_scenario(
    scenario: dict[str, Any],
    fixtures_dir: Path,
) -> dict[str, Any]:
    settings = get_settings()
    sid = str(scenario["id"])
    stream_sid = f"MZ_PSTN_{sid}"
    call_sid = f"CA_PSTN_{sid}"
    ws = _ReplayTwilioWS(stream_sid=stream_sid, call_sid=call_sid)

    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+61280001234",
        company_name=str(scenario["company_name"]),
        caller_name="Sam",
        routing_goal=str(scenario["routing_goal"]),
        resolution_goal=str(scenario["resolution_goal"]),
        context_facts={"full_name": "Sam Taylor", "claim_number": "CLM-1042"},
        disclose_ai=True,
    )
    session = ManagedSession(brief=brief)
    session.set_state(SessionState.CONNECTING)
    session.driver_context["live_hold_switch_to_realtime_secs"] = float(
        scenario.get("hold_switch_secs", 300.0)
    )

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
            stream_sid=stream_sid,
            call_sid=call_sid,
            settings=settings,
        )
    )

    stage_results: list[dict[str, Any]] = []
    try:
        # Let gpt-live-1.2 finish WS handshake before streaming real PSTN audio
        await _stream_mulaw(ws, _silence_mulaw(2.5))

        for stage in scenario["stages"]:
            clip_path = fixtures_dir / str(stage["clip"])
            clip_ulaw = _load_wav_mulaw_8k(clip_path)
            clip_secs = len(clip_ulaw) / 8000.0
            trail_secs = float(stage.get("trailing_silence_secs", 4.5))

            dtmf_before = len(session.status.dtmf_history)
            holds_before = session.status.hold_announcements_filtered
            turns_before = len([t for t in session.status.transcript if t.speaker == "agent"])
            t_stage_start = time.monotonic()

            await _stream_mulaw(ws, clip_ulaw)
            t_clip_end = time.monotonic()
            await _stream_mulaw(ws, _silence_mulaw(trail_secs))
            t_stage_end = time.monotonic()

            dtmf_delta = list(session.status.dtmf_history[dtmf_before:])
            holds_delta = session.status.hold_announcements_filtered - holds_before
            agent_turns_delta = [t.text for t in session.status.transcript if t.speaker == "agent"][
                turns_before:
            ]
            non_silent_count, first_audio_ts = _non_silent_outbound_frames(
                ws.outbound_events, t_stage_start, t_stage_end
            )
            # Latency relative to end of remote clip (can be negative if overlapped slightly)
            first_after_clip = [
                ts
                for ts, ev in ws.outbound_events
                if t_clip_end - 0.5 <= ts <= t_stage_end
                and ev.get("event") == "media"
                and audioop.rms(audioop.ulaw2lin(base64.b64decode(ev["media"]["payload"]), 2), 2)
                > 120
            ]
            reply_latency = round(first_after_clip[0] - t_clip_end, 2) if first_after_clip else None

            checks: dict[str, bool] = {}
            if "expect_dtmf" in stage:
                checks["dtmf_matched"] = str(stage["expect_dtmf"]) in "".join(dtmf_delta)
            if stage.get("expect_spoke"):
                checks["spoke"] = non_silent_count > 12 or bool(agent_turns_delta)
            if stage.get("expect_silent"):
                checks["stayed_silent"] = not agent_turns_delta
            if stage.get("expect_hold_filtered"):
                checks["hold_filtered"] = holds_delta >= 1

            stage_results.append(
                {
                    "stage": stage["name"],
                    "clip_secs": round(clip_secs, 1),
                    "dtmf": dtmf_delta,
                    "holds_filtered": holds_delta,
                    "non_silent_frames": non_silent_count,
                    "reply_latency_secs": reply_latency,
                    "agent_turns": agent_turns_delta,
                    "checks": checks,
                    "passed": all(checks.values()),
                }
            )
    finally:
        await ws.push_json({"event": "stop", "streamSid": stream_sid})
        await ws.close()
        await asyncio.wait_for(pipeline_task, timeout=20.0)

    switched = any(a.action_type == "voice_engine_switched" for a in session.status.actions)
    expect_switch = bool(scenario.get("expect_switch", False))
    switch_ok = switched is expect_switch
    all_ok = switch_ok and all(s["passed"] for s in stage_results)

    return {
        "id": sid,
        "switched_to_realtime": switched,
        "switch_ok": switch_ok,
        "passed": all_ok,
        "stages": stage_results,
    }


async def main_async(args: argparse.Namespace) -> int:
    fixtures_dir = Path(args.fixtures_dir).expanduser()
    manifest_path = fixtures_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"Manifest not found at {manifest_path}", flush=True)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenarios = manifest.get("scenarios", [])
    if args.scenario:
        scenarios = [s for s in scenarios if s.get("id") == args.scenario]
        if not scenarios:
            print(f"No scenario matching {args.scenario!r}", flush=True)
            return 2

    all_passed = True
    results: list[dict[str, Any]] = []
    for sc in scenarios:
        print(f"\n=== Replaying real PSTN fixture: {sc['id']} ===", flush=True)
        res = await run_fixture_scenario(sc, fixtures_dir)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)
        if not res["passed"]:
            all_passed = False

    passed_count = sum(1 for r in results if r["passed"])
    print(f"\nPSTN Replay Summary: {passed_count}/{len(results)} scenarios passed.", flush=True)
    return 0 if all_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay local chopped real-world PSTN audio fixtures through run_voice_pipeline."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Required opt-in flag to run paid live OpenAI voice API sessions.",
    )
    parser.add_argument(
        "--fixtures-dir",
        default="~/.local/share/service-seeker/replay_fixtures",
        help="Directory containing local manifest.json and chopped WAV clips.",
    )
    parser.add_argument(
        "--scenario",
        default="",
        help="Optional single scenario id to run.",
    )
    args = parser.parse_args()
    if not args.live:
        print(
            "Refusing to run paid live OpenAI voice sessions without --live. "
            "Re-run with --live to execute.",
            flush=True,
        )
        sys.exit(2)
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
