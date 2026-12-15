"""Live E2E test for VoiceChannelDriver FIFO queuing + SessionScheduler + MCP interplay.

Runs REAL full-duplex OpenAI Realtime voice pipelines (Imogen <-> live AI rep) through
VoiceChannelDriver's InProcessWebSocketPair, SessionManager, SessionScheduler, and MCP server:

  1. Scheduled Call 1 (Vero Insurance) fires at t=0 via SessionScheduler -> dials immediately.
  2. Parallel Email job fires at t=0 via SessionScheduler -> runs IMMEDIATELY alongside Call 1.
  3. Ad-hoc Call 2 (Arlo Support) fires via MCP `start_service_session` while Call 1 is live ->
     MUST queue at position 1 (zero SIP concurrency collision).
  4. Ad-hoc Call 3 (CancelMe Co) fires via MCP `start_service_session` -> queues at position 2,
     then is cancelled via MCP `end_service_session` -> MUST NEVER dial.
  5. Scheduled Call 4 (Optus Support) is due at t=0 -> stays deferred by SessionScheduler until
     Call 1 AND queued Call 2 finish, then fires automatically.

Verifies:
  - max_concurrent_active_calls == 1 across the entire run
  - Exact dial order: [Call 1 (Vero), Call 2 (Arlo), Call 4 (Optus)]
  - Call 3 (cancelled while queued) NEVER dials and ends in CANCELLED
  - Cooldown gap >= configured cooldown between Call 1->2 and Call 2->4
  - Real two-way stereo audio (L-channel rep RMS > 100 AND R-channel Imogen RMS > 100) on ALL 3 calls
  - Parallel non-voice job starts while Call 1 is still active
  - Full cleanup of temporary recordings & scheduler state on exit
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import sys
import tempfile
import time
import wave
from datetime import timedelta
from pathlib import Path
from typing import Any

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.voice.driver import VoiceChannelDriver
from service_seeker.config import Settings, get_settings
from service_seeker.core.models import (
    TERMINAL_STATES,
    CaseBrief,
    ChannelType,
    SessionState,
    utc_now,
)
from service_seeker.core.scheduler import SessionScheduler
from service_seeker.core.session_manager import ManagedSession, SessionManager
from service_seeker.mcp.server import create_mcp_server
from service_seeker.testing.realtime_rep_sim import RealtimeRepSimulator, RepPersona


def _wav_channel_rms(wav_path: Path) -> tuple[float, float, float]:
    """Return (left_rms, right_rms, duration_secs) for a 16-bit stereo WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        rate = wf.getframerate()
        raw = wf.readframes(n_frames)
    duration = n_frames / float(rate) if rate else 0.0
    if n_channels != 2 or n_frames == 0:
        return (0.0, 0.0, duration)
    samples = struct.unpack(f"<{n_frames * 2}h", raw)
    left = samples[0::2]
    right = samples[1::2]
    l_rms = math.sqrt(sum(s * s for s in left) / len(left))
    r_rms = math.sqrt(sum(s * s for s in right) / len(right))
    return (l_rms, r_rms, duration)


class SimulatedLocalSipCall:
    """Drop-in replacement for SipCallSession backed by a real RealtimeRepSimulator."""

    def __init__(
        self,
        *,
        session_id: str,
        target: str,
        ws_token: str,
        call_sid: str,
        settings: Settings,
        status_callback: Any,
        media_ws: Any,
        personas_by_target: dict[str, RepPersona],
        tracker: dict[str, Any],
    ) -> None:
        self.session_id = session_id
        self.target = target
        self.call_sid = call_sid
        self._settings = settings
        self._status_callback = status_callback
        self._media_ws = media_ws
        self._persona = personas_by_target[target]
        self._tracker = tracker
        self._sim = RealtimeRepSimulator(
            persona=self._persona,
            api_key=settings.openai_api_key,
            stream_sid=f"MZ_E2E_{session_id}",
            call_sid=call_sid,
        )

    async def run(self) -> None:
        self._tracker["active"] += 1
        self._tracker["max_active"] = max(self._tracker["max_active"], self._tracker["active"])
        self._tracker["dial_order"].append((self.session_id, self._persona.company_name))
        self._tracker["dial_times"][self.session_id] = time.monotonic()
        print(
            f"  [DIAL] {self._persona.company_name} ({self.session_id}) started "
            f"(active={self._tracker['active']}, max={self._tracker['max_active']})"
        )
        try:
            await self._status_callback(
                {"type": "call_status", "status": "answered", "detail": "SIP 200 OK (E2E)"}
            )
            await self._sim.run(self._media_ws)
        finally:
            self._tracker["active"] -= 1
            self._tracker["end_times"][self.session_id] = time.monotonic()
            print(
                f"  [HANGUP] {self._persona.company_name} ({self.session_id}) ended "
                f"(active={self._tracker['active']})"
            )

    async def hangup(self) -> None:
        self._sim._stop_event.set()

    async def send_dtmf(self, digits: str) -> None:
        pass


class ParallelEmailStub(ChannelDriver):
    """Non-voice driver verifying parallel execution alongside active voice calls."""

    def __init__(self) -> None:
        self.started_at: dict[str, float] = {}

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.EMAIL

    async def start_session(self, session: ManagedSession) -> None:
        self.started_at[session.status.session_id] = time.monotonic()
        session.status.outcome_summary = "Parallel email dispatched immediately."
        session.set_state(SessionState.RESOLVED, detail="Email dispatched")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        if session.status.state not in TERMINAL_STATES:
            session.set_state(SessionState.CANCELLED, detail=reason)


def _decode_mcp(raw: Any) -> dict[str, Any]:
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
        return raw[1]
    if hasattr(raw, "structured_content") and isinstance(raw.structured_content, dict):
        return raw.structured_content
    if hasattr(raw, "content") and raw.content:
        return json.loads(raw.content[0].text)
    return dict(raw)


async def _wait_until(predicate: Any, timeout: float, label: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.1)
    raise TimeoutError(f"Timed out after {timeout}s waiting for: {label}")


async def main() -> int:
    base_settings = get_settings()
    if not base_settings.openai_api_key:
        print("ERROR: OPENAI_API_KEY not configured.", file=sys.stderr)
        return 2

    cooldown_secs = 2.0
    personas: dict[str, RepPersona] = {
        "+611300888073": RepPersona(
            id="vero_rep",
            company_name="Vero Insurance",
            rep_name="Mark",
            voice="ash",
            opening_cue="Answer the phone concisely: 'Vero Claims, Mark speaking, how can I help?'",
            system_prompt=(
                "You are Mark at Vero Insurance Claims. Keep answers very brief (1-2 sentences). "
                "When the caller gives claim number CLM-100200, confirm immediately: "
                "'Thanks, I see claim CLM-100200 — the inspection photos from the repairer arrived "
                "this morning and an assessor will approve the rework by tomorrow afternoon.' "
                "When they thank you or wrap up, say 'You're welcome, bye!' and call end_call."
            ),
            max_duration_secs=55.0,
        ),
        "+611800619567": RepPersona(
            id="arlo_rep",
            company_name="Arlo Support",
            rep_name="Priya",
            voice="coral",
            opening_cue="Answer the phone concisely: 'Arlo Support, Priya speaking, how can I help?'",
            system_prompt=(
                "You are Priya at Arlo Support. Keep answers very brief (1-2 sentences). "
                "When the caller asks about case ARLO-9921 for a doorbell chime issue, confirm: "
                "'I have case ARLO-9921 open — a replacement chime kit is shipping via Express Post "
                "today, tracking number AP88421.' "
                "When they thank you or wrap up, say 'Happy to help, goodbye!' and call end_call."
            ),
            max_duration_secs=55.0,
        ),
        "+611300300937": RepPersona(
            id="optus_rep",
            company_name="Optus Support",
            rep_name="Liam",
            voice="ballad",
            opening_cue="Answer the phone concisely: 'Optus Support, Liam here, how can I help?'",
            system_prompt=(
                "You are Liam at Optus Support. Keep answers very brief (1-2 sentences). "
                "When the caller asks about ticket OPT-4410 for an NBN outage credit, confirm: "
                "'Ticket OPT-4410 is approved — a $25 outage credit has been applied to the next bill.' "
                "When they thank you or wrap up, say 'No worries, bye!' and call end_call."
            ),
            max_duration_secs=55.0,
        ),
    }

    tracker: dict[str, Any] = {
        "active": 0,
        "max_active": 0,
        "dial_order": [],
        "dial_times": {},
        "end_times": {},
    }

    with tempfile.TemporaryDirectory(prefix="ss_e2e_queue_") as tmpdir:
        tmp = Path(tmpdir)
        settings = base_settings.model_copy(
            update={
                "safe_mode": False,
                "sip_username": "e2e-local-sip",
                "sip_password": "e2e-password",
                "sip_server": "e2e.local",
                "record_calls": True,
                "recordings_dir": str(tmp / "recordings"),
                "scheduler_state_file": str(tmp / "scheduler.json"),
                "notify_mode": "none",
                "profile_path": "",
            }
        )

        def _sip_factory(**kwargs: Any) -> SimulatedLocalSipCall:
            return SimulatedLocalSipCall(
                **kwargs,
                personas_by_target=personas,
                tracker=tracker,
            )

        voice_driver = VoiceChannelDriver(
            settings=settings,
            sip_call_factory=_sip_factory,
            voice_cooldown_secs=cooldown_secs,
        )
        email_driver = ParallelEmailStub()

        sm = SessionManager(settings=settings)
        sm.register_driver(voice_driver)
        sm.register_driver(email_driver)

        scheduler = SessionScheduler(
            session_manager=sm,
            settings=settings,
            voice_cooldown_secs=cooldown_secs,
        )
        mcp = create_mcp_server(
            session_manager=sm,
            settings=settings,
            scheduler=scheduler,
        )

        print("=== Live E2E Voice Queuing Test ===")
        try:
            now = utc_now()
            # 1. Schedule Call 1 (Vero), Call 4 (Optus), and Parallel Email at t=now
            scheduler.schedule(
                brief=CaseBrief(
                    session_id="e2e_vero_01",
                    channel=ChannelType.VOICE,
                    target="+611300888073",
                    company_name="Vero Insurance",
                    caller_name="Alex",
                    routing_goal="Speak to Claims",
                    resolution_goal=(
                        "Get status update on claim CLM-100200 (repairer inspection photos). "
                        "Once confirmed, thank them and hang up."
                    ),
                    context_facts={"claim_number": "CLM-100200"},
                    notify_mode="none",
                ),
                scheduled_for=now - timedelta(milliseconds=10),
            )
            j_optus = scheduler.schedule(
                brief=CaseBrief(
                    session_id="e2e_optus_04",
                    channel=ChannelType.VOICE,
                    target="+611300300937",
                    company_name="Optus Support",
                    caller_name="Alex",
                    routing_goal="Speak to Support",
                    resolution_goal=(
                        "Confirm $25 outage credit on ticket OPT-4410. "
                        "Once confirmed, thank them and hang up."
                    ),
                    context_facts={"ticket_number": "OPT-4410"},
                    notify_mode="none",
                ),
                scheduled_for=now + timedelta(milliseconds=50),
            )
            j_email = scheduler.schedule(
                brief=CaseBrief(
                    session_id="e2e_email_par",
                    channel=ChannelType.EMAIL,
                    target="support@example.com",
                    company_name="Parallel Email Co",
                    routing_goal="Email",
                    resolution_goal="Send parallel check",
                    notify_mode="none",
                ),
                scheduled_for=now - timedelta(milliseconds=10),
            )

            # Wait for Call 1 (Vero) AND Parallel Email to launch
            await _wait_until(
                lambda: "e2e_vero_01" in tracker["dial_times"],
                timeout=15.0,
                label="Vero call to dial",
            )
            await _wait_until(
                lambda: "e2e_email_par" in email_driver.started_at,
                timeout=5.0,
                label="Parallel email to dispatch",
            )
            assert j_email.status in ("completed", "running")
            assert j_optus.status == "pending", "Optus scheduled call should be deferred!"
            print("  [OK] Parallel email ran immediately alongside active Vero call.")
            print("  [OK] Scheduled Optus call deferred while Vero is live.")

            # 2. Fire ad-hoc Call 2 (Arlo) via MCP while Vero is live!
            arlo_res = _decode_mcp(
                await mcp.call_tool(
                    "start_service_session",
                    {
                        "target": "+611800619567",
                        "company_name": "Arlo Support",
                        "caller_name": "Alex",
                        "routing_goal": "Speak to Support",
                        "resolution_goal": (
                            "Check replacement chime shipping status for case ARLO-9921. "
                            "Once confirmed, thank them and hang up."
                        ),
                        "context_facts": {"case_number": "ARLO-9921"},
                        "notify_mode": "none",
                    },
                )
            )
            arlo_sid = arlo_res["session_id"]
            assert arlo_res.get("queued") is True, f"Expected Arlo queued=True, got {arlo_res}"
            assert arlo_res.get("queue_position") == 1
            print(f"  [OK] Ad-hoc Arlo ({arlo_sid}) queued at position 1 while Vero is live.")

            # 3. Fire ad-hoc Call 3 (CancelMe) via MCP -> queues at pos 2, then cancel!
            cancel_res = _decode_mcp(
                await mcp.call_tool(
                    "start_service_session",
                    {
                        "target": "+611300888073",
                        "company_name": "CancelMe Co",
                        "caller_name": "Alex",
                        "routing_goal": "Support",
                        "resolution_goal": "Should be cancelled before dialing",
                        "notify_mode": "none",
                    },
                )
            )
            cancel_sid = cancel_res["session_id"]
            assert cancel_res.get("queued") is True
            assert cancel_res.get("queue_position") == 2
            await mcp.call_tool(
                "end_service_session",
                {"session_id": cancel_sid, "reason": "E2E cancel queued test"},
            )
            assert sm.get_session(cancel_sid).status.state == SessionState.CANCELLED
            print(f"  [OK] Ad-hoc CancelMe ({cancel_sid}) cancelled cleanly while queued.")

            # 4. Wait for ALL 3 real voice calls (Vero -> Arlo -> Optus) to complete!
            await _wait_until(
                lambda: (
                    sm.get_session("e2e_vero_01").status.state in TERMINAL_STATES
                    and sm.get_session(arlo_sid).status.state in TERMINAL_STATES
                    and j_optus.status in ("completed", "failed", "cancelled")
                ),
                timeout=260.0,
                label="all 3 serialized live voice calls to complete",
            )
            # Wait briefly for watcher to settle
            await _wait_until(
                lambda: voice_driver.active_outbound_session_id is None,
                timeout=10.0,
                label="voice line release",
            )

            # Verify strict serialization & dial order
            assert tracker["max_active"] == 1, (
                f"Overlap detected! max_active={tracker['max_active']}"
            )
            dialed_names = [name for _, name in tracker["dial_order"]]
            assert dialed_names == ["Vero Insurance", "Arlo Support", "Optus Support"], (
                f"Unexpected dial order: {dialed_names}"
            )
            assert cancel_sid not in tracker["dial_times"], "Cancelled call must never dial!"

            # Verify cooldown gaps
            gap_1_2 = tracker["dial_times"][arlo_sid] - tracker["end_times"]["e2e_vero_01"]
            gap_2_4 = tracker["dial_times"]["e2e_optus_04"] - tracker["end_times"][arlo_sid]
            assert gap_1_2 >= cooldown_secs - 0.2, f"Gap 1->2 too short: {gap_1_2:.2f}s"
            assert gap_2_4 >= cooldown_secs - 0.2, f"Gap 2->4 too short: {gap_2_4:.2f}s"
            print(
                f"  [OK] Cooldown gaps verified: Vero->Arlo={gap_1_2:.2f}s, Arlo->Optus={gap_2_4:.2f}s"
            )

            # Verify two-way audio + transcripts + recordings on ALL 3 calls
            for sid, label in [
                ("e2e_vero_01", "Vero Insurance"),
                (arlo_sid, "Arlo Support"),
                ("e2e_optus_04", "Optus Support"),
            ]:
                sess = sm.get_session(sid)
                rec = sess.status.recording_path
                assert rec and Path(rec).is_file(), f"Missing recording for {label}"
                l_rms, r_rms, dur = _wav_channel_rms(Path(rec))
                agent_turns = [t for t in sess.status.transcript if t.speaker == "agent"]
                rep_turns = [t for t in sess.status.transcript if t.speaker == "remote_human"]
                print(
                    f"  [CALL] {label}: state={sess.status.state.value}, dur={dur:.1f}s, "
                    f"L_rms={l_rms:.0f}, R_rms={r_rms:.0f}, "
                    f"turns(agent={len(agent_turns)}, rep={len(rep_turns)})"
                )
                assert l_rms > 100.0, f"{label}: L-channel (rep) audio too quiet ({l_rms:.1f})"
                assert r_rms > 100.0, f"{label}: R-channel (Imogen) audio too quiet ({r_rms:.1f})"
                assert len(agent_turns) >= 1 and len(rep_turns) >= 1, f"{label}: missing transcript"
                assert sess.status.state == SessionState.RESOLVED, (
                    f"{label}: expected RESOLVED, got {sess.status.state.value}"
                )

            print("\nALL E2E VOICE QUEUING ASSERTIONS PASSED! (Temp files will now be cleaned up.)")
            return 0
        finally:
            await scheduler.stop()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
