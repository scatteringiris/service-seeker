#!/usr/bin/env python3
"""Autonomous 5-Phase Real-Audio E2E Voice & Contact Centre Simulator Evaluation (Stage 1)."""

import argparse
import asyncio
import json
import sys
import time
from typing import Any

import uvicorn

from service_seeker.app import create_app
from service_seeker.config import get_settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager
from service_seeker.testing.contact_centre_sim import (
    TwilioContactCentreSimulator,
    generate_hold_music_ulaw,
    generate_silence_ulaw,
    synthesize_tts_ulaw,
    transcribe_pcm_8k,
)


async def _wait_for_condition(
    predicate: Any,
    *,
    timeout: float,
    poll_interval: float = 0.1,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(poll_interval)
    return bool(predicate())


async def run_stage1_evaluation(*, port: int = 8788, wav_out: str = "") -> dict[str, Any]:
    """Run the 5-phase real-audio Contact Centre evaluation and return full telemetry."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required to run the real-audio E2E voice evaluation.")

    print(
        "==> [Stage 1] Synthesizing Contact Centre IVR, Hold Announcements, and Sarah TTS audio..."
    )
    (
        ivr_menu_ulaw,
        hold_transfer_ulaw,
        comfort_1_ulaw,
        sarah_pickup_ulaw,
        sarah_midcall_hold_ulaw,
        midcall_comfort_ulaw,
        sarah_return_ulaw,
    ) = await asyncio.gather(
        synthesize_tts_ulaw(
            "Welcome to Acme Broadband. For new sales, press 1. "
            "For NBN technical fault support, press 2. For billing inquiries, press 3.",
            api_key=settings.openai_api_key,
            voice="alloy",
        ),
        synthesize_tts_ulaw(
            "Please hold while we connect you to the next available NBN technical specialist.",
            api_key=settings.openai_api_key,
            voice="alloy",
        ),
        synthesize_tts_ulaw(
            "Your call is important to us. All of our representatives are currently busy "
            "assisting other callers. Please continue to hold.",
            api_key=settings.openai_api_key,
            voice="alloy",
        ),
        synthesize_tts_ulaw(
            "Hello, thanks for waiting, this is Sarah in NBN technical support. "
            "How can I help you today?",
            api_key=settings.openai_api_key,
            voice="nova",
        ),
        synthesize_tts_ulaw(
            "Got it, I see fault ticket I N C 9 8 7 6 5 under Alex. "
            "Please hold on the line for just a moment while I check the technician dispatch schedule.",
            api_key=settings.openai_api_key,
            voice="nova",
        ),
        synthesize_tts_ulaw(
            "Thank you for holding, please stay on the line.",
            api_key=settings.openai_api_key,
            voice="alloy",
        ),
        synthesize_tts_ulaw(
            "Hi again, thanks for holding! Good news, the NBN technician is scheduled for "
            "tomorrow between 9 AM and 12 PM under confirmation code NBN-4455. "
            "Is there anything else I can help with today?",
            api_key=settings.openai_api_key,
            voice="nova",
        ),
    )
    comfort_2_ulaw = comfort_1_ulaw
    hold_music_3s_ulaw = generate_hold_music_ulaw(3.0)

    session_manager = SessionManager(settings=settings)
    app = create_app(
        settings=settings.model_copy(update={"allow_unauthenticated_http": True}),
        session_manager=session_manager,
    )

    brief = CaseBrief(
        session_id="e2e_stage1_sim",
        channel=ChannelType.VOICE,
        target="+611300000000",
        company_name="Acme Broadband",
        caller_name="Alex",
        routing_goal="Reach NBN technical fault support (option 2)",
        resolution_goal=(
            "Check the status of NBN fault ticket #INC98765 under Alex and get the "
            "scheduled technician appointment window and confirmation code"
        ),
        context_facts={
            "fault_ticket": "INC98765",
            "account_holder": "Alex",
        },
        allowed_decisions=[
            "Accept and confirm any technician appointment window scheduled for tomorrow",
        ],
        disclose_ai=True,
    )
    session = ManagedSession(brief)
    session.set_state(SessionState.CONNECTING, detail="Stage 1 simulator session initialized")
    session_manager._sessions[brief.session_id] = session

    uv_config = uvicorn.Config(
        app=app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
    )
    server = uvicorn.Server(uv_config)
    server_task = asyncio.create_task(server.serve())
    await _wait_for_condition(lambda: server.started, timeout=10.0)

    ws_url = f"ws://127.0.0.1:{port}/ws/{brief.session_id}"
    sim = TwilioContactCentreSimulator(
        ws_url=ws_url,
        ws_token=session.ws_token,
        stream_sid="MZ_STAGE1_ACME_01",
        call_sid="CA_STAGE1_ACME_01",
    )

    telemetry: dict[str, Any] = {
        "session_id": brief.session_id,
        "phases": {},
        "assertions": {},
        "latencies_ms": {},
    }

    try:
        print(f"==> [Stage 1] Connecting Twilio Media Stream Simulator to {ws_url}...")
        await sim.connect()
        # Allow OpenAI Realtime WebSocket handshake + session.update to settle
        await sim.stream_ulaw(generate_silence_ulaw(2.5), label="initial_handshake_silence")

        # ------------------------------------------------------------------
        # PHASE 1: IVR Menu Navigation & Physical Goertzel DTMF Verification
        # ------------------------------------------------------------------
        print("==> [Phase 1] Streaming Acme Broadband IVR Menu...")
        t_ivr_end = await sim.stream_ulaw(ivr_menu_ulaw, label="phase1_ivr_menu")
        dtmf_hit = await sim.wait_for_dtmf("2", timeout=15.0)
        dtmf_latency_ms = (dtmf_hit.detected_at - t_ivr_end) * 1000.0
        # Stream 1.0s post-DTMF silence to confirm bot does not babble out loud
        await sim.stream_ulaw(generate_silence_ulaw(1.0), label="phase1_post_dtmf_silence")

        phase1_passed = (
            "2" in session.status.dtmf_history and dtmf_hit.digit == "2" and len(sim.bot_turns) == 0
        )
        telemetry["phases"]["phase1_ivr"] = {
            "dtmf_history": list(session.status.dtmf_history),
            "goertzel_detected_digit": dtmf_hit.digit,
            "goertzel_row_hz": dtmf_hit.row_hz,
            "goertzel_col_hz": dtmf_hit.col_hz,
            "goertzel_power_ratio": round(dtmf_hit.power_ratio, 3),
            "ivr_end_to_dtmf_ms": round(dtmf_latency_ms, 1),
            "bot_spoken_turns_during_ivr": len(sim.bot_turns),
        }
        telemetry["assertions"]["assertion_1_ivr_dtmf_and_silent"] = phase1_passed
        telemetry["latencies_ms"]["phase1_ivr_end_to_dtmf_ms"] = round(dtmf_latency_ms, 1)
        print(
            f"    [Phase 1 Result] PASS={phase1_passed} | dtmf_history={session.status.dtmf_history} | "
            f"Goertzel={dtmf_hit.digit} ({dtmf_hit.row_hz}Hz+{dtmf_hit.col_hz}Hz, ratio={dtmf_hit.power_ratio:.2f}) | "
            f"bot_spoken_turns={len(sim.bot_turns)}"
        )

        # ------------------------------------------------------------------
        # PHASE 2: Hold Queue Transfer + Hold Music + 2 Comfort Announcements
        # ------------------------------------------------------------------
        print(
            "==> [Phase 2] Streaming Transfer-to-Queue, Hold Music Chords, and 2 Comfort Announcements..."
        )
        await sim.stream_ulaw(hold_transfer_ulaw, label="phase2_hold_transfer")
        await sim.stream_ulaw(generate_silence_ulaw(1.4), label="phase2_gap_1")
        await sim.stream_ulaw(hold_music_3s_ulaw, label="phase2_hold_music_1")
        await sim.stream_ulaw(generate_silence_ulaw(1.4), label="phase2_gap_2")
        await sim.stream_ulaw(comfort_1_ulaw, label="phase2_comfort_1")
        await sim.stream_ulaw(generate_silence_ulaw(1.4), label="phase2_gap_3")
        await sim.stream_ulaw(hold_music_3s_ulaw, label="phase2_hold_music_2")
        await sim.stream_ulaw(generate_silence_ulaw(1.4), label="phase2_gap_4")
        await sim.stream_ulaw(comfort_2_ulaw, label="phase2_comfort_2")
        await sim.stream_ulaw(generate_silence_ulaw(2.2), label="phase2_post_comfort_2_settle")
        await _wait_for_condition(
            lambda: session.status.hold_announcements_filtered >= 3,
            timeout=3.0,
        )

        phase2_passed = (
            session.status.state == SessionState.WAITING_IN_QUEUE
            and session.status.hold_announcements_filtered >= 2
            and len(sim.bot_turns) == 0
        )
        telemetry["phases"]["phase2_hold_queue"] = {
            "session_state": session.status.state.value,
            "hold_announcements_filtered": session.status.hold_announcements_filtered,
            "bot_spoken_turns_during_hold": len(sim.bot_turns),
        }
        telemetry["assertions"]["assertion_2_hold_filtered_zero_s2s_replies"] = phase2_passed
        print(
            f"    [Phase 2 Result] PASS={phase2_passed} | state={session.status.state.value} | "
            f"hold_announcements_filtered={session.status.hold_announcements_filtered} | "
            f"bot_spoken_turns={len(sim.bot_turns)}"
        )

        # ------------------------------------------------------------------
        # PHASE 3: Live Human Agent Pickup (Sarah) — Zero-Pause Readiness Check
        # ------------------------------------------------------------------
        print("==> [Phase 3] Streaming Live Human Representative Pickup (Sarah)...")
        turns_before_phase3 = len(sim.bot_turns)
        t_sarah_pickup_end = await sim.stream_ulaw(sarah_pickup_ulaw, label="phase3_sarah_pickup")
        turn3 = await sim.wait_for_bot_turn(min_turn_count=turns_before_phase3 + 1, timeout=22.0)

        phase3_speech_end_to_first_audio_ms = (turn3.first_audio_at - t_sarah_pickup_end) * 1000.0
        # Subtract the 900ms hold-mode Silero VAD stop_secs window to get post-VAD-stop pipeline latency
        phase3_vad_stop_to_first_audio_ms = max(0.0, phase3_speech_end_to_first_audio_ms - 900.0)
        turn3.transcript = await transcribe_pcm_8k(turn3.pcm_8k, api_key=settings.openai_api_key)

        # Wait briefly for LLMAssistantAggregator to append the agent transcript turn
        await asyncio.sleep(0.5)
        agent_transcripts_p3 = [t.text for t in session.status.transcript if t.speaker == "agent"]
        combined_p3_text = f"{turn3.transcript} {' '.join(agent_transcripts_p3)}".lower()
        mentions_goal = any(
            kw in combined_p3_text
            for kw in ("98765", "nine eight", "fault", "ticket", "technician", "alex", "nbn")
        )
        phase3_passed = (
            session.status.state == SessionState.IN_CONVERSATION
            and mentions_goal
            and turn3.duration_secs > 1.0
        )
        telemetry["phases"]["phase3_human_pickup"] = {
            "session_state": session.status.state.value,
            "speech_end_to_bot_first_audio_ms": round(phase3_speech_end_to_first_audio_ms, 1),
            "vad_stop_to_bot_first_audio_ms": round(phase3_vad_stop_to_first_audio_ms, 1),
            "bot_audio_duration_secs": round(turn3.duration_secs, 2),
            "wire_stt_transcript": turn3.transcript,
            "session_agent_transcripts": agent_transcripts_p3,
        }
        telemetry["assertions"]["assertion_3_human_pickup_coherent_response"] = phase3_passed
        telemetry["latencies_ms"]["phase3_speech_end_to_first_audio_ms"] = round(
            phase3_speech_end_to_first_audio_ms, 1
        )
        telemetry["latencies_ms"]["phase3_vad_stop_to_first_audio_ms"] = round(
            phase3_vad_stop_to_first_audio_ms, 1
        )
        print(
            f"    [Phase 3 Result] PASS={phase3_passed} | state={session.status.state.value} | "
            f"speech_end_to_first_audio={phase3_speech_end_to_first_audio_ms:.0f}ms "
            f"(post_vad_stop={phase3_vad_stop_to_first_audio_ms:.0f}ms) | "
            f"bot_reply={turn3.transcript!r}"
        )

        # ------------------------------------------------------------------
        # PHASE 4: Mid-Call Hold Request, Hold Comfort Announcement & Return
        # ------------------------------------------------------------------
        print("==> [Phase 4] Streaming Sarah's Mid-Call Hold Request...")
        turns_before_midhold = len(sim.bot_turns)
        filtered_before_midhold = session.status.hold_announcements_filtered
        await sim.stream_ulaw(sarah_midcall_hold_ulaw, label="phase4_sarah_midcall_hold")

        # Wait for bot to either call enter_hold_mode (state -> WAITING_IN_QUEUE) or finish its brief verbal ack
        await _wait_for_condition(
            lambda: (
                session.status.state == SessionState.WAITING_IN_QUEUE
                or len(sim.bot_turns) > turns_before_midhold
            ),
            timeout=12.0,
        )
        # Allow any trailing audio frames of the ack turn to finish and _on_assistant_turn_stopped to fire
        await sim.stream_ulaw(generate_silence_ulaw(1.5), label="phase4_post_ack_settle")

        turns_before_midhold_comfort = len(sim.bot_turns)
        print(
            f"    [Phase 4 Mid-Hold Ack] state={session.status.state.value} | "
            f"bot_turns_after_ack={turns_before_midhold_comfort}"
        )

        print("==> [Phase 4] Streaming Mid-Call Hold Comfort Announcement...")
        await sim.stream_ulaw(midcall_comfort_ulaw, label="phase4_midcall_comfort")
        await sim.stream_ulaw(generate_silence_ulaw(2.2), label="phase4_post_comfort_settle")

        midhold_silent = len(sim.bot_turns) == turns_before_midhold_comfort
        midhold_filtered = session.status.hold_announcements_filtered > filtered_before_midhold
        print(
            f"    [Phase 4 Mid-Hold Comfort Check] silent={midhold_silent} | "
            f"filtered_incremented={midhold_filtered} (total={session.status.hold_announcements_filtered})"
        )

        print(
            "==> [Phase 4] Streaming Sarah Returning from Hold with Appointment & Reference Code..."
        )
        turns_before_return = len(sim.bot_turns)
        t_sarah_return_end = await sim.stream_ulaw(sarah_return_ulaw, label="phase4_sarah_return")
        turn4 = await sim.wait_for_bot_turn(min_turn_count=turns_before_return + 1, timeout=22.0)

        phase4_speech_end_to_first_audio_ms = (turn4.first_audio_at - t_sarah_return_end) * 1000.0
        phase4_vad_stop_to_first_audio_ms = max(0.0, phase4_speech_end_to_first_audio_ms - 900.0)
        turn4.transcript = await transcribe_pcm_8k(turn4.pcm_8k, api_key=settings.openai_api_key)

        # ------------------------------------------------------------------
        # PHASE 5: Call Completion & Outcome Summary Verification
        # ------------------------------------------------------------------
        print("==> [Phase 5] Waiting for complete_call(outcome='resolved', ...)...")
        await _wait_for_condition(
            lambda: session.status.state == SessionState.RESOLVED,
            timeout=15.0,
        )

        all_agent_text = " ".join(
            [turn4.transcript]
            + [t.text for t in session.status.transcript if t.speaker == "agent"]
            + [session.status.outcome_summary or ""]
        ).lower()
        confirms_details = any(
            kw in all_agent_text for kw in ("4455", "four four", "9", "12", "tomorrow", "nbn")
        )
        phase4_passed = midhold_silent and midhold_filtered and confirms_details
        phase5_passed = (
            session.status.state == SessionState.RESOLVED
            and bool(session.status.outcome_summary)
            and confirms_details
        )

        telemetry["phases"]["phase4_midcall_hold_and_return"] = {
            "midhold_silent_during_comfort": midhold_silent,
            "midhold_comfort_filtered": midhold_filtered,
            "total_hold_announcements_filtered": session.status.hold_announcements_filtered,
            "return_speech_end_to_bot_first_audio_ms": round(
                phase4_speech_end_to_first_audio_ms, 1
            ),
            "return_vad_stop_to_bot_first_audio_ms": round(phase4_vad_stop_to_first_audio_ms, 1),
            "wire_stt_closing_transcript": turn4.transcript,
        }
        telemetry["phases"]["phase5_completion"] = {
            "final_state": session.status.state.value,
            "outcome_summary": session.status.outcome_summary,
            "total_queue_seconds": round(session.status.total_queue_seconds, 2),
        }
        telemetry["assertions"]["assertion_4_midcall_hold_and_confirmation"] = phase4_passed
        telemetry["assertions"]["assertion_5_resolved_with_outcome_summary"] = phase5_passed
        telemetry["latencies_ms"]["phase4_return_speech_end_to_first_audio_ms"] = round(
            phase4_speech_end_to_first_audio_ms, 1
        )
        telemetry["latencies_ms"]["phase4_return_vad_stop_to_first_audio_ms"] = round(
            phase4_vad_stop_to_first_audio_ms, 1
        )

        telemetry["transcript"] = [
            {
                "speaker": t.speaker,
                "text": t.text,
                "metadata": t.metadata,
            }
            for t in session.status.transcript
        ]
        telemetry["actions"] = [
            {
                "action_type": a.action_type,
                "detail": a.detail,
            }
            for a in session.status.actions
        ]
        telemetry["all_passed"] = all(telemetry["assertions"].values())

        print(
            f"    [Phase 4 & 5 Result] PASS_P4={phase4_passed} PASS_P5={phase5_passed} | "
            f"final_state={session.status.state.value} | "
            f"outcome_summary={session.status.outcome_summary!r} | "
            f"closing_reply={turn4.transcript!r}"
        )
        if wav_out:
            sim.export_recording_wav(wav_out)
            telemetry["recording_wav"] = wav_out
        return telemetry

    finally:
        await sim.close()
        server.should_exit = True
        try:
            await asyncio.wait_for(server_task, timeout=5.0)
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 E2E Voice Simulator Evaluation.")
    parser.add_argument("--port", type=int, default=8788, help="Local uvicorn port for evaluation.")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON telemetry.")
    parser.add_argument("--wav-out", default="", help="Optional path to write mixed call WAV.")
    args = parser.parse_args()

    telemetry = asyncio.run(run_stage1_evaluation(port=args.port, wav_out=args.wav_out))
    print("\n================ STAGE 1 E2E VOICE TELEMETRY SCORECARD ================")
    print(json.dumps(telemetry, indent=2))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(telemetry, f, indent=2)

    if not telemetry.get("all_passed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
