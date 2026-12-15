"""Unit tests for the Realtime-vs-Realtime call-centre simulator."""

from __future__ import annotations

from service_seeker.testing.realtime_rep_sim import (
    CHUNK_BYTES_ULAW,
    SAMPLE_RATE_8K,
    RealtimeRepSimulator,
    RepPersona,
    synthesize_hold_music_ulaw,
)


def test_synthesize_hold_music_ulaw_produces_valid_8k_audio() -> None:
    audio = synthesize_hold_music_ulaw(2.0)
    assert len(audio) == 2 * SAMPLE_RATE_8K
    assert len(audio) % CHUNK_BYTES_ULAW == 0
    # Must not be flat silence
    assert len(set(audio)) > 10


def test_rep_simulator_builds_pcmu_session_update() -> None:
    persona = RepPersona(
        id="test_rep",
        company_name="Telstra",
        rep_name="Chloe",
        voice="coral",
        system_prompt="You are Chloe from Telstra.",
    )
    sim = RealtimeRepSimulator(
        persona=persona,
        api_key="sk-test",
        stream_sid="MZ_test",
        call_sid="CA_test",
    )
    evt = sim._build_session_update(
        instructions=persona.system_prompt,
        voice="coral",
        turn_detection_enabled=True,
    )
    assert evt["type"] == "session.update"
    assert evt["session"]["audio"]["input"]["format"] == {"type": "audio/pcmu"}
    assert evt["session"]["audio"]["output"]["format"] == {"type": "audio/pcmu"}
    assert evt["session"]["audio"]["output"]["voice"] == "coral"
    assert evt["session"]["audio"]["input"]["turn_detection"]["type"] == "semantic_vad"
    tool_names = {t["name"] for t in evt["session"]["tools"]}
    assert tool_names == {"put_caller_on_hold", "transfer_to_rep", "hang_up"}
