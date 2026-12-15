"""Unit tests for 3-way owner conference bridge, μ-law mixer, and whisper/Press-1 routes."""

from __future__ import annotations

import asyncio
import base64
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from service_seeker.channels.voice.conference import (
    ConferenceBridgeWebSocket,
    OwnerConferenceState,
    mix_mulaw_frames,
    mulaw_to_pcm16,
    pcm16_to_mulaw,
)
from service_seeker.channels.voice.inbound import create_inbound_voice_router
from service_seeker.channels.voice.sip_bridge import InProcessWebSocketPair
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType
from service_seeker.core.session_manager import ManagedSession, SessionManager


def test_mulaw_roundtrip_and_mixing() -> None:
    t = np.arange(160, dtype=np.float64)
    tone_a = (np.sin(2 * np.pi * 440 * t / 8000.0) * 6000).astype(np.int16)
    tone_b = (np.sin(2 * np.pi * 880 * t / 8000.0) * 6000).astype(np.int16)

    mu_a = pcm16_to_mulaw(tone_a)
    mu_b = pcm16_to_mulaw(tone_b)
    assert len(mu_a) == 160
    assert len(mu_b) == 160

    decoded_a = mulaw_to_pcm16(mu_a)
    assert int(np.max(np.abs(decoded_a))) > 5000

    mixed_mu = mix_mulaw_frames(mu_a, mu_b)
    assert len(mixed_mu) == 160
    decoded_mix = mulaw_to_pcm16(mixed_mu)
    assert int(np.max(np.abs(decoded_mix))) > 8000


@pytest.mark.asyncio
async def test_conference_bridge_mutes_ai_and_bridges_owner_and_rep() -> None:
    rep_pair = InProcessWebSocketPair()
    owner_pair = InProcessWebSocketPair()
    bridge = ConferenceBridgeWebSocket(rep_pair.server, rep_stream_sid="MZ_REP")

    t = np.arange(160, dtype=np.float64)
    rep_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 440 * t / 8000.0) * 5000).astype(np.int16))
    owner_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 880 * t / 8000.0) * 5000).astype(np.int16))
    ai_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 300 * t / 8000.0) * 5000).astype(np.int16))

    # Before owner attaches: AI audio flows to rep cleanly
    await bridge.send_text(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_REP",
                "media": {"payload": base64.b64encode(ai_mu).decode("ascii")},
            }
        )
    )
    rep_got_ai = json.loads(await anext(rep_pair.client))
    assert rep_got_ai["event"] == "media"

    # Attach owner
    disconnected = asyncio.Event()

    async def _on_disc() -> None:
        disconnected.set()

    await bridge.attach_owner(owner_pair.server, "MZ_OWNER", on_disconnect=_on_disc)

    # 1. While owner is active, AI media frames MUST be dropped (100% muted)
    await bridge.send_text(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_REP",
                "media": {"payload": base64.b64encode(ai_mu).decode("ascii")},
            }
        )
    )
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(anext(rep_pair.client), timeout=0.05)

    # 2. Owner sends media -> Rep receives Owner's audio immediately
    await owner_pair.client.send(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_OWNER",
                "media": {"payload": base64.b64encode(owner_mu).decode("ascii")},
            }
        )
    )
    rep_got_owner = json.loads(await asyncio.wait_for(anext(rep_pair.client), timeout=1.0))
    assert rep_got_owner["streamSid"] == "MZ_REP"
    assert base64.b64decode(rep_got_owner["media"]["payload"]) == owner_mu

    # 3. Rep sends media -> Owner receives Rep's audio AND Pipecat receives mixed Rep+Owner
    await rep_pair.client.send(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_REP",
                "media": {"payload": base64.b64encode(rep_mu).decode("ascii")},
            }
        )
    )
    pipecat_msg = json.loads(await asyncio.wait_for(bridge.receive_text(), timeout=1.0))
    owner_got_rep = json.loads(await asyncio.wait_for(anext(owner_pair.client), timeout=1.0))
    assert owner_got_rep["streamSid"] == "MZ_OWNER"
    assert base64.b64decode(owner_got_rep["media"]["payload"]) == rep_mu
    assert pipecat_msg["event"] == "media"
    assert len(bridge.get_owner_wav_bytes()) > 44

    # 4. Owner hangs up -> bridge detaches cleanly while Rep stays connected
    await owner_pair.client.send(json.dumps({"event": "stop", "streamSid": "MZ_OWNER"}))
    await asyncio.wait_for(disconnected.wait(), timeout=1.0)
    assert bridge.owner_active is False

    # AI audio flows again to Rep immediately after owner leaves
    await bridge.send_text(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_REP",
                "media": {"payload": base64.b64encode(ai_mu).decode("ascii")},
            }
        )
    )
    rep_got_ai_after = json.loads(await asyncio.wait_for(anext(rep_pair.client), timeout=1.0))
    assert rep_got_ai_after["event"] == "media"


def test_owner_conference_whisper_and_press1_routes() -> None:
    settings = Settings(
        public_base_url="https://portal.example.com/service-seeker",
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
    mgr = SessionManager(settings=settings)
    sess = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+61131813",
            company_name="Harbour Motor Insurance",
            routing_goal="Claims",
            resolution_goal="Warranty assessment",
            notify_mode="none",
        )
    )
    conf = OwnerConferenceState(
        reason="verbal authority for claim C004821950",
        company_name="Harbour Motor Insurance",
    )
    sess.driver_context["owner_conference"] = conf
    mgr._sessions[sess.status.session_id] = sess

    app = FastAPI()
    app.include_router(create_inbound_voice_router(session_manager=mgr, settings=settings))
    client = TestClient(app)

    sid = sess.status.session_id
    tok = conf.conference_token

    # Wrong token rejected (403)
    bad = client.post(f"/twilio/owner-conference-twiml/{sid}?token=wrong")
    assert bad.status_code == 403

    # Valid token returns private whisper + Press-1 Gather
    ok = client.post(f"/twilio/owner-conference-twiml/{sid}?token={tok}")
    assert ok.status_code == 200
    assert "<Gather" in ok.text
    assert "Harbour Motor Insurance" in ok.text
    assert "Press 1 to join" in ok.text

    # Press 1 -> returns Connect/Stream to owner-leg-ws
    g1 = client.post(f"/twilio/owner-conference-gather/{sid}?token={tok}", data={"Digits": "1"})
    assert g1.status_code == 200
    assert f"wss://portal.example.com/service-seeker/twilio/owner-leg-ws/{sid}" in g1.text

    # Any other digit -> sets owner_declined and hangs up
    g2 = client.post(f"/twilio/owner-conference-gather/{sid}?token={tok}", data={"Digits": "2"})
    assert g2.status_code == 200
    assert "<Hangup" in g2.text
    assert conf.owner_declined.is_set()


@pytest.mark.asyncio
async def test_au_ringback_tone_and_40ms_jitter_buffer() -> None:
    from service_seeker.channels.voice.conference import generate_au_ringback_frames

    frames = generate_au_ringback_frames()
    assert len(frames) == 150  # 3.0s at 20ms per frame
    assert all(len(f) == 160 for f in frames)

    rep_pair = InProcessWebSocketPair()
    owner_pair = InProcessWebSocketPair()
    bridge = ConferenceBridgeWebSocket(rep_pair.server, rep_stream_sid="MZ_REP")

    # Ringback emits media frames to rep and stops cleanly when owner attaches
    bridge.start_ringback(delay_secs=0.0)
    rb_msg = json.loads(await asyncio.wait_for(anext(rep_pair.client), timeout=1.0))
    assert rb_msg["event"] == "media"
    await bridge.attach_owner(owner_pair.server, "MZ_OWNER")
    assert bridge._ringback_task is None

    # 40ms (320-byte) jitter cushion primes on 2nd owner frame and mixes smoothly
    t = np.arange(160, dtype=np.float64)
    owner_mu = pcm16_to_mulaw((np.sin(2 * np.pi * 880 * t / 8000.0) * 6000).astype(np.int16))
    rep_silence = b"\xff" * 160
    for _ in range(2):
        await owner_pair.client.send(
            json.dumps(
                {
                    "event": "media",
                    "streamSid": "MZ_OWNER",
                    "media": {"payload": base64.b64encode(owner_mu).decode("ascii")},
                }
            )
        )
    # Wait briefly for pump to prime 320-byte FIFO
    for _ in range(20):
        if bridge._owner_buf_primed:
            break
        await asyncio.sleep(0.01)
    assert bridge._owner_buf_primed is True

    await rep_pair.client.send(
        json.dumps(
            {
                "event": "media",
                "streamSid": "MZ_REP",
                "media": {"payload": base64.b64encode(rep_silence).decode("ascii")},
            }
        )
    )
    mixed_msg = json.loads(await asyncio.wait_for(bridge.receive_text(), timeout=1.0))
    mixed_pcm = mulaw_to_pcm16(base64.b64decode(mixed_msg["media"]["payload"]))
    assert int(np.max(np.abs(mixed_pcm))) > 4000
    await bridge.detach_owner()
