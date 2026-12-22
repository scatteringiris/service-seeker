"""Unit tests for PCI-safe payment handoff across Voice, Browser, Email, and SMS."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from unhold.channels.email.driver import EmailChannelDriver, _EmailRuntime
from unhold.channels.email.transport import InboundEmail
from unhold.channels.payment_guard import detect_payment_screen, extract_payment_urls
from unhold.channels.sms_driver import SmsChannelDriver
from unhold.channels.voice.conference import (
    ConferenceBridgeWebSocket,
    OwnerConferenceState,
)
from unhold.channels.voice.inbound import create_inbound_voice_router
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import ManagedSession, SessionManager


class _FakeWS:
    def __init__(self, incoming: list[dict[str, Any]] | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self._q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for item in incoming or []:
            self._q.put_nowait(item)

    async def accept(self) -> None:
        pass

    async def receive(self) -> dict[str, Any]:
        return await self._q.get()

    async def send_text(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def close(self, code: int = 1000) -> None:
        pass


@pytest.mark.asyncio
async def test_voice_private_payment_conference_mutes_pipecat_and_forwards_dtmf() -> None:
    """In private_mode, Rep<->Owner audio + DTMF pass through while Pipecat/recorder gets pure silence."""
    rep_audio_b64 = base64.b64encode(b"\x10" * 160).decode("ascii")
    owner_audio_b64 = base64.b64encode(b"\x20" * 160).decode("ascii")
    silence_b64 = base64.b64encode(b"\xff" * 160).decode("ascii")

    rep_ws = _FakeWS(
        incoming=[
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {
                        "event": "media",
                        "streamSid": "MZ_REP",
                        "media": {"payload": rep_audio_b64},
                    }
                ),
            }
        ]
    )
    owner_ws = _FakeWS(
        incoming=[
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {
                        "event": "media",
                        "streamSid": "MZ_OWNER",
                        "media": {"payload": owner_audio_b64},
                    }
                ),
            },
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {
                        "event": "dtmf",
                        "streamSid": "MZ_OWNER",
                        "dtmf": {"digit": "4"},
                    }
                ),
            },
            {
                "type": "websocket.receive",
                "text": json.dumps({"event": "stop", "streamSid": "MZ_OWNER"}),
            },
        ]
    )

    bridge = ConferenceBridgeWebSocket(rep_ws, rep_stream_sid="MZ_SIP_REP")
    done_ev = asyncio.Event()

    async def _on_disc() -> None:
        done_ev.set()

    await bridge.attach_owner(
        owner_ws,
        "MZ_OWNER",
        on_disconnect=_on_disc,
        private_mode=True,
    )

    # Receive one Rep media frame via Pipecat's receive() while private_mode=True
    pipecat_msg = await bridge.receive()
    pipecat_data = json.loads(pipecat_msg["text"])
    assert pipecat_data["media"]["payload"] == silence_b64

    # Wait for owner pump to finish processing media + dtmf + stop
    await asyncio.wait_for(done_ev.wait(), timeout=2.0)

    # Owner received raw Rep audio directly
    assert any(
        m.get("event") == "media" and m["media"]["payload"] == rep_audio_b64 for m in owner_ws.sent
    )
    # Rep received raw Owner audio AND forwarded DTMF digit directly (Local SIP dtmf_out)
    assert any(
        m.get("event") == "media" and m["media"]["payload"] == owner_audio_b64 for m in rep_ws.sent
    )
    assert any(m.get("event") == "dtmf_out" and m.get("digits") == "4" for m in rep_ws.sent)
    # Zero owner audio buffered in RAM for Whisper transcription
    assert bridge.get_owner_wav_bytes() == b""
    assert bridge.private_mode is False


@pytest.mark.asyncio
async def test_voice_private_payment_twilio_rep_emits_inband_dtmf_media() -> None:
    """On Twilio PSTN rep legs, owner keypad presses synthesize in-band mu-law DTMF media frames."""
    rep_ws = _FakeWS()
    owner_ws = _FakeWS(
        incoming=[
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {
                        "event": "dtmf",
                        "streamSid": "MZ_OWNER",
                        "dtmf": {"digit": "5"},
                    }
                ),
            },
            {
                "type": "websocket.receive",
                "text": json.dumps({"event": "stop", "streamSid": "MZ_OWNER"}),
            },
        ]
    )
    bridge = ConferenceBridgeWebSocket(rep_ws, rep_stream_sid="MZ_TWILIO_REP")
    done_ev = asyncio.Event()

    async def _on_disc() -> None:
        done_ev.set()

    await bridge.attach_owner(
        owner_ws,
        "MZ_OWNER",
        on_disconnect=_on_disc,
        private_mode=True,
    )
    await asyncio.wait_for(done_ev.wait(), timeout=2.0)

    # Should emit 8 in-band 20ms mu-law media frames (120ms tone + 40ms silence) and NO dtmf_out
    assert not any(m.get("event") == "dtmf_out" for m in rep_ws.sent)
    media_frames = [m for m in rep_ws.sent if m.get("event") == "media"]
    assert len(media_frames) == 8


def test_private_payment_conference_whisper_twiml() -> None:
    """Private payment conference TwiML explicitly announces paused recording/AI transcription."""
    settings = Settings(
        _env_file=None,
        allow_unauthenticated_webhooks=True,
        public_base_url="https://example.com/unhold",
    )
    mgr = SessionManager()
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        company_name="Acme Plumbing",
        target="+61280001111",
        caller_name="Alex Taylor",
        routing_goal="Billing",
        resolution_goal="Pay invoice",
    )
    sess = ManagedSession(brief)
    conf = OwnerConferenceState(
        reason="Provide payment of $220",
        company_name="Acme Plumbing",
        private_payment=True,
    )
    sess.driver_context["owner_conference"] = conf
    mgr._sessions[sess.status.session_id] = sess

    app = FastAPI()
    app.include_router(create_inbound_voice_router(mgr, settings=settings))
    client = TestClient(app)

    resp = client.post(
        f"/twilio/owner-conference-twiml/{sess.status.session_id}?token={conf.conference_token}"
    )
    assert resp.status_code == 200
    assert "private payment" in resp.text.lower()
    assert "recording and ai transcription are paused" in resp.text.lower()
    assert "press 1 to join" in resp.text.lower()


@pytest.mark.asyncio
async def test_detect_payment_screen_urls_iframes_and_inputs() -> None:
    """detect_payment_screen flags payment gateways/iframes/card inputs and ignores normal pages."""

    class _FakeFrame:
        def __init__(self, url: str, js_hit: str = "") -> None:
            self.url = url
            self._js_hit = js_hit

        async def evaluate(self, _script: str) -> str:
            return self._js_hit

    class _FakePage:
        def __init__(self, url: str, frames: list[_FakeFrame]) -> None:
            self.url = url
            self.frames = frames

    # 1. Hosted Stripe Checkout URL
    p1 = _FakePage("https://checkout.stripe.com/c/pay/cs_live_123", [])
    assert "checkout.stripe.com" in (await detect_payment_screen(p1) or "")

    # 2. Embedded Stripe Elements iframe
    p2 = _FakePage(
        "https://acme.example.com/booking",
        [_FakeFrame("https://js.stripe.com/v3/elements-inner-card.html")],
    )
    assert "js.stripe.com" in (await detect_payment_screen(p2) or "")

    # 3. Card input metadata (autocomplete=cc-number)
    p3 = _FakePage(
        "https://acme.example.com/pay",
        [_FakeFrame("https://acme.example.com/pay", js_hit="autocomplete=cc-number")],
    )
    assert "cc-number" in (await detect_payment_screen(p3) or "")

    # 4. Normal confirmation / booking page
    p4 = _FakePage(
        "https://acme.example.com/booking-confirmed",
        [_FakeFrame("https://acme.example.com/booking-confirmed", js_hit="")],
    )
    assert await detect_payment_screen(p4) is None

    # 5. Stripe.js hidden background telemetry iframes (e.g. m-outer 1265x1 on a homepage)
    class _FakeElement:
        def __init__(self, box: dict[str, float] | None) -> None:
            self._box = box

        async def bounding_box(self) -> dict[str, float] | None:
            return self._box

    class _SizedFakeFrame(_FakeFrame):
        def __init__(
            self,
            url: str,
            box: dict[str, float] | None,
            js_hit: str = "",
        ) -> None:
            super().__init__(url, js_hit=js_hit)
            self._el = _FakeElement(box)

        async def frame_element(self) -> _FakeElement:
            return self._el

    p5 = _FakePage(
        "https://www.hertz.com.au/rentacar/reservation/",
        [
            _SizedFakeFrame(
                "https://js.stripe.com/v3/m-outer-0edadf75b42c6ef7240c043f3272f3f9.html",
                {"x": 0, "y": 0, "width": 1265, "height": 1},
            ),
            _SizedFakeFrame(
                "https://js.stripe.com/v3/controller-abc123.html",
                {"x": 0, "y": 0, "width": 300, "height": 100},
            ),
            _SizedFakeFrame(
                "https://checkout.stripe.com/hidden-preload",
                None,
            ),
        ],
    )
    assert await detect_payment_screen(p5) is None

    # 6. Visible Stripe Elements card iframe MUST still trigger
    p6 = _FakePage(
        "https://acme.example.com/checkout",
        [
            _SizedFakeFrame(
                "https://js.stripe.com/v3/elements-inner-card-123.html",
                {"x": 100, "y": 200, "width": 320, "height": 48},
            )
        ],
    )
    assert "js.stripe.com" in (await detect_payment_screen(p6) or "")


def test_extract_payment_urls() -> None:
    """extract_payment_urls catches Stripe/Xero/ServiceM8 links and rejects HTTP or unrelated URLs."""
    text = (
        "Hi Alex, please pay your invoice online here: "
        "https://invoice.stripe.com/i/acct_123/live_456. "
        "View our privacy policy at https://acme.example.com/privacy or unsubscribe at "
        "https://acme.example.com/unsubscribe. "
        "Ignore insecure http://evil.example.com/pay."
    )
    urls = extract_payment_urls(text)
    assert urls == ["https://invoice.stripe.com/i/acct_123/live_456"]

    non_payment = "Thanks for booking! See our FAQ at https://example.com/faq."
    assert extract_payment_urls(non_payment) == []


@pytest.mark.asyncio
async def test_email_inbound_payment_link_pauses_with_verification_badge() -> None:
    """Inbound email with a payment link pauses in NEEDS_USER_INPUT without calling the LLM."""
    settings = Settings(_env_file=None, cases_state_file="")
    driver = EmailChannelDriver(settings=settings)
    llm_called = False

    async def _fail_if_called(*_a: Any, **_kw: Any) -> None:
        nonlocal llm_called
        llm_called = True

    driver._invoke_llm_turn = _fail_if_called  # type: ignore[method-assign]

    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        company_name="Acme Plumbing",
        target="billing@acme.example.com",
        caller_name="Alex Taylor",
        routing_goal="Billing",
        resolution_goal="Pay invoice",
    )
    sess = ManagedSession(brief)
    runtime = _EmailRuntime()

    reply = InboundEmail(
        uid="1",
        message_id="<inv-1@acme.example.com>",
        in_reply_to="",
        references=[],
        from_addr="billing@acme.example.com",
        to_addr="assistant@example.com",
        cc_addr="",
        subject="Invoice #1042 ready to pay",
        body_text=(
            "Hi, your invoice is ready. Please pay online at "
            "https://in.xero.com/pay/inv-1042 ($220)."
        ),
        auth_results="mx.google.com; dmarc=pass header.from=acme.example.com",
    )
    await driver._handle_inbound_reply(sess, runtime, reply)

    assert llm_called is False
    assert sess.status.state == SessionState.NEEDS_USER_INPUT
    assert "https://in.xero.com/pay/inv-1042" in (sess.status.pending_question or "")
    assert "VERIFIED sender" in (sess.status.pending_question or "")
    assert any(a.action_type == "payment_link_forwarded" for a in sess.status.actions)


@pytest.mark.asyncio
async def test_sms_paid_instruction_sends_natural_confirmation_message() -> None:
    """Replying PAID on an SMS session awaiting payment composes a natural confirmation SMS."""
    settings = Settings(
        _env_file=None,
        safe_mode=False,
        assistant_name="Imogen Stanley",
        twilio_account_sid="AC_TEST",
        twilio_auth_token="secret",
        twilio_phone_number="+61485000999",
    )
    driver = SmsChannelDriver(settings=settings)
    sent_messages: list[tuple[str, str]] = []

    def _fake_send(to_e164: str, body: str) -> str:
        sent_messages.append((to_e164, body))
        return "SM_PAID_01"

    driver._send_twilio_sms_sync = _fake_send  # type: ignore[method-assign]

    brief = CaseBrief(
        channel=ChannelType.SMS,
        company_name="Acme Plumbing",
        target="+61412345678",
        caller_name="Alex Taylor",
        routing_goal="Booking",
        resolution_goal="Pay deposit and confirm",
    )
    sess = ManagedSession(brief)
    sess.set_state(SessionState.NEEDS_USER_INPUT, detail="Payment link SMS")
    sess.driver_context["sms_awaiting_payment"] = True

    await driver.send_instruction(sess, "PAID")

    assert len(sent_messages) == 1
    assert sent_messages[0][0] == "+61412345678"
    assert "completed the payment" in sent_messages[0][1].lower()
    assert sess.driver_context["sms_awaiting_payment"] is False
    assert sess.driver_context["sms_booking_confirmed"] is True
    assert sess.status.state == SessionState.WAITING_IN_QUEUE
