"""Unit tests for Imogen's inbound receptionist (external SMS + inbound Twilio Voice)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from service_seeker.channels.sms_webhook import create_sms_webhook_router, is_replyable_sender
from service_seeker.channels.voice.inbound import (
    build_inbound_receptionist_prompt,
    build_safe_active_tasks_summary,
    create_inbound_voice_router,
)
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager


def test_is_replyable_sender() -> None:
    assert is_replyable_sender("+61412345678") is True
    assert is_replyable_sender("0412345678") is True
    assert is_replyable_sender("Vero") is False
    assert is_replyable_sender("AusPost") is False
    assert is_replyable_sender("199888") is False


def test_build_safe_active_tasks_and_prompt_exclude_pii() -> None:
    mgr = SessionManager(settings=Settings(allow_unauthenticated_http=True))
    s = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.EMAIL,
            target="claims@harbourmotor.example.com",
            company_name="Harbour Motor Insurance",
            routing_goal="Claims",
            resolution_goal="Follow up claim C004821950",
            context_facts={"date_of_birth": "15 March 1988", "account_number": "99887766"},
            notify_mode="none",
        )
    )
    s.set_state(SessionState.WAITING_IN_QUEUE, detail="Awaiting reply")
    mgr._sessions[s.status.session_id] = s

    tasks = build_safe_active_tasks_summary(mgr)
    assert len(tasks) == 1
    assert tasks[0]["company_name"] == "Harbour Motor Insurance"
    prompt = build_inbound_receptionist_prompt(
        caller_number="+61290001111",
        active_tasks=tasks,
        owner_first_name="Sam",
        assistant_first_name="Imogen",
    )
    # Live voice prompt must NOT leak active task organisations or PII (matching is post-call only)
    assert "Harbour Motor Insurance" not in prompt
    assert "15 March 1988" not in prompt
    assert "99887766" not in prompt
    assert "C004821950" not in prompt


def test_external_sms_triage_urgency_reply_and_rate_limit() -> None:
    auth_token = "test_token_inbound_sms"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        twilio_account_sid="AC_TEST_ACCOUNT_SID",
        twilio_auth_token=auth_token,
        twilio_phone_number="+61485000000",
        notify_sms_to="+61412345678",
        public_base_url=public_base,
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings)
    active_sess = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.EMAIL,
            target="claims@harbourmotor.example.com",
            company_name="Harbour Motor Insurance",
            routing_goal="Claims",
            resolution_goal="Follow up claim",
            notify_mode="none",
        )
    )
    active_sess.set_state(SessionState.WAITING_IN_QUEUE, detail="Waiting")
    mgr._sessions[active_sess.status.session_id] = active_sess

    notifier = AsyncMock()

    async def _fake_triager(
        from_raw: str, body: str, tasks: list[dict[str, str]], _settings: Settings
    ) -> dict[str, Any]:
        if "today" in body.lower():
            return {
                "matched_session_id": active_sess.status.session_id,
                "organisation": "Harbour Motor Insurance",
                "urgency": "urgent",
                "is_one_way_or_spam": False,
                "should_reply": False,
                "reply_text": "",
                "summary": "Assessor confirmed inspection today at 2pm.",
            }
        if "please call" in body.lower():
            return {
                "matched_session_id": "",
                "organisation": "",
                "urgency": "normal",
                "is_one_way_or_spam": False,
                "should_reply": True,
                "reply_text": "Hi, this is Imogen, Sam's assistant. Could you share your name, company, and what this is regarding?",
                "summary": "Unknown number asked for a callback with no details.",
            }
        return {
            "matched_session_id": "",
            "organisation": "AusPost",
            "urgency": "normal",
            "is_one_way_or_spam": True,
            "should_reply": True,  # Should still be suppressed because one-way/alphanumeric!
            "reply_text": "Should not be sent",
            "summary": "One-way delivery update.",
        }

    app = FastAPI()
    app.include_router(
        create_sms_webhook_router(
            session_manager=mgr,
            settings=settings,
            notifier=notifier,
            triage_external_sms_fn=_fake_triager,
        )
    )
    client = TestClient(app)
    validator = RequestValidator(auth_token)
    url = f"{public_base}/twilio/sms"

    def _post(from_num: str, body: str, sid: str) -> Any:
        params = {
            "AccountSid": settings.twilio_account_sid,
            "To": settings.twilio_phone_number,
            "From": from_num,
            "Body": body,
            "MessageSid": sid,
        }
        sig = validator.compute_signature(url, params)
        return client.post("/twilio/sms", data=params, headers={"X-Twilio-Signature": sig})

    # 1. Urgent task update -> texts owner, records on matched session, no unnecessary reply
    r1 = _post("+61499111222", "Hi from Harbour Motor, assessor coming today 2pm", "SM1")
    assert r1.status_code == 200
    assert "<Message>" not in r1.text
    notifier.send_sms.assert_awaited_once()
    assert any(a.action_type == "external_sms_update" for a in active_sess.status.actions)

    # 2. Vague human SMS -> emails owner AND sends 1 polite clarification reply (capped at 2/hr)
    r2 = _post("+61499333444", "Hi please call me back", "SM2")
    assert r2.status_code == 200
    assert "Imogen" in r2.text
    assert notifier.send_email.await_count == 1

    r3 = _post("+61499333444", "Still waiting, please call", "SM3")
    assert "Imogen" in r3.text
    r4 = _post("+61499333444", "Hello please call", "SM4")
    assert "<Message>" not in r4.text  # 3rd reply within 1hr suppressed by rate limit

    # 3. Alphanumeric one-way sender -> emails owner (never dropped!), ZERO reply
    r5 = _post("AusPost", "Your parcel is out for delivery", "SM5")
    assert r5.status_code == 200
    assert "<Message>" not in r5.text
    assert notifier.send_email.await_count == 4


def test_inbound_voice_webhook_security_and_twiml() -> None:
    auth_token = "test_token_inbound_voice"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        twilio_account_sid="AC_TEST_ACCOUNT_SID",
        twilio_auth_token=auth_token,
        twilio_phone_number="+61485000000",
        public_base_url=public_base,
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings)
    app = FastAPI()
    app.include_router(create_inbound_voice_router(session_manager=mgr, settings=settings))
    client = TestClient(app)
    validator = RequestValidator(auth_token)
    url = f"{public_base}/twilio/voice-inbound"

    # 1. Invalid signature -> 403
    bad = client.post(
        "/twilio/voice-inbound",
        data={
            "AccountSid": settings.twilio_account_sid,
            "To": settings.twilio_phone_number,
            "From": "+61290001111",
            "CallSid": "CA123",
        },
        headers={"X-Twilio-Signature": "forged"},
    )
    assert bad.status_code == 403

    # 2. Valid signed inbound call -> returns TwiML Connect/Stream to /twilio/voice-ws/{id}
    params = {
        "AccountSid": settings.twilio_account_sid,
        "To": settings.twilio_phone_number,
        "From": "+61290001111",
        "CallSid": "CA123",
    }
    sig = validator.compute_signature(url, params)
    ok = client.post("/twilio/voice-inbound", data=params, headers={"X-Twilio-Signature": sig})
    assert ok.status_code == 200
    assert "wss://portal.example.com/service-seeker/twilio/voice-ws/" in ok.text
    assert len(mgr.list_sessions()) == 1


def test_outbound_prompt_includes_assistant_followup_contact_details() -> None:
    from service_seeker.channels.voice.prompts import build_voice_system_instructions

    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+61290001111",
        company_name="Acme Repairs",
        caller_name="Alex Taylor",
        routing_goal="Reach bookings",
        resolution_goal="Check repair booking date",
        context_facts={"customer_mobile": "+61400999888"},
    )
    prompt_with = build_voice_system_instructions(
        brief,
        assistant_name="Imogen",
        assistant_phone="+61400123456",
        assistant_email="assistant@example.com",
    )
    assert "ASSISTANT FOLLOW-UP CONTACT DETAILS" in prompt_with
    assert "+61400123456" in prompt_with
    assert "zero four, zero zero, one two, three four, five six" in prompt_with
    assert "assistant@example.com" in prompt_with
    assert "ONLY offer your own number" in prompt_with
    assert "account verification only" in prompt_with

    prompt_without = build_voice_system_instructions(brief, assistant_name="Imogen")
    assert "ASSISTANT FOLLOW-UP CONTACT DETAILS" not in prompt_without


def test_inbound_voice_hardening_limits_recording_notice_and_sanitization() -> None:
    from service_seeker.channels.voice.inbound import sanitize_untrusted_text

    # 1. Recording notice included when record_calls=True, omitted when False;
    #    active_tasks are NEVER leaked into the live prompt.
    p_rec = build_inbound_receptionist_prompt(
        caller_number="+61290001111",
        active_tasks=[
            {"company_name": "Secret Bank", "channel": "voice", "state": "in_conversation"}
        ],
        owner_first_name="Alex",
        assistant_first_name="Taylor",
        record_calls=True,
    )
    assert "this call may be recorded" in p_rec.lower()
    assert "Secret Bank" not in p_rec

    p_norec = build_inbound_receptionist_prompt(
        caller_number="+61290001111",
        owner_first_name="Alex",
        assistant_first_name="Taylor",
        record_calls=False,
    )
    assert "this call may be recorded" not in p_norec.lower()

    # 2. Control characters and phishing URLs stripped from untrusted text
    dirty = "Bank\r\nBcc: evil@attacker.test — click https://evil.example/steal now"
    cleaned = sanitize_untrusted_text(dirty, single_line=True, strip_urls=True)
    assert "\r" not in cleaned and "\n" not in cleaned
    assert "https://evil.example" not in cleaned
    assert "[link removed]" in cleaned

    # 3. Concurrency cap & per-caller cooldown return busy TwiML instead of creating sessions
    auth_token = "test_token_limits"
    public_base = "https://portal.example.com/service-seeker"
    settings = Settings(
        twilio_account_sid="AC_TEST_ACCOUNT_SID",
        twilio_auth_token=auth_token,
        twilio_phone_number="+61485000000",
        public_base_url=public_base,
    )
    mgr = SessionManager(settings=settings)
    app = FastAPI()
    app.include_router(
        create_inbound_voice_router(
            session_manager=mgr,
            settings=settings,
            max_concurrent=1,
            per_caller_cooldown_secs=60.0,
        )
    )
    client = TestClient(app)
    validator = RequestValidator(auth_token)
    url = f"{public_base}/twilio/voice-inbound"

    def _call(from_num: str, sid: str) -> Any:
        params = {
            "AccountSid": settings.twilio_account_sid,
            "To": settings.twilio_phone_number,
            "From": from_num,
            "CallSid": sid,
        }
        sig = validator.compute_signature(url, params)
        return client.post(
            "/twilio/voice-inbound", data=params, headers={"X-Twilio-Signature": sig}
        )

    r1 = _call("+61290001111", "CA1")
    assert r1.status_code == 200
    assert "<Stream" in r1.text
    assert len(mgr.list_sessions()) == 1

    # Second concurrent call hits max_concurrent=1 -> busy TwiML, no new session
    r2 = _call("+61290002222", "CA2")
    assert r2.status_code == 200
    assert "<Hangup" in r2.text
    assert "<Stream" not in r2.text
    assert len(mgr.list_sessions()) == 1
