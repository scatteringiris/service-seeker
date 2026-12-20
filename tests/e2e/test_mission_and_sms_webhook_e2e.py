"""E2E test: Mission parallel_quotes + signed Twilio /twilio/sms webhook + GO -> booking."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest
from twilio.request_validator import RequestValidator

from service_seeker.app import create_app
from service_seeker.channels.email.driver import EmailChannelDriver
from service_seeker.channels.sms_driver import SmsChannelDriver
from service_seeker.core.mission import (
    CandidateStatus,
    Mission,
    MissionCandidate,
    MissionStatus,
)
from service_seeker.core.models import ChannelType, SessionState

from .conftest import (
    InMemoryEmailTransport,
    ScriptedToolAndJsonLLM,
    make_e2e_settings,
)


def _signed_twilio_sms_request(
    *,
    auth_token: str,
    public_base_url: str,
    account_sid: str,
    from_number: str,
    to_number: str,
    body: str,
    message_sid: str,
) -> tuple[dict[str, str], dict[str, str]]:
    form = {
        "AccountSid": account_sid,
        "MessageSid": message_sid,
        "From": from_number,
        "To": to_number,
        "Body": body,
    }
    url = f"{public_base_url.rstrip('/')}/twilio/sms"
    sig = RequestValidator(auth_token).compute_signature(url, form)
    return (form, {"X-Twilio-Signature": sig})


@pytest.mark.asyncio
async def test_mission_sms_webhook_go_booking_and_sibling_cancel_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise full Mission -> SMS quote -> Owner GO -> Provider confirmation -> COMPLETED."""
    settings = make_e2e_settings(tmp_path)
    app = create_app(settings=settings)
    sm = app.state.session_manager
    runner = app.state.mission_runner
    sms_driver = sm._drivers[ChannelType.SMS]
    email_driver = sm._drivers[ChannelType.EMAIL]
    assert isinstance(sms_driver, SmsChannelDriver)
    assert isinstance(email_driver, EmailChannelDriver)

    sent_sms: list[tuple[str, str]] = []
    monkeypatch.setattr(
        sms_driver,
        "_send_twilio_sms_sync",
        lambda to_e164, body: sent_sms.append((to_e164, body)) or f"SM_{len(sent_sms)}",
    )

    inmem_email = InMemoryEmailTransport()
    email_driver._transport = inmem_email
    email_driver._enable_background_polling = False
    email_driver._llm_client = ScriptedToolAndJsonLLM(
        tool_calls=[
            (
                "send_email",
                {
                    "subject": "Termite inspection quote request",
                    "body": "Hi, requesting a termite inspection quote.",
                },
            )
        ]
    )

    async with app.router.lifespan_context(app):
        mission = Mission(
            title="Annual Termite Inspection",
            goal="Book an annual termite inspection under $350",
            availability="Friday 15 Jan afternoon",
            mode="parallel_quotes",
            preferred_channels=["sms", "email"],
            max_budget="$350",
            caller_name="Sam",
            candidates=[
                MissionCandidate(
                    company_name="Coastal Pest",
                    sms_number="+61412345678",
                ),
                MissionCandidate(
                    company_name="Metro Termites",
                    email="quotes@metrotermites.example.com",
                ),
            ],
        )
        started = await runner.start_mission(mission)
        assert started.status == MissionStatus.ACTIVE
        assert len(sent_sms) == 1
        assert sent_sms[0][0] == "+61412345678"
        assert len(inmem_email.sent) == 1

        asgi = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=asgi, base_url="http://test") as client:
            # 1. Unsigned webhook request must be rejected (403)
            bad = await client.post("/twilio/sms", data={"From": "+61400111222", "Body": "status"})
            assert bad.status_code == 403

            # 2. Vendor texts back a quote -> Mission enters AWAITING_OWNER
            form, headers = _signed_twilio_sms_request(
                auth_token=settings.twilio_auth_token,
                public_base_url=settings.public_base_url,
                account_sid=settings.twilio_account_sid,
                from_number="+61412345678",
                to_number=settings.twilio_phone_number,
                body="Hi! We can do Fri 15 Jan at 1:30pm for $295 inc GST.",
                message_sid="SM_VENDOR_1",
            )
            r_vendor = await client.post("/twilio/sms", data=form, headers=headers)
            assert r_vendor.status_code == 200
            for _ in range(20):
                if (
                    runner.store.get_mission(started.mission_id).status
                    == MissionStatus.AWAITING_OWNER
                ):
                    break
                await asyncio.sleep(0.02)

            m_wait = runner.store.get_mission(started.mission_id)
            assert m_wait.status == MissionStatus.AWAITING_OWNER

            # 3. Owner texts "status" -> sees the active mission
            form, headers = _signed_twilio_sms_request(
                auth_token=settings.twilio_auth_token,
                public_base_url=settings.public_base_url,
                account_sid=settings.twilio_account_sid,
                from_number=settings.notify_sms_to,
                to_number=settings.twilio_phone_number,
                body="status",
                message_sid="SM_OWNER_STATUS",
            )
            r_status = await client.post("/twilio/sms", data=form, headers=headers)
            assert r_status.status_code == 200
            assert "Annual Termite Inspection" in r_status.text

            # 4. Owner texts "GO" -> natural confirmation SMS sent (NOT literal "GO" / internal note)
            form, headers = _signed_twilio_sms_request(
                auth_token=settings.twilio_auth_token,
                public_base_url=settings.public_base_url,
                account_sid=settings.twilio_account_sid,
                from_number=settings.notify_sms_to,
                to_number=settings.twilio_phone_number,
                body="GO",
                message_sid="SM_OWNER_GO",
            )
            r_go = await client.post("/twilio/sms", data=form, headers=headers)
            assert r_go.status_code == 200
            assert len(sent_sms) == 2
            confirm_sms = sent_sms[1][1]
            assert "please lock it in" in confirm_sms.lower()
            assert "Owner replied GO" not in confirm_sms

            # 5. Vendor confirms booking -> SMS session resolves, Mission COMPLETED, sibling cancelled!
            form, headers = _signed_twilio_sms_request(
                auth_token=settings.twilio_auth_token,
                public_base_url=settings.public_base_url,
                account_sid=settings.twilio_account_sid,
                from_number="+61412345678",
                to_number=settings.twilio_phone_number,
                body="All locked in for Fri 15 Jan 1:30pm! Ref #CP-441.",
                message_sid="SM_VENDOR_CONFIRM",
            )
            r_confirm = await client.post("/twilio/sms", data=form, headers=headers)
            assert r_confirm.status_code == 200
            for _ in range(20):
                if runner.store.get_mission(started.mission_id).status == MissionStatus.COMPLETED:
                    break
                await asyncio.sleep(0.02)

        m_done = runner.store.get_mission(started.mission_id)
        assert m_done.status == MissionStatus.COMPLETED
        coastal = next(c for c in m_done.candidates if c.company_name == "Coastal Pest")
        metro = next(c for c in m_done.candidates if c.company_name == "Metro Termites")
        assert coastal.status == CandidateStatus.BOOKED
        assert sm.get_session(metro.active_session_id).status.state == SessionState.CANCELLED
