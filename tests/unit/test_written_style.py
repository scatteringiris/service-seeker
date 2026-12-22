"""Unit tests for written style sanitization and Option C friendly-local channel prompts."""

from __future__ import annotations

from unhold.channels.email.prompts import build_email_system_instructions
from unhold.channels.sms_driver import SmsChannelDriver
from unhold.channels.webchat.prompts import build_webchat_system_instructions
from unhold.channels.webform.prompts import build_webform_system_instructions
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType
from unhold.core.session_manager import ManagedSession
from unhold.core.text_style import sanitize_written_text


def test_sanitize_written_text_strips_ai_punctuation() -> None:
    raw = "Hi there — Sam’s FY25–26 “receipt” is sorted… thanks!"
    cleaned = sanitize_written_text(raw)
    assert cleaned == 'Hi there - Sam\'s FY25-26 "receipt" is sorted... thanks!'
    assert "—" not in cleaned
    assert "–" not in cleaned
    assert "’" not in cleaned
    assert "“" not in cleaned
    assert "…" not in cleaned


def test_initial_sms_uses_friendly_local_style_without_stop_footer() -> None:
    settings = Settings(_env_file=None, assistant_name="Alex Morgan")
    driver = SmsChannelDriver(settings=settings)
    brief = CaseBrief(
        channel=ChannelType.SMS,
        target="+61412345678",
        company_name="Local Pest Co",
        caller_name="Sam Taylor",
        routing_goal="Quotes",
        resolution_goal="Looking to book an annual termite inspection.",
        disclose_ai=False,
    )
    sess = ManagedSession(brief)
    msg = driver._build_initial_sms(sess)
    assert "STOP to opt out" not in msg
    assert "Hi there, I'm Alex helping Sam Taylor." in msg
    assert "—" not in msg and "–" not in msg


def test_written_channel_prompts_ban_ai_style_punctuation() -> None:
    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="support@example.com",
        company_name="Example Co",
        caller_name="Sam Taylor",
        routing_goal="Support",
        resolution_goal="Get receipt",
    )
    email_prompt = build_email_system_instructions(brief, sender_name="Alex Morgan")
    assert "NEVER use em-dashes" in email_prompt
    assert "Cheers,\nAlex" in email_prompt

    webchat_prompt = build_webchat_system_instructions(brief)
    assert "NEVER use em-dashes" in webchat_prompt

    webform_prompt = build_webform_system_instructions(brief)
    assert "NEVER use em-dashes" in webform_prompt
