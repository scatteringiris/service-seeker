"""Unit tests for config, core models, and safety validation."""

from datetime import UTC

import pytest

from service_seeker.config import Settings, get_settings
from service_seeker.core.models import (
    ActionEvent,
    CaseBrief,
    ChannelType,
    SessionState,
    SessionStatus,
    TranscriptTurn,
    utc_now,
)
from service_seeker.core.safety import (
    SafetyError,
    e164_to_aussie_dial_string,
    normalize_e164,
    validate_https_url,
    validate_target,
    validate_voice_target,
)


def test_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SAFE_MODE", "true")
    monkeypatch.setenv("PORT", "9001")
    monkeypatch.setenv("SAFE_MODE_ALLOWED_NUMBERS", '["+61412345678"]')

    settings = get_settings()
    assert isinstance(settings, Settings)
    assert settings.safe_mode is True
    assert settings.port == 9001
    assert settings.safe_mode_allowed_numbers == ["+61412345678"]
    assert settings.twilio_region == "us1"
    assert settings.twilio_edge == "sydney"
    assert settings.default_max_hold_minutes == 120


def test_models_defaults_and_serialization() -> None:
    brief = CaseBrief(
        target="+61280001234",
        company_name="Acme Telco",
        routing_goal="Reach billing",
        resolution_goal="Check invoice discrepancy",
        context_facts={"account_id": "12345"},
    )
    assert len(brief.session_id) == 12
    assert brief.channel == ChannelType.VOICE
    assert brief.caller_name == ""
    assert brief.disclose_ai is True
    assert brief.max_hold_minutes == 120

    turn = TranscriptTurn(speaker="remote_human", text="Hello, how can I help?")
    assert turn.timestamp.tzinfo == UTC
    assert turn.metadata == {}

    event = ActionEvent(action_type="dtmf", detail="Sent DTMF: 1")
    assert event.timestamp.tzinfo == UTC

    now = utc_now()
    status = SessionStatus(
        session_id=brief.session_id,
        channel=brief.channel,
        target=brief.target,
        company_name=brief.company_name,
        state=SessionState.INITIATING,
        created_at=now,
        updated_at=now,
        transcript=[turn],
        actions=[event],
    )
    dumped = status.model_dump(mode="json")
    assert dumped["state"] == "initiating"
    assert dumped["transcript"][0]["speaker"] == "remote_human"
    assert dumped["actions"][0]["action_type"] == "dtmf"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("+61280001234", "+61280001234"),
        (" +61 (2) 8000-1234 ", "+61280001234"),
        ("+1-800-555-0199", "+18005550199"),
        ("+61400000000", "+61400000000"),
        ("+15550000000", "+15550000000"),
    ],
)
def test_normalize_e164_valid(raw: str, expected: str) -> None:
    assert normalize_e164(raw) == expected


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        "0412345678",
        "+0123456789",
        "+12345",
        "+1234567890123456",
        "+61abc123456",
        "not-a-number",
    ],
)
def test_normalize_e164_invalid(invalid: str) -> None:
    with pytest.raises(SafetyError):
        normalize_e164(invalid)


@pytest.mark.parametrize(
    "emergency",
    [
        "000",
        "911",
        "112",
        "999",
        "106",
        "+000",
        "+61000",
        "+61 000",
        "+1-911",
        "+19110000",
        "+610000000",
        "+44999",
        "+44112",
    ],
)
def test_validate_voice_target_blocks_emergency(emergency: str) -> None:
    with pytest.raises(SafetyError):
        validate_voice_target(emergency)


@pytest.mark.parametrize(
    "premium",
    [
        "+611900123456",
        "+61 190 212 345",
        "+19005551234",
        "+19765551234",
        "+449001234567",
        "+499001234567",
    ],
)
def test_validate_voice_target_blocks_premium(premium: str) -> None:
    with pytest.raises(SafetyError):
        validate_voice_target(premium)


def test_validate_voice_target_safe_mode() -> None:
    allowed = ["+61 412 345 678"]
    assert (
        validate_voice_target("+61412345678", safe_mode=True, allowed_numbers=allowed)
        == "+61412345678"
    )

    with pytest.raises(SafetyError, match="safe_mode_allowed_numbers"):
        validate_voice_target("+61499999999", safe_mode=True, allowed_numbers=allowed)

    with pytest.raises(SafetyError):
        validate_voice_target("+61412345678", safe_mode=True, allowed_numbers=None)

    # Emergency and premium remain blocked even if present in allowed_numbers
    with pytest.raises(SafetyError):
        validate_voice_target("+611900123456", safe_mode=True, allowed_numbers=["+611900123456"])


def test_validate_target_dispatch() -> None:
    voice_brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+61 (2) 8000-1234",
        company_name="Bank",
        routing_goal="Support",
        resolution_goal="Reset PIN",
    )
    assert validate_target(voice_brief) == "+61280001234"

    web_brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target=" https://support.example.com/chat ",
        company_name="Example",
        routing_goal="Support",
        resolution_goal="Check order",
    )
    assert validate_target(web_brief) == "https://support.example.com/chat"

    portal_brief = CaseBrief(
        channel=ChannelType.PORTAL,
        target="http://insecure.example.com/portal",
        company_name="Example",
        routing_goal="Support",
        resolution_goal="Submit form",
    )
    with pytest.raises(SafetyError, match="https://"):
        validate_target(portal_brief)

    bad_url_brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target="https://",
        company_name="Example",
        routing_goal="Support",
        resolution_goal="Chat",
    )
    with pytest.raises(SafetyError):
        validate_target(bad_url_brief)

    msg_phone_brief = CaseBrief(
        channel=ChannelType.MESSAGING,
        target="+61 412 000 111",
        company_name="Carrier",
        routing_goal="Support",
        resolution_goal="Check SIM",
    )
    assert validate_target(msg_phone_brief) == "+61412000111"


@pytest.mark.parametrize(
    "smuggled",
    [
        "+611831000",
        "+611831190012345",
        "+611832000",
        "+610011190055512",
        "+6100111911",
        "+61141112345",
    ],
)
def test_validate_voice_target_and_dial_string_block_au_prefix_smuggling(smuggled: str) -> None:
    with pytest.raises(SafetyError):
        validate_voice_target(smuggled)
    with pytest.raises(SafetyError):
        e164_to_aussie_dial_string(smuggled)


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "https://127.0.0.1/chat",
        "https://169.254.169.254/latest",
        "https://10.0.0.1/chat",
        "https://192.168.1.1/chat",
        "https://[::1]/chat",
        "https://localhost/chat",
        "https://user:pass@support.example.com/chat",
        "https://internal.local/chat",
    ],
)
def test_validate_https_url_blocks_ssrf_and_credentials(unsafe_url: str) -> None:
    with pytest.raises(SafetyError):
        validate_https_url(unsafe_url)
