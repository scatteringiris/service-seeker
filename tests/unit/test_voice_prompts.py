"""Unit tests for voice system prompt generation and spoken digit formatting."""

from service_seeker.channels.voice.prompts import (
    build_voice_system_instructions,
    format_spoken_digits,
)
from service_seeker.core.models import CaseBrief


class TestFormatSpokenDigits:
    """Tests for format_spoken_digits across Australian, international, and account numbers."""

    def test_australian_mobile_e164_converts_to_zero_four_pairs(self) -> None:
        result = format_spoken_digits("+61412345678")
        assert result == "zero four, one two, three four, five six, seven eight"

    def test_australian_landline_e164_converts_to_zero_two_pairs(self) -> None:
        result = format_spoken_digits("+61 2 9876 5432")
        assert result == "zero two, nine eight, seven six, five four, three two"

    def test_international_us_number_uses_plus_prefix(self) -> None:
        result = format_spoken_digits("+14155550199")
        assert result == "plus one, four one, five five, five five, zero one, nine nine"

    def test_other_international_number_uses_plus_prefix(self) -> None:
        result = format_spoken_digits("+442079460958")
        assert result.startswith("plus four four")
        assert "zero nine, five eight" in result

    def test_even_length_account_number_grouped_in_pairs(self) -> None:
        result = format_spoken_digits("88412099")
        assert result == "eight eight, four one, two zero, nine nine"

    def test_odd_length_account_number_starts_with_triple(self) -> None:
        result = format_spoken_digits("12345")
        assert result == "one two three, four five"

    def test_alphanumeric_order_number_inserts_space_before_digits(self) -> None:
        result = format_spoken_digits("ORD54321")
        assert result == "ORD five four three, two one"

    def test_empty_string_returns_empty(self) -> None:
        assert format_spoken_digits("   ") == ""


class TestBuildVoiceSystemInstructions:
    """Tests for build_voice_system_instructions across AI disclosure and brief fields."""

    def test_includes_goals_facts_and_ai_disclosure_when_true(self) -> None:
        brief = CaseBrief(
            target="+61132200",
            company_name="Telstra",
            caller_name="Alex",
            routing_goal="Reach NBN technical faults",
            resolution_goal="Book an NBN technician visit for dropout fault",
            context_facts={
                "Account Number": "88412099",
                "Callback Phone": "+61412345678",
                "Address": "42 Wallaby Way, Sydney",
            },
            allowed_decisions=["Accept morning technician appointments"],
            must_ask_user_for=["Any fee over $0"],
            disclose_ai=True,
        )

        instructions = build_voice_system_instructions(brief)

        assert "Telstra" in instructions
        assert "Alex" in instructions
        assert "AI assistant" in instructions
        assert "Reach NBN technical faults" in instructions
        assert "Book an NBN technician visit for dropout fault" in instructions
        assert "press_dtmf" in instructions
        assert "enter_hold_mode" in instructions
        assert "call back to confirm" in instructions
        assert "hang_up" in instructions
        assert "zero four, one two, three four, five six, seven eight" in instructions
        assert "eight eight, four one, two zero, nine nine" in instructions
        assert "Accept morning technician appointments" in instructions
        assert "Any fee over $0" in instructions

    def test_disclose_ai_false_instructs_not_to_volunteer_ai_status(self) -> None:
        brief = CaseBrief(
            target="+61132200",
            company_name="Acme Energy",
            caller_name="Alex",
            routing_goal="Billing department",
            resolution_goal="Request meter read review",
            disclose_ai=False,
        )

        instructions = build_voice_system_instructions(brief)

        assert "Do not proactively volunteer that you are an AI assistant" in instructions
        assert "never claim to be a human" in instructions

    def test_empty_caller_name_uses_generic_customer_label(self) -> None:
        brief = CaseBrief(
            target="+61132200",
            company_name="Acme Energy",
            routing_goal="Billing department",
            resolution_goal="Request meter read review",
        )
        instructions = build_voice_system_instructions(brief)
        assert "on behalf of the customer" in instructions

    def test_phase_a_includes_automated_resolution_hang_up_guidance(self) -> None:
        brief = CaseBrief(
            target="+61285038000",
            company_name="Sean Test IVR",
            routing_goal="Press 1",
            resolution_goal="Hear caller ID readback",
        )
        instructions = build_voice_system_instructions(brief)
        phase_a_section = instructions.split("Phase A:", 1)[1].split("Phase B:", 1)[0]
        assert "hang_up" in phase_a_section
        assert "do not speak out loud" in phase_a_section
