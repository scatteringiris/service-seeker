"""Unit tests for TfidfLoopDetector and hold/human heuristic classification."""

import pytest

from unhold.core.loop_detector import (
    TfidfLoopDetector,
    classify_hold_utterance_heuristic,
)


def test_loop_detector_short_utterances_ignored() -> None:
    detector = TfidfLoopDetector()
    is_loop, sim = detector.add_and_check("Hold on")
    assert is_loop is False
    assert sim == 0.0
    assert detector.window_count == 0


def test_loop_detector_exact_and_near_repeat() -> None:
    detector = TfidfLoopDetector()
    first = "We are experiencing higher call volumes than usual right now."
    is_loop1, sim1 = detector.add_and_check(first)
    assert is_loop1 is False
    assert sim1 == 0.0

    # check_similarity does not mutate window
    peek_sim = detector.check_similarity(first)
    assert peek_sim == pytest.approx(1.0, rel=1e-6)
    assert detector.window_count == 1

    # Near-identical variation triggers loop detection
    variant = "We are experiencing higher call volumes than usual right now please wait."
    is_loop2, sim2 = detector.add_and_check(variant)
    assert is_loop2 is True
    assert sim2 >= 0.82


def test_loop_detector_distinct_utterances_do_not_trigger() -> None:
    detector = TfidfLoopDetector()
    detector.add_and_check("Welcome to Acme customer care centre.")
    is_loop, sim = detector.add_and_check("Please state your policy reference number clearly.")
    assert is_loop is False
    assert sim < 0.82


def test_loop_detector_window_eviction_and_reset() -> None:
    detector = TfidfLoopDetector(window_size=2)
    phrase = "Your call remains in the priority queue."
    detector.add_and_check(phrase)
    detector.add_and_check("Alpha bravo charlie delta echo.")
    detector.add_and_check("Foxtrot golf hotel india juliet.")
    assert detector.window_count == 2

    # Original phrase was evicted
    is_loop, sim = detector.add_and_check(phrase)
    assert is_loop is False
    assert sim < 0.5

    detector.reset()
    assert detector.window_count == 0


def test_loop_detector_consecutive_moderate_similarity() -> None:
    detector = TfidfLoopDetector(
        similarity_threshold=0.95,
        consecutive_threshold=3,
        consecutive_similarity_threshold=0.65,
    )
    detector.add_and_check(
        "Your current estimated wait time in the priority queue is fifteen minutes."
    )
    is_loop1, sim1 = detector.add_and_check(
        "Your current estimated wait time in the priority queue is fourteen minutes."
    )
    assert sim1 >= 0.65
    assert is_loop1 is False
    is_loop2, sim2 = detector.add_and_check(
        "Your current estimated wait time in the priority queue is thirteen minutes."
    )
    assert sim2 >= 0.65
    assert is_loop2 is False
    is_loop3, sim3 = detector.add_and_check(
        "Your current estimated wait time in the priority queue is twelve minutes."
    )
    assert sim3 >= 0.65
    assert is_loop3 is True


@pytest.mark.parametrize(
    "text",
    [
        "Your call is important to us, please remain seated.",
        "Please continue to hold and an agent will be with you.",
        "Thank you for holding.",
        "Thank you for your patience.",
        "All of our agents are currently busy assisting other callers.",
        "Your call will be answered by the next available representative.",
        "Your estimated wait time is twelve minutes.",
        "You are currently number 4 in the queue.",
        "Please stay on the line.",
        "We appreciate your patience.",
        "Due to high call volume, wait times are longer than expected.",
        "Please continue to hold, or press 1 to request a callback.",
    ],
)
def test_classify_hold_announcements(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "hold_announcement"


@pytest.mark.parametrize(
    "text",
    [
        "Hi, this is Sarah, how can I help you today?",
        "Good morning, thanks for waiting, my name is Liam.",
        "How may I assist you?",
        "Speaking, how can I help?",
        "Who am I speaking with?",
        "Can I get your account number?",
    ],
)
def test_classify_human_pickup(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "human_agent"


@pytest.mark.parametrize(
    "text",
    [
        "Press 1 for billing, press 2 for technical support.",
        "For existing reservations, press 3.",
        "Press star to repeat this menu.",
    ],
)
def test_classify_ivr_menu(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "ivr_menu"


def test_classify_conflict_and_loop_fallback() -> None:
    # A human greeting that also thanks the caller for holding must NOT be filtered as hold
    mixed = "Thank you for holding, my name is Sam, how can I help you?"
    assert classify_hold_utterance_heuristic(mixed) == "ambiguous"

    detector = TfidfLoopDetector()
    novel_hold = "Our specialists are reviewing incoming requests in order received."
    assert classify_hold_utterance_heuristic(novel_hold, detector) == "ambiguous"
    assert classify_hold_utterance_heuristic(novel_hold, detector) == "hold_announcement"

    # Repeated human check-in must not be swallowed as hold loop
    checkin = "Hello? Are you there?"
    assert classify_hold_utterance_heuristic(checkin, detector) == "ambiguous"
    assert classify_hold_utterance_heuristic(checkin, detector) == "ambiguous"

    assert classify_hold_utterance_heuristic("   ") == "ambiguous"


@pytest.mark.parametrize(
    "text",
    [
        "Before speaking with our team, visit our app.",
        "When speaking with an agent, have your ID ready.",
        "Good news! You can now pay your bill in our app.",
    ],
)
def test_promo_phrases_do_not_false_positive_as_human_agent(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "ambiguous"


@pytest.mark.parametrize(
    "text",
    [
        "Hi, Sarah speaking",
        "Sarah speaking.",
        "Hi again, thanks for holding! Good news, your booking is confirmed.",
    ],
)
def test_real_human_pickups_still_match_after_regex_tightening(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "human_agent"


@pytest.mark.parametrize(
    "text",
    [
        (
            "Welcome to Acme Insurance. Please note that calls to and from this organisation "
            "may be monitored or recorded for training, verification and quality assurance purposes."
        ),
        (
            "Any personal information you provide to us will be collected, held, used and "
            "disclosed in accordance with our Privacy Policy. Please refer to our website to "
            "review this document."
        ),
        "Our phone lines may get busy. To save time, you can lodge your claim online.",
    ],
)
def test_aussie_call_disclaimers_classify_as_hold_announcement(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "hold_announcement"


@pytest.mark.parametrize(
    "text",
    [
        "To hear our privacy policy, press 4.",
        "For personal injury, press one.",
        "To lodge a new claim, please press 1. To make an inquiry on an existing claim, please press 2.",
        "If you know your claim number, please press 1.",
    ],
)
def test_aussie_ivr_word_digits_and_privacy_option_classify_as_ivr_menu(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "ivr_menu"


@pytest.mark.parametrize(
    "text",
    [
        "Hi, it's Sarah here.",
        "Hi Pat, it's Alex calling from Acme.",
        "Hello, Sam, it's David here from Acme.",
        "How can I help today?",
        "How may I assist?",
    ],
)
def test_aussie_human_pickups_classify_as_human_agent(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "human_agent"


@pytest.mark.parametrize(
    "text",
    [
        "Hi, it's great from start to finish.",
        "Hello, it's quick and easy online.",
        "Hi, it's busy here today.",
    ],
)
def test_non_name_its_phrases_stay_ambiguous(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "ambiguous"


@pytest.mark.parametrize(
    "text",
    [
        "Hi, I'm the Medibank virtual concierge. How can I help you today?",
        "Hello! I'm Eva, your virtual assistant. How can I help?",
        "Welcome to our automated assistant. How can I assist you today?",
    ],
)
def test_virtual_bot_intros_classify_as_ivr_menu_not_human(text: str) -> None:
    assert classify_hold_utterance_heuristic(text) == "ivr_menu"
