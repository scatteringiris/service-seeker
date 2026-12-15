"""Unit tests for 3-tier inbound caller verification and safe task-context release."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from service_seeker.channels.voice.caller_verify import (
    KnownCallersStore,
    build_safe_verified_task_context,
    extract_au_phone_numbers,
    format_au_display,
    normalize_au_phone,
    verify_caller_and_get_task_context,
)
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager


def test_au_phone_normalization_and_extraction() -> None:
    assert normalize_au_phone("02 4200 1234") == "+61242001234"
    assert normalize_au_phone("(07) 3362-8899") == "+61733628899"
    assert normalize_au_phone("0412 345 678") == "+61412345678"
    assert normalize_au_phone("+61 412 345 678") == "+61412345678"
    assert normalize_au_phone("13 18 13") == "131813"
    assert normalize_au_phone("1300 123 456") == "1300123456"

    assert format_au_display("+61242001234") == "(02) 4200 1234"
    assert format_au_display("+61412345678") == "0412 345 678"

    email_sig = (
        "Kind regards,\nSarah\nClaims Officer\n"
        "Direct: (07) 3362 8899 | Mobile: 0412 345 678 | General: 13 18 13\n"
    )
    extracted = extract_au_phone_numbers(email_sig)
    assert "+61733628899" in extracted
    assert "+61412345678" in extracted
    assert "131813" in extracted


def test_safe_verified_task_context_scrubs_all_pii() -> None:
    sess = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+61131813",
            company_name="Harbour Motor Insurance",
            routing_goal="Claims",
            resolution_goal="Follow up warranty paint assessment on claim C004821950",
            context_facts={
                "claim_number": "C004821950",
                "registration": "XYZ42B",
                "date_of_birth": "15 March 1988",
                "home_address": "123 Secret St, Sydney NSW 2000",
                "personal_email": "owner@example.com",
                "mobile_phone": "+61400999888",
                "password": "super-secret-password",
            },
            notify_mode="none",
        )
    )
    sess.status.outcome_summary = "Waiting for assessor callback."
    ctx = build_safe_verified_task_context(sess)

    assert ctx["company_name"] == "Harbour Motor Insurance"
    assert ctx["safe_references"]["claim_number"] == "C004821950"
    assert ctx["safe_references"]["registration"] == "XYZ42B"
    # Zero sensitive PII leaked
    dumped = str(ctx)
    assert "15 March 1988" not in dumped
    assert "123 Secret St" not in dumped
    assert "owner@example.com" not in dumped
    assert "+61400999888" not in dumped
    assert "super-secret-password" not in dumped


@pytest.mark.asyncio
async def test_three_tier_caller_verification_and_caching(tmp_path: Path) -> None:
    known_file = tmp_path / "known_callers.json"
    settings = Settings(
        known_callers_file=str(known_file),
        profile_path="",
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings)
    sess = ManagedSession(
        brief=CaseBrief(
            channel=ChannelType.EMAIL,
            target="claims@harbourmotor.example.com",
            company_name="Harbour Motor Insurance",
            routing_goal="Claims",
            resolution_goal="Confirm warranty assessment for claim C004821950",
            context_facts={"claim_number": "C004821950", "date_of_birth": "15 March 1988"},
            notify_mode="none",
        )
    )
    sess.set_state(SessionState.WAITING_IN_QUEUE, detail="Waiting for claims reply")
    mgr._sessions[sess.status.session_id] = sess

    # 1. Tier 1: Email-mined direct number verifies in 0 ms without web search
    store = KnownCallersStore(known_file)
    store.record_numbers("Harbour Motor Insurance", {"(07) 3362 8899"})

    web_calls: list[dict[str, Any]] = []

    async def _fake_web_verify(**kwargs: Any) -> tuple[bool, str]:
        web_calls.append(kwargs)
        if kwargs["caller_number"] == "+61282751111":
            return True, "Official Harbour Motor Sydney outbound line"
        return False, "No match"

    res1 = await verify_caller_and_get_task_context(
        caller_number="+61733628899",
        organisation="Harbour Motor",
        session_manager=mgr,
        settings=settings,
        web_verify_fn=_fake_web_verify,
    )
    assert res1.matched is True
    assert res1.verified is True
    assert res1.tier == "tier1_known_number"
    assert len(web_calls) == 0  # Tier 1 short-circuited before web lookup
    assert res1.task_context is not None
    assert "15 March 1988" not in str(res1.task_context)

    # 2. Tier 3: Unlisted outbound DID + exact matching claim reference verifies,
    #    and MUST NOT persist to KnownCallersStore (no permanent Tier-1 trust from Tier 3!)
    res3 = await verify_caller_and_get_task_context(
        caller_number="+61390005555",
        organisation="Harbour Motor Insurance",
        reference_number="C004821950",
        session_manager=mgr,
        settings=settings,
        web_verify_fn=_fake_web_verify,
    )
    assert res3.verified is True
    assert res3.tier == "tier3_reference_match"
    assert "+61390005555" not in store.numbers_for_org("Harbour Motor Insurance")

    # 2b. Regression: bypass attempts with generic words or 1-2 char orgs MUST fail
    for bad_org, bad_ref in [
        ("a", "C004821950"),
        ("co", "C004821950"),
        ("Harbour Motor", "claim"),
        ("Harbour Motor", "warranty"),
        ("Harbour Motor", "C0048"),  # partial prefix < 6 chars
    ]:
        bad_res = await verify_caller_and_get_task_context(
            caller_number="+61499888777",
            organisation=bad_org,
            reference_number=bad_ref,
            session_manager=mgr,
            settings=settings,
            web_verify_fn=_fake_web_verify,
        )
        assert bad_res.verified is False, f"Bypass succeeded for org={bad_org!r}, ref={bad_ref!r}"

    # 3. Tier 2: Unknown DID verified via live web lookup -> cached for future Tier 1 hits
    web_calls.clear()
    res2 = await verify_caller_and_get_task_context(
        caller_number="+61282751111",
        organisation="Harbour Motor",
        session_manager=mgr,
        settings=settings,
        web_verify_fn=_fake_web_verify,
    )
    assert res2.verified is True
    assert res2.tier == "tier2_web_verified"
    assert len(web_calls) == 1
    assert "+61282751111" in store.numbers_for_org("Harbour Motor Insurance")

    # 4. Unverified caller -> returns matched=False, verified=False in tool response (no task leak!)
    res_fail = await verify_caller_and_get_task_context(
        caller_number="+61499000111",
        organisation="Harbour Motor",
        session_manager=mgr,
        settings=settings,
        web_verify_fn=_fake_web_verify,
    )
    assert res_fail.verified is False
    tool_resp = res_fail.to_tool_response()
    assert tool_resp["verified"] is False
    assert tool_resp["matched"] is False
    assert "C004821950" not in str(tool_resp)
