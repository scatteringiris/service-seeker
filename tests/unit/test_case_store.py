"""Unit tests for persistent multi-channel Cases across restarts, sessions, and inbound callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from service_seeker.channels.base import ChannelDriver
from service_seeker.channels.voice.caller_verify import (
    KnownCallersStore,
    verify_caller_and_get_task_context,
)
from service_seeker.channels.voice.inbound import build_safe_active_tasks_summary
from service_seeker.config import Settings
from service_seeker.core.case_store import CaseEvent, CaseStatus, CaseStore
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession, SessionManager


class _StubVoiceDriver(ChannelDriver):
    channel_type = ChannelType.VOICE

    def __init__(self) -> None:
        self.started_briefs: list[CaseBrief] = []

    async def start_session(self, session: ManagedSession) -> None:
        self.started_briefs.append(session.brief)
        session.set_state(SessionState.IN_CONVERSATION, detail="Stub connected")

    async def send_instruction(
        self, session: ManagedSession, instruction: str, **kwargs: Any
    ) -> str:
        return "ok"

    async def end_session(self, session: ManagedSession, reason: str = "") -> None:
        session.status.outcome_summary = "Booked assessment for Thursday; ref WR9921."
        session.set_state(SessionState.RESOLVED, detail=reason)


@pytest.mark.asyncio
async def test_case_persists_across_restarts_and_carries_context_into_new_sessions(
    tmp_path: Path,
) -> None:
    cases_file = tmp_path / "cases.json"
    known_file = tmp_path / "known_callers.json"

    # 1. Create a multi-channel case (e.g. insurer + repairer alias)
    store1 = CaseStore(cases_file)
    case = store1.create_case(
        company_name="Harbour Motor Insurance",
        aliases=["Capital SMART Wollongong"],
        title="Bonnet paint warranty rectification",
        overall_goal="Get peeling paint rectified under Lifetime Repair Guarantee",
        references={"claim_number": "C004821950", "registration": "XYZ42B"},
        initial_note="Emailed claims on 2 Dec with 2 defect photos.",
    )
    store1.update_case(
        case.case_id,
        status=CaseStatus.WAITING_ON_PROVIDER,
        note="Owner attended assessment centre on 9 Dec; awaiting repairer booking.",
    )

    # 2. Simulate full server restart (fresh CaseStore + fresh empty SessionManager)
    store2 = CaseStore(cases_file)
    reloaded = store2.get_case(case.case_id)
    assert reloaded.status == CaseStatus.WAITING_ON_PROVIDER
    assert len(reloaded.timeline) == 3  # initial_note + status_change + owner_note

    settings = Settings(
        cases_state_file=str(cases_file),
        known_callers_file=str(known_file),
        profile_path="",
        allow_unauthenticated_http=True,
    )
    mgr = SessionManager(settings=settings, case_store=store2)
    driver = _StubVoiceDriver()
    mgr.register_driver(driver)

    # 3. Start a new outbound voice session linked via case_id -> auto-injects case history & refs!
    brief = CaseBrief(
        case_id=case.case_id,
        channel=ChannelType.VOICE,
        target="+61290001111",
        company_name="Harbour Motor Insurance",
        routing_goal="Claims",
        resolution_goal="Follow up on assessment outcome",
        notify_mode="none",
    )
    sess = await mgr.create_and_start_session(brief)
    assert driver.started_briefs[0].context_facts["claim_number"] == "C004821950"
    assert (
        "attended assessment centre" in driver.started_briefs[0].context_facts["prior_case_history"]
    )

    # 4. Completing the session automatically appends session_completed onto the Case timeline
    await mgr.end_session(sess.status.session_id, reason="Done")
    after = store2.get_case(case.case_id)
    assert any(
        ev.event_type == "session_completed" and "WR9921" in ev.summary for ev in after.timeline
    )

    # 5. Simulate ANOTHER restart (empty SessionManager._sessions!) and verify an inbound callback
    #    from the repairer alias ("Capital SMART Wollongong") still matches & verifies the Case!
    mgr_after_reboot = SessionManager(settings=settings, case_store=CaseStore(cases_file))
    active_tasks = build_safe_active_tasks_summary(mgr_after_reboot)
    assert any(t["session_id"] == case.case_id for t in active_tasks)

    KnownCallersStore(known_file).record_numbers("Capital SMART Wollongong", {"(02) 4200 1234"})
    res = await verify_caller_and_get_task_context(
        caller_number="+61242001234",
        organisation="Capital SMART Wollongong",
        session_manager=mgr_after_reboot,
        settings=settings,
    )
    assert res.verified is True
    assert res.tier == "tier1_known_number"
    assert res.task_context is not None
    assert res.task_context["case_id"] == case.case_id
    assert res.task_context["safe_references"]["claim_number"] == "C004821950"

    # 6. Recording an inbound call event persists cleanly
    mgr_after_reboot.case_store.record_event(  # type: ignore[union-attr]
        case.case_id,
        CaseEvent(
            event_type="inbound_call",
            channel="voice",
            direction="inbound",
            summary="Dave from Capital SMART confirmed bumper arrived for Tuesday.",
        ),
    )
    final_case = CaseStore(cases_file).get_case(case.case_id)
    assert any(
        ev.event_type == "inbound_call" and "bumper" in ev.summary for ev in final_case.timeline
    )
