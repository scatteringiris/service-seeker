"""Unit tests for Portal save_page_pdf, completion email attachments, FIFO browser queue, and scheduler dedupe."""

from __future__ import annotations

import asyncio
import base64
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from service_seeker.channels.portal.driver import PortalChannelDriver, _PortalRuntime
from service_seeker.channels.webchat.driver import acquire_browser_profile
from service_seeker.config import Settings
from service_seeker.core.case_store import CaseStore
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.notifier import UserNotifier
from service_seeker.core.scheduler import SessionScheduler
from service_seeker.core.session_manager import ManagedSession, SessionManager
from service_seeker.mcp.server import _SERVER_INSTRUCTIONS


@pytest.mark.asyncio
async def test_portal_save_page_pdf_and_notifier_attaches_to_completion_email(
    tmp_path: Path,
) -> None:
    """save_page_pdf uses CDP Page.printToPDF and UserNotifier attaches it on completion."""
    att_dir = tmp_path / "service-seeker" / "case_attachments"
    settings = Settings(
        _env_file=None,
        case_attachments_dir=str(att_dir),
        notify_enabled=True,
        notify_email="owner@example.com",
    )
    driver = PortalChannelDriver(settings=settings)
    brief = CaseBrief(
        channel=ChannelType.PORTAL,
        company_name="Amnesty International Australia",
        target="https://action.amnesty.org.au/",
        caller_name="Alex Taylor",
        routing_goal="Tax Receipt",
        resolution_goal="Save FY25-26 tax receipt PDF",
    )
    sess = ManagedSession(brief)
    runtime = _PortalRuntime(downloads_dir=att_dir / "portal")

    pdf_payload = b"%PDF-1.4\n%Mock Tax Statement\n%%EOF\n"
    detached = False

    class _FakeCdp:
        async def send(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
            assert method == "Page.printToPDF"
            assert params.get("printBackground") is True
            return {"data": base64.b64encode(pdf_payload).decode("ascii")}

        async def detach(self) -> None:
            nonlocal detached
            detached = True

    class _FakeContext:
        async def new_cdp_session(self, _page: Any) -> _FakeCdp:
            return _FakeCdp()

    class _FakePage:
        context = _FakeContext()
        url = "https://action.amnesty.org.au/receipt"

        async def title(self) -> str:
            return "Tax Receipt"

        async def evaluate(self, _script: str) -> str:
            return ""

    res = await driver._execute_tool(
        sess,
        runtime,
        _FakePage(),
        "save_page_pdf",
        {"filename_hint": "amnesty-fy25-26-tax-receipt.pdf"},
    )
    assert "Saved PDF" in res
    assert detached is True
    assert len(runtime.downloaded_files) == 1
    saved_path = Path(runtime.downloaded_files[0])
    assert saved_path.exists()
    assert saved_path.read_bytes() == pdf_payload
    assert sess.driver_context["downloaded_files"] == [str(saved_path)]

    # Calling save_page_pdf again with the same filename_hint deduplicates instead of overwriting
    res2 = await driver._execute_tool(
        sess,
        runtime,
        _FakePage(),
        "save_page_pdf",
        {"filename_hint": "amnesty-fy25-26-tax-receipt.pdf"},
    )
    assert "Saved PDF" in res2
    assert len(runtime.downloaded_files) == 2
    saved_path2 = Path(runtime.downloaded_files[1])
    assert saved_path2 != saved_path
    assert saved_path2.name.endswith("_1.pdf")
    assert saved_path2.exists()

    # Verify UserNotifier attaches the saved PDFs to the Completed email
    sent_emails: list[dict[str, Any]] = []

    class _FakeEmailTransport:
        async def send_email(self, **kwargs: Any) -> str:
            sent_emails.append(kwargs)
            return "<msg-1>"

    notifier = UserNotifier(settings=settings, email_transport=_FakeEmailTransport())
    sess.status.outcome_summary = "Saved FY25-26 tax statement."
    sess.set_state(SessionState.RESOLVED, detail="Done")
    email_ok, _sms_ok = await notifier.notify_session(sess, event="completed")
    assert email_ok is True
    assert len(sent_emails) == 1
    assert sent_emails[0]["attachments"] == [str(saved_path), str(saved_path2)]

    # Verify save_page_pdf refuses to print when a PCI payment form is visible
    class _FakePaymentPage(_FakePage):
        url = "https://checkout.stripe.com/pay/cs_test_123"

    blocked = await driver._execute_tool(
        sess,
        runtime,
        _FakePaymentPage(),
        "save_page_pdf",
        {"filename_hint": "card-page.pdf"},
    )
    assert "GUARDRAIL BLOCKED" in blocked and "payment" in blocked.lower()


@pytest.mark.asyncio
async def test_session_manager_links_portal_downloads_to_case_attachments(tmp_path: Path) -> None:
    """Completing a case-linked portal session attaches downloaded_files onto ServiceCase."""
    settings = Settings(
        _env_file=None,
        cases_state_file=str(tmp_path / "cases.json"),
    )
    case_store = CaseStore(state_file=str(tmp_path / "cases.json"))
    case = case_store.create_case(
        company_name="Amnesty International Australia",
        title="FY25-26 Tax Receipt",
        overall_goal="Get FY25-26 tax receipt",
    )
    mgr = SessionManager(settings=settings, case_store=case_store)
    brief = CaseBrief(
        channel=ChannelType.PORTAL,
        company_name="Amnesty International Australia",
        target="https://action.amnesty.org.au/",
        routing_goal="Tax Receipt",
        resolution_goal="Download receipt",
        case_id=case.case_id,
    )
    sess = ManagedSession(brief)
    pdf_path = str(tmp_path / "receipt.pdf")
    sess.driver_context["downloaded_files"] = [pdf_path]
    sess.set_state(SessionState.RESOLVED, detail="Downloaded")
    mgr._handle_session_state_change(sess, SessionState.IN_CONVERSATION, SessionState.RESOLVED)

    updated = case_store.get_case(case.case_id)
    assert pdf_path in updated.attachments


@pytest.mark.asyncio
async def test_acquire_browser_profile_queues_concurrent_sessions_fifo(tmp_path: Path) -> None:
    """Second session waits in WAITING_IN_QUEUE until first releases the profile lock."""
    profile_dir = str(tmp_path / "profile")
    b1 = CaseBrief(
        channel=ChannelType.PORTAL,
        company_name="Amnesty",
        target="https://amnesty.example.com",
        routing_goal="Tax",
        resolution_goal="PDF",
    )
    b2 = CaseBrief(
        channel=ChannelType.PORTAL,
        company_name="Red Cross",
        target="https://redcross.example.com",
        routing_goal="Tax",
        resolution_goal="PDF",
    )
    s1 = ManagedSession(b1)
    s2 = ManagedSession(b2)
    stop1 = asyncio.Event()
    stop2 = asyncio.Event()
    release_s1 = asyncio.Event()
    order: list[str] = []

    async def _run_s1() -> None:
        async with acquire_browser_profile(profile_dir, s1, stop1):
            order.append("s1_start")
            await release_s1.wait()
            order.append("s1_end")

    async def _run_s2() -> None:
        async with acquire_browser_profile(profile_dir, s2, stop2):
            order.append("s2_start")

    t1 = asyncio.create_task(_run_s1())
    await asyncio.sleep(0.03)
    t2 = asyncio.create_task(_run_s2())
    await asyncio.sleep(0.05)

    assert order == ["s1_start"]
    assert s2.status.state == SessionState.WAITING_IN_QUEUE
    assert any(a.action_type == "browser_profile_queued" for a in s2.status.actions)

    release_s1.set()
    await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
    assert order == ["s1_start", "s1_end", "s2_start"]


def test_scheduler_rejects_duplicate_pending_job_within_five_minutes(tmp_path: Path) -> None:
    """SessionScheduler.schedule() rejects duplicate pending jobs for the same company/channel/time."""
    settings = Settings(
        _env_file=None,
        scheduler_state_file=str(tmp_path / "sched.json"),
    )
    sched = SessionScheduler(session_manager=SessionManager(settings=settings), settings=settings)
    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        company_name="Amnesty International Australia",
        target="supporter@amnesty.org.au",
        routing_goal="Receipts",
        resolution_goal="Follow up",
    )
    t0 = datetime.now(UTC) + timedelta(days=5)
    job1 = sched.schedule(brief=brief, scheduled_for=t0)
    with pytest.raises(ValueError, match="Duplicate pending scheduled job"):
        sched.schedule(brief=brief, scheduled_for=t0 + timedelta(seconds=60))

    # Cancelling the first job allows re-scheduling cleanly
    assert sched.cancel(job1.job_id).status == "cancelled"
    job2 = sched.schedule(brief=brief, scheduled_for=t0)
    assert job2.job_id != job1.job_id


def test_mcp_server_instructions_include_channel_preference_hierarchy() -> None:
    for token in ("portal", "webchat", "webform", "sms", "email", "voice", "save_page_pdf"):
        assert token in _SERVER_INSTRUCTIONS
