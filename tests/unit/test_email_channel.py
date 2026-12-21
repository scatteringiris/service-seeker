"""Unit and mocked-transport E2E tests for the Email channel driver."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from service_seeker.channels.email.auto_reply import (
    classify_email_reply_heuristic,
    extract_ticket_reference,
)
from service_seeker.channels.email.driver import EmailChannelDriver
from service_seeker.channels.email.prompts import build_email_system_instructions
from service_seeker.channels.email.transport import (
    InboundEmail,
    normalize_subject,
    strip_quoted_reply,
)
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.safety import SafetyError, validate_email_target, validate_target
from service_seeker.core.session_manager import SessionManager


def test_validate_email_target_and_safe_mode() -> None:
    assert validate_email_target("  Support@Example.COM ") == "support@example.com"
    with pytest.raises(SafetyError):
        validate_email_target("bad-email")
    with pytest.raises(SafetyError):
        validate_email_target("support@example.com\r\nBcc: evil@example.com")
    with pytest.raises(SafetyError):
        validate_email_target(
            "support@example.com",
            safe_mode=True,
            allowed_emails=["allowed@example.com"],
        )
    assert (
        validate_email_target(
            "allowed@example.com",
            safe_mode=True,
            allowed_emails=["Allowed@Example.com"],
        )
        == "allowed@example.com"
    )

    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="Help@Council.gov.au",
        company_name="Council",
        routing_goal="Rates",
        resolution_goal="Check rates notice",
    )
    assert validate_target(brief) == "help@council.gov.au"


def test_auto_reply_detection_ticket_extraction_and_quote_stripping() -> None:
    assert (
        classify_email_reply_heuristic(
            subject="Re: Enquiry",
            body="We have received your request. Your ticket #TKT-4410 has been created.",
            headers={"Auto-Submitted": "auto-replied"},
        )
        == "auto_acknowledgement"
    )
    assert (
        classify_email_reply_heuristic(
            subject="Automatic reply: Billing",
            body="This is an automated response. A member of our team will get back to you within 2 business days.",
        )
        == "auto_acknowledgement"
    )
    assert (
        classify_email_reply_heuristic(
            subject="Re: Rates enquiry",
            body="Hi Alex, I've checked the account and can confirm the credit has been applied. Kind regards, Sam",
        )
        == "human_reply"
    )
    assert extract_ticket_reference("Ticket #TKT-4410 received", "Thanks") == "TKT-4410"
    assert extract_ticket_reference("Re: Help", "Your reference number: REF-88219") == "REF-88219"
    assert normalize_subject("Re: Fwd:   Rates Enquiry  ") == "rates enquiry"

    raw = "Hi Alex,\nAll sorted!\n\nOn Mon, Nov 22 wrote:\n> Earlier message\n> Line 2"
    assert strip_quoted_reply(raw) == "Hi Alex,\nAll sorted!"


def test_email_prompt_includes_pa_identity_and_cc_note() -> None:
    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="support@example.com",
        company_name="Example Utility",
        caller_name="Cam",
        routing_goal="Billing",
        resolution_goal="Request duplicate bill credit",
        context_facts={"full_name": "Sam Edward Taylor", "account_number": "ACC-123"},
        disclose_ai=True,
    )
    prompt = build_email_system_instructions(
        brief,
        sender_name="Alex Morgan",
        cc_address="owner@example.com",
    )
    assert "Alex Morgan" in prompt
    assert "Sam Edward Taylor" in prompt
    assert "owner@example.com" in prompt
    assert "CRITICAL ROLE BOUNDARY" in prompt
    assert "automated assistant" in prompt


class _FakeEmailTransport:
    """In-memory SMTP/IMAP transport double for deterministic E2E testing."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.inbox: list[InboundEmail] = []
        self._counter = 0

    async def send_email(
        self,
        *,
        to_addr: str,
        subject: str,
        body: str,
        cc_addr: str = "",
        in_reply_to: str = "",
        references: list[str] | None = None,
    ) -> str:
        self._counter += 1
        msg_id = f"<sent-{self._counter}@assistant.test>"
        self.sent.append(
            {
                "message_id": msg_id,
                "to_addr": to_addr,
                "cc_addr": cc_addr,
                "subject": subject,
                "body": body,
                "in_reply_to": in_reply_to,
                "references": list(references or []),
            }
        )
        return msg_id

    async def fetch_thread_replies(
        self,
        *,
        thread_message_ids: set[str],
        normalized_subject: str,
        remote_addr: str,
        seen_message_ids: set[str],
    ) -> list[InboundEmail]:
        matched: list[InboundEmail] = []
        for msg in self.inbox:
            if msg.message_id in seen_message_ids:
                continue
            if (
                msg.in_reply_to in thread_message_ids
                or normalize_subject(msg.subject) == normalized_subject
            ):
                matched.append(msg)
        return matched


def _make_tool_resp(calls: list[tuple[str, dict[str, Any]]]) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id=f"call_{i}_{name}",
                            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                        )
                        for i, (name, args) in enumerate(calls)
                    ],
                )
            )
        ]
    )


class _ScriptedEmailLLM:
    def __init__(self) -> None:
        self.call_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, messages: list[dict[str, Any]], **_kwargs: Any) -> Any:
        self.call_count += 1
        if (
            messages
            and messages[-1].get("role") == "tool"
            and "Email sent" in str(messages[-1].get("content", ""))
        ):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[]))]
            )
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") in ("user", "developer"):
                last_user = str(msg.get("content", ""))
                break
        lower = last_user.lower()

        if "draft and send the opening email" in lower:
            return _make_tool_resp(
                [
                    (
                        "send_email",
                        {
                            "subject": "Rates Notice Enquiry - Property PROP100200",
                            "body": (
                                "Hello,\n\nI am Alex Morgan, Sam Taylor's assistant, "
                                "writing on his behalf regarding property PROP100200. Could you "
                                "please resend the latest rates notice?\n\nKind regards,\nAlex Morgan"
                            ),
                        },
                    )
                ]
            )
        if "approve the $15 reissue fee" in lower:
            return _make_tool_resp(
                [
                    (
                        "ask_user_for_input",
                        {
                            "question": "Council asked whether you approve a $15 paper reissue fee.",
                        },
                    )
                ]
            )
        if "[live user instruction" in lower:
            return _make_tool_resp(
                [
                    (
                        "send_email",
                        {
                            "subject": "Re: Rates Notice Enquiry - Property PROP100200",
                            "body": "Hi Sam,\n\nPlease send the free PDF copy instead.\n\nKind regards,\nAlex Morgan",
                        },
                    )
                ]
            )
        if "ref-9918" in lower:
            return _make_tool_resp(
                [
                    (
                        "complete_session",
                        {
                            "outcome": "resolved",
                            "summary": "Free PDF rates notice sent by council. Reference: REF-9918.",
                        },
                    )
                ]
            )
        return _make_tool_resp([("wait_for_reply", {"reason": "Waiting"})])


@pytest.mark.asyncio
async def test_email_channel_full_lifecycle_persistence_and_auto_ack_filtering(tmp_path) -> None:
    state_file = tmp_path / "email_sessions.json"
    settings = Settings(
        email_username="assistant@example.com",
        email_app_password="test-app-password",
        email_sender_name="Alex Morgan",
        email_cc_address="owner@example.com",
        email_state_file=str(state_file),
        profile_path="",
    )
    transport = _FakeEmailTransport()
    llm = _ScriptedEmailLLM()

    driver = EmailChannelDriver(
        settings=settings,
        transport=transport,
        llm_client=llm,
        enable_background_polling=False,
    )
    mgr = SessionManager(settings=settings)
    mgr.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="council@wollongong.nsw.gov.au",
        company_name="Wollongong City Council",
        caller_name="Sam",
        routing_goal="Rates team",
        resolution_goal="Get a copy of the latest rates notice for property PROP100200",
        context_facts={"property_id": "PROP100200"},
    )
    sess = await mgr.create_and_start_session(brief)
    assert sess.status.state == SessionState.WAITING_IN_QUEUE
    assert len(transport.sent) == 1
    assert transport.sent[0]["cc_addr"] == "owner@example.com"
    assert state_file.is_file()
    assert llm.call_count == 1

    # 1. Automated ticket acknowledgement -> filtered at $0 LLM cost!
    transport.inbox.append(
        InboundEmail(
            uid="101",
            message_id="<auto-101@wollongong.nsw.gov.au>",
            in_reply_to=transport.sent[0]["message_id"],
            references=[transport.sent[0]["message_id"]],
            from_addr="noreply@wollongong.nsw.gov.au",
            to_addr="assistant@example.com",
            cc_addr="owner@example.com",
            subject="Re: Rates Notice Enquiry - Property PROP100200 [Ticket #TKT-4410]",
            body_text="This is an automated response. We have received your enquiry.",
            headers={"Auto-Submitted": "auto-replied"},
        )
    )
    assert await driver.poll_session(sess) == 1
    assert sess.status.state == SessionState.WAITING_IN_QUEUE
    assert sess.status.hold_announcements_filtered == 1
    assert llm.call_count == 1  # Zero LLM calls burned on auto-ack!
    assert any(
        a.action_type == "ticket_logged" and "TKT-4410" in a.detail for a in sess.status.actions
    )

    # 1b. Owner (CC'd user) replies on the thread -> ignored without LLM call or outbound email
    transport.inbox.append(
        InboundEmail(
            uid="101b",
            message_id="<owner-101b@gmail.com>",
            in_reply_to=transport.sent[0]["message_id"],
            references=[transport.sent[0]["message_id"]],
            from_addr="Sam Taylor <owner@example.com>",
            to_addr="council@wollongong.nsw.gov.au",
            cc_addr="assistant@example.com",
            subject="Re: Rates Notice Enquiry - Property PROP100200",
            body_text="Just adding extra context for the council team.",
        )
    )
    assert await driver.poll_session(sess) == 1
    assert sess.status.state == SessionState.WAITING_IN_QUEUE
    assert llm.call_count == 1
    assert len(transport.sent) == 1
    assert any(a.action_type == "owner_reply_ignored" for a in sess.status.actions)

    # 2. Simulate process restart -> restore persisted session into a fresh SessionManager
    mgr2 = SessionManager(settings=settings)
    driver2 = EmailChannelDriver(
        settings=settings,
        transport=transport,
        llm_client=llm,
        enable_background_polling=False,
    )
    mgr2.register_driver(driver2)
    assert driver2.restore_persisted_sessions(mgr2) == 1
    restored = mgr2.get_session(sess.status.session_id)
    assert restored.status.state == SessionState.WAITING_IN_QUEUE

    # 3. Human asks about unauthorized $15 fee -> NEEDS_USER_INPUT
    transport.inbox.append(
        InboundEmail(
            uid="102",
            message_id="<human-102@wollongong.nsw.gov.au>",
            in_reply_to=transport.sent[0]["message_id"],
            references=[transport.sent[0]["message_id"]],
            from_addr="sam@wollongong.nsw.gov.au",
            to_addr="assistant@example.com",
            cc_addr="owner@example.com",
            subject="Re: Rates Notice Enquiry - Property PROP100200",
            body_text="Hi Alex, could you please confirm if Sam will approve the $15 reissue fee for a paper copy? Kind regards, Sam",
        )
    )
    assert await driver2.poll_session(restored) == 1
    assert restored.status.state == SessionState.NEEDS_USER_INPUT
    assert restored.status.pending_question is not None

    # 4. User responds via send_instruction -> Alex sends threaded reply
    await mgr2.send_instruction(restored.status.session_id, "Decline the fee, ask for free PDF.")
    assert restored.status.state == SessionState.WAITING_IN_QUEUE
    assert len(transport.sent) == 2
    assert transport.sent[1]["in_reply_to"] == "<human-102@wollongong.nsw.gov.au>"
    assert transport.sent[1]["cc_addr"] == "owner@example.com"

    # 5. Human sends confirmation with reference -> RESOLVED
    transport.inbox.append(
        InboundEmail(
            uid="103",
            message_id="<human-103@wollongong.nsw.gov.au>",
            in_reply_to=transport.sent[1]["message_id"],
            references=[
                transport.sent[0]["message_id"],
                "<human-102@wollongong.nsw.gov.au>",
                transport.sent[1]["message_id"],
            ],
            from_addr="sam@wollongong.nsw.gov.au",
            to_addr="assistant@example.com",
            cc_addr="owner@example.com",
            subject="Re: Rates Notice Enquiry - Property PROP100200",
            body_text="Hi Alex, I've emailed the free PDF rates notice. Reference: REF-9918. Kind regards, Sam",
        )
    )
    assert await driver2.poll_session(restored) == 1
    assert restored.status.state == SessionState.RESOLVED
    assert restored.status.outcome_summary is not None
    assert "REF-9918" in restored.status.outcome_summary


@pytest.mark.asyncio
async def test_email_bounce_fails_fast_and_attachments_saved(tmp_path) -> None:
    from service_seeker.channels.email.auto_reply import is_bounce_email

    assert is_bounce_email(
        from_addr="mailer-daemon@googlemail.com",
        subject="Delivery Status Notification (Failure)",
        body="550 5.1.1 Address not found",
    )
    assert not is_bounce_email(
        from_addr="mark.smith@suncorp.com.au",
        subject="Re: Bonnet paint enquiry",
        body="Hi Alex, please find attached the assessment details.",
    )

    state_file = tmp_path / "bounce_sessions.json"
    settings = Settings(
        email_username="assistant@example.com",
        email_app_password="test-app-password",
        email_sender_name="Alex Morgan",
        email_cc_address="owner@example.com",
        email_state_file=str(state_file),
        profile_path="",
    )
    transport = _FakeEmailTransport()
    llm = _ScriptedEmailLLM()
    driver = EmailChannelDriver(
        settings=settings,
        transport=transport,
        llm_client=llm,
        enable_background_polling=False,
    )
    mgr = SessionManager(settings=settings)
    mgr.register_driver(driver)

    # 1. Bounce -> immediate FAILED
    brief1 = CaseBrief(
        channel=ChannelType.EMAIL,
        target="nonexistent@example.com",
        company_name="Example",
        routing_goal="Support",
        resolution_goal="Test bounce",
    )
    s1 = await mgr.create_and_start_session(brief1)
    transport.inbox.append(
        InboundEmail(
            uid="201",
            message_id="<bounce-201@googlemail.com>",
            in_reply_to=transport.sent[-1]["message_id"],
            references=[transport.sent[-1]["message_id"]],
            from_addr="mailer-daemon@googlemail.com",
            to_addr="assistant@example.com",
            cc_addr="",
            subject="Delivery Status Notification (Failure)",
            body_text="Address not found: nonexistent@example.com",
        )
    )
    await driver.poll_session(s1)
    assert s1.status.state == SessionState.FAILED
    assert any(a.action_type == "email_bounced" for a in s1.status.actions)

    # 2. Cross-domain reply (@suncorp.com.au replying to @vero.com.au) + PDF attachment saved
    brief2 = CaseBrief(
        channel=ChannelType.EMAIL,
        target="claims@vero.com.au",
        company_name="Vero",
        routing_goal="Claims",
        resolution_goal="Get PDF confirmation",
    )
    s2 = await mgr.create_and_start_session(brief2)
    transport.inbox.append(
        InboundEmail(
            uid="202",
            message_id="<suncorp-202@suncorp.com.au>",
            in_reply_to=transport.sent[-1]["message_id"],
            references=[transport.sent[-1]["message_id"]],
            from_addr="mark.smith@suncorp.com.au",
            to_addr="assistant@example.com",
            cc_addr="owner@example.com",
            subject="Re: Rates Notice Enquiry - Property PROP100200",
            body_text="Hi Alex, attached is the confirmation. Reference: REF-9918.",
            attachments=[("confirmation.pdf", b"%PDF-1.4 fake pdf bytes")],
        )
    )
    await driver.poll_session(s2)
    assert s2.status.state == SessionState.RESOLVED
    saved_actions = [a.detail for a in s2.status.actions if a.action_type == "attachment_saved"]
    assert len(saved_actions) == 1
    assert saved_actions[0].endswith("confirmation.pdf")


@pytest.mark.asyncio
async def test_email_send_instruction_uses_developer_role_and_allows_post_send_close(
    tmp_path,
) -> None:
    """Live owner instructions must arrive as role='developer' and allow send_email + complete_session."""
    captured_messages: list[list[dict]] = []

    class _ClosingScriptedLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.chat = self
            self.completions = self

        async def create(self, **kwargs):
            self.calls += 1
            msgs = list(kwargs.get("messages") or [])
            captured_messages.append(msgs)
            if self.calls == 1:
                return _make_tool_resp(
                    [
                        (
                            "send_email",
                            {
                                "subject": "FY25-26 receipt request",
                                "body": "Please send my receipt.",
                            },
                        )
                    ]
                )
            if self.calls == 2:
                # Must see the live instruction as role='developer' (matching system prompt boundary)
                live_msgs = [
                    m for m in msgs if "[LIVE USER INSTRUCTION" in str(m.get("content") or "")
                ]
                assert live_msgs and live_msgs[-1]["role"] == "developer"
                return _make_tool_resp(
                    [
                        (
                            "send_email",
                            {
                                "subject": "Re: FY25-26 receipt request",
                                "body": "Thanks, retrieved from portal — please disregard.",
                            },
                        )
                    ]
                )
            return _make_tool_resp(
                [
                    (
                        "complete_session",
                        {
                            "outcome": "resolved",
                            "summary": "Sent closing email on thread and closed.",
                        },
                    )
                ]
            )

    settings = Settings(
        email_username="assistant@example.com",
        email_app_password="test-app-password",
        email_sender_name="Alex Morgan",
        email_cc_address="owner@example.com",
        email_state_file=str(tmp_path / "email_instr.json"),
        profile_path="",
    )
    transport = _FakeEmailTransport()
    driver = EmailChannelDriver(
        settings=settings,
        transport=transport,
        llm_client=_ClosingScriptedLLM(),
        enable_background_polling=False,
    )
    mgr = SessionManager(settings=settings)
    mgr.register_driver(driver)

    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="supporter@example.org",
        company_name="Example Charity",
        routing_goal="Receipts",
        resolution_goal="Get FY25-26 receipt",
    )
    session = await mgr.create_and_start_session(brief)
    assert session.status.state == SessionState.WAITING_IN_QUEUE
    assert len(transport.sent) == 1

    await driver.send_instruction(
        session,
        "Reply on this thread that we got the receipt from the portal and close the thread.",
    )
    assert len(transport.sent) == 2
    assert transport.sent[1]["in_reply_to"] == transport.sent[0]["message_id"]
    assert session.status.state == SessionState.RESOLVED
