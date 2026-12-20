"""E2E test: owner forward-and-hold -> CaseStore + attachments -> HTTP /mcp -> outbound email."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from service_seeker.app import create_app
from service_seeker.channels.email.driver import EmailChannelDriver
from service_seeker.channels.email.transport import InboundEmail
from service_seeker.core.models import ChannelType

from .conftest import (
    VALID_OWNER_AUTH,
    InMemoryEmailTransport,
    ScriptedToolAndJsonLLM,
    make_e2e_settings,
    mcp_call_tool,
    mcp_jsonrpc,
)


@pytest.mark.asyncio
async def test_forward_hold_case_attachment_mcp_to_outbound_email_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the full Forward -> Held Case -> MCP -> Outbound Email with PDF attachment flow."""
    monkeypatch.setenv("SERVICE_SEEKER_ENV_FILE", "")
    settings = make_e2e_settings(tmp_path)
    app = create_app(settings=settings)
    sm = app.state.session_manager
    monitor = app.state.mailbox_monitor
    assert monitor is not None
    email_driver = sm._drivers[ChannelType.EMAIL]
    assert isinstance(email_driver, EmailChannelDriver)

    # Inject in-memory email transport & scripted LLM into the real app's drivers
    inmem_transport = InMemoryEmailTransport(
        inbox=[
            InboundEmail(
                uid="101",
                message_id="<fwd-dural-e2e@gmail.com>",
                in_reply_to="",
                references=[],
                from_addr="owner@example.com",
                to_addr="assistant@example.com",
                cc_addr="",
                subject="Fwd: Dural Irrigation Order #83920",
                body_text="Hold this so we can follow up from MCP.",
                raw_body_text=(
                    "Hold this so we can follow up from MCP.\n"
                    "---------- Forwarded message ---------\n"
                    "From: customerservice@duralirrigation.com.au\n"
                    "Order #83920 confirmed, awaiting dispatch."
                ),
                attachments=[
                    ("order_83920.pdf", b"%PDF-1.4 order confirmation"),
                    (".env", b"SECRET_KEY=should_be_blocked"),
                ],
                auth_results=VALID_OWNER_AUTH,
            )
        ]
    )
    monitor._transport = inmem_transport
    monitor._llm_client = ScriptedToolAndJsonLLM(
        json_replies=[
            {
                "case_id": "",
                "company_name": "Dural Irrigation",
                "title": "Order #83920 follow-up",
                "overall_goal": "Get dispatch ETA for order #83920",
                "case_summary": "Order #83920 confirmed, awaiting dispatch.",
                "case_next_action": "Email Dural Irrigation via MCP.",
                "case_status": "",
            }
        ]
    )
    email_driver._transport = inmem_transport
    email_driver._enable_background_polling = False
    email_driver._llm_client = ScriptedToolAndJsonLLM(
        tool_calls=[
            (
                "send_email",
                {
                    "subject": "Order #83920 dispatch ETA",
                    "body": "Hi team, I'm Alex writing on behalf of Sam regarding Order #83920.",
                    "attachments": ["order_83920.pdf"],
                },
            )
        ]
    )

    # Patch get_settings() so safety.py default case_attachments_dir resolves to our test settings
    monkeypatch.setattr("service_seeker.config.get_settings", lambda: settings)

    async with app.router.lifespan_context(app):
        # 1. MailboxMonitor captures the forwarded email + PDF into .../service-seeker/case_attachments/
        sweep = await monitor.run_sweep(archive_noise=True, notify_digest=True)
        assert len(sweep["owner_forwards_logged"]) == 1
        logged = sweep["owner_forwards_logged"][0]
        case_id = logged["case_id"]
        assert logged["created"] is True
        assert len(logged["attachments"]) == 1
        saved_pdf = logged["attachments"][0]
        assert "service-seeker" in saved_pdf
        assert Path(saved_pdf).is_file()

        # 2. MCP client connects over HTTP /mcp with Bearer token, lists & reads the held Case
        asgi = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=asgi, base_url="http://localhost:8765") as client:
            await mcp_jsonrpc(
                client,
                method="initialize",
                params={
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "e2e-client", "version": "1.0"},
                },
                token=settings.mcp_bearer_token,
            )

            cases = await mcp_call_tool(
                client,
                name="list_cases",
                arguments={"open_only": True},
                token=settings.mcp_bearer_token,
                req_id=2,
            )
            if isinstance(cases, dict):
                cases = [cases]
            assert any(c["case_id"] == case_id and c["attachments_count"] == 1 for c in cases)

            case_detail = await mcp_call_tool(
                client,
                name="get_case",
                arguments={"case_id": case_id},
                token=settings.mcp_bearer_token,
                req_id=3,
            )
            assert case_detail["attachments"] == [saved_pdf]
            assert any(
                "Order #83920 confirmed" in ev.get("metadata", {}).get("raw_email_body", "")
                for ev in case_detail["timeline"]
            )

            # 3. MCP client launches an outbound email session WITH the held PDF attachment!
            #    This exercises validate_attachment_paths() against .../service-seeker/case_attachments/
            started = await mcp_call_tool(
                client,
                name="start_service_session",
                arguments={
                    "case_id": case_id,
                    "channel": "email",
                    "target": "customerservice@duralirrigation.com.au",
                    "company_name": "Dural Irrigation",
                    "routing_goal": "Customer service",
                    "resolution_goal": "Get dispatch ETA for order #83920",
                    "attachments": [saved_pdf],
                },
                token=settings.mcp_bearer_token,
                req_id=4,
            )
            assert started["case_id"] == case_id
            assert started["state"] == "waiting_in_queue"

        # Verify outbound email actually sent with the validated PDF attached & owner CC'd
        outbound = [
            m for m in inmem_transport.sent if m["to"] == "customerservice@duralirrigation.com.au"
        ]
        assert len(outbound) == 1
        assert outbound[0]["cc"] == "owner@example.com"
        assert outbound[0]["attachments"] == [str(Path(saved_pdf).resolve())]
