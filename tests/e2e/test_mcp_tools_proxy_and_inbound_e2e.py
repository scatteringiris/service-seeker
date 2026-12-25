"""Hermetic $0 E2E tests closing MCP tool, signed attachment download, mcp-proxy, and inbound WS gaps.

Covers:
1. All 7 previously untested MCP tools (`list_scheduled_sessions`, `cancel_scheduled_session`,
   `check_mailbox_now`, `get_calendar_availability`, `list_calendar_events`,
   `create_calendar_event`, `get_case_attachment`) + live `GET /attachments/{token}/{filename}`
   signed download with CSP headers.
2. `unhold.mcp.proxy.run_proxy` bidirectional JSON-RPC forwarding between stdio and HTTP.
3. Full `/twilio/voice-inbound` -> `/twilio/voice-ws/{session_id}` inbound receptionist WS flow.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from unhold.app import create_app
from unhold.channels.voice.inbound import create_inbound_voice_router
from unhold.core.case_store import CaseStore
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.scheduler import SessionScheduler
from unhold.core.session_manager import SessionManager
from unhold.mcp.proxy import run_proxy
from unhold.mcp.server import create_mcp_server

from .conftest import make_e2e_settings


async def _call_tool(mcp: Any, name: str, args: dict[str, Any]) -> Any:
    """Invoke a FastMCP tool directly and parse its JSON payload."""
    res = await mcp.call_tool(name, args)
    sc = getattr(res, "structured_content", None)
    if isinstance(sc, dict):
        if set(sc.keys()) == {"result"} and isinstance(sc["result"], list):
            return sc["result"]
        return sc
    if isinstance(res, tuple):
        content_blocks = res[0]
    elif hasattr(res, "content"):
        content_blocks = res.content
    else:
        content_blocks = res
    if isinstance(content_blocks, list) and content_blocks:
        text = getattr(content_blocks[0], "text", None)
        if isinstance(text, str):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text
    return res


@pytest.mark.asyncio
async def test_all_seven_mcp_tools_and_signed_attachment_download_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise all 7 MCP tools + download the signed attachment URL over FastAPI."""
    settings = make_e2e_settings(
        tmp_path,
        public_base_url="https://assistant.test",
        mcp_bearer_token="e2e-secret-token-for-hmac",
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    scheduler = SessionScheduler(session_manager=sm, settings=settings)

    # Seed a case + attachment file on disk
    case = case_store.create_case(
        company_name="Acme Energy",
        title="Quarterly bill inquiry",
        overall_goal="Download and verify quarterly statement",
    )
    att_dir = Path(settings.case_attachments_dir) / case.case_id
    att_dir.mkdir(parents=True, exist_ok=True)
    att_file = att_dir / "statement_q4.txt"
    att_file.write_text("Acme Energy Q4 Statement: Total Due $142.50", encoding="utf-8")
    case_store.update_case(case.case_id, attachments=[str(att_file)])

    # Schedule a pending job so list_scheduled_sessions + cancel_scheduled_session exercise real state
    run_at = datetime.now(UTC) + timedelta(hours=3)
    job = scheduler.schedule(
        brief=CaseBrief(
            channel=ChannelType.VOICE,
            target="+611300555019",
            company_name="Acme Energy",
            routing_goal="Billing",
            resolution_goal="Confirm Q4 credit",
            case_id=case.case_id,
            notify_mode="none",
        ),
        scheduled_for=run_at,
    )

    # Mock MailboxMonitor + GoogleCalendarClient so zero external network calls happen
    fake_mailbox = AsyncMock()
    fake_mailbox.ensure_started = lambda: None
    fake_mailbox.run_sweep = AsyncMock(
        return_value={"checked": 3, "matched_cases": 1, "archived": 2}
    )

    fake_gcal = AsyncMock()
    fake_gcal.get_availability = AsyncMock(
        return_value={
            "timezone": "Australia/Sydney",
            "busy": [],
            "free_windows": [
                {"start": "2026-12-28T09:00:00+11:00", "end": "2026-12-28T17:00:00+11:00"}
            ],
            "summary": "Available Monday 9am-5pm",
        }
    )
    fake_gcal.list_events = AsyncMock(
        return_value=[{"id": "evt_1", "summary": "Dentist", "start": "2026-12-29T10:00:00+11:00"}]
    )
    fake_gcal.create_event = AsyncMock(
        return_value={"id": "evt_new", "summary": "Solar inspection", "status": "confirmed"}
    )
    monkeypatch.setattr("unhold.mcp.server.GoogleCalendarClient", lambda _s: fake_gcal)

    mcp = create_mcp_server(
        session_manager=sm,
        settings=settings,
        scheduler=scheduler,
        mailbox_monitor=fake_mailbox,
    )

    # 1 & 2. list_scheduled_sessions + cancel_scheduled_session
    listed = await _call_tool(mcp, "list_scheduled_sessions", {"include_completed": True})
    assert listed["count"] == 1
    assert listed["jobs"][0]["job_id"] == job.job_id
    cancelled = await _call_tool(mcp, "cancel_scheduled_session", {"job_id": job.job_id})
    assert cancelled["status"] == "cancelled"

    # 3. check_mailbox_now
    sweep = await _call_tool(
        mcp, "check_mailbox_now", {"archive_noise": True, "notify_digest": False}
    )
    assert sweep["checked"] == 3
    fake_mailbox.run_sweep.assert_awaited_once()

    # 4, 5, 6. Calendar tools
    avail = await _call_tool(mcp, "get_calendar_availability", {"days_ahead": 7})
    assert avail["summary"] == "Available Monday 9am-5pm"
    events = await _call_tool(mcp, "list_calendar_events", {"days_ahead": 7})
    first_evt = events[0] if isinstance(events, list) else events
    assert first_evt["id"] == "evt_1"
    created = await _call_tool(
        mcp,
        "create_calendar_event",
        {
            "summary": "Solar inspection",
            "start_iso": "2026-12-30T10:00:00+11:00",
            "end_iso": "2026-12-30T11:00:00+11:00",
        },
    )
    assert created["id"] == "evt_new"

    # 7. get_case_attachment + real HTTP GET /attachments/{token}/{filename}
    att_info = await _call_tool(
        mcp,
        "get_case_attachment",
        {"path_or_filename": str(att_file), "include_text": True, "include_base64": False},
    )
    assert "Total Due $142.50" in (
        att_info.get("extracted_text") or att_info.get("text") or str(att_info)
    )
    dl_url = att_info["download_url"]
    assert dl_url.startswith("https://assistant.test/attachments/")
    dl_path = dl_url.removeprefix("https://assistant.test")

    app = create_app(settings=settings)
    client = TestClient(app)
    resp = client.get(dl_path)
    assert resp.status_code == 200
    assert b"Total Due $142.50" in resp.content
    assert "default-src 'none'" in resp.headers.get("content-security-policy", "")
    # Tampered token must be rejected
    bad_resp = client.get("/attachments/tampered-token/statement_q4.txt")
    assert bad_resp.status_code in (403, 404)


@pytest.mark.asyncio
async def test_mcp_stdio_proxy_forwards_messages_bidirectionally_e2e(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise `unhold.mcp.proxy.run_proxy` forwarding JSON-RPC both directions."""
    stdio_in_send, stdio_in_recv = anyio.create_memory_object_stream[Any](10)
    stdio_out_send, stdio_out_recv = anyio.create_memory_object_stream[Any](10)
    remote_in_send, remote_in_recv = anyio.create_memory_object_stream[Any](10)
    remote_out_send, remote_out_recv = anyio.create_memory_object_stream[Any](10)
    captured_headers: dict[str, str] = {}

    @asynccontextmanager
    async def _fake_stdio_server():
        yield (stdio_in_recv, stdio_out_send)

    @asynccontextmanager
    async def _fake_streamable_http(url: str, *, http_client: Any):
        assert url == "https://assistant.example.com/mcp"
        captured_headers.update(dict(http_client.headers))
        yield (remote_in_recv, remote_out_send)

    monkeypatch.setattr("unhold.mcp.proxy.stdio_server", _fake_stdio_server)
    monkeypatch.setattr("unhold.mcp.proxy.streamable_http_client", _fake_streamable_http)

    # Queue one request from stdio -> remote, and one reply from remote -> stdio, then close
    await stdio_in_send.send({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    await stdio_in_send.aclose()
    await remote_in_send.send({"jsonrpc": "2.0", "id": 1, "result": {"tools": []}})
    await remote_in_send.aclose()

    await asyncio.wait_for(
        run_proxy("https://assistant.example.com/mcp", bearer_token="tok-123"),
        timeout=3.0,
    )

    assert captured_headers.get("authorization") == "Bearer tok-123"
    forwarded_to_remote = await remote_out_recv.receive()
    forwarded_to_stdio = await stdio_out_recv.receive()
    assert forwarded_to_remote["method"] == "tools/list"
    assert forwarded_to_stdio["result"] == {"tools": []}


def test_inbound_receptionist_voice_webhook_to_ws_pipeline_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E inbound call: POST /twilio/voice-inbound -> WS /twilio/voice-ws/{sid} -> pipeline."""
    settings = make_e2e_settings(
        tmp_path,
        public_base_url="https://assistant.example.com",
        twilio_auth_token="",
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
        inbound_receptionist_enabled=True,
        inbound_prewarm_enabled=False,
    )
    sm = SessionManager(settings=settings)
    captured_sessions: list[str] = []

    async def _fake_inbound_pipeline(
        *,
        websocket: Any,
        session: Any,
        settings: Any,
        stream_sid: str,
        call_sid: str,
        **_kwargs: Any,
    ) -> None:
        captured_sessions.append(session.status.session_id)
        session.add_transcript("remote_human", "Hi, calling from Acme Solar about Tuesday.")
        session.status.outcome_summary = "Acme Solar called to confirm Tuesday 10am visit."
        session.set_state(SessionState.RESOLVED, detail="Message captured")
        try:
            await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
        except Exception:
            pass

    app = FastAPI()
    app.include_router(
        create_inbound_voice_router(
            session_manager=sm,
            settings=settings,
            pipeline_runner=_fake_inbound_pipeline,
            prewarm_enabled=False,
        )
    )
    client = TestClient(app)

    # 1. Twilio hits POST /twilio/voice-inbound
    resp = client.post(
        "/twilio/voice-inbound",
        data={
            "AccountSid": settings.twilio_account_sid,
            "CallSid": "CA99999999999999999999999999999999",
            "From": "+61290001234",
            "To": settings.twilio_phone_number,
        },
    )
    assert resp.status_code == 200
    assert "<Connect>" in resp.text
    assert "/twilio/voice-ws/" in resp.text

    # Extract session_id and ws_token from TwiML
    import re

    m_url = re.search(r"/twilio/voice-ws/([a-f0-9]+)", resp.text)
    m_tok = re.search(r'name="token"\s+value="([^"]+)"', resp.text)
    assert m_url is not None and m_tok is not None
    sid = m_url.group(1)
    ws_token = m_tok.group(1)

    # 2. Twilio opens WebSocket to /twilio/voice-ws/{sid}
    with client.websocket_connect(f"/twilio/voice-ws/{sid}") as ws:
        ws.send_text(
            json.dumps(
                {
                    "event": "start",
                    "streamSid": "MZ_INBOUND_E2E",
                    "start": {
                        "streamSid": "MZ_INBOUND_E2E",
                        "callSid": "CA99999999999999999999999999999999",
                        "customParameters": {"token": ws_token},
                    },
                }
            )
        )
        ws.send_text(json.dumps({"event": "stop", "streamSid": "MZ_INBOUND_E2E"}))

    assert captured_sessions == [sid]
    sess = sm.get_session(sid)
    assert sess.status.state == SessionState.RESOLVED
    assert "Acme Solar" in (sess.status.outcome_summary or "")


@pytest.mark.asyncio
async def test_promote_and_attach_unassociated_inbound_calls_post_hoc_e2e(tmp_path: Path) -> None:
    """Unassociated inbound recordings survive restart, show up in list_service_sessions, and attach to Cases."""
    settings = make_e2e_settings(tmp_path)
    rec_dir = Path(settings.recordings_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    wav1 = rec_dir / "2026-12-24_110000_inbound-call_inb111111111.wav"
    wav1.write_bytes(b"RIFF")
    (rec_dir / "2026-12-24_110000_inbound-call_inb111111111.json").write_text(
        json.dumps(
            {
                "session_id": "inb111111111",
                "channel": "voice",
                "company_name": "Inbound Call (+61290005555)",
                "target": "+61290005555",
                "state": "resolved",
                "outcome_summary": "Plumber Joe called to quote $220 for tap replacement.",
                "recording_path": str(wav1),
            }
        ),
        encoding="utf-8",
    )
    wav2 = rec_dir / "2026-12-24_120000_inbound-call_inb222222222.wav"
    wav2.write_bytes(b"RIFF")
    (rec_dir / "2026-12-24_120000_inbound-call_inb222222222.json").write_text(
        json.dumps(
            {
                "session_id": "inb222222222",
                "channel": "voice",
                "company_name": "Inbound Call (+61290005555)",
                "target": "+61290005555",
                "state": "resolved",
                "outcome_summary": "Plumber Joe confirmed Tuesday 9am availability.",
                "recording_path": str(wav2),
            }
        ),
        encoding="utf-8",
    )

    case_store = CaseStore(settings.cases_state_file)
    sm = SessionManager(settings=settings, case_store=case_store)
    mcp = create_mcp_server(session_manager=sm, settings=settings)

    # 1. Discover archived unassociated inbound calls
    listed = await _call_tool(
        mcp,
        "list_service_sessions",
        {"active_only": False, "include_recent_recordings": True},
    )
    by_sid = {item["session_id"]: item for item in listed}
    assert "inb111111111" in by_sid
    assert by_sid["inb111111111"]["linked_case_ids"] == []
    assert by_sid["inb111111111"]["from_recording_archive"] is True

    # 2. Promote first inbound call into a brand-new Case via create_case(attach_session_id=...)
    created = await _call_tool(
        mcp,
        "create_case",
        {
            "company_name": "Joe Plumbing",
            "title": "Kitchen Tap Replacement",
            "overall_goal": "Book tap replacement",
            "attach_session_id": "inb111111111",
        },
    )
    cid = created["case_id"]
    inb_events = [ev for ev in created["timeline"] if ev["event_type"] == "inbound_call"]
    assert len(inb_events) == 1
    assert inb_events[0]["session_id"] == "inb111111111"
    assert inb_events[0]["recording_path"] == str(wav1)
    assert created["references"].get("provider_phone_inb111") == "+61290005555"

    # Verify future callback from that promoted number passes Tier-1 verification in 0 ms!
    from unhold.channels.voice.caller_verify import verify_caller_and_get_task_context

    v_res = await verify_caller_and_get_task_context(
        caller_number="+61290005555",
        organisation="Joe Plumbing",
        session_manager=sm,
        settings=settings,
    )
    assert v_res.verified is True
    assert v_res.tier == "tier1_known_number"

    # 3. Attach second inbound call post-hoc via update_case(attach_session_id=...) + idempotency
    updated = await _call_tool(
        mcp,
        "update_case",
        {"case_id": cid, "attach_session_id": "inb222222222"},
    )
    updated_again = await _call_tool(
        mcp,
        "update_case",
        {"case_id": cid, "attach_session_id": "inb222222222"},
    )
    inb_events2 = [ev for ev in updated_again["timeline"] if ev["event_type"] == "inbound_call"]
    assert len(inb_events2) == 2
    assert {ev["session_id"] for ev in inb_events2} == {"inb111111111", "inb222222222"}
    assert updated["case_id"] == cid

    # 4. list_service_sessions now reflects linked_case_ids
    listed_after = await _call_tool(
        mcp,
        "list_service_sessions",
        {"active_only": False, "include_recent_recordings": True},
    )
    by_sid_after = {item["session_id"]: item for item in listed_after}
    assert by_sid_after["inb111111111"]["linked_case_ids"] == [cid]
    assert by_sid_after["inb222222222"]["linked_case_ids"] == [cid]


@pytest.mark.asyncio
async def test_mcp_personal_contacts_seed_confirm_and_delete_e2e(tmp_path: Path) -> None:
    """MCP tools can list, seed, confirm relationships on learned callers, and delete contacts."""
    from unhold.channels.voice.inbound import PersonalContactsStore, _lookup_personal_contact

    prof = tmp_path / "profile.yaml"
    prof.write_text(
        "identity:\n  full_name: Alex Test\ncontacts:\n"
        "  - name: Jane\n    relationship: mum\n    phone: '+61412000111'\n",
        encoding="utf-8",
    )
    settings = make_e2e_settings(
        tmp_path,
        profile_path=str(prof),
        personal_contacts_file=str(tmp_path / "personal_contacts.json"),
        gcal_timezone="Australia/Sydney",
    )
    store = PersonalContactsStore(settings.personal_contacts_file)
    # Simulate a previously learned caller (name only, no relationship)
    assert store.record("+61499111222", "Sam") is True

    sm = SessionManager(settings=settings)
    mcp = create_mcp_server(session_manager=sm, settings=settings)

    # 1. list_personal_contacts returns both seeded and learned contacts
    listed = await _call_tool(mcp, "list_personal_contacts", {})
    assert listed["count"] == 2
    by_phone = {c["phone"]: c for c in listed["contacts"]}
    assert by_phone["+61412000111"]["source"] == "seeded"
    assert by_phone["+61412000111"]["has_met"] is False
    assert by_phone["+61499111222"]["source"] == "learned"
    assert by_phone["+61499111222"]["relationship"] == ""
    assert by_phone["+61499111222"]["has_met"] is True

    # 2. Owner confirms Sam's relationship via MCP (preserves has_met=True)
    res_confirm = await _call_tool(
        mcp,
        "manage_personal_contact",
        {
            "action": "upsert",
            "phone": "0499 111 222",
            "name": "Sam Taylor",
            "relationship": "cousin",
        },
    )
    assert res_confirm["saved"] is True
    assert res_confirm["contact"]["confirmed"] is True
    assert res_confirm["contact"]["met"] is True
    sam_lookup = _lookup_personal_contact("+61499111222", settings)
    assert sam_lookup is not None
    assert sam_lookup["source"] == "confirmed"
    assert sam_lookup["relationship"] == "cousin"
    assert sam_lookup["has_met"] == "true"

    # Auto-learning CANNOT overwrite an owner-confirmed contact
    assert store.record("+61499111222", "Impostor") is True
    sam_after = _lookup_personal_contact("+61499111222", settings)
    assert sam_after is not None
    assert sam_after["name"] == "Sam Taylor"
    assert sam_after["relationship"] == "cousin"

    # 3. Seed a brand-new contact via MCP (has_met starts False so first call uses standard intro)
    res_new = await _call_tool(
        mcp,
        "manage_personal_contact",
        {
            "action": "upsert",
            "phone": "0400 222 333",
            "name": "Dave",
            "relationship": "mate",
        },
    )
    assert res_new["saved"] is True
    assert res_new["contact"]["met"] is False
    assert store.has_met("+61400222333") is False

    # Editing an unmet MCP-seeded contact without passing has_met must keep met=False
    res_edit = await _call_tool(
        mcp,
        "manage_personal_contact",
        {
            "action": "upsert",
            "phone": "0400 222 333",
            "name": "Dave",
            "relationship": "mate",
            "notes": "Lives in Wollongong",
        },
    )
    assert res_edit["saved"] is True
    assert res_edit["contact"]["met"] is False
    assert res_edit["contact"]["calls_count"] == 0
    assert store.has_met("+61400222333") is False

    # 4. Delete contact via MCP
    res_del = await _call_tool(
        mcp,
        "manage_personal_contact",
        {"action": "delete", "phone": "+61400222333"},
    )
    assert res_del["deleted"] is True
    assert _lookup_personal_contact("+61400222333", settings) is None
