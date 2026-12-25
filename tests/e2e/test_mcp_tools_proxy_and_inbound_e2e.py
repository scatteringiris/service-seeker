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
    fake_gcal.update_event = AsyncMock(
        return_value={
            "id": "evt_new",
            "summary": "Available: Solar inspection",
            "start": "2026-12-30T11:00:00+11:00",
            "end": "2026-12-30T12:00:00+11:00",
            "updated": True,
        }
    )
    fake_gcal.delete_event = AsyncMock(return_value={"id": "evt_new", "deleted": True})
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
    updated_evt = await _call_tool(
        mcp,
        "update_calendar_event",
        {
            "event_id": "evt_new",
            "summary": "Available: Solar inspection",
            "start_iso": "2026-12-30T11:00:00+11:00",
            "end_iso": "2026-12-30T12:00:00+11:00",
        },
    )
    assert updated_evt["updated"] is True
    assert updated_evt["summary"] == "Available: Solar inspection"
    fake_gcal.update_event.assert_awaited_once()
    deleted_evt = await _call_tool(mcp, "delete_calendar_event", {"event_id": "evt_new"})
    assert deleted_evt == {"id": "evt_new", "deleted": True}
    fake_gcal.delete_event.assert_awaited_once_with("evt_new")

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

    # 5. Remote MCP client can fetch a 15-minute signed HTTPS download link for the WAV recording
    from urllib.parse import urlparse

    from mcp.server.mcpserver.exceptions import ToolError

    dl_settings = make_e2e_settings(
        tmp_path,
        recordings_dir=str(rec_dir),
        public_base_url="https://assistant.test",
        mcp_bearer_token="e2e-rec-download-token",
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
    )
    app_dl = create_app(settings=dl_settings)
    mcp_dl = create_mcp_server(session_manager=sm, settings=dl_settings)
    wav_info = await _call_tool(
        mcp_dl,
        "get_case_attachment",
        {"path_or_filename": str(wav1), "include_text": False},
    )
    assert wav_info["filename"] == wav1.name
    assert wav_info["download_url"].startswith("https://assistant.test/attachments/")
    with TestClient(app_dl) as dl_client:
        dl_resp = dl_client.get(urlparse(wav_info["download_url"]).path)
        assert dl_resp.status_code == 200
        assert dl_resp.content == b"RIFF"

    # Non-recording files and sensitive JSON state files inside recordings_dir are refused
    bad_file = rec_dir / "notes.txt"
    bad_file.write_text("not a recording", encoding="utf-8")
    with pytest.raises(ToolError, match="not allowed"):
        await _call_tool(
            mcp_dl,
            "get_case_attachment",
            {"path_or_filename": str(bad_file)},
        )
    sens_json = rec_dir / "oauth_state.json"
    sens_json.write_text("{}", encoding="utf-8")
    with pytest.raises(ToolError, match="sensitive file"):
        await _call_tool(
            mcp_dl,
            "get_case_attachment",
            {"path_or_filename": str(sens_json)},
        )

    # 6. Hybrid laptop->VPS fallback for remote recordings & attachments
    remote_fwd = AsyncMock()
    remote_fwd.call_tool = AsyncMock(
        side_effect=[
            [{"filename": "remote_bill.pdf", "path": "/data/case_attachments/remote_bill.pdf"}],
            {
                "filename": "remote_call.wav",
                "download_url": "https://vps.example/attachments/tok123/remote_call.wav",
            },
        ]
    )
    mcp_hybrid = create_mcp_server(
        session_manager=sm, settings=dl_settings, remote_forwarder=remote_fwd
    )
    hybrid_list = await _call_tool(mcp_hybrid, "list_case_attachments", {})
    assert any(item["filename"] == "remote_bill.pdf" for item in hybrid_list)
    hybrid_rec = await _call_tool(
        mcp_hybrid,
        "get_case_attachment",
        {"path_or_filename": "remote_call.wav", "include_text": False},
    )
    assert hybrid_rec["download_url"].endswith("/remote_call.wav")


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

    # 4. Override seeded profile.yaml contact via MCP and verify list_personal_contacts merged view
    res_override = await _call_tool(
        mcp,
        "manage_personal_contact",
        {
            "action": "upsert",
            "phone": "+61412000111",
            "name": "Jane Smith",
            "relationship": "mum",
            "notes": "Updated via MCP",
        },
    )
    assert res_override["saved"] is True
    listed_after = await _call_tool(mcp, "list_personal_contacts", {})
    by_phone_after = {c["phone"]: c for c in listed_after["contacts"]}
    assert by_phone_after["+61412000111"]["source"] == "confirmed"
    assert by_phone_after["+61412000111"]["in_profile_yaml"] is True
    assert by_phone_after["+61412000111"]["notes"] == "Updated via MCP"
    assert by_phone_after["+61499111222"]["source"] == "confirmed"
    assert by_phone_after["+61499111222"]["in_profile_yaml"] is False

    assert (
        store.mark_met("+61412000111", recent_summary="Old note", timezone_name="Australia/Sydney")
        is True
    )
    res_clear = await _call_tool(
        mcp,
        "manage_personal_contact",
        {
            "action": "upsert",
            "phone": "+61412000111",
            "name": "Jane Smith",
            "relationship": "mum",
            "notes": "Updated via MCP",
            "clear_history": True,
        },
    )
    assert res_clear["contact"]["recent_calls"] == []
    assert store.recent_calls_for("+61412000111") == []

    # 5. ToolError validation for invalid phone / empty name
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="Invalid E.164 phone number"):
        await _call_tool(
            mcp,
            "manage_personal_contact",
            {"action": "upsert", "phone": "not-a-phone", "name": "Nobody"},
        )
    with pytest.raises(ToolError, match="Contact name is required"):
        await _call_tool(
            mcp,
            "manage_personal_contact",
            {"action": "upsert", "phone": "+61400222333", "name": ""},
        )

    # 6. Delete contact via MCP
    res_del = await _call_tool(
        mcp,
        "manage_personal_contact",
        {"action": "delete", "phone": "+61400222333"},
    )
    assert res_del["deleted"] is True
    assert _lookup_personal_contact("+61400222333", settings) is None

    # 7. Hybrid forwarder pass-through for both personal contact tools
    fake_forwarder = AsyncMock()
    fake_forwarder.call_tool = AsyncMock(
        side_effect=[
            {"contacts": [{"phone": "+61412000111", "name": "Jane"}], "count": 1},
            {"saved": True, "contact": {"phone": "+61400222333", "name": "Dave"}},
        ]
    )
    mcp_fwd = create_mcp_server(
        session_manager=sm, settings=settings, remote_forwarder=fake_forwarder
    )
    fwd_list = await _call_tool(mcp_fwd, "list_personal_contacts", {})
    assert fwd_list["count"] == 1
    fwd_upsert = await _call_tool(
        mcp_fwd,
        "manage_personal_contact",
        {
            "action": "upsert",
            "phone": "+61400222333",
            "name": "Dave",
            "relationship": "mate",
            "has_met": False,
        },
    )
    assert fwd_upsert["saved"] is True
    assert fake_forwarder.call_tool.await_count == 2


@pytest.mark.asyncio
async def test_external_sms_labels_seeded_personal_contact_e2e(tmp_path: Path) -> None:
    """Inbound SMS from a seeded personal contact labels the owner notification with name & relationship."""
    from unittest.mock import MagicMock

    from unhold.channels.sms_webhook import create_sms_webhook_router
    from unhold.core.notifier import UserNotifier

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
        notify_sms_to="+61400999888",
        twilio_account_sid="",
        twilio_auth_token="",
        twilio_phone_number="",
        allow_unauthenticated_webhooks=True,
    )
    sm = SessionManager(settings=settings)
    notifier = MagicMock(spec=UserNotifier)
    notifier.send_email = AsyncMock(return_value=True)
    notifier.send_sms = AsyncMock(return_value=True)

    async def _fake_triager(
        _from_raw: str, _body: str, _tasks: list[dict[str, str]], _settings: Any
    ) -> dict[str, Any]:
        return {
            "organisation": "",
            "matched_session_id": "",
            "urgency": "normal",
            "is_one_way_or_spam": False,
            "should_reply": False,
            "reply_text": "",
            "summary": "Asking if you are coming for dinner tonight.",
        }

    app = FastAPI()
    app.include_router(
        create_sms_webhook_router(
            session_manager=sm,
            settings=settings,
            notifier=notifier,
            triage_external_sms_fn=_fake_triager,
        )
    )
    with TestClient(app) as client:
        resp = client.post(
            "/twilio/sms",
            data={
                "From": "+61412000111",
                "Body": "Are you coming for dinner tonight?",
                "MessageSid": "SM_PERSONAL_1",
            },
        )
        assert resp.status_code == 200
        await asyncio.sleep(0.15)

    assert notifier.send_email.await_count == 1
    call_kwargs = notifier.send_email.await_args.kwargs
    call_args = notifier.send_email.await_args.args
    combined = " ".join([*(str(a) for a in call_args), *(str(v) for v in call_kwargs.values())])
    assert "Jane (mum)" in combined


@pytest.mark.asyncio
async def test_real_run_inbound_voice_pipeline_greetings_tools_and_learning_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drives the REAL `run_inbound_voice_pipeline()` through greetings, tools, mark_met, and learning."""
    import contextlib
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from pipecat.frames.frames import EndFrame, Frame, TranscriptionFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.services.llm_service import FunctionCallParams

    from unhold.channels.voice.inbound import (
        PersonalContactsStore,
        _lookup_personal_contact,
        run_inbound_voice_pipeline,
    )
    from unhold.channels.voice.sip_bridge import InProcessWebSocketPair
    from unhold.core.notifier import UserNotifier
    from unhold.core.session_manager import ManagedSession

    class _StubInboundRealtimeLLM(FrameProcessor):
        def __init__(self) -> None:
            super().__init__()
            self._is_openai_live = False
            self._websocket = object()  # satisfies _wait_for_realtime_ready immediately
            self._api_session_ready = True
            self.registered_tools: dict[str, Any] = {}
            self.injected_events: list[Any] = []
            self.greeting_seen = asyncio.Event()

        def register_function(self, name: str, handler: Any) -> None:
            self.registered_tools[name] = handler

        async def send_client_event(self, event: Any) -> None:
            self.injected_events.append(event)
            self.greeting_seen.set()

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    def _make_triage_stub(payload: dict[str, Any]) -> Any:
        async def _create(**_kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
            )

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))

    prof = tmp_path / "profile.yaml"
    prof.write_text(
        "identity:\n  full_name: Alex Test\n  preferred_name: Alex\n"
        "contacts:\n  - name: Jane\n    relationship: mum\n    phone: '+61412000111'\n",
        encoding="utf-8",
    )
    settings = make_e2e_settings(
        tmp_path,
        profile_path=str(prof),
        personal_contacts_file=str(tmp_path / "personal_contacts.json"),
        openai_api_key="sk-test-fake",
        openai_realtime_model="gpt-realtime-2.1",
        assistant_name="Taylor",
        record_calls=True,
        gcal_timezone="Australia/Sydney",
    )
    case_store = CaseStore(settings.cases_state_file)
    case = case_store.create_case(
        company_name="Acme Smash Repairs",
        title="Bumper repair booking",
        overall_goal="Book drop-off",
        references={"repairer_phone": "+61290007777"},
    )
    sm = SessionManager(settings=settings, case_store=case_store)
    store = PersonalContactsStore(settings.personal_contacts_file)

    async def _run_call(
        caller_phone: str,
        *,
        utterances: list[str],
        triage_payload: dict[str, Any],
        extra_fn: Any = None,
    ) -> tuple[_StubInboundRealtimeLLM, MagicMock]:
        sess = ManagedSession(
            brief=CaseBrief(
                channel=ChannelType.VOICE,
                target=caller_phone,
                company_name=f"Inbound Call ({caller_phone})",
                routing_goal="Inbound",
                resolution_goal="Handle inbound call",
            )
        )
        sm._sessions[sess.status.session_id] = sess
        stream_sid = f"MZ_{sess.status.session_id[:6]}"
        ws_pair = InProcessWebSocketPair()
        llm = _StubInboundRealtimeLLM()
        notifier = MagicMock(spec=UserNotifier)
        notifier.send_email = AsyncMock(return_value=True)
        notifier.send_sms = AsyncMock(return_value=True)
        triage_stub = _make_triage_stub(triage_payload)

        pipe_task = asyncio.create_task(
            run_inbound_voice_pipeline(
                websocket=ws_pair.server,
                session=sess,
                settings=settings,
                stream_sid=stream_sid,
                call_sid="CA_INB_E2E",
                session_manager=sm,
                notifier=notifier,
                realtime_llm_override=llm,
                triage_openai_override=triage_stub,
            )
        )
        try:
            await ws_pair.client.send(
                json.dumps(
                    {
                        "event": "start",
                        "streamSid": stream_sid,
                        "start": {"callSid": "CA_INB_E2E", "streamSid": stream_sid},
                    }
                )
            )
            await asyncio.wait_for(llm.greeting_seen.wait(), timeout=5.0)
            for text in utterances:
                await llm.push_frame(
                    TranscriptionFrame(text=text, user_id="remote", timestamp=""),
                    FrameDirection.UPSTREAM,
                )
            await asyncio.sleep(0.05)
            if extra_fn is not None:
                await extra_fn(llm, sess)
        finally:
            await ws_pair.client.close()
            ptask = sess.driver_context.get("pipeline_task")
            if ptask is not None:
                await ptask.queue_frame(EndFrame())
            try:
                await asyncio.wait_for(pipe_task, timeout=10.0)
            except BaseException:
                pipe_task.cancel()
                with contextlib.suppress(BaseException):
                    await pipe_task
        return llm, notifier

    def _greeting_texts(llm: _StubInboundRealtimeLLM) -> str:
        parts: list[str] = []
        for ev in llm.injected_events:
            item = getattr(ev, "item", None)
            for c in getattr(item, "content", None) or []:
                txt = getattr(c, "text", None)
                if txt:
                    parts.append(str(txt))
        return " ".join(parts)

    # 1a. Seeded contact silent hangup (0 caller turns) -> standard intro, stays unmet
    llm_silent, _ = await _run_call(
        "+61412000111",
        utterances=[],
        triage_payload={"caller_name": "", "organisation": "", "summary": "Silent hangup"},
    )
    assert "Hi, this is Taylor, Alex's AI assistant on a recorded line." in _greeting_texts(
        llm_silent
    )
    assert store.has_met("+61412000111") is False

    # 1b. Seeded contact speaks -> standard intro on 1st call, flips met=True, email labels "Jane (mum)"
    llm_first, notif_first = await _run_call(
        "+61412000111",
        utterances=["Hi Taylor, it's Jane, just checking in on Alex."],
        triage_payload={
            "caller_name": "Jane",
            "organisation": "",
            "matched_session_id": "",
            "urgency": "normal",
            "summary": "Jane called to check in.",
            "callback_info": "+61412000111",
            "action_needed": "",
        },
    )
    assert "Hi, this is Taylor, Alex's AI assistant on a recorded line." in _greeting_texts(
        llm_first
    )
    assert store.has_met("+61412000111") is True
    assert any("check in" in line for line in store.recent_calls_for("+61412000111"))
    assert notif_first.send_email.await_count == 1
    first_email_text = " ".join(
        [
            *(str(a) for a in notif_first.send_email.await_args.args),
            *(str(v) for v in notif_first.send_email.await_args.kwargs.values()),
        ]
    )
    assert "Jane (mum)" in first_email_text

    # 2. Seeded contact repeat call -> concise familiar greeting by name!
    llm_repeat, _ = await _run_call(
        "+61412000111",
        utterances=["Just forgot to mention dinner is at 7."],
        triage_payload={
            "caller_name": "Jane",
            "organisation": "",
            "summary": "Dinner is at 7.",
        },
    )
    assert "Hi Jane, it's Taylor on a recorded line. How can I help?" in _greeting_texts(llm_repeat)

    # 3. Unknown personal caller -> learned cleanly with no relationship
    await _run_call(
        "+61499555666",
        utterances=["Hi, it's Sarah, tell Alex I'll drop the books off tomorrow."],
        triage_payload={
            "caller_name": "Sarah",
            "organisation": "",
            "summary": "Sarah dropping books off tomorrow.",
        },
    )
    learned = _lookup_personal_contact("+61499555666", settings)
    assert learned is not None
    assert learned["name"] == "Sarah"
    assert learned["relationship"] == ""
    assert learned["source"] == "learned"

    # 4. Robocall ended via live `hang_up` handler -> NOT learned!
    async def _trigger_robocall_hangup(llm: _StubInboundRealtimeLLM, _sess: Any) -> None:
        results: list[Any] = []

        async def _cb(res: Any) -> None:
            results.append(res)

        await llm.registered_tools["hang_up"](
            FunctionCallParams(
                function_name="hang_up",
                tool_call_id="tc_1",
                arguments={"reason": "Automated/robocall message"},
                llm=llm,
                context=None,
                result_callback=_cb,
                pipeline_worker=None,
            )
        )
        assert results and results[0]["status"] == "hanging_up"

    await _run_call(
        "+61488777111",
        utterances=["Hi this is Chloe calling about solar rebates."],
        triage_payload={
            "caller_name": "Chloe",
            "organisation": "",
            "summary": "Solar rebate cold call.",
        },
        extra_fn=_trigger_robocall_hangup,
    )
    assert _lookup_personal_contact("+61488777111", settings) is None

    # 5. Live tool handlers: check_calendar_availability blocked pre-verify, allowed post-verify
    from unhold.core.calendar import GoogleCalendarClient

    monkeypatch.setattr(
        GoogleCalendarClient,
        "get_availability",
        AsyncMock(return_value={"source": "gcal", "availability_summary": "Free Tue 9am-5pm"}),
    )

    async def _exercise_verify_and_calendar(llm: _StubInboundRealtimeLLM, _sess: Any) -> None:
        pre_cal: list[Any] = []
        await llm.registered_tools["check_calendar_availability"](
            FunctionCallParams(
                function_name="check_calendar_availability",
                tool_call_id="tc_cal_pre",
                arguments={"days_ahead": 7},
                llm=llm,
                context=None,
                result_callback=AsyncMock(side_effect=lambda r: pre_cal.append(r)),
                pipeline_worker=None,
            )
        )
        assert pre_cal[0]["allowed"] is False

        v_out: list[Any] = []
        await llm.registered_tools["lookup_task_context"](
            FunctionCallParams(
                function_name="lookup_task_context",
                tool_call_id="tc_v",
                arguments={"organisation": "Acme Smash Repairs"},
                llm=llm,
                context=None,
                result_callback=AsyncMock(side_effect=lambda r: v_out.append(r)),
                pipeline_worker=None,
            )
        )
        assert v_out[0]["verified"] is True
        assert v_out[0]["task_context"]["case_id"] == case.case_id

        post_cal: list[Any] = []
        await llm.registered_tools["check_calendar_availability"](
            FunctionCallParams(
                function_name="check_calendar_availability",
                tool_call_id="tc_cal_post",
                arguments={"days_ahead": 7},
                llm=llm,
                context=None,
                result_callback=AsyncMock(side_effect=lambda r: post_cal.append(r)),
                pipeline_worker=None,
            )
        )
        assert post_cal[0]["source"] == "gcal"
        assert "Free Tue" in post_cal[0]["availability_summary"]

    await _run_call(
        "+61290007777",
        utterances=["Hi, calling from Acme Smash Repairs about the bumper booking."],
        triage_payload={
            "caller_name": "Mike",
            "organisation": "Acme Smash Repairs",
            "matched_session_id": case.case_id,
            "summary": "Checked availability for bumper drop-off.",
        },
        extra_fn=_exercise_verify_and_calendar,
    )
