"""End-to-end integration tests for FastAPI, Voice webhooks, and MCP Server lifecycle."""

import asyncio
import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError

from service_seeker.app import create_app
from service_seeker.channels.voice.driver import VoiceChannelDriver
from service_seeker.config import Settings
from service_seeker.core.models import SessionState
from service_seeker.core.session_manager import SessionManager


class FakeTwilioCallHandle:
    """Test double for `client.calls(sid)` supporting `.update(status=...)`."""

    def __init__(self, sid: str, updates: list[tuple[str, dict[str, Any]]]) -> None:
        self._sid = sid
        self._updates = updates

    def update(self, **kwargs: Any) -> SimpleNamespace:
        self._updates.append((self._sid, kwargs))
        return SimpleNamespace(sid=self._sid, **kwargs)


class FakeTwilioCallsResource:
    """Test double for `client.calls` supporting `.create(...)` and `(sid)` lookup."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updated: list[tuple[str, dict[str, Any]]] = []
        self._counter = 0

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self._counter += 1
        sid = f"CA_FAKE_{self._counter:04d}"
        self.created.append({"sid": sid, **kwargs})
        return SimpleNamespace(sid=sid, status="queued")

    def __call__(self, sid: str) -> FakeTwilioCallHandle:
        return FakeTwilioCallHandle(sid, self.updated)


class FakeTwilioClient:
    """Minimal fake Twilio REST client for network-free integration testing."""

    def __init__(self) -> None:
        self.calls = FakeTwilioCallsResource()


def _make_test_app(
    *,
    bearer_token: str = "",
) -> tuple[Any, FakeTwilioClient, SessionManager]:
    settings = Settings(
        twilio_account_sid="AC_TEST",
        twilio_auth_token="test_auth_token",
        twilio_phone_number="+61280009999",
        openai_api_key="sk-test",
        public_base_url="https://your-vps.example.com/service-seeker",
        mcp_bearer_token=bearer_token,
        allow_unauthenticated_http=not bool(bearer_token),
        sip_username="",
        sip_password="",
        service_seeker_remote_mcp_url="",
    )
    fake_twilio = FakeTwilioClient()
    session_manager = SessionManager(settings=settings)
    session_manager.register_driver(
        VoiceChannelDriver(settings=settings, twilio_client=fake_twilio)  # type: ignore[arg-type]
    )
    app = create_app(settings=settings, session_manager=session_manager)
    return app, fake_twilio, session_manager


def _extract_tool_data(result: Any) -> Any:
    """Extract structured JSON payload from an MCPServer `CallToolResult`."""
    if result.structured_content is not None:
        if (
            isinstance(result.structured_content, dict)
            and set(result.structured_content.keys()) == {"result"}
            and isinstance(result.structured_content["result"], list)
        ):
            return result.structured_content["result"]
        return result.structured_content
    return json.loads(result.content[0].text)


async def test_full_mcp_and_voice_webhook_lifecycle() -> None:
    app, fake_twilio, session_manager = _make_test_app()
    mcp_server = app.state.mcp_server

    with TestClient(app) as client:
        # 1. Initial health check: zero active sessions
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "version": "0.1.0",
            "active_sessions": 0,
            "sip_bridge_connected": False,
        }

        # 2. Start a voice session via MCP tool
        start_res = await mcp_server.call_tool(
            "start_service_session",
            {
                "target": "+61 2 8000 1234",
                "company_name": "Aussie Broadband",
                "routing_goal": "Navigate to NBN technical support",
                "resolution_goal": "Check fault ticket #12345 and get technician ETA",
                "context_facts": {"account_number": "123456"},
            },
        )
        started = _extract_tool_data(start_res)
        session_id = started["session_id"]
        assert started["state"] == "connecting"
        assert started["target"] == "+61280001234"
        assert started["company_name"] == "Aussie Broadband"
        assert started["provider_sid"] == "CA_FAKE_0001"
        assert started["version"] >= 1

        assert len(fake_twilio.calls.created) == 1
        created_call = fake_twilio.calls.created[0]
        assert created_call["to"] == "+61280001234"
        assert created_call["from_"] == "+61280009999"
        assert f"/twiml/{session_id}?token=" in created_call["url"]

        # Health now reports 1 active session
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["active_sessions"] == 1

        # 3. TwiML webhook validation (rejects bad token / missing session, accepts valid token)
        session = session_manager.get_session(session_id)

        bad_twiml = client.post(
            f"/twiml/{session_id}?token=invalid-token",
            data={"CallSid": "CA_FAKE_0001"},
        )
        assert bad_twiml.status_code == 403

        missing_twiml = client.post("/twiml/does-not-exist?token=anything")
        assert missing_twiml.status_code == 404

        good_twiml = client.post(
            f"/twiml/{session_id}?token={session.ws_token}",
            data={"CallSid": "CA_FAKE_0001"},
        )
        assert good_twiml.status_code == 200
        assert "application/xml" in good_twiml.headers["content-type"]

        root = ET.fromstring(good_twiml.text)
        stream_el = root.find("./Connect/Stream")
        assert stream_el is not None
        assert (
            stream_el.attrib["url"] == f"wss://your-vps.example.com/service-seeker/ws/{session_id}"
        )
        params = {p.attrib["name"]: p.attrib["value"] for p in stream_el.findall("Parameter")}
        assert params["token"] == session.ws_token
        assert params["call_sid"] == "CA_FAKE_0001"

        # 4. Simulate transcript + pending question and inspect via get_session_status
        session.add_transcript("remote_automation", "Press 1 for support")
        session.add_transcript("remote_human", "Hi, can I approve a $15 credit?")
        session.status.pending_question = "Approve $15 service credit?"
        session.set_state(SessionState.NEEDS_USER_INPUT, detail="Awaiting approval")
        current_version = session.version

        status_res = await mcp_server.call_tool(
            "get_session_status",
            {
                "session_id": session_id,
                "wait_for_change_secs": 0.0,
                "last_n_transcript_turns": 1,
            },
        )
        status_data = _extract_tool_data(status_res)
        assert status_data["state"] == "needs_user_input"
        assert status_data["pending_question"] == "Approve $15 service credit?"
        assert status_data["version"] == current_version
        assert len(status_data["transcript"]) == 1
        assert status_data["transcript"][0]["text"] == "Hi, can I approve a $15 credit?"

        # 5. Send instruction + DTMF + state override via send_session_instruction
        instr_res = await mcp_server.call_tool(
            "send_session_instruction",
            {
                "session_id": session_id,
                "instruction": "Yes, accept the $15 credit and thank them.",
                "press_dtmf": "1#",
            },
        )
        instr_data = _extract_tool_data(instr_res)
        assert instr_data["state"] == "in_conversation"
        assert instr_data["pending_question"] is None
        assert instr_data["dtmf_history"] == ["1#"]
        assert instr_data["version"] > current_version
        assert any(a.action_type == "instruction_injected" for a in session.status.actions)

        # Force state override works cleanly
        force_res = await mcp_server.call_tool(
            "send_session_instruction",
            {
                "session_id": session_id,
                "force_state": "waiting_in_queue",
            },
        )
        assert _extract_tool_data(force_res)["state"] == "waiting_in_queue"

        # 6. List sessions (active_only=False and active_only=True)
        listed_all = _extract_tool_data(
            await mcp_server.call_tool("list_service_sessions", {"active_only": False})
        )
        assert len(listed_all) == 1
        assert listed_all[0]["session_id"] == session_id
        assert listed_all[0]["state"] == "waiting_in_queue"

        # 7. End session via MCP tool -> transitions to cancelled & hangs up Twilio call
        end_res = await mcp_server.call_tool(
            "end_service_session",
            {"session_id": session_id, "reason": "Integration test complete"},
        )
        ended = _extract_tool_data(end_res)
        assert ended["state"] == "cancelled"
        assert fake_twilio.calls.updated == [("CA_FAKE_0001", {"status": "completed"})]

        # Active-only listing is now empty, full listing retains the session
        listed_active = _extract_tool_data(
            await mcp_server.call_tool("list_service_sessions", {"active_only": True})
        )
        assert listed_active == []
        listed_after = _extract_tool_data(
            await mcp_server.call_tool("list_service_sessions", {"active_only": False})
        )
        assert len(listed_after) == 1
        assert listed_after[0]["state"] == "cancelled"

        # Health now reports 0 active sessions
        assert client.get("/health").json()["active_sessions"] == 0


async def test_long_poll_wait_for_change_and_status_callback() -> None:
    app, _fake_twilio, session_manager = _make_test_app()
    mcp_server = app.state.mcp_server

    with TestClient(app) as client:
        start_res = await mcp_server.call_tool(
            "start_service_session",
            {
                "target": "+61412345678",
                "company_name": "Example Telco",
                "routing_goal": "Billing",
                "resolution_goal": "Verify payment",
            },
        )
        started = _extract_tool_data(start_res)
        session_id = started["session_id"]
        initial_version = started["version"]
        session = session_manager.get_session(session_id)

        async def mutate_soon() -> None:
            await asyncio.sleep(0.03)
            session.set_state(SessionState.IN_CONVERSATION, detail="Agent answered")

        mutator = asyncio.create_task(mutate_soon())
        polled = _extract_tool_data(
            await mcp_server.call_tool(
                "get_session_status",
                {
                    "session_id": session_id,
                    "wait_for_change_secs": 1.0,
                    "since_version": initial_version,
                },
            )
        )
        await mutator
        assert polled["state"] == "in_conversation"
        assert polled["version"] > initial_version

        # Twilio status callback rejects invalid token; completed without outcome_summary -> FAILED
        bad_cb = client.post(
            f"/status-callback/{session_id}?token=wrong",
            data={"CallStatus": "completed"},
        )
        assert bad_cb.status_code == 403

        dropped_cb = client.post(
            f"/status-callback/{session_id}?token={session.ws_token}",
            data={"CallStatus": "completed", "CallSid": "CA_FAKE_0001"},
        )
        assert dropped_cb.status_code == 200
        assert session.status.state == SessionState.FAILED

        # Completed callback WITH outcome_summary -> RESOLVED
        start_res2 = await mcp_server.call_tool(
            "start_service_session",
            {
                "target": "+61412345679",
                "company_name": "Example Telco",
                "routing_goal": "Billing",
                "resolution_goal": "Verify payment",
            },
        )
        session_id2 = _extract_tool_data(start_res2)["session_id"]
        session2 = session_manager.get_session(session_id2)
        session2.set_state(SessionState.IN_CONVERSATION, detail="Agent answered")
        session2.status.outcome_summary = "Payment verified under REF-123"
        good_cb = client.post(
            f"/status-callback/{session_id2}?token={session2.ws_token}",
            data={"CallStatus": "completed", "CallSid": "CA_FAKE_0002"},
        )
        assert good_cb.status_code == 200
        assert session2.status.state == SessionState.RESOLVED


async def test_mcp_bearer_auth_and_streamable_http_endpoint() -> None:
    app, _fake_twilio, session_manager = _make_test_app(bearer_token="super-secret-token")

    with TestClient(app) as client:
        # Health remains accessible without MCP bearer token
        assert client.get("/health").status_code == 200

        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0.0"},
            },
        }
        mcp_headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }

        # Missing or wrong Bearer token on /mcp is rejected with 401
        unauth = client.post("/mcp", json=init_payload, headers=mcp_headers)
        assert unauth.status_code == 401
        assert unauth.headers.get("www-authenticate") == "Bearer"

        wrong_auth = client.post(
            "/mcp",
            json=init_payload,
            headers={**mcp_headers, "Authorization": "Bearer wrong-token"},
        )
        assert wrong_auth.status_code == 401

        # Valid Bearer token succeeds and completes MCP initialize handshake
        ok_resp = client.post(
            "/mcp",
            json=init_payload,
            headers={**mcp_headers, "Authorization": "Bearer super-secret-token"},
        )
        assert ok_resp.status_code == 200
        assert "service-seeker" in ok_resp.text

        # Voice TwiML webhook remains accessible using per-session ws_token (not MCP bearer token)
        mcp_server = app.state.mcp_server
        start_res = await mcp_server.call_tool(
            "start_service_session",
            {
                "target": "+61400111222",
                "company_name": "Acme Bank",
                "routing_goal": "Card support",
                "resolution_goal": "Unblock card",
            },
        )
        session_id = _extract_tool_data(start_res)["session_id"]
        session = session_manager.get_session(session_id)
        twiml_resp = client.post(f"/twiml/{session_id}?token={session.ws_token}")
        assert twiml_resp.status_code == 200


async def test_mcp_tool_validation_errors() -> None:
    app, _fake_twilio, _session_manager = _make_test_app()
    mcp_server = app.state.mcp_server

    with pytest.raises(ToolError, match="Emergency numbers are strictly blocked"):
        await mcp_server.call_tool(
            "start_service_session",
            {
                "target": "000",
                "company_name": "Emergency",
                "routing_goal": "Test",
                "resolution_goal": "Test",
            },
        )

    with pytest.raises(ToolError, match="Invalid channel"):
        await mcp_server.call_tool(
            "start_service_session",
            {
                "target": "+61400111222",
                "company_name": "Test",
                "routing_goal": "Test",
                "resolution_goal": "Test",
                "channel": "carrier_pigeon",
            },
        )

    with pytest.raises(ToolError, match="Session not found"):
        await mcp_server.call_tool(
            "get_session_status",
            {"session_id": "nonexistent", "wait_for_change_secs": 0.0},
        )


async def test_http_security_hardening_and_default_max_hold_minutes() -> None:
    # 1. Fail-closed HTTP mode when mcp_bearer_token is empty and allow_unauthenticated_http=False
    with pytest.raises(RuntimeError, match="MCP_BEARER_TOKEN"):
        create_app(settings=Settings(mcp_bearer_token="", allow_unauthenticated_http=False))

    # 2. /test-cc routes return 404 by default; mounted only when enable_test_loopback_routes=True
    app_default, _fake_twilio, _sm = _make_test_app(bearer_token="secret-tok")
    with TestClient(app_default) as client_default:
        assert client_default.get("/test-cc/telemetry").status_code == 404

        # 3. DNS rebinding protection rejects spoofed Host header on /mcp (HTTP 421)
        spoofed = client_default.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            headers={
                "Authorization": "Bearer secret-tok",
                "Host": "evil.example.com",
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
            },
        )
        assert spoofed.status_code == 421

    # Opt-in enables /test-cc routes and respects Settings.default_max_hold_minutes
    settings_optin = Settings(
        twilio_account_sid="AC_TEST",
        twilio_auth_token="test_auth_token",
        twilio_phone_number="+61280009999",
        public_base_url="https://your-vps.example.com/service-seeker",
        allow_unauthenticated_http=True,
        enable_test_loopback_routes=True,
        default_max_hold_minutes=17,
        sip_username="",
        sip_password="",
    )
    fake_twilio = FakeTwilioClient()
    sm = SessionManager(settings=settings_optin)
    sm.register_driver(VoiceChannelDriver(settings=settings_optin, twilio_client=fake_twilio))  # type: ignore[arg-type]
    app_optin = create_app(settings=settings_optin, session_manager=sm)
    with TestClient(app_optin) as client_optin:
        assert client_optin.get("/test-cc/telemetry").status_code == 200

    res = await app_optin.state.mcp_server.call_tool(
        "start_service_session",
        {
            "target": "+61400111333",
            "company_name": "Acme Bank",
            "routing_goal": "Support",
            "resolution_goal": "Check account",
        },
    )
    sid = _extract_tool_data(res)["session_id"]
    assert sm.get_session(sid).brief.max_hold_minutes == 17
