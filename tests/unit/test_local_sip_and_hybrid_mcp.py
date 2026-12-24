"""Unit tests for Option C1: InProcessWebSocketPair, Direct Local SIP, and Hybrid MCP routing."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import WebSocketDisconnect
from mcp.server.mcpserver.exceptions import ToolError
from starlette.websockets import WebSocketState

from unhold.channels.voice.driver import VoiceChannelDriver
from unhold.channels.voice.sip_bridge import (
    InProcessWebSocketPair,
)
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import ManagedSession, SessionManager
from unhold.mcp.server import create_mcp_server


def _extract_tool_data(result: Any) -> Any:
    if result.structured_content is not None:
        if (
            isinstance(result.structured_content, dict)
            and set(result.structured_content.keys()) == {"result"}
            and isinstance(result.structured_content["result"], list)
        ):
            return result.structured_content["result"]
        return result.structured_content
    return json.loads(result.content[0].text)


class _FakeLocalSipCall:
    """In-memory fake SipCallSession that performs the Twilio Media Streams handshake over media_ws."""

    def __init__(
        self,
        *,
        session_id: str,
        target: str,
        ws_token: str = "",
        call_sid: str,
        settings: Settings,
        status_callback: Any = None,
        media_ws: Any = None,
    ) -> None:
        self.session_id = session_id
        self.target = target
        self.ws_token = ws_token
        self.call_sid = call_sid
        self.settings = settings
        self.status_callback = status_callback
        self.media_ws = media_ws
        self.dtmf_sent: list[str] = []
        self.hung_up = False
        self._stop = asyncio.Event()

    async def send_dtmf(self, digits: str) -> None:
        self.dtmf_sent.append(digits)

    async def hangup(self) -> None:
        self.hung_up = True
        self._stop.set()

    async def run(self) -> None:
        if self.status_callback is not None:
            await self.status_callback(
                {
                    "type": "call_status",
                    "session_id": self.session_id,
                    "call_sid": self.call_sid,
                    "status": "answered",
                    "detail": "SIP 200 OK",
                }
            )
        if self.media_ws is not None:
            async with self.media_ws as ws:
                await ws.send(json.dumps({"event": "connected", "protocol": "Call"}))
                await ws.send(
                    json.dumps(
                        {
                            "event": "start",
                            "streamSid": f"MZ_LOCAL_{self.session_id}",
                            "start": {
                                "streamSid": f"MZ_LOCAL_{self.session_id}",
                                "callSid": self.call_sid,
                            },
                        }
                    )
                )
                await self._stop.wait()


@pytest.mark.asyncio
async def test_in_process_websocket_pair_bidirectional_and_close() -> None:
    pair = InProcessWebSocketPair()
    assert pair.server.client_state == WebSocketState.CONNECTED
    assert pair.server.application_state == WebSocketState.CONNECTED

    # Client -> Server text and binary
    await pair.client.send('{"event": "connected"}')
    msg1 = await pair.server.receive()
    assert msg1 == {"type": "websocket.receive", "text": '{"event": "connected"}'}

    await pair.client.send(b"\x01\x02")
    msg2 = await pair.server.receive()
    assert msg2 == {"type": "websocket.receive", "bytes": b"\x01\x02"}

    # Server -> Client text
    await pair.server.send_text('{"event": "media"}')
    received_by_client: list[str | bytes] = []

    async def _read_one() -> None:
        async for frame in pair.client:
            received_by_client.append(frame)
            break

    await _read_one()
    assert received_by_client == ['{"event": "media"}']

    # Closing client triggers disconnect on server
    await pair.client.close()
    disc = await pair.server.receive()
    assert disc["type"] == "websocket.disconnect"
    assert pair.server.client_state == WebSocketState.DISCONNECTED

    with pytest.raises(WebSocketDisconnect):
        await pair.server.receive_text()


@pytest.mark.asyncio
async def test_voice_driver_direct_local_sip_routes_au_numbers_and_runs_pipeline() -> None:
    pipeline_called = asyncio.Event()
    pipeline_args: dict[str, Any] = {}
    created_calls: list[_FakeLocalSipCall] = []

    def _sip_factory(**kwargs: Any) -> _FakeLocalSipCall:
        call = _FakeLocalSipCall(**kwargs)
        created_calls.append(call)
        return call

    async def _fake_pipeline(
        *,
        websocket: Any,
        session: ManagedSession,
        settings: Settings,
        stream_sid: str,
        call_sid: str,
    ) -> None:
        pipeline_args.update(
            {
                "websocket": websocket,
                "session_id": session.brief.session_id,
                "stream_sid": stream_sid,
                "call_sid": call_sid,
            }
        )
        pipeline_called.set()

    twilio_mock = MagicMock()
    settings = Settings(
        sip_username="sip-user-01",
        sip_password="secret",
        sip_registrar="sip.example.com",
        unhold_remote_mcp_url="",
    )
    driver = VoiceChannelDriver(
        settings=settings,
        twilio_client=twilio_mock,
        pipeline_runner=_fake_pipeline,
        sip_call_factory=_sip_factory,
    )

    # AU geographic number with carrier="auto" -> Direct Local SIP
    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+61285038000",
        company_name="Test IVR",
        routing_goal="Press 1",
        resolution_goal="Hear caller ID",
        carrier="auto",
    )
    session = ManagedSession(brief=brief)
    await driver.start_session(session)

    assert session.driver_context["carrier"] == "local_sip"
    assert session.status.provider_sid is not None
    assert session.status.provider_sid.startswith("SIP_")
    twilio_mock.calls.create.assert_not_called()

    await asyncio.wait_for(pipeline_called.wait(), timeout=2.0)
    assert session.status.state == SessionState.NAVIGATING_AUTOMATION
    assert pipeline_args["stream_sid"] == f"MZ_LOCAL_{brief.session_id}"

    # DTMF routes directly to local SipCallSession
    res = await driver.send_instruction(session, "", action_payload={"press_dtmf": "1"})
    assert "dtmf:1" in res
    assert created_calls[0].dtmf_sent == ["1"]

    # End session hangs up local SipCallSession
    await driver.end_session(session)
    assert created_calls[0].hung_up is True


@pytest.mark.asyncio
async def test_voice_driver_routes_twilio_and_non_au_to_twilio() -> None:
    twilio_mock = MagicMock()
    twilio_mock.calls.create.return_value = MagicMock(sid="CA_INTL_0001")

    settings = Settings(
        sip_username="sip-user-01",
        sip_password="secret",
        twilio_account_sid="AC_TEST",
        twilio_auth_token="tok",
        twilio_phone_number="+61280009999",
        unhold_remote_mcp_url="",
    )

    async def _noop_pipeline(**_kwargs: Any) -> None:
        return None

    driver = VoiceChannelDriver(
        settings=settings,
        twilio_client=twilio_mock,
        sip_call_factory=_FakeLocalSipCall,
        pipeline_runner=_noop_pipeline,
        voice_cooldown_secs=0.0,
    )

    # 1. Non-AU number with carrier="auto" -> uses configured local_sip globally!
    us_session = ManagedSession(
        CaseBrief(
            channel=ChannelType.VOICE,
            target="+14155551234",
            company_name="US Support",
            routing_goal="Support",
            resolution_goal="Check order",
            carrier="auto",
        )
    )
    await driver.start_session(us_session)
    assert us_session.driver_context["carrier"] == "local_sip"
    await driver.end_session(us_session, reason="Done")
    us_session.set_state(SessionState.RESOLVED, detail="Done")
    for _ in range(40):
        if driver._active_outbound_session is None:
            break
        await asyncio.sleep(0.05)

    # 2. AU number with explicit carrier="twilio" -> Twilio
    au_twilio_session = ManagedSession(
        CaseBrief(
            channel=ChannelType.VOICE,
            target="+61285038000",
            company_name="Test IVR",
            routing_goal="Press 1",
            resolution_goal="Check caller ID",
            carrier="twilio",
        )
    )
    await driver.start_session(au_twilio_session)
    assert au_twilio_session.driver_context["carrier"] == "twilio"
    assert au_twilio_session.status.provider_sid == "CA_INTL_0001"
    assert twilio_mock.calls.create.call_count == 1


@pytest.mark.asyncio
async def test_hybrid_mcp_server_routes_au_locally_and_twilio_or_intl_remotely() -> None:
    settings = Settings(
        sip_registrar="sip.example.com.au",
        sip_username="sip-user-01",
        sip_password="secret",
        unhold_remote_mcp_url="https://your-vps.example.com/unhold/mcp",
        mcp_bearer_token="test-token",
    )

    async def _noop_pipeline(**_kwargs: Any) -> None:
        return None

    session_manager = SessionManager(settings=settings)
    session_manager.register_driver(
        VoiceChannelDriver(
            settings=settings,
            pipeline_runner=_noop_pipeline,
            sip_call_factory=_FakeLocalSipCall,
        )
    )

    remote_forwarder = MagicMock()
    remote_forwarder.call_tool = AsyncMock()

    mcp = create_mcp_server(
        session_manager=session_manager,
        settings=settings,
        remote_forwarder=remote_forwarder,
    )

    # 1. Australian number (carrier="auto") -> runs 100% locally via local_sip
    au_res = _extract_tool_data(
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "+61 2 8503 8000",
                "company_name": "Test IVR",
                "routing_goal": "Press 1",
                "resolution_goal": "Hear caller ID",
                "carrier": "auto",
            },
        )
    )
    local_sid = au_res["session_id"]
    assert au_res["carrier"] == "local_sip"
    assert au_res["provider_sid"].startswith("SIP_")
    remote_forwarder.call_tool.assert_not_awaited()

    # 2. Domestic 1300 number (carrier="auto") -> normalizes to +611300... -> runs locally
    inn_res = _extract_tool_data(
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "1300 123 456",
                "company_name": "AU Bank",
                "routing_goal": "Support",
                "resolution_goal": "Check balance",
                "carrier": "auto",
            },
        )
    )
    assert inn_res["carrier"] == "local_sip"
    assert inn_res["target"] == "+611300123456"
    remote_forwarder.call_tool.assert_not_awaited()

    # 3. Explicit carrier="twilio" -> forwarded to remote VPS
    remote_forwarder.call_tool.return_value = {
        "session_id": "remote_us_01",
        "state": "connecting",
        "target": "+14155551234",
        "company_name": "US Airline",
        "provider_sid": "CA_REMOTE_01",
        "version": 1,
    }
    us_res = _extract_tool_data(
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "+14155551234",
                "company_name": "US Airline",
                "routing_goal": "Rebooking",
                "resolution_goal": "Change flight",
                "carrier": "twilio",
            },
        )
    )
    assert us_res["session_id"] == "remote_us_01"
    remote_forwarder.call_tool.assert_awaited_once()
    call_name, call_args = remote_forwarder.call_tool.call_args.args
    assert call_name == "start_service_session"
    assert call_args["target"] == "+14155551234"

    # 4. Explicit carrier="twilio" for AU number -> forwarded to remote VPS
    remote_forwarder.call_tool.reset_mock()
    remote_forwarder.call_tool.return_value = {
        "session_id": "remote_tw_02",
        "state": "connecting",
        "target": "+61285038000",
        "company_name": "Test IVR",
        "provider_sid": "CA_REMOTE_02",
        "version": 1,
    }
    tw_res = _extract_tool_data(
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "+61285038000",
                "company_name": "Test IVR",
                "routing_goal": "Press 1",
                "resolution_goal": "Hear caller ID",
                "carrier": "twilio",
            },
        )
    )
    assert tw_res["session_id"] == "remote_tw_02"
    remote_forwarder.call_tool.assert_awaited_once()

    # 5. get_session_status: local session stays local, remote session forwards
    remote_forwarder.call_tool.reset_mock()
    local_status = _extract_tool_data(
        await mcp.call_tool(
            "get_session_status",
            {"session_id": local_sid, "wait_for_change_secs": 0.0},
        )
    )
    assert local_status["session_id"] == local_sid
    remote_forwarder.call_tool.assert_not_awaited()

    remote_forwarder.call_tool.return_value = {
        "session_id": "remote_us_01",
        "state": "in_conversation",
        "version": 3,
    }
    remote_status = _extract_tool_data(
        await mcp.call_tool(
            "get_session_status",
            {"session_id": "remote_us_01", "wait_for_change_secs": 0.0},
        )
    )
    assert remote_status["session_id"] == "remote_us_01"
    remote_forwarder.call_tool.assert_awaited_once()

    # 6. send_session_instruction & end_service_session forward for remote session
    remote_forwarder.call_tool.reset_mock()
    remote_forwarder.call_tool.return_value = {
        "session_id": "remote_us_01",
        "state": "in_conversation",
    }
    await mcp.call_tool(
        "send_session_instruction",
        {"session_id": "remote_us_01", "instruction": "Say yes"},
    )
    assert remote_forwarder.call_tool.call_args.args[0] == "send_session_instruction"

    remote_forwarder.call_tool.reset_mock()
    remote_forwarder.call_tool.return_value = {"session_id": "remote_us_01", "state": "cancelled"}
    await mcp.call_tool("end_service_session", {"session_id": "remote_us_01"})
    assert remote_forwarder.call_tool.call_args.args[0] == "end_service_session"

    # 7. list_service_sessions merges local + remote sessions
    remote_forwarder.call_tool.reset_mock()
    remote_forwarder.call_tool.return_value = [
        {"session_id": "remote_us_01", "state": "cancelled", "company_name": "US Airline"}
    ]
    listed = _extract_tool_data(
        await mcp.call_tool("list_service_sessions", {"active_only": False})
    )
    listed_ids = {item["session_id"] for item in listed}
    assert local_sid in listed_ids
    assert inn_res["session_id"] in listed_ids
    assert "remote_us_01" in listed_ids

    # 8. Safety rules still block emergency numbers locally without forwarding
    remote_forwarder.call_tool.reset_mock()
    with pytest.raises(ToolError, match="Emergency numbers are strictly blocked"):
        await mcp.call_tool(
            "start_service_session",
            {
                "target": "000",
                "company_name": "Emergency",
                "routing_goal": "Test",
                "resolution_goal": "Test",
            },
        )
    remote_forwarder.call_tool.assert_not_awaited()

    # Clean up local sessions
    await mcp.call_tool("end_service_session", {"session_id": local_sid})
    await mcp.call_tool("end_service_session", {"session_id": inn_res["session_id"]})
