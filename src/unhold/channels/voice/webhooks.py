"""FastAPI webhooks and WebSocket endpoint for Twilio Voice Media Streams."""

import asyncio
import json
import secrets
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse
from xml.sax.saxutils import escape as xml_escape

from fastapi import APIRouter, HTTPException, Query, Request, Response, WebSocket, status
from loguru import logger

from unhold.channels.voice.pipeline import run_voice_pipeline
from unhold.channels.voice.sip_bridge import SipBridgeHub
from unhold.config import Settings, get_settings
from unhold.core.models import TERMINAL_STATES, SessionState
from unhold.core.session_manager import ManagedSession, SessionManager, SessionNotFoundError


def _build_wss_stream_url(public_base_url: str, session_id: str) -> str:
    """Convert an HTTP(S) public base URL into a WSS stream URL for `/ws/{session_id}`."""
    base = public_base_url.rstrip("/")
    parsed = urlparse(base)
    scheme = "wss" if parsed.scheme in ("https", "wss", "") else "ws"
    netloc = parsed.netloc or parsed.path
    path = parsed.path if parsed.netloc else ""
    return f"{scheme}://{netloc}{path}/ws/{session_id}"


def _verify_session_token(
    session_manager: SessionManager,
    session_id: str,
    token: str | None,
) -> ManagedSession:
    """Look up a session and perform constant-time verification of its `ws_token`."""
    try:
        session = session_manager.get_session(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id!r} not found",
        ) from exc

    if not token or not secrets.compare_digest(token, session.ws_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid session token",
        )
    return session


def create_voice_router(
    session_manager: SessionManager,
    settings: Settings | None = None,
    pipeline_runner: Callable[..., Any] = run_voice_pipeline,
    sip_bridge_hub: SipBridgeHub | None = None,
) -> APIRouter:
    """Create the FastAPI APIRouter providing `/twiml`, `/ws`, `/status-callback`, and `/sip-bridge/control`."""
    resolved_settings = settings or get_settings()
    router = APIRouter(tags=["voice"])

    @router.websocket("/sip-bridge/control")
    async def sip_bridge_control_websocket(websocket: WebSocket) -> None:
        """Persistent authenticated control WebSocket for the home Aussie Broadband SIP bridge."""
        if sip_bridge_hub is None:
            await websocket.close(code=1011)
            return

        if resolved_settings.mcp_bearer_token:
            auth_header = websocket.headers.get("authorization", "")
            scheme, _, token = auth_header.partition(" ")
            if scheme.lower() != "bearer" or not secrets.compare_digest(
                token, resolved_settings.mcp_bearer_token
            ):
                await websocket.close(code=1008)
                return
        elif not resolved_settings.allow_unauthenticated_http:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        await sip_bridge_hub.attach(websocket)
        try:
            async for raw_msg in websocket.iter_text():
                try:
                    data = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict):
                    await sip_bridge_hub.handle_bridge_message(data, session_manager)
        except Exception:
            pass
        finally:
            await sip_bridge_hub.detach(websocket)

    @router.post("/twiml/{session_id}")
    async def twiml_webhook(
        session_id: str,
        request: Request,
        token: str | None = Query(default=None),
    ) -> Response:
        """Return TwiML instructing Twilio to connect a bidirectional Media Stream."""
        session = _verify_session_token(session_manager, session_id, token)

        form_data = await request.form()
        call_sid = str(form_data.get("CallSid") or session.status.provider_sid or "")
        if call_sid and not session.status.provider_sid:
            session.status.provider_sid = call_sid

        wss_url = _build_wss_stream_url(resolved_settings.public_base_url, session_id)
        escaped_url = xml_escape(wss_url, {'"': "&quot;"})
        escaped_token = xml_escape(session.ws_token, {'"': "&quot;"})
        escaped_call_sid = xml_escape(call_sid, {'"': "&quot;"})

        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            "  <Connect>\n"
            f'    <Stream url="{escaped_url}">\n'
            f'      <Parameter name="token" value="{escaped_token}" />\n'
            f'      <Parameter name="call_sid" value="{escaped_call_sid}" />\n'
            "    </Stream>\n"
            "  </Connect>\n"
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    @router.websocket("/ws/{session_id}")
    async def media_stream_websocket(
        websocket: WebSocket,
        session_id: str,
        token: str | None = Query(default=None),
    ) -> None:
        """Handle the bidirectional Twilio Media Stream WebSocket connection."""
        try:
            session = session_manager.get_session(session_id)
        except SessionNotFoundError:
            await websocket.close(code=1008)
            return

        await websocket.accept()

        stream_sid = ""
        call_sid = session.status.provider_sid or ""
        handshake_token = token or ""

        # Read Twilio's initial 'connected' and 'start' JSON events
        started = False
        try:
            for _ in range(5):
                raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
                data = json.loads(raw_msg)
                event_type = data.get("event")
                if event_type == "connected":
                    continue
                if event_type == "start":
                    start_info = data.get("start") or {}
                    stream_sid = str(start_info.get("streamSid") or data.get("streamSid") or "")
                    call_sid = str(
                        start_info.get("callSid")
                        or (start_info.get("customParameters") or {}).get("call_sid")
                        or call_sid
                    )
                    custom_params = start_info.get("customParameters") or {}
                    if "token" in custom_params:
                        handshake_token = str(custom_params["token"])
                    started = True
                    break
        except Exception:
            await websocket.close(code=1008)
            return

        if (
            not started
            or not handshake_token
            or not secrets.compare_digest(handshake_token, session.ws_token)
        ):
            await websocket.close(code=1008)
            return

        if call_sid and not session.status.provider_sid:
            session.status.provider_sid = call_sid

        if session.status.state in (SessionState.INITIATING, SessionState.CONNECTING):
            session.set_state(
                SessionState.NAVIGATING_AUTOMATION,
                detail=f"Twilio Media Stream connected ({stream_sid})",
            )

        await pipeline_runner(
            websocket=websocket,
            session=session,
            settings=resolved_settings,
            stream_sid=stream_sid,
            call_sid=call_sid,
        )

    @router.post("/status-callback/{session_id}")
    async def status_callback_webhook(
        session_id: str,
        request: Request,
        token: str | None = Query(default=None),
    ) -> dict[str, str]:
        """Handle Twilio call status callbacks to finalize sessions on hangup or failure."""
        session = _verify_session_token(session_manager, session_id, token)
        form_data = await request.form()

        call_status = str(form_data.get("CallStatus") or "").lower()
        call_sid = str(form_data.get("CallSid") or "")
        if call_sid and not session.status.provider_sid:
            session.status.provider_sid = call_sid

        session.record_action("twilio_call_status", f"CallStatus={call_status}")

        if call_status in ("busy", "no-answer", "failed", "canceled", "completed"):
            stashed_rec = session.driver_context.pop("twiml_dtmf_recorder", None)
            session.driver_context.pop("twiml_dtmf_reconnect_until", None)
            if (
                stashed_rec is not None
                and hasattr(stashed_rec, "has_audio")
                and stashed_rec.has_audio()
                and not session.status.recording_path
                and resolved_settings.recordings_dir
            ):
                try:
                    import asyncio
                    from pathlib import Path

                    from unhold.channels.voice.pipeline import (
                        _build_recording_stem,
                        _save_recorder_artifacts,
                    )

                    saved_path = await asyncio.to_thread(
                        _save_recorder_artifacts,
                        Path(resolved_settings.recordings_dir).expanduser(),
                        _build_recording_stem(session),
                        session.status.model_copy(deep=True),
                        stashed_rec,
                    )
                    if saved_path is not None:
                        session.status.recording_path = str(saved_path)
                        session.record_action("call_recorded", str(saved_path))
                except Exception as exc:
                    logger.warning(f"[Webhook] Failed saving stashed DTMF recorder: {exc}")

        if session.status.state not in TERMINAL_STATES:
            if call_status in ("busy", "no-answer", "failed"):
                session.status.error_message = f"Twilio call ended with status: {call_status}"
                session.set_state(
                    SessionState.FAILED,
                    detail=f"Twilio CallStatus={call_status}",
                )
            elif call_status == "canceled":
                session.set_state(
                    SessionState.CANCELLED,
                    detail="Twilio call canceled",
                )
            elif call_status == "completed":
                if session.status.outcome_summary:
                    session.set_state(
                        SessionState.RESOLVED,
                        detail="Call completed with outcome summary",
                    )
                elif session.driver_context.get("pipeline_task") is not None and (
                    session.status.transcript
                ):
                    # Defer terminal state to run_voice_pipeline's finally block so
                    # summarize_voice_call() can evaluate the transcript first.
                    session.driver_context["remote_hangup_detail"] = (
                        "Remote party ended the call before resolution was confirmed"
                    )
                else:
                    if not session.status.error_message:
                        session.status.error_message = (
                            "Remote party ended the call before resolution was confirmed"
                        )
                    session.set_state(
                        SessionState.FAILED,
                        detail="Remote party ended the call before resolution was confirmed",
                    )

        return {"status": "ok", "call_status": call_status}

    return router
