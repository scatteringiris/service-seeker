"""Twilio + Pipecat Voice Channel Driver implementation."""

import asyncio
import contextlib
import json
import time
import uuid
from collections import deque
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urlparse

from fastapi import WebSocketDisconnect
from loguru import logger
from pipecat.frames.frames import (
    EndFrame,
    KeypadEntry,
    LLMMessagesAppendFrame,
    OutputDTMFUrgentFrame,
)
from twilio.rest import Client as TwilioClient

from unhold.channels.base import ChannelDriver
from unhold.channels.voice.sip_bridge import (
    InProcessServerWebSocket,
    InProcessWebSocketPair,
    SipBridgeHub,
    SipCallSession,
    apply_sip_call_status,
)
from unhold.config import Settings, get_settings
from unhold.core.models import TERMINAL_STATES, ChannelType, SessionState
from unhold.core.session_manager import ManagedSession

_VALID_DTMF_CHARS = frozenset("0123456789*#wW")


_DEFAULT_TWILIO_REGION_EDGES: dict[str, str] = {
    "au1": "sydney",
    "ie1": "dublin",
}


def _default_edge_for_region(region: str, edge: str) -> str:
    """Return `edge` or the required regional default edge for non-`us1` Twilio regions."""
    cleaned_edge = (edge or "").strip()
    if cleaned_edge:
        return cleaned_edge
    return _DEFAULT_TWILIO_REGION_EDGES.get((region or "").strip().lower(), "")


def resolve_twilio_voice_credentials(settings: Settings) -> dict[str, str]:
    """Return effective Voice region, edge, API key, and auth token (falling back to global TWILIO_*)."""
    global_region = (settings.twilio_region or "us1").strip()
    explicit_voice_region = (settings.twilio_voice_region or "").strip()
    region = explicit_voice_region or global_region
    cross_region = bool(
        explicit_voice_region and explicit_voice_region.lower() != global_region.lower()
    )
    raw_edge = (
        settings.twilio_voice_edge or ("" if cross_region else settings.twilio_edge) or ""
    ).strip()
    edge = _default_edge_for_region(region, raw_edge)

    api_key_sid = (settings.twilio_voice_api_key_sid or "").strip()
    api_key_secret = (settings.twilio_voice_api_key_secret or "").strip()
    if not (api_key_sid and api_key_secret) and not cross_region:
        api_key_sid = (settings.twilio_api_key_sid or "").strip()
        api_key_secret = (settings.twilio_api_key_secret or "").strip()

    auth_token = (settings.twilio_voice_auth_token or "").strip()
    if not auth_token and not cross_region:
        auth_token = (settings.twilio_auth_token or "").strip()
    return {
        "region": region,
        "edge": edge,
        "api_key_sid": api_key_sid,
        "api_key_secret": api_key_secret,
        "auth_token": auth_token,
    }


def has_twilio_voice_credentials(settings: Settings) -> bool:
    """Return True if Twilio Account SID + Voice-scoped API key or auth token are configured."""
    if not (settings.twilio_account_sid or "").strip():
        return False
    vc = resolve_twilio_voice_credentials(settings)
    return bool((vc["api_key_sid"] and vc["api_key_secret"]) or vc["auth_token"])


def create_twilio_client(settings: Settings) -> TwilioClient:
    """Instantiate a Twilio REST Client (global/SMS region) using API Key or Auth Token."""
    region = (settings.twilio_region or "").strip() or None
    edge = _default_edge_for_region(region or "", settings.twilio_edge or "") or None

    if settings.twilio_api_key_sid and settings.twilio_api_key_secret:
        return TwilioClient(
            username=settings.twilio_api_key_sid,
            password=settings.twilio_api_key_secret,
            account_sid=settings.twilio_account_sid,
            region=region,
            edge=edge,
        )

    return TwilioClient(
        username=settings.twilio_account_sid,
        password=settings.twilio_auth_token,
        region=region,
        edge=edge,
    )


def create_twilio_voice_client(settings: Settings) -> TwilioClient:
    """Instantiate a Twilio REST Client scoped to the Voice region (e.g. `au1` + `sydney`)."""
    vc = resolve_twilio_voice_credentials(settings)
    region = vc["region"] or None
    edge = vc["edge"] or None

    if vc["api_key_sid"] and vc["api_key_secret"]:
        return TwilioClient(
            username=vc["api_key_sid"],
            password=vc["api_key_secret"],
            account_sid=settings.twilio_account_sid,
            region=region,
            edge=edge,
        )

    return TwilioClient(
        username=settings.twilio_account_sid,
        password=vc["auth_token"],
        region=region,
        edge=edge,
    )


class VoiceChannelDriver(ChannelDriver):
    """Outbound and live voice channel driver powered by Local SIP, SIP Bridge, or Twilio + Pipecat."""

    def __init__(
        self,
        settings: Settings | None = None,
        twilio_client: TwilioClient | None = None,
        sip_bridge_hub: SipBridgeHub | None = None,
        pipeline_runner: Callable[..., Any] | None = None,
        sip_call_factory: Callable[..., Any] = SipCallSession,
        voice_cooldown_secs: float = 5.0,
    ) -> None:
        self._settings = settings or get_settings()
        self._twilio_client = twilio_client
        self._sip_bridge_hub = sip_bridge_hub
        self._pipeline_runner = pipeline_runner
        self._sip_call_factory = sip_call_factory
        self._voice_cooldown_secs = max(0.0, float(voice_cooldown_secs))
        self._active_outbound_session: ManagedSession | None = None
        self._outbound_queue: deque[ManagedSession] = deque()
        self._last_outbound_ended_at: float = 0.0
        self._queue_watcher_task: asyncio.Task[None] | None = None

    @property
    def active_outbound_session_id(self) -> str | None:
        """Return the session_id currently holding the outbound voice line, if any."""
        if self._active_outbound_session is None:
            return None
        return self._active_outbound_session.status.session_id

    @property
    def queued_session_ids(self) -> list[str]:
        """Return session_ids currently waiting in the FIFO outbound voice queue."""
        return [s.status.session_id for s in self._outbound_queue]

    def _in_cooldown(self) -> bool:
        if self._voice_cooldown_secs <= 0 or self._last_outbound_ended_at <= 0:
            return False
        return (time.monotonic() - self._last_outbound_ended_at) < self._voice_cooldown_secs

    def _refresh_queue_positions(self) -> None:
        for idx, queued in enumerate(self._outbound_queue, start=1):
            queued.driver_context["voice_queue_position"] = idx

    def _ensure_queue_watcher(self) -> None:
        if self._queue_watcher_task is not None and not self._queue_watcher_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._queue_watcher_task = loop.create_task(self._watch_and_drain_queue())

    async def _await_session_teardown(
        self,
        session: ManagedSession,
        *,
        connecting_timeout_secs: float = 90.0,
    ) -> None:
        """Wait for an active outbound voice session to finish and close its SIP/pipeline tasks.

        Bounds how long a call may stay stuck in `CONNECTING` (e.g. lost Twilio/bridge callback)
        so a wedged call can never block the outbound FIFO queue indefinitely.
        """
        connecting_since: float | None = (
            time.monotonic() if session.status.state == SessionState.CONNECTING else None
        )
        while session.status.state not in TERMINAL_STATES:
            if session.status.state == SessionState.CONNECTING:
                if connecting_since is None:
                    connecting_since = time.monotonic()
                elif (time.monotonic() - connecting_since) >= connecting_timeout_secs:
                    msg = f"Outbound voice call timed out in CONNECTING after {int(connecting_timeout_secs)}s."
                    logger.warning(f"[VoiceQueue] {msg} ({session.status.session_id})")
                    session.status.error_message = msg
                    session.set_state(SessionState.FAILED, detail=msg)
                    with contextlib.suppress(Exception):
                        await self.end_session(session, reason=msg)
                    break
            else:
                connecting_since = None
            ver = session.version
            await session.wait_for_update(since_version=ver, timeout=5.0)

        for task_key in ("local_pipeline_task", "local_sip_task"):
            bg_task = session.driver_context.get(task_key)
            if isinstance(bg_task, asyncio.Task) and not bg_task.done():
                with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                    await asyncio.wait_for(asyncio.shield(bg_task), timeout=5.0)

    async def _watch_and_drain_queue(self) -> None:
        """Single background coordinator that releases the line and dials queued calls in FIFO order."""
        try:
            while True:
                if self._active_outbound_session is not None:
                    active = self._active_outbound_session
                    await self._await_session_teardown(active)
                    self._last_outbound_ended_at = time.monotonic()
                    if self._active_outbound_session is active:
                        self._active_outbound_session = None

                # Prune any already-cancelled/terminal entries from the head before sleeping.
                while (
                    self._outbound_queue and self._outbound_queue[0].status.state in TERMINAL_STATES
                ):
                    stale = self._outbound_queue.popleft()
                    stale.driver_context["voice_queued"] = False
                    stale.driver_context.pop("voice_queue_position", None)
                self._refresh_queue_positions()

                if not self._outbound_queue:
                    return

                # Keep the head item in _outbound_queue during cooldown so any new call queues
                # behind it AND cancelling the head item during cooldown still removes it cleanly.
                if self._voice_cooldown_secs > 0 and self._last_outbound_ended_at > 0:
                    remaining = self._voice_cooldown_secs - (
                        time.monotonic() - self._last_outbound_ended_at
                    )
                    if remaining > 0:
                        await asyncio.sleep(remaining)

                next_session: ManagedSession | None = None
                while self._outbound_queue:
                    candidate = self._outbound_queue.popleft()
                    candidate.driver_context["voice_queued"] = False
                    candidate.driver_context.pop("voice_queue_position", None)
                    if candidate.status.state in TERMINAL_STATES:
                        continue
                    next_session = candidate
                    break
                self._refresh_queue_positions()

                if next_session is None:
                    return

                self._active_outbound_session = next_session
                next_session.record_action(
                    "voice_dequeued",
                    "Outbound voice line is free; dialing queued call now.",
                )
                logger.info(
                    f"[VoiceQueue] Dequeued session {next_session.status.session_id} "
                    f"({next_session.brief.company_name}); dialing now."
                )
                try:
                    await self._dial_now(next_session)
                except Exception as exc:
                    logger.error(
                        f"[VoiceQueue] Failed to dial queued session "
                        f"{next_session.status.session_id}: {exc}"
                    )
                    next_session.status.error_message = str(exc)
                    if next_session.status.state not in TERMINAL_STATES:
                        next_session.set_state(SessionState.FAILED, detail=str(exc))
                    self._last_outbound_ended_at = time.monotonic()
                    if self._active_outbound_session is next_session:
                        self._active_outbound_session = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(f"[VoiceQueue] Unexpected queue watcher error: {exc}")

    @property
    def sip_bridge_hub(self) -> SipBridgeHub | None:
        """Return the attached SIP bridge hub, if configured."""
        return self._sip_bridge_hub

    @property
    def has_local_sip(self) -> bool:
        """Return True if local SIP trunk credentials are configured."""
        return bool(self._settings.sip_username and self._settings.sip_password)

    @property
    def channel_type(self) -> ChannelType:
        """Return ChannelType.VOICE."""
        return ChannelType.VOICE

    def _get_twilio_client(self) -> TwilioClient:
        if self._twilio_client is not None:
            return self._twilio_client
        return create_twilio_voice_client(self._settings)

    def _build_wss_stream_url(self, session_id: str) -> str:
        base = self._settings.public_base_url.rstrip("/")
        parsed = urlparse(base)
        scheme = "wss" if parsed.scheme in ("https", "wss", "") else "ws"
        netloc = parsed.netloc or parsed.path
        path = parsed.path if parsed.netloc else ""
        return f"{scheme}://{netloc}{path}/ws/{session_id}"

    async def _run_local_media_pipeline(
        self,
        server_ws: InProcessServerWebSocket,
        session: ManagedSession,
        call_sid: str,
    ) -> None:
        """Wait for the in-process SIP media `start` handshake and run the local Pipecat pipeline."""
        stream_sid = f"MZ_SIP_{session.brief.session_id}"
        started = False
        try:
            for _ in range(5):
                raw_msg = await server_ws.receive_text()
                data = json.loads(raw_msg)
                event_type = data.get("event")
                if event_type == "connected":
                    continue
                if event_type == "start":
                    start_info = data.get("start") or {}
                    stream_sid = str(
                        start_info.get("streamSid") or data.get("streamSid") or stream_sid
                    )
                    started = True
                    break
        except WebSocketDisconnect:
            return
        except Exception as exc:
            logger.warning(f"[LocalSIP {session.brief.session_id}] Handshake error: {exc}")
            return

        if not started:
            return

        if session.status.state in (SessionState.INITIATING, SessionState.CONNECTING):
            session.set_state(
                SessionState.NAVIGATING_AUTOMATION,
                detail=f"Local SIP media connected ({stream_sid})",
            )

        runner = self._pipeline_runner
        if runner is None:
            from unhold.channels.voice.pipeline import run_voice_pipeline

            runner = run_voice_pipeline

        try:
            await runner(
                websocket=server_ws,
                session=session,
                settings=self._settings,
                stream_sid=stream_sid,
                call_sid=call_sid,
            )
        except Exception as exc:
            logger.exception(f"[LocalSIP {session.brief.session_id}] Local pipeline error: {exc}")
            if session.status.state not in TERMINAL_STATES:
                session.status.error_message = f"Local voice pipeline error: {exc}"
                session.set_state(SessionState.FAILED, detail=str(exc))

    def _resolve_carrier(self, session: ManagedSession) -> str:
        """Determine which outbound carrier ('sip_bridge', 'local_sip', or 'twilio') will dial."""
        carrier = session.brief.carrier
        hub_connected = self._sip_bridge_hub is not None and self._sip_bridge_hub.is_connected
        if hub_connected and carrier in ("sip_bridge", "auto"):
            return "sip_bridge"
        if self.has_local_sip and carrier in ("sip_bridge", "auto"):
            return "local_sip"
        if carrier == "sip_bridge":
            return "sip_bridge"
        return "twilio"

    async def start_session(self, session: ManagedSession) -> None:
        """Initiate an outbound voice call, or queue it FIFO if another outbound call is active.

        Enforcing 1 concurrent outbound voice call prevents two simultaneous calls from colliding
        on a single residential Local SIP trunk (which drops outbound RTP on the 2nd channel).
        """
        # Synchronously check & claim/enqueue before any await so concurrent callers cannot race.
        line_busy = (
            self._active_outbound_session is not None
            or bool(self._outbound_queue)
            or self._in_cooldown()
        )
        if line_busy:
            self._outbound_queue.append(session)
            pos = len(self._outbound_queue)
            session.driver_context["voice_queued"] = True
            session.driver_context["voice_queue_position"] = pos
            session.driver_context["carrier"] = self._resolve_carrier(session)
            holder = (
                self._active_outbound_session.status.session_id
                if self._active_outbound_session is not None
                else "post-call cooldown"
            )
            session.record_action(
                "voice_queued",
                f"Queued for outbound voice line (position {pos}, waiting on {holder}); "
                "will dial automatically once free.",
            )
            logger.info(
                f"[VoiceQueue] Queued outbound call {session.status.session_id} "
                f"({session.brief.company_name}) at position {pos} (waiting on {holder})."
            )
            self._ensure_queue_watcher()
            return

        self._active_outbound_session = session
        try:
            await self._dial_now(session)
        except Exception:
            if self._active_outbound_session is session:
                self._active_outbound_session = None
            if self._outbound_queue:
                self._ensure_queue_watcher()
            raise
        self._ensure_queue_watcher()

    async def _dial_now(self, session: ManagedSession) -> None:
        """Actually place the outbound voice call via SIP bridge hub, Direct Local SIP, or Twilio."""
        session_id = session.brief.session_id
        carrier = session.brief.carrier
        target = session.brief.target

        hub_connected = self._sip_bridge_hub is not None and self._sip_bridge_hub.is_connected
        resolved_carrier = self._resolve_carrier(session)
        use_sip_bridge_hub = hub_connected and resolved_carrier == "sip_bridge"

        if use_sip_bridge_hub and self._sip_bridge_hub is not None:
            call_sid = f"SIP_{uuid.uuid4().hex[:16]}"
            wss_url = self._build_wss_stream_url(session_id)
            session.status.provider_sid = call_sid
            session.driver_context["call_sid"] = call_sid
            session.driver_context["carrier"] = "sip_bridge"
            session.driver_context["sip_bridge_hub"] = self._sip_bridge_hub

            await self._sip_bridge_hub.send_dial(
                session_id=session_id,
                target=target,
                ws_url=wss_url,
                ws_token=session.ws_token,
                call_sid=call_sid,
            )
            session.set_state(
                SessionState.CONNECTING,
                detail=f"SIP bridge call initiated ({call_sid})",
            )
            return

        use_local_sip = self.has_local_sip and resolved_carrier == "local_sip"

        if use_local_sip:
            call_sid = f"SIP_{uuid.uuid4().hex[:16]}"
            ws_pair = InProcessWebSocketPair()

            async def _on_sip_status(payload: dict[str, Any]) -> None:
                if payload.get("type") == "call_status":
                    apply_sip_call_status(
                        session,
                        str(payload.get("status") or ""),
                        str(payload.get("detail") or ""),
                    )

            sip_call = self._sip_call_factory(
                session_id=session_id,
                target=target,
                ws_token=session.ws_token,
                call_sid=call_sid,
                settings=self._settings,
                status_callback=_on_sip_status,
                media_ws=ws_pair.client,
            )
            session.status.provider_sid = call_sid
            session.driver_context["call_sid"] = call_sid
            session.driver_context["carrier"] = "local_sip"
            session.driver_context["local_sip_call"] = sip_call
            session.driver_context["local_sip_task"] = asyncio.create_task(sip_call.run())
            session.driver_context["local_pipeline_task"] = asyncio.create_task(
                self._run_local_media_pipeline(ws_pair.server, session, call_sid)
            )
            session.set_state(
                SessionState.CONNECTING,
                detail=f"Local SIP call initiated ({call_sid})",
            )
            return

        if carrier == "sip_bridge":
            raise RuntimeError(
                "SIP bridge is not connected and local SIP credentials are not configured."
            )

        base_url = self._settings.public_base_url.rstrip("/")
        encoded_token = quote(session.ws_token, safe="")

        twiml_url = f"{base_url}/twiml/{session_id}?token={encoded_token}"
        status_callback_url = f"{base_url}/status-callback/{session_id}?token={encoded_token}"

        client = self._get_twilio_client()

        def _create_call() -> Any:
            return client.calls.create(
                to=session.brief.target,
                from_=self._settings.twilio_phone_number,
                url=twiml_url,
                method="POST",
                status_callback=status_callback_url,
                status_callback_method="POST",
                status_callback_event=["initiated", "ringing", "answered", "completed"],
            )

        call = await asyncio.to_thread(_create_call)
        call_sid = getattr(call, "sid", None)
        session.status.provider_sid = call_sid
        session.driver_context["call_sid"] = call_sid
        session.driver_context["carrier"] = "twilio"
        session.set_state(
            SessionState.CONNECTING,
            detail=f"Twilio outbound call initiated ({call_sid})",
        )

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        """Inject a live developer instruction, DTMF sequence, or state override into the call."""
        payload = action_payload or {}
        task = session.driver_context.get("pipeline_task")
        actions_taken: list[str] = []

        force_state_raw = payload.get("force_state")
        if force_state_raw:
            target_state = (
                force_state_raw
                if isinstance(force_state_raw, SessionState)
                else SessionState(str(force_state_raw))
            )
            session.set_state(target_state, detail="Forced state via send_instruction")
            actions_taken.append(f"state->{target_state.value}")

        dtmf_digits = payload.get("press_dtmf")
        if isinstance(dtmf_digits, str) and dtmf_digits.strip():
            cleaned = "".join(ch for ch in dtmf_digits if ch in _VALID_DTMF_CHARS)
            if cleaned:
                session.record_dtmf(cleaned)
                call_sid = (
                    session.status.provider_sid or session.driver_context.get("call_sid") or ""
                )
                has_twilio_creds = has_twilio_voice_credentials(self._settings)
                local_sip_call = session.driver_context.get("local_sip_call")
                if call_sid.startswith("SIP_") and local_sip_call is not None:
                    await local_sip_call.send_dtmf(cleaned)
                elif call_sid.startswith("SIP_") and self._sip_bridge_hub is not None:
                    await self._sip_bridge_hub.send_dtmf(session.brief.session_id, cleaned)
                elif call_sid.startswith("CA") and len(call_sid) == 34 and has_twilio_creds:
                    from xml.sax.saxutils import escape as xml_escape

                    wss_url = self._build_wss_stream_url(session.brief.session_id)
                    twiml = (
                        '<?xml version="1.0" encoding="UTF-8"?>\n'
                        "<Response>\n"
                        f'  <Play digits="{xml_escape(cleaned, {chr(34): "&quot;"})}"/>\n'
                        "  <Connect>\n"
                        f'    <Stream url="{xml_escape(wss_url, {chr(34): "&quot;"})}">\n'
                        f'      <Parameter name="token" value="{xml_escape(session.ws_token, {chr(34): "&quot;"})}" />\n'
                        f'      <Parameter name="call_sid" value="{xml_escape(call_sid, {chr(34): "&quot;"})}" />\n'
                        "    </Stream>\n"
                        "  </Connect>\n"
                        "</Response>"
                    )
                    client = self._get_twilio_client()
                    await asyncio.to_thread(lambda: client.calls(call_sid).update(twiml=twiml))
                elif task is not None:
                    for ch in cleaned:
                        if ch.lower() == "w":
                            await asyncio.sleep(0.5)
                            continue
                        await task.queue_frame(OutputDTMFUrgentFrame(button=KeypadEntry(ch)))
                actions_taken.append(f"dtmf:{cleaned}")

        cleaned_instruction = instruction.strip()
        if cleaned_instruction:
            if session.status.state == SessionState.NEEDS_USER_INPUT:
                session.status.pending_question = None
                session.set_state(
                    SessionState.IN_CONVERSATION,
                    detail="User provided requested input",
                )

            caller_label = (session.brief.caller_name.strip() or "the customer").upper()
            cue_text = f"LIVE USER INSTRUCTION FROM {caller_label}: {cleaned_instruction}"
            realtime_llm = session.driver_context.get("realtime_llm")
            if realtime_llm is not None:
                from unhold.channels.voice.pipeline import inject_realtime_prompt

                try:
                    await inject_realtime_prompt(realtime_llm, cue_text)
                    actions_taken.append("injected_realtime_instruction")
                except Exception as exc:
                    logger.warning(f"[Voice] Realtime instruction injection failed: {exc}")
                    actions_taken.append("realtime_injection_failed")
            elif task is not None:
                await task.queue_frame(
                    LLMMessagesAppendFrame(
                        messages=[{"role": "developer", "content": cue_text}],
                        run_llm=True,
                    )
                )
                actions_taken.append("injected_developer_message")
            else:
                actions_taken.append("no_active_pipeline")

        summary = ", ".join(actions_taken) if actions_taken else "noop"
        return f"Voice instruction applied ({summary})"

    async def end_session(
        self,
        session: ManagedSession,
        reason: str = "User requested termination",
    ) -> None:
        """Terminate the active Pipecat pipeline/call, or remove a queued call before it dials."""
        if session in self._outbound_queue:
            with contextlib.suppress(ValueError):
                self._outbound_queue.remove(session)
            session.driver_context["voice_queued"] = False
            session.driver_context.pop("voice_queue_position", None)
            self._refresh_queue_positions()
            session.record_action(
                "voice_dequeued",
                f"Removed from outbound voice queue before dialing ({reason})",
            )
            logger.info(
                f"[VoiceQueue] Cancelled queued session {session.status.session_id} before dialing."
            )
            return

        task = session.driver_context.get("pipeline_task")
        if task is not None:
            try:
                await task.queue_frame(EndFrame())
            except Exception:
                pass

        call_sid = session.status.provider_sid or session.driver_context.get("call_sid") or ""
        local_sip_call = session.driver_context.get("local_sip_call")
        if call_sid.startswith("SIP_") and local_sip_call is not None:
            try:
                await local_sip_call.hangup()
            except Exception:
                pass
            local_pipeline_task = session.driver_context.get("local_pipeline_task")
            if local_pipeline_task is not None and not local_pipeline_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(local_pipeline_task), timeout=5.0)
                except TimeoutError:
                    if task is not None:
                        try:
                            await task.cancel()
                        except Exception:
                            pass
                    try:
                        await asyncio.wait_for(asyncio.shield(local_pipeline_task), timeout=3.0)
                    except (TimeoutError, Exception):
                        local_pipeline_task.cancel()
                except Exception:
                    pass
            local_sip_task = session.driver_context.get("local_sip_task")
            if local_sip_task is not None and not local_sip_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(local_sip_task), timeout=2.5)
                except TimeoutError:
                    local_sip_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await local_sip_task
                except Exception:
                    pass
            return

        if call_sid.startswith("SIP_") and self._sip_bridge_hub is not None:
            try:
                await self._sip_bridge_hub.send_hangup(session.brief.session_id)
            except Exception:
                pass
            return

        has_twilio_creds = has_twilio_voice_credentials(self._settings)
        if call_sid and (self._twilio_client is not None or has_twilio_creds):
            client = self._get_twilio_client()

            def _hangup_call() -> None:
                client.calls(call_sid).update(status="completed")

            try:
                await asyncio.to_thread(_hangup_call)
            except Exception:
                pass
