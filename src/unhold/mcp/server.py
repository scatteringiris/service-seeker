"""MCP Server exposing autonomous customer service session tools."""

import asyncio
import json
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import httpx
from loguru import logger
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from unhold import __version__
from unhold.channels.email.driver import EmailChannelDriver
from unhold.channels.email.mailbox_monitor import MailboxMonitor
from unhold.channels.portal.driver import PortalChannelDriver
from unhold.channels.sms_driver import SmsChannelDriver
from unhold.channels.voice.driver import VoiceChannelDriver
from unhold.channels.webchat.driver import WebchatChannelDriver
from unhold.channels.webform.driver import WebformChannelDriver
from unhold.config import Settings, get_settings
from unhold.core.attachments import (
    AttachmentTokenStore,
    extract_attachment_text,
    fence_untrusted_attachment_text,
    list_safe_case_attachments,
    resolve_safe_case_attachment,
)
from unhold.core.calendar import CalendarNotConfiguredError, GoogleCalendarClient
from unhold.core.case_store import CaseNotFoundError, CaseStatus, CaseStore
from unhold.core.mission import (
    Mission,
    MissionCandidate,
    MissionNotFoundError,
    MissionRunner,
    MissionStore,
)
from unhold.core.models import TERMINAL_STATES, CaseBrief, ChannelType, SessionStatus
from unhold.core.notifier import UserNotifier
from unhold.core.safety import (
    SafetyError,
    validate_attachment_paths,
    validate_voice_target,
)
from unhold.core.scheduler import SessionScheduler, parse_scheduled_time
from unhold.core.session_manager import (
    SessionManager,
    SessionNotFoundError,
    UnsupportedChannelError,
)


class MissionCandidateInput(TypedDict):
    """Input schema for a provider candidate in `start_mission` / `update_mission`."""

    company_name: str
    rating_summary: NotRequired[str]
    webform_url: NotRequired[str]
    email: NotRequired[str]
    phone: NotRequired[str]
    sms_number: NotRequired[str]


def _extract_remote_tool_result(result: Any) -> Any:
    """Extract JSON payload or raise ToolError from a remote MCP CallToolResult."""
    is_error = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
    content = getattr(result, "content", None) or []
    first_text = getattr(content[0], "text", "") if content else ""

    if is_error:
        raise ToolError(first_text or "Remote MCP tool call failed")

    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if structured is not None:
        if (
            isinstance(structured, dict)
            and set(structured.keys()) == {"result"}
            and isinstance(structured["result"], list)
        ):
            return structured["result"]
        return structured

    if first_text:
        try:
            return json.loads(first_text)
        except json.JSONDecodeError:
            return {"text": first_text}
    return {}


class RemoteMcpForwarder:
    """Stateless Streamable HTTP client for forwarding selected MCP tool calls to a remote HTTP MCP server."""

    def __init__(
        self,
        remote_url: str,
        bearer_token: str = "",
        timeout: float = 120.0,
    ) -> None:
        self._remote_url = remote_url
        self._bearer_token = bearer_token
        self._timeout = timeout

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Invoke a single MCP tool on the remote Streamable HTTP MCP server."""
        headers = {"Authorization": f"Bearer {self._bearer_token}"} if self._bearer_token else {}
        async with (
            httpx.AsyncClient(headers=headers, timeout=self._timeout) as http_client,
            streamable_http_client(self._remote_url, http_client=http_client) as (
                remote_read,
                remote_write,
            ),
            ClientSession(remote_read, remote_write) as client_session,
        ):
            await client_session.initialize()
            result = await client_session.call_tool(tool_name, arguments)
            return _extract_remote_tool_result(result)


_SERVER_INSTRUCTIONS = (
    "Unhold autonomously handles customer service across 6 channels: "
    "`portal`, `webchat`, `webform`, `sms`, `email`, and `voice`, plus persistent Cases, "
    "multi-vendor Missions, and two-way Google Calendar sync.\n\n"
    "CHANNEL PREFERENCE ORDER (prefer cheaper, faster, self-service channels first):\n"
    "1. `portal` — First choice for account lookups, bills, tax receipts, statements, order "
    "status, or self-service downloads (supports `save_page_pdf` for print-only pages and live "
    "noVNC handoff for login/2FA/payment). Multiple portal/webchat sessions queue automatically.\n"
    "2. `webchat`, `webform`, or `sms` — Preferred for quick enquiries, quote forms, bookings, "
    "and local trades when a live chat widget, public form, or business SMS number is available.\n"
    "3. `email` — Preferred for async paper trails, sending attachments, or non-urgent requests "
    "(the owner is always CC'd in code; inbound payment links are forwarded safely).\n"
    "4. `voice` — Use when live human conversation, negotiation, or urgent resolution is needed "
    "(navigates IVRs, handles long holds, supports 3-way owner conferencing and PCI-safe private "
    "payment conferencing, and queues concurrent calls FIFO).\n\n"
    "WORKFLOW BEST PRACTICES:\n"
    "- Persistent Cases: Check `list_cases` first if the request may relate to an existing issue "
    "and pass its `case_id`. If `case_id` is omitted, `start_service_session` automatically links "
    "to an unambiguous open Case for that company or creates a new Case so replies, portal PDFs, "
    "and follow-ups stay connected. Pass `one_shot=True` ONLY for trivial standalone enquiries "
    "(e.g., checking store hours) that will not need follow-up or a Case record.\n"
    "- Multi-vendor quotes/bookings: Use `start_mission` with `mode='parallel_quotes'` or "
    "`'sequential'` and check `get_calendar_availability` first.\n"
    "- Poll `get_session_status` with `since_version` and `wait_for_change_secs` for updates; "
    "if state becomes `needs_user_input`, inspect `pending_question` and reply via "
    "`send_session_instruction`.\n"
    "- Attachments & downloaded PDFs: Use `list_case_attachments` and `get_case_attachment` to "
    "read extracted text or generate a short-lived HTTPS download link for the user."
)


def _status_to_dict(
    status: SessionStatus,
    *,
    version: int | None = None,
    last_n_transcript_turns: int | None = None,
) -> dict[str, Any]:
    """Serialize a SessionStatus snapshot to a JSON-compatible dictionary."""
    data = status.model_dump(mode="json")
    if last_n_transcript_turns is not None:
        if last_n_transcript_turns == 0:
            data["transcript"] = []
        elif last_n_transcript_turns > 0:
            data["transcript"] = data["transcript"][-last_n_transcript_turns:]
    if version is not None:
        data["version"] = version
    return data


def create_mcp_server(
    session_manager: SessionManager | None = None,
    settings: Settings | None = None,
    *,
    enable_remote_forwarding: bool = False,
    remote_forwarder: RemoteMcpForwarder | None = None,
    scheduler: SessionScheduler | None = None,
    notifier: UserNotifier | None = None,
    mission_runner: MissionRunner | None = None,
    mailbox_monitor: MailboxMonitor | None = None,
    attachment_token_store: AttachmentTokenStore | None = None,
) -> MCPServer:
    """Create and configure the `unhold` MCPServer with session & scheduler tools."""
    resolved_settings = settings or get_settings()
    resolved_notifier = notifier or UserNotifier(resolved_settings)
    email_driver: EmailChannelDriver | None = None
    if session_manager is None:
        session_manager = SessionManager(settings=resolved_settings, notifier=resolved_notifier)
        session_manager.register_driver(VoiceChannelDriver(settings=resolved_settings))
        session_manager.register_driver(WebchatChannelDriver(settings=resolved_settings))
        session_manager.register_driver(
            PortalChannelDriver(settings=resolved_settings, notifier=resolved_notifier)
        )
        session_manager.register_driver(WebformChannelDriver(settings=resolved_settings))
        session_manager.register_driver(SmsChannelDriver(settings=resolved_settings))
        email_driver = EmailChannelDriver(settings=resolved_settings)
        session_manager.register_driver(email_driver)
        email_driver.restore_persisted_sessions(session_manager)
    else:
        if session_manager._notifier is None:
            session_manager.set_notifier(resolved_notifier)
        existing_email = session_manager._drivers.get(ChannelType.EMAIL)
        if isinstance(existing_email, EmailChannelDriver):
            email_driver = existing_email

    resolved_scheduler = scheduler or SessionScheduler(
        session_manager=session_manager,
        settings=resolved_settings,
        notifier=resolved_notifier,
    )
    resolved_scheduler.ensure_started()

    resolved_mailbox_monitor: MailboxMonitor | None = mailbox_monitor
    if resolved_mailbox_monitor is None and email_driver is not None:
        resolved_mailbox_monitor = MailboxMonitor(
            session_manager=session_manager,
            email_driver=email_driver,
            notifier=resolved_notifier,
            scheduler=resolved_scheduler,
            settings=resolved_settings,
        )
    if resolved_mailbox_monitor is not None:
        resolved_mailbox_monitor.ensure_started()

    resolved_forwarder = remote_forwarder
    if (
        resolved_forwarder is None
        and enable_remote_forwarding
        and resolved_settings.unhold_remote_mcp_url
    ):
        resolved_forwarder = RemoteMcpForwarder(
            remote_url=resolved_settings.unhold_remote_mcp_url,
            bearer_token=resolved_settings.mcp_bearer_token,
        )

    remote_sessions: set[str] = set()

    mcp = MCPServer(
        name="unhold",
        title="Unhold",
        instructions=_SERVER_INSTRUCTIONS,
        version=__version__,
    )

    def _has_local_session(session_id: str) -> bool:
        try:
            session_manager.get_session(session_id)
            return True
        except SessionNotFoundError:
            return False

    @mcp.tool(
        name="start_service_session",
        description=(
            "Start (or schedule) an autonomous customer service session on `portal`, `webchat`, "
            "`webform`, `sms`, `email`, or `voice`. Always set `channel` explicitly (the default "
            "`voice` is legacy-only) and prefer cheaper, faster self-service channels "
            "(`portal` -> `webchat`/`webform`/`sms` -> `email` -> `voice`) whenever available. "
            "Check `list_cases` first and pass `case_id` if this continues an existing issue; "
            "when `case_id` is omitted, Unhold automatically links to an unambiguous open Case "
            "for the same company or creates a new persistent Case (pass `one_shot=True` only for "
            "trivial standalone queries that never need a Case). Use `start_mission` when you want "
            "automatic hands-off fallback across channels or multiple providers."
        ),
    )
    async def start_service_session(
        target: str,
        company_name: str,
        routing_goal: str,
        resolution_goal: str,
        channel: str = "voice",
        caller_name: str = "",
        context_facts: dict[str, str] | None = None,
        attachments: list[str] | None = None,
        allowed_decisions: list[str] | None = None,
        must_ask_user_for: list[str] | None = None,
        disclose_ai: bool = True,
        max_hold_minutes: int | None = None,
        carrier: Literal["auto", "twilio", "sip_bridge"] = "auto",
        scheduled_for: str = "",
        notify_mode: Literal["auto", "email", "sms", "both", "none"] = "auto",
        case_id: str = "",
        only_if_no_case_reply: bool = False,
        one_shot: bool = False,
    ) -> dict[str, Any]:
        """Validate the case brief, launch (or schedule) the channel session, and return details."""
        resolved_scheduler.ensure_started()
        resolved_max_hold = (
            max_hold_minutes
            if max_hold_minutes is not None
            else resolved_settings.default_max_hold_minutes
        )
        if resolved_max_hold < 1:
            raise ToolError("max_hold_minutes must be at least 1.")

        try:
            channel_enum = ChannelType(channel.strip().lower())
        except ValueError as exc:
            valid = ", ".join(c.value for c in ChannelType)
            raise ToolError(f"Invalid channel {channel!r}. Expected one of: {valid}.") from exc

        effective_allowed_dirs = (
            [*resolved_settings.attachment_allowed_dirs, resolved_settings.case_attachments_dir]
            if resolved_settings.attachment_allowed_dirs and resolved_settings.case_attachments_dir
            else list(resolved_settings.attachment_allowed_dirs)
        )
        try:
            validated_attachments = validate_attachment_paths(
                attachments,
                allowed_dirs=effective_allowed_dirs,
                extra_blocked_paths=[
                    resolved_settings.profile_path,
                    resolved_settings.recordings_dir,
                    resolved_settings.gcal_token_file,
                    resolved_settings.personal_contacts_file,
                ],
                case_attachments_dir=resolved_settings.case_attachments_dir,
            )
        except SafetyError as exc:
            raise ToolError(str(exc)) from exc

        ambiguous_open_cases: list[dict[str, str]] = []

        def _resolve_or_create_case_id(
            raw_case_id: str,
            *,
            validate_brief: CaseBrief | None = None,
            allow_create: bool = True,
        ) -> str:
            explicit = raw_case_id.strip()
            if explicit or one_shot or session_manager.case_store is None:
                return explicit
            if validate_brief is not None:
                from unhold.core.safety import validate_target

                validate_target(
                    validate_brief,
                    safe_mode=resolved_settings.safe_mode,
                    allowed_numbers=resolved_settings.safe_mode_allowed_numbers,
                    allowed_emails=resolved_settings.safe_mode_allowed_emails,
                    allow_local_http=resolved_settings.webchat_allow_local_http,
                    default_region=resolved_settings.default_region,
                )
            from unhold.channels.voice.caller_verify import _org_match_score

            open_cases = session_manager.case_store.list_cases(open_only=True)
            matches = [
                c
                for c in open_cases
                if any(
                    _org_match_score(org, company_name) >= 0.7
                    for org in (c.company_name, *c.aliases)
                )
            ]
            if len(matches) == 1:
                return matches[0].case_id
            if len(matches) > 1:
                ambiguous_open_cases.extend(
                    {"case_id": c.case_id, "title": c.title} for c in matches[:5]
                )
                return ""
            if not allow_create:
                return ""
            title_src = (resolution_goal or "").strip()
            case_title = title_src[:120] if title_src else f"{company_name} ({channel_enum.value})"
            created = session_manager.case_store.create_case(
                company_name=company_name,
                title=case_title,
                overall_goal=resolution_goal or case_title,
                attachments=validated_attachments or None,
            )
            return created.case_id

        if scheduled_for.strip():
            try:
                run_at = parse_scheduled_time(scheduled_for)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            probe_brief = CaseBrief(
                case_id=case_id.strip(),
                channel=channel_enum,
                target=target,
                company_name=company_name,
                caller_name=caller_name,
                routing_goal=routing_goal,
                resolution_goal=resolution_goal,
                context_facts=dict(context_facts or {}),
                attachments=validated_attachments,
                allowed_decisions=list(allowed_decisions or []),
                must_ask_user_for=list(must_ask_user_for or []),
                disclose_ai=disclose_ai,
                max_hold_minutes=resolved_max_hold,
                carrier=carrier,
                notify_mode=notify_mode,
            )
            try:
                resolved_cid = _resolve_or_create_case_id(
                    case_id,
                    validate_brief=probe_brief,
                    allow_create=not only_if_no_case_reply,
                )
                if only_if_no_case_reply and not resolved_cid:
                    raise ToolError(
                        "only_if_no_case_reply=True requires an explicit case_id or a single "
                        "matching open case so the scheduler knows which timeline to check."
                    )
                brief = (
                    probe_brief.model_copy(update={"case_id": resolved_cid})
                    if resolved_cid != probe_brief.case_id
                    else probe_brief
                )
                from unhold.core.models import utc_now

                job = resolved_scheduler.schedule(
                    brief=brief,
                    scheduled_for=run_at,
                    only_if_no_reply_since=utc_now()
                    if (only_if_no_case_reply and brief.case_id)
                    else None,
                )
            except (SafetyError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            sched_res: dict[str, Any] = {
                "job_id": job.job_id,
                "case_id": job.brief.case_id,
                "status": "scheduled",
                "scheduled_for": job.scheduled_for.isoformat(),
                "only_if_no_case_reply": bool(job.only_if_no_reply_since),
                "company_name": job.brief.company_name,
                "target": job.brief.target,
                "channel": job.brief.channel.value,
                "notify_mode": job.brief.notify_mode,
            }
            if ambiguous_open_cases:
                sched_res["ambiguous_open_cases"] = ambiguous_open_cases
            return sched_res

        if resolved_forwarder is not None and channel_enum == ChannelType.VOICE:
            try:
                normalized_target = validate_voice_target(
                    target,
                    safe_mode=resolved_settings.safe_mode,
                    allowed_numbers=resolved_settings.safe_mode_allowed_numbers,
                    default_region=resolved_settings.default_region,
                )
            except SafetyError as exc:
                raise ToolError(str(exc)) from exc

            has_local_sip = bool(
                resolved_settings.sip_registrar
                and resolved_settings.sip_username
                and resolved_settings.sip_password
            )
            run_locally = has_local_sip and carrier in ("sip_bridge", "auto")
            if not run_locally:
                forward_args: dict[str, Any] = {
                    "target": normalized_target,
                    "company_name": company_name,
                    "routing_goal": routing_goal,
                    "resolution_goal": resolution_goal,
                    "channel": channel_enum.value,
                    "caller_name": caller_name,
                    "context_facts": dict(context_facts or {}),
                    "allowed_decisions": list(allowed_decisions or []),
                    "must_ask_user_for": list(must_ask_user_for or []),
                    "disclose_ai": disclose_ai,
                    "max_hold_minutes": resolved_max_hold,
                    "carrier": carrier,
                    "case_id": case_id,
                    "one_shot": one_shot,
                    "notify_mode": notify_mode,
                }
                remote_res = await resolved_forwarder.call_tool(
                    "start_service_session", forward_args
                )
                if isinstance(remote_res, dict) and remote_res.get("session_id"):
                    remote_sessions.add(str(remote_res["session_id"]))
                return dict(remote_res) if isinstance(remote_res, dict) else {"result": remote_res}

        probe_brief = CaseBrief(
            case_id=case_id.strip(),
            channel=channel_enum,
            target=target,
            company_name=company_name,
            caller_name=caller_name,
            routing_goal=routing_goal,
            resolution_goal=resolution_goal,
            context_facts=dict(context_facts or {}),
            attachments=validated_attachments,
            allowed_decisions=list(allowed_decisions or []),
            must_ask_user_for=list(must_ask_user_for or []),
            disclose_ai=disclose_ai,
            max_hold_minutes=resolved_max_hold,
            carrier=carrier,
            notify_mode=notify_mode,
        )

        try:
            resolved_cid = _resolve_or_create_case_id(case_id, validate_brief=probe_brief)
            brief = (
                probe_brief.model_copy(update={"case_id": resolved_cid})
                if resolved_cid != probe_brief.case_id
                else probe_brief
            )
            session = await session_manager.create_and_start_session(brief)
        except (SafetyError, UnsupportedChannelError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to start session: {exc}") from exc

        result: dict[str, Any] = {
            "session_id": session.status.session_id,
            "case_id": session.brief.case_id,
            "state": session.status.state.value,
            "target": session.status.target,
            "company_name": session.status.company_name,
            "provider_sid": session.status.provider_sid,
            "carrier": session.driver_context.get("carrier", carrier),
            "notify_mode": session.brief.notify_mode,
            "version": session.version,
            "next_action_hint": (
                f"Call get_session_status(session_id={session.status.session_id!r}, "
                f"since_version={session.version}, wait_for_change_secs=15) to monitor progress."
            ),
        }
        if ambiguous_open_cases:
            result["ambiguous_open_cases"] = ambiguous_open_cases
        if session.driver_context.get("voice_queued"):
            result["queued"] = True
            result["queue_position"] = session.driver_context.get("voice_queue_position")
        return result

    @mcp.tool(
        name="list_scheduled_sessions",
        description="List pending, running, or completed scheduled service sessions.",
    )
    async def list_scheduled_sessions(include_completed: bool = True) -> dict[str, Any]:
        """Return all persisted scheduled jobs managed by the MCP server."""
        resolved_scheduler.ensure_started()
        jobs = resolved_scheduler.list_jobs(include_completed=include_completed)
        return {
            "count": len(jobs),
            "jobs": [
                {
                    "job_id": j.job_id,
                    "status": j.status,
                    "scheduled_for": j.scheduled_for.isoformat(),
                    "company_name": j.brief.company_name,
                    "target": j.brief.target,
                    "channel": j.brief.channel.value,
                    "notify_mode": j.brief.notify_mode,
                    "session_id": j.session_id,
                    "outcome_summary": j.outcome_summary,
                    "error_message": j.error_message,
                }
                for j in jobs
            ],
        }

    @mcp.tool(
        name="cancel_scheduled_session",
        description="Cancel a pending scheduled service session before it fires.",
    )
    async def cancel_scheduled_session(job_id: str) -> dict[str, Any]:
        """Cancel a pending scheduled job by job_id."""
        try:
            job = resolved_scheduler.cancel(job_id)
        except (KeyError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        return {
            "job_id": job.job_id,
            "status": job.status,
            "company_name": job.brief.company_name,
        }

    @mcp.tool(
        name="get_session_status",
        description=(
            "Get the current status, queue hold metrics, actions, and recent transcript "
            "turns for a session, optionally long-polling until an update arrives."
        ),
    )
    async def get_session_status(
        session_id: str,
        wait_for_change_secs: float = 15.0,
        since_version: int | None = None,
        last_n_transcript_turns: int = 20,
    ) -> dict[str, Any]:
        """Return a SessionStatus snapshot (with monotonic `version`), optionally long-polling."""
        wait_for_change_secs = max(0.0, min(float(wait_for_change_secs), 60.0))
        try:
            session = session_manager.get_session(session_id)
        except SessionNotFoundError as exc:
            if resolved_forwarder is not None:
                args: dict[str, Any] = {
                    "session_id": session_id,
                    "wait_for_change_secs": wait_for_change_secs,
                    "last_n_transcript_turns": last_n_transcript_turns,
                }
                if since_version is not None:
                    args["since_version"] = since_version
                remote_res = await resolved_forwarder.call_tool("get_session_status", args)
                return dict(remote_res) if isinstance(remote_res, dict) else {"result": remote_res}
            raise ToolError(str(exc)) from exc

        if (
            session.brief.channel == ChannelType.EMAIL
            and session.status.state not in TERMINAL_STATES
        ):
            driver = session_manager._drivers.get(ChannelType.EMAIL)
            if isinstance(driver, EmailChannelDriver):
                try:
                    await driver.poll_session(session)
                except Exception as exc:
                    logger.warning(f"[MCP] On-demand email poll failed: {exc}")

        if wait_for_change_secs > 0 and session.status.state not in TERMINAL_STATES:
            status_snapshot = await session.wait_for_update(
                timeout=wait_for_change_secs,
                since_version=since_version,
            )
        else:
            status_snapshot = session.status.model_copy(deep=True)

        status_dict = _status_to_dict(
            status_snapshot,
            version=session.version,
            last_n_transcript_turns=last_n_transcript_turns,
        )
        if status_snapshot.state.value == "needs_user_input":
            status_dict["next_action_hint"] = (
                "Relay pending_question to the user and pass their reply (e.g. 6-digit OTP or "
                "approval) via send_session_instruction(session_id=..., instruction=...)."
            )
        elif status_snapshot.state not in TERMINAL_STATES:
            status_dict["next_action_hint"] = (
                f"Still active ({status_snapshot.state.value}). Call get_session_status("
                f"session_id={session_id!r}, since_version={session.version}, "
                "wait_for_change_secs=15) to wait for the next update."
            )
        return status_dict

    @mcp.tool(
        name="send_session_instruction",
        description=(
            "Inject a live developer instruction, answer a pending_question, send DTMF "
            "digits immediately, or override the state of an active session."
        ),
    )
    async def send_session_instruction(
        session_id: str,
        instruction: str = "",
        press_dtmf: str | None = None,
        force_state: str | None = None,
        attachments: list[str] | None = None,
    ) -> dict[str, Any]:
        """Forward a live instruction, DTMF sequence, attachments, or state override to the channel driver."""
        effective_allowed_dirs = (
            [*resolved_settings.attachment_allowed_dirs, resolved_settings.case_attachments_dir]
            if resolved_settings.attachment_allowed_dirs and resolved_settings.case_attachments_dir
            else list(resolved_settings.attachment_allowed_dirs)
        )
        try:
            validated_attachments = validate_attachment_paths(
                attachments,
                allowed_dirs=effective_allowed_dirs,
                extra_blocked_paths=[
                    resolved_settings.profile_path,
                    resolved_settings.recordings_dir,
                    resolved_settings.gcal_token_file,
                    resolved_settings.personal_contacts_file,
                ],
                case_attachments_dir=resolved_settings.case_attachments_dir,
            )
        except SafetyError as exc:
            raise ToolError(str(exc)) from exc

        if not _has_local_session(session_id) and resolved_forwarder is not None:
            args: dict[str, Any] = {
                "session_id": session_id,
                "instruction": instruction,
            }
            if press_dtmf is not None:
                args["press_dtmf"] = press_dtmf
            if force_state is not None:
                args["force_state"] = force_state
            if validated_attachments:
                args["attachments"] = validated_attachments
            remote_res = await resolved_forwarder.call_tool("send_session_instruction", args)
            return dict(remote_res) if isinstance(remote_res, dict) else {"result": remote_res}

        action_payload: dict[str, Any] = {}
        if press_dtmf is not None:
            action_payload["press_dtmf"] = press_dtmf
        if force_state is not None:
            action_payload["force_state"] = force_state
        if validated_attachments:
            action_payload["attachments"] = validated_attachments

        try:
            result = await session_manager.send_instruction(
                session_id,
                instruction,
                action_payload=action_payload or None,
            )
            session = session_manager.get_session(session_id)
        except (SessionNotFoundError, UnsupportedChannelError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

        return {
            "session_id": session_id,
            "result": result,
            "state": session.status.state.value,
            "version": session.version,
            "pending_question": session.status.pending_question,
            "dtmf_history": list(session.status.dtmf_history),
        }

    @mcp.tool(
        name="end_service_session",
        description="Terminate an active customer service session and hang up any active call.",
    )
    async def end_service_session(
        session_id: str,
        reason: str = "Ended by user via MCP",
    ) -> dict[str, Any]:
        """End the session cleanly via its channel driver and return the final SessionStatus."""
        if not _has_local_session(session_id) and resolved_forwarder is not None:
            remote_res = await resolved_forwarder.call_tool(
                "end_service_session",
                {"session_id": session_id, "reason": reason},
            )
            remote_sessions.discard(session_id)
            return dict(remote_res) if isinstance(remote_res, dict) else {"result": remote_res}

        try:
            final_status = await session_manager.end_session(session_id, reason=reason)
            session = session_manager.get_session(session_id)
        except (SessionNotFoundError, UnsupportedChannelError) as exc:
            raise ToolError(str(exc)) from exc

        return _status_to_dict(final_status, version=session.version)

    @mcp.tool(
        name="list_service_sessions",
        description=(
            "List summaries of all managed customer service sessions (or active only). "
            "Set include_recent_recordings=True to also include recent persisted call recordings "
            "from disk (such as unassociated inbound calls after a restart) with linked_case_ids."
        ),
    )
    async def list_service_sessions(
        active_only: bool = False,
        include_recent_recordings: bool = False,
    ) -> list[dict[str, Any]]:
        """Return summary records for managed sessions, optionally including archived recordings."""
        sessions = session_manager.list_sessions()
        if active_only:
            sessions = [s for s in sessions if s.state not in TERMINAL_STATES]

        linked_by_sid: dict[str, list[str]] = {}
        if session_manager.case_store is not None:
            for c in session_manager.case_store.list_cases(open_only=False):
                for ev in c.timeline:
                    if ev.session_id:
                        linked_by_sid.setdefault(ev.session_id, [])
                        if c.case_id not in linked_by_sid[ev.session_id]:
                            linked_by_sid[ev.session_id].append(c.case_id)

        combined: list[dict[str, Any]] = [
            {
                "session_id": s.session_id,
                "channel": s.channel.value,
                "company_name": s.company_name,
                "target": s.target,
                "state": s.state.value,
                "total_queue_seconds": s.total_queue_seconds,
                "hold_announcements_filtered": s.hold_announcements_filtered,
                "outcome_summary": s.outcome_summary,
                "recording_path": s.recording_path or "",
                "linked_case_ids": linked_by_sid.get(s.session_id, []),
            }
            for s in sessions
        ]
        seen_ids = {item["session_id"] for item in combined}

        if include_recent_recordings and not active_only and resolved_settings.recordings_dir:
            rec_dir = Path(resolved_settings.recordings_dir).expanduser()
            if rec_dir.is_dir():
                json_files = sorted(
                    rec_dir.glob("*.json"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )[:25]
                for jf in json_files:
                    try:
                        data = json.loads(jf.read_text(encoding="utf-8"))
                        sid = str(data.get("session_id") or "").strip()
                        if not sid or sid in seen_ids:
                            continue
                        seen_ids.add(sid)
                        combined.append(
                            {
                                "session_id": sid,
                                "channel": str(data.get("channel") or "voice"),
                                "company_name": str(data.get("company_name") or ""),
                                "target": str(data.get("target") or ""),
                                "state": str(data.get("state") or "resolved"),
                                "total_queue_seconds": float(data.get("total_queue_seconds") or 0),
                                "hold_announcements_filtered": int(
                                    data.get("hold_announcements_filtered") or 0
                                ),
                                "outcome_summary": str(data.get("outcome_summary") or ""),
                                "recording_path": str(data.get("recording_path") or ""),
                                "linked_case_ids": linked_by_sid.get(sid, []),
                                "from_recording_archive": True,
                            }
                        )
                    except Exception:
                        continue

        if resolved_forwarder is not None:
            try:
                remote_list = await resolved_forwarder.call_tool(
                    "list_service_sessions",
                    {
                        "active_only": active_only,
                        "include_recent_recordings": include_recent_recordings,
                    },
                )
                if isinstance(remote_list, list):
                    for item in remote_list:
                        if isinstance(item, dict) and item.get("session_id") not in seen_ids:
                            combined.append(item)
                            if item.get("session_id"):
                                seen_ids.add(str(item["session_id"]))
            except Exception as exc:
                logger.warning(f"[MCP] Failed to fetch remote sessions: {exc}")

        return combined

    @mcp.tool(
        name="check_mailbox_now",
        description=(
            "Trigger an immediate assistant mailbox sweep: polls active email sessions, captures "
            "verified owner-forwarded emails (and attachments) into persistent Cases for MCP "
            "follow-up, archives routine clutter, and emails a digest if anything needs attention. "
            "Call this before creating a new Case if the user just forwarded an email/receipt to "
            "the assistant, or whenever checking immediately for a recent vendor reply."
        ),
    )
    async def check_mailbox_now(
        archive_noise: bool = True,
        notify_digest: bool = True,
    ) -> dict[str, Any]:
        """Run an on-demand inbox sweep via MailboxMonitor."""
        if resolved_mailbox_monitor is None:
            raise ToolError("Mailbox monitor is not initialized (email driver unavailable).")
        resolved_mailbox_monitor.ensure_started()
        return await resolved_mailbox_monitor.run_sweep(
            archive_noise=archive_noise,
            notify_digest=notify_digest,
        )

    def _get_case_store() -> CaseStore:
        if session_manager.case_store is None:
            session_manager.set_case_store(CaseStore(resolved_settings.cases_state_file))
        assert session_manager.case_store is not None
        return session_manager.case_store

    def _resolve_session_record_for_case_attach(raw_session_id: str) -> dict[str, Any]:
        """Validate and resolve an in-memory or archived recording session before mutating CaseStore."""
        import re as _re

        sid = (raw_session_id or "").strip()
        if not _re.fullmatch(r"[A-Za-z0-9_-]{4,64}", sid):
            raise ToolError(f"Invalid attach_session_id format: {sid!r}")

        try:
            sess = session_manager.get_session(sid)
            channel = sess.brief.channel.value
            company_name = sess.brief.company_name
            target = sess.brief.target
            summary = (
                sess.status.outcome_summary
                or sess.status.error_message
                or f"{channel} session ({sess.status.state.value})"
            )
            recording_path = sess.status.recording_path or ""
            is_inbound = bool(sess.driver_context.get("inbound")) or company_name.startswith(
                "Inbound Call"
            )
        except SessionNotFoundError:
            found_data: dict[str, Any] | None = None
            if resolved_settings.recordings_dir:
                rec_dir = Path(resolved_settings.recordings_dir).expanduser()
                if rec_dir.is_dir():
                    for jf in sorted(
                        rec_dir.glob(f"*_{sid}.json"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    ):
                        try:
                            parsed = json.loads(jf.read_text(encoding="utf-8"))
                            if str(parsed.get("session_id") or "").strip() == sid:
                                found_data = parsed
                                break
                        except Exception:
                            continue
            if found_data is None:
                raise ToolError(
                    f"Session {sid!r} not found in active sessions or recordings archive."
                ) from None
            channel = str(found_data.get("channel") or "voice")
            company_name = str(found_data.get("company_name") or "")
            target = str(found_data.get("target") or "")
            summary = (
                str(found_data.get("outcome_summary") or "").strip()
                or f"{channel} recording ({company_name or target})"
            )
            recording_path = str(found_data.get("recording_path") or "")
            is_inbound = company_name.startswith("Inbound Call")

        return {
            "session_id": sid,
            "channel": channel,
            "company_name": company_name,
            "target": target,
            "summary": summary,
            "recording_path": recording_path,
            "is_inbound": is_inbound,
        }

    def _write_attached_session_event(target_case_id: str, record: dict[str, Any]) -> None:
        """Append a deduplicated timeline event and provider phone reference onto a Case."""
        from unhold.core.case_store import CaseEvent

        sid = record["session_id"]
        store = _get_case_store()
        existing_case = store.get_case(target_case_id)
        if any(ev.session_id == sid for ev in existing_case.timeline):
            return

        is_inbound = bool(record["is_inbound"])
        target = str(record["target"] or "")
        company_name = str(record["company_name"] or "")
        summary = str(record["summary"] or "")
        event_type = "inbound_call" if is_inbound else "session_completed"
        direction = "inbound" if is_inbound else "outbound"
        ev_summary = (
            f"Inbound call ({target or company_name}): {summary[:360]}"
            if is_inbound
            else summary[:400]
        )
        store.record_event(
            target_case_id,
            CaseEvent(
                event_type=event_type,
                channel=str(record["channel"] or "voice"),
                direction=direction,
                session_id=sid,
                summary=ev_summary,
                recording_path=str(record["recording_path"] or ""),
                metadata={"attached_post_hoc": True},
            ),
        )
        if is_inbound and target and target.startswith("+"):
            store.update_case(
                target_case_id,
                references={f"provider_phone_{sid[:6]}": target},
            )

    @mcp.tool(
        name="create_case",
        description=(
            "Create a persistent multi-channel Case to track an ongoing customer service issue "
            "across multiple calls, emails, SMS, webchats, and portal runs (survives restarts). "
            "Pass attach_session_id to promote an unassociated inbound call or prior session into "
            "this new Case (including its summary and recording path, even after a restart)."
        ),
    )
    async def create_case(
        company_name: str,
        title: str,
        overall_goal: str,
        aliases: list[str] | None = None,
        references: dict[str, str] | None = None,
        status: Literal[
            "open", "waiting_on_provider", "waiting_on_owner", "resolved", "closed"
        ] = "open",
        initial_note: str = "",
        next_action: str = "",
        next_follow_up_at: str = "",
        attach_session_id: str = "",
    ) -> dict[str, Any]:
        """Create and persist a new multi-channel ServiceCase."""
        attach_record = (
            _resolve_session_record_for_case_attach(attach_session_id)
            if attach_session_id.strip()
            else None
        )
        case = _get_case_store().create_case(
            company_name=company_name,
            title=title,
            overall_goal=overall_goal,
            aliases=aliases,
            references=references,
            status=CaseStatus(status),
            initial_note=initial_note,
            next_action=next_action,
            next_follow_up_at=next_follow_up_at,
        )
        if attach_record is not None:
            _write_attached_session_event(case.case_id, attach_record)
            case = _get_case_store().get_case(case.case_id)
        return case.model_dump(mode="json")

    @mcp.tool(
        name="get_case",
        description=(
            "Retrieve a persistent multi-channel Case including its full contact timeline, "
            "forwarded email context, saved attachment paths, and references."
        ),
    )
    async def get_case(case_id: str) -> dict[str, Any]:
        """Return a ServiceCase by case_id."""
        try:
            return _get_case_store().get_case(case_id).model_dump(mode="json")
        except CaseNotFoundError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        name="list_cases",
        description="List persistent multi-channel Cases (optionally filtered to open cases or a company name).",
    )
    async def list_cases(
        open_only: bool = True,
        company_name: str = "",
    ) -> list[dict[str, Any]]:
        """Return summaries of persisted multi-channel cases."""
        cases = _get_case_store().list_cases(open_only=open_only, company_name=company_name)
        return [
            {
                "case_id": c.case_id,
                "company_name": c.company_name,
                "aliases": c.aliases,
                "title": c.title,
                "status": c.status.value,
                "references": c.references,
                "attachments": c.attachments,
                "attachments_count": len(c.attachments),
                "next_action": c.next_action,
                "next_follow_up_at": c.next_follow_up_at,
                "events_count": len(c.timeline),
                "updated_at": c.updated_at.isoformat(),
            }
            for c in cases
        ]

    @mcp.tool(
        name="update_case",
        description=(
            "Update a persistent Case: change status (e.g. waiting_on_provider / resolved), "
            "add an owner note (e.g. 'went to assessment centre'), merge new reference numbers "
            "or related company aliases (e.g. repairer name), set next_action, or pass "
            "attach_session_id to link an unassociated inbound call or archived recording post-hoc. "
            "When the owner shares appointment/booking availability preferences for a Case, store "
            "the plain-English summary in `references={'availability': ...}` AND also create "
            "matching `Available: <topic>` blocks via `create_calendar_event(..., invite_owner=False)` "
            "so the owner can visually inspect/adjust them on their calendar."
        ),
    )
    async def update_case(
        case_id: str,
        status: Literal["open", "waiting_on_provider", "waiting_on_owner", "resolved", "closed"]
        | None = None,
        note: str = "",
        references: dict[str, str] | None = None,
        aliases: list[str] | None = None,
        next_action: str | None = None,
        next_follow_up_at: str | None = None,
        attach_session_id: str = "",
    ) -> dict[str, Any]:
        """Update fields and/or append an owner note or archived session to an existing ServiceCase."""
        try:
            attach_record = (
                _resolve_session_record_for_case_attach(attach_session_id)
                if attach_session_id.strip()
                else None
            )
            case = _get_case_store().update_case(
                case_id,
                status=CaseStatus(status) if status is not None else None,
                note=note,
                references=references,
                aliases=aliases,
                next_action=next_action,
                next_follow_up_at=next_follow_up_at,
            )
            if attach_record is not None:
                _write_attached_session_event(case_id, attach_record)
                case = _get_case_store().get_case(case_id)
            return case.model_dump(mode="json")
        except CaseNotFoundError as exc:
            raise ToolError(str(exc)) from exc

    resolved_mission_runner = mission_runner or MissionRunner(
        mission_store=MissionStore(resolved_settings.missions_state_file),
        session_manager=session_manager,
        case_store=_get_case_store(),
        scheduler=resolved_scheduler,
        notifier=resolved_notifier,
    )

    @mcp.tool(
        name="start_mission",
        description=(
            "Start a persistent autonomous Mission in one of three modes:\n"
            "- `sequential` / `parallel_quotes`: Multi-provider sourcing/booking across a ranked "
            "shortlist of `candidates`, creating isolated Cases per candidate and pausing for owner "
            "GO/NEXT before any paid or binding commitment.\n"
            "- `case_followup`: Autonomous multi-channel follow-up attached to an existing `case_id` "
            "(e.g. an ongoing insurance claim or dispute). After each session or inbound provider "
            "reply, dynamically chooses the next channel, counterparty, and schedule (via "
            "SessionScheduler, respecting business hours and `max_attempts`), while gating any new "
            "unapproved third-party target or unauthorized commitment for owner GO approval."
        ),
    )
    async def start_mission(
        title: str = "",
        goal: str = "",
        candidates: list[MissionCandidateInput] | None = None,
        availability: str = "",
        mode: Literal["sequential", "parallel_quotes", "case_followup"] = "sequential",
        case_id: str = "",
        preferred_channels: list[str] | None = None,
        max_budget: str = "",
        caller_name: str = "",
        context_facts: dict[str, str] | None = None,
        attachments: list[str] | None = None,
        allowed_decisions: list[str] | None = None,
        must_ask_user_for: list[str] | None = None,
        wait_before_escalate_hours: float = 24.0,
        max_attempts: int = 8,
        min_followup_gap_hours: float = 24.0,
        dry_run: bool = False,
        notify_mode: Literal["auto", "email", "sms", "both", "none"] = "auto",
    ) -> dict[str, Any]:
        """Create and launch a multi-candidate or single-case autonomous Mission."""
        effective_allowed_dirs = (
            [*resolved_settings.attachment_allowed_dirs, resolved_settings.case_attachments_dir]
            if resolved_settings.attachment_allowed_dirs and resolved_settings.case_attachments_dir
            else list(resolved_settings.attachment_allowed_dirs)
        )
        try:
            validated_attachments = validate_attachment_paths(
                attachments,
                allowed_dirs=effective_allowed_dirs,
                extra_blocked_paths=[
                    resolved_settings.profile_path,
                    resolved_settings.recordings_dir,
                    resolved_settings.gcal_token_file,
                    resolved_settings.personal_contacts_file,
                ],
                case_attachments_dir=resolved_settings.case_attachments_dir,
            )
        except SafetyError as exc:
            raise ToolError(str(exc)) from exc

        parsed_candidates: list[MissionCandidate] = []
        for raw in candidates or []:
            if not isinstance(raw, dict) or not str(raw.get("company_name") or "").strip():
                raise ToolError("Each candidate must be an object with a non-empty company_name.")
            parsed_candidates.append(
                MissionCandidate(
                    company_name=str(raw["company_name"]).strip(),
                    rating_summary=str(raw.get("rating_summary") or "").strip(),
                    webform_url=str(raw.get("webform_url") or "").strip(),
                    email=str(raw.get("email") or "").strip(),
                    phone=str(raw.get("phone") or "").strip(),
                    sms_number=str(raw.get("sms_number") or "").strip(),
                )
            )
        if mode == "case_followup":
            if not case_id.strip():
                raise ToolError("start_mission with mode='case_followup' requires case_id.")
        else:
            if not title.strip() or not goal.strip():
                raise ToolError("start_mission requires non-empty title and goal.")
            if not parsed_candidates:
                raise ToolError("start_mission requires at least one candidate.")

        mission = Mission(
            title=title.strip(),
            goal=goal.strip(),
            availability=availability.strip(),
            mode=mode,
            case_id=case_id.strip(),
            preferred_channels=list(preferred_channels or ["webform", "email", "sms", "voice"]),
            max_budget=max_budget.strip(),
            caller_name=caller_name.strip(),
            context_facts=dict(context_facts or {}),
            attachments=validated_attachments,
            allowed_decisions=list(allowed_decisions or []),
            must_ask_user_for=list(must_ask_user_for or []),
            wait_before_escalate_hours=float(wait_before_escalate_hours),
            max_attempts=max(1, int(max_attempts)),
            min_followup_gap_hours=max(0.0, float(min_followup_gap_hours)),
            dry_run=bool(dry_run),
            notify_mode=notify_mode,
            candidates=parsed_candidates,
        )
        try:
            started = await resolved_mission_runner.start_mission(mission)
        except Exception as exc:
            raise ToolError(f"Failed to start mission: {exc}") from exc
        return started.model_dump(mode="json")

    @mcp.tool(
        name="get_mission",
        description="Get full status, candidates, quotes, and timeline for a Mission.",
    )
    async def get_mission(mission_id: str) -> dict[str, Any]:
        """Return a Mission snapshot by mission_id."""
        try:
            return resolved_mission_runner.store.get_mission(mission_id).model_dump(mode="json")
        except MissionNotFoundError as exc:
            raise ToolError(str(exc)) from exc

    @mcp.tool(
        name="list_missions",
        description="List persistent multi-candidate Missions (optionally filtered to active/awaiting_owner).",
    )
    async def list_missions(active_only: bool = True) -> list[dict[str, Any]]:
        """Return summaries of persisted Missions."""
        missions = resolved_mission_runner.store.list_missions(active_only=active_only)
        return [
            {
                "mission_id": m.mission_id,
                "title": m.title,
                "status": m.status.value,
                "mode": m.mode,
                "case_id": m.case_id,
                "candidates_count": len(m.candidates),
                "active_candidate_id": m.active_candidate_id,
                "attempts_made": m.attempts_made,
                "max_attempts": m.max_attempts,
                "active_scheduled_job_id": m.active_scheduled_job_id,
                "pending_owner_prompt": m.pending_owner_prompt,
                "updated_at": m.updated_at.isoformat(),
            }
            for m in missions
        ]

    @mcp.tool(
        name="update_mission",
        description=(
            "Update an active Mission: apply owner decision ('go' to approve/proceed, 'next' to "
            "skip current provider and advance to the next candidate, 'cancel' to abort), or "
            "append additional candidate providers."
        ),
    )
    async def update_mission(
        mission_id: str,
        decision: Literal["go", "next", "cancel"] | None = None,
        note: str = "",
        add_candidates: list[MissionCandidateInput] | None = None,
    ) -> dict[str, Any]:
        """Apply an owner decision or add candidates to an existing Mission."""
        try:
            if add_candidates:
                new_cands = [
                    MissionCandidate(
                        company_name=str(raw["company_name"]).strip(),
                        rating_summary=str(raw.get("rating_summary") or "").strip(),
                        webform_url=str(raw.get("webform_url") or "").strip(),
                        email=str(raw.get("email") or "").strip(),
                        phone=str(raw.get("phone") or "").strip(),
                        sms_number=str(raw.get("sms_number") or "").strip(),
                    )
                    for raw in add_candidates
                    if isinstance(raw, dict) and str(raw.get("company_name") or "").strip()
                ]
                if new_cands:
                    await resolved_mission_runner.add_candidates(mission_id, new_cands)
            if decision is not None:
                updated = await resolved_mission_runner.handle_owner_decision(
                    mission_id, decision, note=note
                )
                return updated.model_dump(mode="json")
            return resolved_mission_runner.store.get_mission(mission_id).model_dump(mode="json")
        except (MissionNotFoundError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    gcal_client = GoogleCalendarClient(resolved_settings)

    @mcp.tool(
        name="get_calendar_availability",
        description=(
            "Read available appointment windows from the assistant's Google Calendar "
            "(prioritising explicit 'Available: ...' blocks matching the optional topic) "
            "plus any configured read-only iCloud CalDAV calendars."
        ),
    )
    async def get_calendar_availability(
        days_ahead: int = 14,
        topic: str = "",
        business_start_hour: int = 8,
        business_end_hour: int = 17,
    ) -> dict[str, Any]:
        """Return structured availability windows and a concise text summary for booking."""
        try:
            return await gcal_client.get_availability(
                days_ahead=days_ahead,
                topic=topic,
                business_start_hour=business_start_hour,
                business_end_hour=business_end_hour,
            )
        except CalendarNotConfiguredError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed reading Google Calendar availability: {exc}") from exc

    @mcp.tool(
        name="list_calendar_events",
        description=(
            "List upcoming booked appointments and events across the assistant's Google "
            "Calendar and any configured read-only personal/family iCloud calendars."
        ),
    )
    async def list_calendar_events(days_ahead: int = 14) -> list[dict[str, Any]]:
        """List upcoming events from Google Calendar."""
        try:
            return await gcal_client.list_events(days_ahead=days_ahead)
        except CalendarNotConfiguredError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed listing Google Calendar events: {exc}") from exc

    @mcp.tool(
        name="create_calendar_event",
        description=(
            "Create an event on the assistant's shared Google Calendar — either a confirmed "
            "appointment (with `invite_owner=True` so it appears on phone and Mac immediately) "
            "or an `Available: <topic>` availability window (with `invite_owner=False`) when "
            "translating the owner's natural-language booking availability into visual blocks "
            "that `get_calendar_availability(topic=...)` prioritizes on calls."
        ),
    )
    async def create_calendar_event(
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        location: str = "",
        invite_owner: bool = True,
    ) -> dict[str, Any]:
        """Create a Google Calendar event for a confirmed appointment."""
        attendees: list[str] = []
        if invite_owner:
            owner_email = (
                resolved_settings.notify_email or resolved_settings.email_cc_address or ""
            ).strip()
            if owner_email:
                attendees.append(owner_email)
        try:
            return await gcal_client.create_event(
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                description=description,
                location=location,
                attendee_emails=attendees or None,
            )
        except (CalendarNotConfiguredError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed creating Google Calendar event: {exc}") from exc

    @mcp.tool(
        name="update_calendar_event",
        description=(
            "Update an existing event or `Available: <topic>` block on the assistant's shared "
            "Google Calendar by `event_id` (from `list_calendar_events` or `create_calendar_event`). "
            "Never modifies read-only personal/iCloud calendars."
        ),
    )
    async def update_calendar_event(
        event_id: str,
        summary: str | None = None,
        start_iso: str | None = None,
        end_iso: str | None = None,
        description: str | None = None,
        location: str | None = None,
    ) -> dict[str, Any]:
        """Patch an existing Google Calendar event on the assistant's calendar."""
        if resolved_forwarder is not None and not gcal_client.is_configured:
            args: dict[str, Any] = {"event_id": event_id}
            if summary is not None:
                args["summary"] = summary
            if start_iso is not None:
                args["start_iso"] = start_iso
            if end_iso is not None:
                args["end_iso"] = end_iso
            if description is not None:
                args["description"] = description
            if location is not None:
                args["location"] = location
            forwarded = await resolved_forwarder.call_tool("update_calendar_event", args)
            return forwarded if isinstance(forwarded, dict) else {"result": forwarded}
        try:
            return await gcal_client.update_event(
                event_id,
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                description=description,
                location=location,
            )
        except (CalendarNotConfiguredError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed updating Google Calendar event: {exc}") from exc

    @mcp.tool(
        name="delete_calendar_event",
        description=(
            "Delete an event or stale `Available: <topic>` block from the assistant's shared "
            "Google Calendar by `event_id` (from `list_calendar_events` or `create_calendar_event`). "
            "Never modifies read-only personal/iCloud calendars."
        ),
    )
    async def delete_calendar_event(event_id: str) -> dict[str, Any]:
        """Delete an event from the assistant's Google Calendar."""
        if resolved_forwarder is not None and not gcal_client.is_configured:
            forwarded = await resolved_forwarder.call_tool(
                "delete_calendar_event", {"event_id": event_id}
            )
            return forwarded if isinstance(forwarded, dict) else {"result": forwarded}
        try:
            return await gcal_client.delete_event(event_id)
        except (CalendarNotConfiguredError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed deleting Google Calendar event: {exc}") from exc

    resolved_attachment_tokens = attachment_token_store or AttachmentTokenStore(
        secret=resolved_settings.mcp_oauth_passphrase or resolved_settings.mcp_bearer_token,
    )

    @mcp.tool(
        name="list_case_attachments",
        description=(
            "List saved attachments (forwarded email files, portal downloads, and saved PDFs) "
            "stored under case_attachments_dir, optionally filtered by case_id or session_id."
        ),
    )
    async def list_case_attachments(
        case_id: str = "",
        session_id: str = "",
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """List saved attachments under `case_attachments_dir` (newest first)."""
        local_items = list_safe_case_attachments(
            resolved_settings.case_attachments_dir,
            case_id=case_id,
            session_id=session_id,
            limit=limit,
        )
        if resolved_forwarder is None:
            return local_items
        try:
            remote_raw = await resolved_forwarder.call_tool(
                "list_case_attachments",
                {"case_id": case_id, "session_id": session_id, "limit": limit},
            )
            remote_items = remote_raw if isinstance(remote_raw, list) else []
        except Exception as exc:
            logger.debug(f"[MCP] Remote list_case_attachments merge skipped: {exc}")
            remote_items = []
        seen = {str(item.get("path") or item.get("filename") or "") for item in local_items}
        merged = list(local_items)
        for item in remote_items:
            if not isinstance(item, dict):
                continue
            key = str(item.get("path") or item.get("filename") or "")
            if key and key not in seen:
                seen.add(key)
                merged.append(item)
        return merged[:limit]

    @mcp.tool(
        name="get_case_attachment",
        description=(
            "Retrieve a saved case/portal attachment (PDF, receipt, invoice) OR a voice call "
            "recording (`.wav` / `.json` from `recordings_dir`) for remote MCP clients: returns "
            "extracted text (when available), a 15-minute signed HTTPS download link, and "
            "optionally base64 bytes (for files <= 2 MB)."
        ),
    )
    async def get_case_attachment(
        path_or_filename: str,
        include_text: bool = True,
        include_base64: bool = False,
    ) -> dict[str, Any]:
        """Inspect and/or generate a short-lived HTTPS download link for an attachment or call recording."""
        import base64
        import mimetypes
        from urllib.parse import quote

        try:
            resolved_path = resolve_safe_case_attachment(
                path_or_filename,
                resolved_settings.case_attachments_dir,
                recordings_dir=resolved_settings.recordings_dir,
            )
        except SafetyError as exc:
            if resolved_forwarder is not None:
                try:
                    forwarded = await resolved_forwarder.call_tool(
                        "get_case_attachment",
                        {
                            "path_or_filename": path_or_filename,
                            "include_text": include_text,
                            "include_base64": include_base64,
                        },
                    )
                    if isinstance(forwarded, dict):
                        return forwarded
                except Exception as fwd_exc:
                    raise ToolError(f"{exc} (remote fallback also failed: {fwd_exc})") from exc
            raise ToolError(str(exc)) from exc

        st = resolved_path.stat()
        mime, _ = mimetypes.guess_type(resolved_path.name)
        download_url = ""
        expires_in = 0
        pub_base = (resolved_settings.public_base_url or "").strip().rstrip("/")
        if (
            resolved_forwarder is None
            and pub_base.startswith(("https://", "http://"))
            and "example.com" not in pub_base.lower()
        ):
            tok, expires_in = resolved_attachment_tokens.issue_token(
                resolved_path,
                case_attachments_dir=resolved_settings.case_attachments_dir,
                recordings_dir=resolved_settings.recordings_dir,
            )
            download_url = f"{pub_base}/attachments/{tok}/{quote(resolved_path.name)}"

        result: dict[str, Any] = {
            "filename": resolved_path.name,
            "path": str(resolved_path),
            "size_bytes": st.st_size,
            "mime_type": mime or "application/octet-stream",
            "download_url": download_url,
            "download_url_expires_in_secs": expires_in,
        }
        if include_text:
            raw_text = await asyncio.to_thread(extract_attachment_text, resolved_path)
            result["extracted_text"] = fence_untrusted_attachment_text(raw_text)
        if include_base64:
            if st.st_size > 2_000_000:
                result["base64_omitted_reason"] = (
                    "File exceeds 2 MB inline base64 limit; use download_url."
                )
            else:
                raw_bytes = await asyncio.to_thread(resolved_path.read_bytes)
                result["content_base64"] = base64.b64encode(raw_bytes).decode("ascii")
        return result

    @mcp.tool(
        name="list_personal_contacts",
        description=(
            "List personal contacts used for warm inbound call greetings and call/SMS "
            "notification labelling, merging seeded `profile.yaml` contacts, owner-confirmed "
            "MCP contacts, and auto-learned non-business callers (including whether they have "
            "spoken with the assistant yet)."
        ),
    )
    async def list_personal_contacts() -> dict[str, Any]:
        """Return all seeded, owner-confirmed, and auto-learned personal contacts."""
        if resolved_forwarder is not None:
            forwarded = await resolved_forwarder.call_tool("list_personal_contacts", {})
            return forwarded if isinstance(forwarded, dict) else {"contacts": forwarded}
        from unhold.channels.voice.inbound import list_personal_contacts_merged

        contacts = list_personal_contacts_merged(resolved_settings)
        return {"contacts": contacts, "count": len(contacts)}

    @mcp.tool(
        name="manage_personal_contact",
        description=(
            "Seed or update an owner-confirmed personal contact (name, phone, relationship, "
            "shared household flag, notes) or delete a learned/confirmed entry. Confirmed "
            "relationships enable warm, familiar greetings after the first call while NEVER "
            "granting extra PII or business Case trust."
        ),
    )
    async def manage_personal_contact(
        action: Literal["upsert", "delete"],
        phone: str,
        name: str = "",
        relationship: str = "",
        shared: bool = False,
        notes: str = "",
        has_met: bool | None = None,
        clear_history: bool = False,
    ) -> dict[str, Any]:
        """Add/update an owner-confirmed personal contact or delete one from the local store."""
        if resolved_forwarder is not None:
            args: dict[str, Any] = {
                "action": action,
                "phone": phone,
                "name": name,
                "relationship": relationship,
                "shared": shared,
                "notes": notes,
                "clear_history": clear_history,
            }
            if has_met is not None:
                args["has_met"] = has_met
            forwarded = await resolved_forwarder.call_tool("manage_personal_contact", args)
            return forwarded if isinstance(forwarded, dict) else {"result": forwarded}

        from unhold.channels.sms_webhook import normalize_phone_number
        from unhold.channels.voice.inbound import PersonalContactsStore

        region = getattr(resolved_settings, "default_region", "") or ""
        norm_phone = normalize_phone_number(phone, default_region=region)
        if not norm_phone:
            raise ToolError(f"Could not normalize phone number: {phone!r}")
        store_path = getattr(resolved_settings, "personal_contacts_file", "")
        if not store_path:
            raise ToolError("PERSONAL_CONTACTS_FILE is not configured.")
        store = PersonalContactsStore(store_path)

        if action == "delete":
            removed = store.delete(norm_phone)
            return {
                "deleted": removed,
                "phone": norm_phone,
                "note": (
                    "Removed from personal_contacts.json. If this number is also listed in "
                    "profile.yaml, remove it there too to stop it from appearing."
                    if removed
                    else "No entry found in personal_contacts.json for this number."
                ),
            }

        try:
            saved = store.upsert_confirmed(
                norm_phone,
                name=name,
                relationship=relationship,
                notes=notes,
                shared=shared,
                has_met=has_met,
                clear_history=clear_history,
            )
        except (ValueError, RuntimeError) as exc:
            raise ToolError(str(exc)) from exc
        return {"saved": True, "contact": saved}

    return mcp
