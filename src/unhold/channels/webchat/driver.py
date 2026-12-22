"""Playwright-backed Webchat channel driver with zero-token MutationObserver queue waiting."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from loguru import logger
from openai import AsyncOpenAI

from unhold.channels.base import ChannelDriver
from unhold.channels.payment_guard import detect_payment_screen
from unhold.channels.webchat.adapters import (
    ChatSurface,
    _try_click_launcher,
    attach_mutation_observer,
    click_quick_reply_in_surface,
    detect_and_fill_prechat_form,
    detect_captcha_or_bot_gate,
    detect_waf_block,
    discover_chat_surface,
    send_message_in_surface,
)
from unhold.channels.webchat.handoff import (
    WebchatHandoffGateway,
    XvfbDisplay,
    resolve_display_env,
)
from unhold.channels.webchat.prompts import (
    WEBCHAT_TOOLS,
    build_webchat_system_instructions,
)
from unhold.config import Settings, get_settings
from unhold.core.llm_compat import create_tool_completion
from unhold.core.loop_detector import (
    classify_hold_utterance_heuristic,
    is_inactivity_prompt,
    is_mid_call_hold_request,
)
from unhold.core.models import TERMINAL_STATES, ChannelType, SessionState
from unhold.core.profile import enrich_brief_from_profile
from unhold.core.safety import (
    DEFAULT_MAX_WEBCHAT_ATTACHMENT_BYTES,
    SafetyError,
    is_disallowed_ip,
    resolve_allowed_attachments,
    validate_attachment_paths,
    validate_https_url,
)
from unhold.core.text_style import sanitize_written_text

if TYPE_CHECKING:
    from unhold.core.session_manager import ManagedSession


_DEFAULT_INACTIVITY_REPLY = "Yes, I'm still here, thank you!"
_LIVE_INSTRUCTION_MARKER_RE = re.compile(r"\[\s*LIVE USER INSTRUCTION", re.IGNORECASE)
_ACTIVE_USER_DATA_DIRS: set[str] = set()
_BROWSER_PROFILE_LOCKS: dict[str, asyncio.Lock] = {}
_BROWSER_PROFILE_HOLDERS: dict[str, str] = {}


@contextlib.asynccontextmanager
async def acquire_browser_profile(
    profile_dir: str,
    session: ManagedSession,
    stop_event: asyncio.Event,
) -> Any:
    """Serialize access to a persistent Chromium `user_data_dir` via a shared FIFO queue.

    If another `portal` or `webchat` session currently holds `profile_dir`, transitions
    `session` into `WAITING_IN_QUEUE` (without starting Xvfb or crashing) and yields as soon
    as the previous browser session finishes. Exits immediately if `stop_event` is set.
    """
    lock = _BROWSER_PROFILE_LOCKS.setdefault(profile_dir, asyncio.Lock())
    acquired = False
    if lock.locked() or profile_dir in _ACTIVE_USER_DATA_DIRS:
        holder = _BROWSER_PROFILE_HOLDERS.get(profile_dir) or "another active browser session"
        msg = (
            f"Queued for browser profile (waiting on {holder}); "
            "will launch automatically once free."
        )
        session.record_action("browser_profile_queued", msg)
        session.set_state(SessionState.WAITING_IN_QUEUE, detail=msg)
        logger.info(
            f"[BrowserQueue] Session {session.status.session_id} ({session.brief.company_name}) "
            f"waiting on {holder} for profile {profile_dir}"
        )

    acq_task = asyncio.create_task(lock.acquire())
    stop_task = asyncio.create_task(stop_event.wait())
    try:
        done, pending = await asyncio.wait(
            {acq_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for p in pending:
            p.cancel()
        if acq_task in done and not acq_task.cancelled():
            acquired = True
        else:
            with contextlib.suppress(asyncio.CancelledError):
                await acq_task
            if lock.locked() and acq_task.done() and not acq_task.cancelled():
                lock.release()
            raise asyncio.CancelledError("Cancelled while waiting in browser profile queue")
    except BaseException:
        if not acq_task.done():
            acq_task.cancel()
        if not stop_task.done():
            stop_task.cancel()
        if acquired:
            lock.release()
        raise

    while profile_dir in _ACTIVE_USER_DATA_DIRS and not stop_event.is_set():
        await asyncio.sleep(0.1)
    if stop_event.is_set():
        lock.release()
        raise asyncio.CancelledError("Cancelled before browser launch")

    _ACTIVE_USER_DATA_DIRS.add(profile_dir)
    _BROWSER_PROFILE_HOLDERS[profile_dir] = (
        f"{session.brief.company_name} ({session.status.session_id})"
    )
    try:
        yield profile_dir
    finally:
        _ACTIVE_USER_DATA_DIRS.discard(profile_dir)
        _BROWSER_PROFILE_HOLDERS.pop(profile_dir, None)
        lock.release()


_FACT_KEY_ALIASES: dict[str, str] = {
    "e-mail": "email",
    "email": "email",
    "email address": "email",
    "dob": "date_of_birth",
    "date of birth": "date_of_birth",
    "birth date": "date_of_birth",
    "name": "full_name",
    "full name": "full_name",
    "phone": "mobile_phone",
    "mobile": "mobile_phone",
    "phone number": "mobile_phone",
    "account": "account_number",
    "account number": "account_number",
    "customer id": "customer_id",
    "member number": "member_number",
    "postcode": "postcode",
    "zip": "zip",
    "address": "address",
}


def _parse_user_facts_instruction(text: str) -> dict[str, str]:
    """Extract `key: value` or `key=value` facts from a live user instruction."""
    parsed: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("-*•").strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z][A-Za-z0-9 _/-]{0,40})\s*[:=]\s*(.+)$", line)
        if not match:
            continue
        raw_key = re.sub(r"\s+", " ", match.group(1).strip().lower())
        val = match.group(2).strip()
        if not val:
            continue
        norm_key = _FACT_KEY_ALIASES.get(raw_key, raw_key.replace(" ", "_").replace("-", "_"))
        parsed[norm_key] = val
    return parsed


def _trim_messages(
    messages: list[dict[str, Any]], *, max_messages: int = 50
) -> list[dict[str, Any]]:
    """Keep system prompt + recent messages without splitting assistant(tool_calls)/tool pairs."""
    if len(messages) <= max_messages + 1:
        return list(messages)
    head = messages[0]
    tail = messages[1:]
    start_idx = max(0, len(tail) - max_messages)
    while start_idx < len(tail) and tail[start_idx].get("role") == "tool":
        start_idx += 1
    return [head, *tail[start_idx:]]


@dataclass
class _WebchatRuntime:
    """Mutable per-session Playwright & event-loop runtime state."""

    event_queue: asyncio.Queue[dict[str, Any]] = field(default_factory=asyncio.Queue)
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    surface: ChatSurface | None = None
    llm_client: Any | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_quick_replies: list[str] = field(default_factory=list)
    display: str = ""


class WebchatChannelDriver(ChannelDriver):
    """Autonomous Webchat ChannelDriver powered by Playwright Chromium + OpenAI Chat Completions."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_client: Any | None = None,
        ambiguous_classifier: Callable[[str], Awaitable[str]] | None = None,
        inactivity_reply_text: str = _DEFAULT_INACTIVITY_REPLY,
        debounce_seconds: float = 0.35,
        widget_discovery_timeout: float = 12.0,
        stop_before_human: bool = False,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_client = llm_client
        self._ambiguous_classifier = ambiguous_classifier
        self._inactivity_reply_text = inactivity_reply_text
        self._debounce_seconds = debounce_seconds
        self._widget_discovery_timeout = widget_discovery_timeout
        self._stop_before_human = stop_before_human

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.WEBCHAT

    def _get_llm_client(self, runtime: _WebchatRuntime | None = None) -> Any:
        if self._llm_client is not None:
            return self._llm_client
        if runtime is not None:
            if runtime.llm_client is None:
                if not self._settings.openai_api_key:
                    raise RuntimeError("OPENAI_API_KEY is required for WebchatChannelDriver.")
                runtime.llm_client = AsyncOpenAI(
                    api_key=self._settings.openai_api_key,
                    timeout=30.0,
                )
            return runtime.llm_client
        if not self._settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required for WebchatChannelDriver.")
        self._llm_client = AsyncOpenAI(api_key=self._settings.openai_api_key, timeout=30.0)
        return self._llm_client

    async def start_session(self, session: ManagedSession) -> None:
        """Launch a headless/persistent Chromium browser and start the webchat event loop."""
        runtime = _WebchatRuntime(
            messages=[
                {
                    "role": "system",
                    "content": build_webchat_system_instructions(session.brief),
                }
            ]
        )
        session.driver_context["webchat_runtime"] = runtime
        session.driver_context["carrier"] = "playwright_webchat"
        session.set_state(SessionState.CONNECTING, detail=f"Opening {session.brief.target}")

        runtime.task = asyncio.create_task(
            self._run_session_loop(session, runtime),
            name=f"webchat-{session.status.session_id}",
        )

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        """Inject a live user instruction, direct chat message, or state override."""
        runtime: _WebchatRuntime | None = session.driver_context.get("webchat_runtime")
        if runtime is None:
            raise ValueError(f"Webchat session {session.status.session_id!r} is not active.")

        payload = action_payload or {}
        if payload.get("force_state"):
            target_state = SessionState(str(payload["force_state"]).strip().lower())
            session.set_state(target_state, detail="Forced via send_session_instruction")

        added_attachments: list[str] = []
        if payload.get("attachments"):
            validated = validate_attachment_paths(
                list(payload["attachments"]),
                max_bytes=DEFAULT_MAX_WEBCHAT_ATTACHMENT_BYTES,
            )
            for p in validated:
                if p not in session.brief.attachments:
                    session.brief.attachments.append(p)
                added_attachments.append(Path(p).name)

        cleaned = instruction.strip()
        if cleaned or added_attachments:
            attach_note = (
                f" [NEW AUTHORIZED ATTACHMENTS AVAILABLE TO UPLOAD: {', '.join(added_attachments)}]"
                if added_attachments
                else ""
            )
            text = f"{cleaned}{attach_note}".strip()
            await runtime.event_queue.put({"type": "user_instruction", "text": text})
            return "Instruction queued for active webchat session."

        return "State updated."

    async def end_session(
        self,
        session: ManagedSession,
        reason: str = "User requested termination",
    ) -> None:
        """Stop the webchat loop and close the Playwright browser cleanly."""
        runtime: _WebchatRuntime | None = session.driver_context.get("webchat_runtime")
        if runtime is None:
            return

        runtime.stop_event.set()
        await runtime.event_queue.put({"type": "shutdown", "reason": reason})

        task = runtime.task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(task, timeout=10.0)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def _run_session_loop(
        self,
        session: ManagedSession,
        runtime: _WebchatRuntime,
    ) -> None:
        """Main async lifecycle for a single Playwright webchat session."""
        from playwright.async_api import async_playwright

        playwright = None
        browser = None
        context = None
        xvfb: XvfbDisplay | None = None
        acquired_user_data_dir = ""
        profile_stack = contextlib.AsyncExitStack()

        max_hold_secs = max(60.0, float(session.brief.max_hold_minutes) * 60.0)
        loop = asyncio.get_running_loop()

        try:
            if self._settings.webchat_user_data_dir:
                resolved_dir = str(
                    Path(self._settings.webchat_user_data_dir).expanduser().resolve()
                )
                acquired_user_data_dir = await profile_stack.enter_async_context(
                    acquire_browser_profile(resolved_dir, session, runtime.stop_event)
                )
            # Start deadline AFTER acquiring the browser profile lock so queue wait doesn't eat session time
            session_deadline = loop.time() + max_hold_secs

            launch_kwargs: dict[str, Any] = {"headless": self._settings.webchat_headless}
            if not self._settings.webchat_headless:
                existing_disp = os.environ.get("DISPLAY", "").strip()
                if existing_disp:
                    runtime.display = existing_disp
                else:
                    xvfb = XvfbDisplay()
                    runtime.display = await xvfb.start()
                    launch_kwargs["env"] = resolve_display_env(runtime.display)

            playwright = await async_playwright().start()
            if self._settings.webchat_user_data_dir:
                context = await playwright.chromium.launch_persistent_context(
                    user_data_dir=acquired_user_data_dir,
                    **launch_kwargs,
                )
                page = context.pages[0] if context.pages else await context.new_page()
            else:
                browser = await playwright.chromium.launch(**launch_kwargs)
                context = await browser.new_context()
                page = await context.new_page()

            async def _on_dom_event(payload: dict[str, Any]) -> None:
                if isinstance(payload, dict) and not runtime.stop_event.is_set():
                    await runtime.event_queue.put(payload)

            async def _ssrf_route_guard(route: Any) -> None:
                request = route.request
                if not request.is_navigation_request():
                    await route.continue_()
                    return
                req_url = str(request.url or "")
                if req_url.startswith(("about:blank", "about:srcdoc")):
                    await route.continue_()
                    return
                try:
                    validate_https_url(
                        req_url,
                        allow_local_http=self._settings.webchat_allow_local_http,
                    )
                except SafetyError as exc:
                    logger.warning(f"[Webchat] Blocked unsafe navigation to {req_url!r}: {exc}")
                    await route.abort("blockedbyclient")
                    return

                parsed_req = urlparse(req_url)
                hostname = (parsed_req.hostname or "").lower().rstrip(".")
                if not (
                    self._settings.webchat_allow_local_http
                    and hostname in {"127.0.0.1", "localhost", "::1"}
                ):
                    try:
                        addr_infos = await asyncio.to_thread(socket.getaddrinfo, hostname, None)
                    except OSError:
                        addr_infos = []
                    for info in addr_infos:
                        resolved_ip = str(info[4][0]).split("%", 1)[0]
                        try:
                            if is_disallowed_ip(resolved_ip):
                                logger.warning(
                                    f"[Webchat] Blocked SSRF redirect to private/internal IP "
                                    f"{resolved_ip} ({req_url!r})"
                                )
                                await route.abort("blockedbyclient")
                                return
                        except ValueError:
                            continue

                await route.continue_()

            await page.route("**/*", _ssrf_route_guard)
            await page.expose_function("__serviceSeekerOnEvent", _on_dom_event)
            try:
                await page.goto(session.brief.target, wait_until="domcontentloaded", timeout=30000)
            except Exception as nav_exc:
                err_str = str(nav_exc)
                if "ERR_HTTP2_PROTOCOL_ERROR" in err_str or "ERR_CONNECTION_RESET" in err_str:
                    msg = (
                        f"Blocked at network/WAF edge while opening {session.brief.target} "
                        f"({err_str.splitlines()[0]}). This site likely blocks automated headless "
                        "browsers; consider using channel='voice' instead."
                    )
                    session.record_action("waf_blocked", msg)
                    session.status.error_message = msg
                    session.set_state(SessionState.FAILED, detail=msg)
                    return
                raise

            waf_reason = await detect_waf_block(page)
            if waf_reason:
                if self._settings.webchat_handoff_enabled and runtime.display:
                    resumed = await self._handle_captcha_block(
                        session,
                        runtime,
                        page,
                        waf_reason,
                        deadline=session_deadline,
                    )
                    if not resumed:
                        return
                else:
                    msg = (
                        f"{waf_reason} at {session.brief.target}. This site blocks automated "
                        "headless browsers; consider using channel='voice' instead."
                    )
                    session.record_action("waf_blocked", waf_reason)
                    session.status.error_message = msg
                    session.set_state(SessionState.FAILED, detail=msg)
                    return

            captcha_reason = await detect_captcha_or_bot_gate(page)
            if captcha_reason:
                resumed = await self._handle_captcha_block(
                    session,
                    runtime,
                    page,
                    captcha_reason,
                    deadline=session_deadline,
                )
                if not resumed:
                    return

            surface = await self._wait_for_chat_surface(
                page,
                session,
                runtime,
                session_deadline=session_deadline,
            )
            if surface is None:
                if session.status.state not in TERMINAL_STATES and (
                    session.status.state != SessionState.NEEDS_USER_INPUT
                ):
                    msg = f"Could not locate a webchat widget at {session.brief.target}"
                    session.status.error_message = msg
                    session.set_state(SessionState.FAILED, detail=msg)
                return

            runtime.surface = surface
            session.record_action(
                "widget_connected",
                f"Connected via {surface.adapter_name} adapter",
            )

            initial_messages, initial_quick_replies = await attach_mutation_observer(surface)

            saw_any_event = bool(initial_messages or initial_quick_replies)
            connected_at = loop.time()
            proactive_opening_sent = False

            for msg in initial_messages:
                await runtime.event_queue.put(msg)
            if initial_quick_replies:
                await runtime.event_queue.put(
                    {"type": "quick_replies", "options": initial_quick_replies}
                )

            session.set_state(
                SessionState.NAVIGATING_AUTOMATION,
                detail=f"Webchat ready ({surface.adapter_name})",
            )

            while not runtime.stop_event.is_set() and session.status.state not in TERMINAL_STATES:
                if loop.time() > session_deadline:
                    session.status.error_message = (
                        f"Exceeded max_hold_minutes ({session.brief.max_hold_minutes}m)."
                    )
                    session.set_state(SessionState.FAILED, detail="Max session duration exceeded")
                    break

                try:
                    first_event = await asyncio.wait_for(runtime.event_queue.get(), timeout=2.0)
                except TimeoutError:
                    if (
                        not saw_any_event
                        and not proactive_opening_sent
                        and (loop.time() - connected_at) >= 4.0
                    ):
                        proactive_opening_sent = True
                        await runtime.event_queue.put(
                            {
                                "type": "message",
                                "sender": "system",
                                "text": (
                                    "[Chat widget opened with an active input box and no initial "
                                    "greeting. Send a brief opening message to start.]"
                                ),
                            }
                        )
                        continue
                    # Periodic CAPTCHA or payment-screen check
                    payment_reason = await detect_payment_screen(page)
                    if payment_reason and session.status.state != SessionState.NEEDS_USER_INPUT:
                        session.record_action("payment_handoff_paused", payment_reason)
                        resumed = await self._handle_captcha_block(
                            session,
                            runtime,
                            page,
                            (
                                f"Payment screen reached ({payment_reason}). Enter your card "
                                "details in the browser, click Pay, and tap Done once confirmed."
                            ),
                            deadline=session_deadline,
                        )
                        if not resumed:
                            break
                        continue
                    captcha_reason = await detect_captcha_or_bot_gate(page)
                    if captcha_reason and session.status.state != SessionState.NEEDS_USER_INPUT:
                        resumed = await self._handle_captcha_block(
                            session,
                            runtime,
                            page,
                            captcha_reason,
                            deadline=session_deadline,
                        )
                        if not resumed:
                            break
                    continue

                if first_event.get("type") == "shutdown":
                    break
                saw_any_event = True

                batch = [first_event]
                if first_event.get("type") in ("message", "quick_replies"):
                    batch.extend(await self._drain_debounced_events(runtime))

                await self._process_event_batch(session, runtime, surface, batch)

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(f"[Webchat] Session {session.status.session_id} failed: {exc}")
            session.status.error_message = str(exc)
            if session.status.state not in TERMINAL_STATES:
                session.set_state(SessionState.FAILED, detail=str(exc))
        finally:
            if runtime.llm_client is not None:
                with contextlib.suppress(Exception):
                    await runtime.llm_client.close()
                runtime.llm_client = None
            with contextlib.suppress(Exception):
                if context is not None:
                    await context.close()
            with contextlib.suppress(Exception):
                if browser is not None:
                    await browser.close()
            with contextlib.suppress(Exception):
                if playwright is not None:
                    await playwright.stop()
            if xvfb is not None:
                with contextlib.suppress(Exception):
                    await xvfb.stop()
            await profile_stack.aclose()

    async def _wait_for_chat_surface(
        self,
        page: Any,
        session: ManagedSession,
        runtime: _WebchatRuntime,
        *,
        session_deadline: float,
    ) -> ChatSurface | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._widget_discovery_timeout
        launcher_clicked = False
        launcher_clicked_at = 0.0
        launcher_retried = False
        child_launcher_clicked = False
        prechat_submitted = False

        while loop.time() < deadline and not runtime.stop_event.is_set():
            captcha_reason = await detect_captcha_or_bot_gate(page)
            if captcha_reason:
                resumed = await self._handle_captcha_block(
                    session,
                    runtime,
                    page,
                    captcha_reason,
                    deadline=session_deadline,
                )
                if not resumed:
                    return None
                deadline = loop.time() + self._widget_discovery_timeout
                continue

            if not prechat_submitted:
                prechat = await detect_and_fill_prechat_form(page, session.brief)
                if prechat.status == "missing_fields":
                    missing_str = ", ".join(prechat.missing_labels)
                    question = (
                        f"Pre-chat verification form requires: {missing_str}. "
                        "Please update ~/.config/unhold/profile.yaml or provide these "
                        "details to continue."
                    )
                    session.status.pending_question = question
                    session.record_action("prechat_missing_fields", missing_str)
                    session.set_state(SessionState.NEEDS_USER_INPUT, detail=question)

                    resumed_prechat = False
                    while (
                        not runtime.stop_event.is_set()
                        and session.status.state not in TERMINAL_STATES
                    ):
                        if loop.time() > session_deadline:
                            session.status.error_message = (
                                f"Exceeded max_hold_minutes ({session.brief.max_hold_minutes}m)."
                            )
                            session.set_state(
                                SessionState.FAILED,
                                detail="Max session duration exceeded while awaiting pre-chat input",
                            )
                            return None
                        try:
                            evt = await asyncio.wait_for(runtime.event_queue.get(), timeout=1.0)
                        except TimeoutError:
                            continue
                        evt_type = evt.get("type")
                        if evt_type == "shutdown":
                            return None
                        if evt_type == "user_instruction":
                            instr_text = str(evt.get("text") or "").strip()
                            parsed_facts = _parse_user_facts_instruction(instr_text)
                            if parsed_facts:
                                merged = dict(session.brief.context_facts)
                                merged.update(parsed_facts)
                                session.brief = session.brief.model_copy(
                                    update={"context_facts": merged}
                                )
                            if self._settings.profile_path:
                                session.brief = enrich_brief_from_profile(
                                    session.brief,
                                    profile_path=self._settings.profile_path,
                                )
                            session.status.pending_question = None
                            session.set_state(
                                SessionState.CONNECTING,
                                detail="Retrying pre-chat form with updated details",
                            )
                            deadline = loop.time() + self._widget_discovery_timeout
                            resumed_prechat = True
                            break
                    if not resumed_prechat:
                        return None
                    continue

                if prechat.status == "submitted":
                    prechat_submitted = True
                    session.record_action(
                        "prechat_form_submitted",
                        f"Filled fields: {', '.join(prechat.filled_fields.keys())}",
                    )
                    await page.wait_for_timeout(1500)
                    continue

            surface = await discover_chat_surface(page, allow_click_launcher=False)
            if surface is not None:
                return surface

            if not launcher_clicked:
                clicked = await _try_click_launcher(page)
                if clicked:
                    launcher_clicked = True
                    launcher_clicked_at = loop.time()
                    # Give slow-booting iframes (e.g. Salesforce Embedded Messaging) time to mount
                    deadline = max(deadline, loop.time() + 12.0)
                    await page.wait_for_timeout(1200)
                    continue
            elif (
                not child_launcher_clicked
                and launcher_clicked_at > 0
                and (loop.time() - launcher_clicked_at) >= 3.0
            ):
                # Some widgets (e.g. Sprinklr) open a menu-first iframe with a "Start chat" button
                child_launcher_clicked = True
                if await _try_click_launcher(page, child_frames_only=True):
                    deadline = max(deadline, loop.time() + 10.0)
                    await page.wait_for_timeout(1200)
                    continue
            elif (
                not launcher_retried
                and launcher_clicked_at > 0
                and (loop.time() - launcher_clicked_at) >= 5.0
            ):
                # Some SPAs render the launcher button before attaching its JS click handler
                launcher_retried = True
                if await _try_click_launcher(page):
                    deadline = max(deadline, loop.time() + 10.0)
                    await page.wait_for_timeout(1200)
                    continue

            await asyncio.sleep(0.5)
        return None

    async def _handle_captcha_block(
        self,
        session: ManagedSession,
        runtime: _WebchatRuntime,
        page: Any,
        reason: str,
        *,
        deadline: float,
    ) -> bool:
        gateway: WebchatHandoffGateway | None = None
        handoff_url = ""
        if self._settings.webchat_handoff_enabled and runtime.display:
            try:
                gateway = WebchatHandoffGateway(
                    display=runtime.display,
                    company_name=session.brief.company_name,
                    reason=reason,
                    public_base_url=self._settings.webchat_handoff_base_url,
                    ssh_host=self._settings.webchat_handoff_ssh_host,
                    gateway_host=self._settings.webchat_handoff_host,
                    gateway_port=self._settings.webchat_handoff_port,
                )
                handoff_url = await gateway.start()
                session.record_action("browser_handoff_started", handoff_url)
            except Exception as exc:
                logger.warning(f"[WebchatHandoff] Could not start noVNC handoff gateway: {exc}")
                gateway = None

        if handoff_url:
            question = (
                f"Human verification needed ({reason}). "
                f"Open browser to complete it, then tap Done: {handoff_url}"
            )
        else:
            question = (
                f"Blocked by anti-bot / human verification gate ({reason}). "
                "Unhold will never bypass CAPTCHAs. Please complete verification "
                "manually or end the session."
            )
        session.status.pending_question = question
        session.record_action("captcha_blocked", reason)
        session.set_state(SessionState.NEEDS_USER_INPUT, detail=reason)
        logger.warning(f"[Webchat] {session.status.session_id}: {question}")

        loop = asyncio.get_running_loop()
        handoff_deadline = min(
            deadline,
            loop.time() + max(30.0, float(self._settings.webchat_handoff_timeout_secs)),
        )
        try:
            while not runtime.stop_event.is_set() and session.status.state not in TERMINAL_STATES:
                if loop.time() > handoff_deadline:
                    session.status.error_message = (
                        "Timed out waiting for human verification handoff."
                    )
                    session.set_state(
                        SessionState.FAILED,
                        detail="Timed out waiting for human verification",
                    )
                    return False

                user_resumed = False
                if gateway is not None and gateway.resume_event.is_set():
                    gateway.resume_event.clear()
                    user_resumed = True
                else:
                    try:
                        evt = await asyncio.wait_for(runtime.event_queue.get(), timeout=0.5)
                    except TimeoutError:
                        continue
                    evt_type = evt.get("type")
                    if evt_type == "shutdown":
                        return False
                    if evt_type == "user_instruction":
                        user_resumed = True

                if user_resumed:
                    still_captcha = await detect_captcha_or_bot_gate(page)
                    still_waf = await detect_waf_block(page)
                    still_blocked = still_captcha or still_waf
                    if still_blocked is None:
                        session.status.pending_question = None
                        session.record_action("captcha_cleared", "Verification gate cleared")
                        session.set_state(
                            SessionState.CONNECTING,
                            detail="Resuming after human verification",
                        )
                        return True
                    session.record_action("captcha_still_present", still_blocked)
            return False
        finally:
            if gateway is not None:
                await gateway.stop()

    async def _drain_debounced_events(
        self,
        runtime: _WebchatRuntime,
    ) -> list[dict[str, Any]]:
        """Collect rapid consecutive DOM events within a short debounce window."""
        extra: list[dict[str, Any]] = []
        deadline = asyncio.get_running_loop().time() + self._debounce_seconds
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                evt = await asyncio.wait_for(runtime.event_queue.get(), timeout=remaining)
            except TimeoutError:
                break
            extra.append(evt)
            if evt.get("type") in ("shutdown", "user_instruction"):
                break
        return extra

    async def _process_event_batch(
        self,
        session: ManagedSession,
        runtime: _WebchatRuntime,
        surface: ChatSurface,
        batch: list[dict[str, Any]],
    ) -> None:
        user_instructions: list[str] = []
        remote_messages: list[tuple[str, str]] = []
        quick_replies: list[str] = []

        for evt in batch:
            evt_type = evt.get("type")
            if evt_type == "shutdown":
                runtime.stop_event.set()
                return
            if evt_type == "user_instruction":
                text = str(evt.get("text", "")).strip()
                if text:
                    user_instructions.append(text)
            elif evt_type == "message":
                text = str(evt.get("text", "")).strip()
                sender = str(evt.get("sender", "remote")).strip().lower()
                if text:
                    remote_messages.append((sender, text))
            elif evt_type == "quick_replies":
                opts = [str(o).strip() for o in (evt.get("options") or []) if str(o).strip()]
                if opts:
                    quick_replies = opts
                    runtime.last_quick_replies = opts

        # 1. Handle live user instructions first
        caller_label = session.brief.caller_name.strip() or "the customer"
        if user_instructions:
            if session.status.state == SessionState.NEEDS_USER_INPUT:
                session.status.pending_question = None
                session.set_state(
                    SessionState.IN_CONVERSATION,
                    detail="Resumed with live user instruction",
                )
            joined_instr = "\n".join(user_instructions)
            runtime.messages.append(
                {
                    "role": "developer",
                    "content": (
                        f"[LIVE USER INSTRUCTION from {caller_label}]: "
                        f"{joined_instr}\n"
                        "Remember: respond to the remote support representative in the chat, "
                        f"NOT to {caller_label}."
                    ),
                }
            )
            await self._invoke_llm_turn(session, runtime, surface)

        if not remote_messages and not quick_replies:
            return

        combined_text = "\n".join(text for _, text in remote_messages)
        senders = {sender for sender, _ in remote_messages}

        # 2. Zero-token queue waiting gate
        if session.status.state == SessionState.WAITING_IN_QUEUE and combined_text:
            if is_inactivity_prompt(combined_text):
                session.add_transcript("remote_automation", combined_text)
                await send_message_in_surface(surface, self._inactivity_reply_text)
                session.add_transcript("agent", self._inactivity_reply_text)
                session.record_action("inactivity_keepalive", combined_text)
                logger.info(
                    f"[Webchat] {session.status.session_id}: Auto-replied to inactivity prompt"
                )
                return

            classification = classify_hold_utterance_heuristic(
                combined_text,
                session.loop_detector,
            )
            if classification == "hold_announcement" and not quick_replies:
                session.record_hold_filtered(combined_text)
                logger.debug(
                    f"[Webchat] {session.status.session_id}: Filtered queue update at $0 cost: "
                    f"{combined_text!r}"
                )
                return

            if is_mid_call_hold_request(combined_text) and classification != "human_agent":
                session.record_hold_filtered(combined_text)
                return

            if classification == "ambiguous" and "agent" not in senders and not quick_replies:
                verdict = ""
                if self._ambiguous_classifier is not None:
                    with contextlib.suppress(Exception):
                        verdict = await asyncio.wait_for(
                            self._ambiguous_classifier(combined_text),
                            timeout=3.0,
                        )
                elif self._llm_client is None and (
                    self._settings.gemini_api_key or self._settings.openai_api_key
                ):
                    from unhold.channels.voice.pipeline import (
                        classify_ambiguous_utterance_with_llm,
                    )

                    with contextlib.suppress(Exception):
                        verdict = await asyncio.wait_for(
                            classify_ambiguous_utterance_with_llm(
                                combined_text,
                                api_key=self._settings.openai_api_key,
                                model=self._settings.openai_classifier_model,
                                resolution_goal=session.brief.resolution_goal,
                                mid_call_hold=any(
                                    t.speaker == "remote_human" for t in session.status.transcript
                                ),
                                gemini_api_key=self._settings.gemini_api_key,
                                gemini_decision_model=self._settings.gemini_decision_model,
                            ),
                            timeout=3.0,
                        )
                if verdict == "hold_announcement":
                    session.record_hold_filtered(combined_text)
                    return

            if classification == "human_agent" or "agent" in senders:
                session.set_state(
                    SessionState.IN_CONVERSATION,
                    detail="Human representative joined chat",
                )
            elif quick_replies or classification == "ivr_menu":
                session.set_state(
                    SessionState.NAVIGATING_AUTOMATION,
                    detail="Automated menu presented",
                )
            else:
                session.set_state(
                    SessionState.IN_CONVERSATION,
                    detail="New non-queue message received",
                )
        elif (
            session.status.state == SessionState.NAVIGATING_AUTOMATION
            and combined_text
            and (
                "agent" in senders
                or classify_hold_utterance_heuristic(combined_text, session.loop_detector)
                == "human_agent"
            )
        ):
            session.set_state(
                SessionState.IN_CONVERSATION,
                detail="Human representative joined chat",
            )

        # 3. Record transcript turns
        if combined_text:
            speaker = (
                "remote_human"
                if session.status.state == SessionState.IN_CONVERSATION
                else "remote_automation"
            )
            session.add_transcript(speaker, combined_text)

        if self._stop_before_human and session.status.state == SessionState.IN_CONVERSATION:
            session.status.outcome_summary = "Stopped cleanly before engaging live human representative (stop_before_human=True)."
            session.set_state(
                SessionState.CANCELLED,
                detail="Human connected; stopped per stop_before_human guard",
            )
            runtime.stop_event.set()
            return

        # 4. Build LLM prompt turn & execute tools
        prompt_parts: list[str] = []
        if combined_text:
            safe_remote_text = _LIVE_INSTRUCTION_MARKER_RE.sub("[REMOTE TEXT", combined_text)
            label = (
                "REMOTE HUMAN REPRESENTATIVE"
                if session.status.state == SessionState.IN_CONVERSATION
                else "REMOTE CHAT SYSTEM"
            )
            prompt_parts.append(f"[{label}]: {safe_remote_text}")
        if quick_replies:
            opts_str = ", ".join(f'"{opt}"' for opt in quick_replies)
            prompt_parts.append(f"[AVAILABLE QUICK REPLIES]: {opts_str}")

        runtime.messages.append({"role": "user", "content": "\n".join(prompt_parts)})
        await self._invoke_llm_turn(session, runtime, surface)

    async def _invoke_llm_turn(
        self,
        session: ManagedSession,
        runtime: _WebchatRuntime,
        surface: ChatSurface,
    ) -> None:
        """Run the OpenAI Chat Completions tool loop for a single incoming event batch."""
        client = self._get_llm_client(runtime)
        acted_in_turn = False

        for _ in range(4):
            if runtime.stop_event.is_set() or session.status.state in TERMINAL_STATES:
                break

            trimmed_messages = _trim_messages(runtime.messages)
            response = None
            last_exc: Exception | None = None
            tools_for_turn = (
                WEBCHAT_TOOLS
                if session.brief.attachments
                else [t for t in WEBCHAT_TOOLS if t["function"]["name"] != "upload_attachment"]
            )
            for attempt in range(3):
                try:
                    response = await create_tool_completion(
                        client,
                        model=self._settings.webchat_model,
                        messages=trimmed_messages,
                        tools=tools_for_turn,
                        temperature=0.2,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        f"[Webchat] {session.status.session_id}: LLM call attempt {attempt + 1}/3 failed: {exc}"
                    )
                    if attempt < 2:
                        await asyncio.sleep(0.5 * (2**attempt))

            if response is None:
                session.record_action("llm_error", str(last_exc))
                return

            choice = response.choices[0]
            msg = choice.message

            tool_calls = list(getattr(msg, "tool_calls", None) or [])
            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ]
            runtime.messages.append(assistant_entry)

            if not tool_calls:
                # Fallback: if the model replied with plain text and hasn't acted yet, send it
                plain = (msg.content or "").strip()
                if (
                    plain
                    and not acted_in_turn
                    and session.status.state != SessionState.WAITING_IN_QUEUE
                ):
                    plain = sanitize_written_text(plain)
                    try:
                        await send_message_in_surface(surface, plain)
                        session.add_transcript("agent", plain)
                        session.record_action("chat_message_sent", plain)
                    except Exception as exc:
                        session.record_action("send_error", str(exc))
                break

            stop_loop = False
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                tool_result, should_stop = await self._execute_tool_call(
                    session, runtime, surface, name, args
                )
                acted_in_turn = True
                runtime.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    }
                )
                if should_stop:
                    stop_loop = True

            if stop_loop:
                break

    async def _execute_tool_call(
        self,
        session: ManagedSession,
        runtime: _WebchatRuntime,
        surface: ChatSurface,
        name: str,
        args: dict[str, Any],
    ) -> tuple[str, bool]:
        """Execute a single webchat tool call and return `(result_text, should_stop_turn)`."""
        if name == "send_chat_message":
            text = sanitize_written_text(str(args.get("text", "")).strip())
            if not text:
                return "Error: empty message text.", False
            try:
                await send_message_in_surface(surface, text)
            except Exception as exc:
                return f"Error: {exc}", False
            session.add_transcript("agent", text)
            session.record_action("chat_message_sent", text)
            return f"Sent chat message: {text}", True

        if name == "click_quick_reply":
            label = str(args.get("label", "")).strip()
            try:
                clicked = await click_quick_reply_in_surface(surface, label)
            except Exception as exc:
                return f"Error: {exc}", False
            session.add_transcript("agent", f"[Clicked quick reply: {clicked}]")
            session.record_action("quick_reply_clicked", clicked)
            return f"Clicked quick reply button: {clicked}", True

        if name == "upload_attachment":
            filename = str(args.get("filename", "")).strip()
            if not filename:
                return "Error: filename is required.", False
            try:
                resolved = resolve_allowed_attachments(
                    [filename],
                    session.brief.attachments,
                    max_bytes=DEFAULT_MAX_WEBCHAT_ATTACHMENT_BYTES,
                )
            except SafetyError as exc:
                return f"Blocked attachment upload: {exc}", False
            target_file = resolved[0]
            uploaded = await self._upload_file_to_surface(surface, target_file)
            if not uploaded:
                return (
                    "Could not find a file upload input in the chat widget. "
                    "Ask the representative how to send the file or pause for user input.",
                    False,
                )
            fname = Path(target_file).name
            session.add_transcript("agent", f"[Uploaded attachment: {fname}]")
            session.record_action("webchat_attachment_uploaded", fname)
            return f"Uploaded attachment: {fname}", True

        if name == "enter_queue_wait":
            reason = str(args.get("reason", "Waiting in queue")).strip()
            session.set_state(SessionState.WAITING_IN_QUEUE, detail=reason)
            return f"Entered zero-token queue wait mode: {reason}", True

        if name == "ask_user_for_input":
            question = str(args.get("question", "")).strip()
            session.status.pending_question = question
            session.set_state(SessionState.NEEDS_USER_INPUT, detail=question)
            return f"Paused for user input: {question}", True

        if name == "complete_session":
            outcome = str(args.get("outcome", "resolved")).strip().lower()
            summary = str(args.get("summary", "")).strip()
            session.status.outcome_summary = summary
            final_state = SessionState.RESOLVED if outcome == "resolved" else SessionState.FAILED
            session.set_state(final_state, detail=summary)
            runtime.stop_event.set()
            return f"Session marked as {final_state.value}: {summary}", True

        return f"Unknown tool: {name}", False

    @staticmethod
    async def _upload_file_to_surface(surface: ChatSurface, file_path: str) -> bool:
        """Upload an allowlisted local file into the chat surface's `<input type='file'>`."""
        frames_to_check: list[Any] = []
        if getattr(surface, "frame", None) is not None:
            frames_to_check.append(surface.frame)
        page = getattr(surface, "page", None)
        if page is not None:
            frames_to_check.append(page)
            for fr in getattr(page, "frames", []) or []:
                if fr not in frames_to_check:
                    frames_to_check.append(fr)

        for container in frames_to_check:
            try:
                loc = container.locator("input[type='file']").first
                if await loc.count() > 0:
                    await loc.set_input_files(file_path)
                    if page is not None and hasattr(page, "wait_for_timeout"):
                        await page.wait_for_timeout(1500)
                    return True
            except Exception:
                continue
        return False
