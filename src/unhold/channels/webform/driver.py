"""Playwright-backed public quote & booking WebformChannelDriver (DOM + Vision + iframes)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from openai import AsyncOpenAI

from unhold.channels.base import ChannelDriver
from unhold.channels.payment_guard import detect_payment_screen
from unhold.channels.webchat.adapters import (
    detect_captcha_or_bot_gate,
    detect_waf_block,
    dismiss_cookie_banner,
    install_context_ssrf_guard,
)
from unhold.channels.webchat.handoff import (
    WebchatHandoffGateway,
    XvfbDisplay,
    redact_handoff_url,
)
from unhold.channels.webform.prompts import (
    WEBFORM_TOOLS,
    build_webform_system_instructions,
)
from unhold.config import Settings, get_settings
from unhold.core.llm_compat import create_tool_completion
from unhold.core.models import TERMINAL_STATES, ChannelType, SessionState
from unhold.core.safety import (
    DEFAULT_MAX_WEBCHAT_ATTACHMENT_BYTES,
    SafetyError,
    validate_attachment_paths,
    validate_https_url,
)

if TYPE_CHECKING:
    from unhold.core.session_manager import ManagedSession

_MAX_WEBFORM_STEPS = 18
_MAX_TOTAL_PAUSE_SECS = 600.0

_PAYMENT_OR_BINDING_RE = re.compile(
    r"\b(?:pay(?:\s+now|\s+\$?\d+|\s+deposit)?|deposit\s+required|"
    r"confirm\s+(?:&|and)\s+pay|submit\s+payment|complete\s+purchase|"
    r"place\s+order|subscribe(?:\s+now)?|create\s+account|sign\s+up|register\s+account|"
    r"credit\s+card|card\s+number|cvv|stripe\s+checkout|checkout(?:\s+now)?|"
    r"charge\s+my\s+card|non-?refundable\s+deposit)\b",
    re.IGNORECASE,
)

_SENSITIVE_FIELD_RE = re.compile(
    r"\b(?:password|passwd|passcode|otp|one[- ]?time[- ]?code|verification\s*code|"
    r"2fa|mfa|totp|pin|credit\s*card|card\s*number|cardholder|cvv|cvc|security\s*code|"
    r"expir(?:y|ation)|bsb|iban|sort\s*code|routing\s*number|bank\s*account|"
    r"tfn|tax\s*file|ssn|nino|nhs|sin|medicare|passport)\b",
    re.IGNORECASE,
)

_VALIDATION_ERROR_RE = re.compile(
    r"\b(?:validation\s+error|invalid|required\s+field|please\s+enter|error:|must\s+be)\b",
    re.IGNORECASE,
)

_FINAL_SUBMIT_BUTTON_RE = re.compile(
    r"\b(?:submit|send\s+(?:request|enquiry|inquiry|message)|request\s+(?:a\s+)?quote|"
    r"confirm\s+booking|book\s+now|complete\s+booking|finish\s+booking)\b",
    re.IGNORECASE,
)

_CAPTCHA_IFRAME_RE = re.compile(
    r"(?:google\.com/recaptcha|recaptcha/api|g-recaptcha|hcaptcha\.com|h-captcha|"
    r"challenges\.cloudflare\.com|cf-turnstile|arkoselabs|geetest)",
    re.IGNORECASE,
)

_INDEX_FRAME_JS = """(framePrefix) => {
  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 1 && rect.height > 1;
  };

  const getLabel = (el) => {
    const aria = el.getAttribute('aria-label');
    if (aria && aria.trim()) return aria.trim();
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && lbl.innerText) return lbl.innerText.trim();
    }
    const parentLbl = el.closest('label');
    if (parentLbl && parentLbl.innerText) return parentLbl.innerText.trim();
    if (el.placeholder) return el.placeholder.trim();
    if (el.innerText && el.innerText.trim()) return el.innerText.trim();
    if (el.value && (el.type === 'submit' || el.type === 'button')) return String(el.value).trim();
    return el.getAttribute('name') || '';
  };

  const selector = [
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'button',
    'a[href]',
    '[role="button"]',
    '[role="radio"]',
    '[role="checkbox"]',
    '[role="option"]',
    '[role="gridcell"]'
  ].join(',');

  const nodes = Array.from(document.querySelectorAll(selector));
  const elements = [];
  let idx = 0;
  for (const el of nodes) {
    if (!isVisible(el)) continue;
    const tag = el.tagName.toLowerCase();
    // Skip plain navigation links in header/footer unless they look like booking actions
    if (tag === 'a' && el.closest('nav, footer')) continue;
    idx += 1;
    const wfId = `${framePrefix}_${idx}`;
    el.setAttribute('data-ss-wf', wfId);
    const info = {
      id: wfId,
      tag,
      type: (el.getAttribute('type') || '').toLowerCase(),
      role: (el.getAttribute('role') || '').toLowerCase(),
      name: el.getAttribute('name') || '',
      label: getLabel(el).replace(/\\s+/g, ' ').slice(0, 100),
      disabled: Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      required: Boolean(el.required || el.getAttribute('aria-required') === 'true'),
    };
    if (tag === 'input' && (info.type === 'checkbox' || info.type === 'radio')) {
      info.checked = Boolean(el.checked);
      info.value = el.value || '';
    } else if (tag === 'input' || tag === 'textarea') {
      info.value = String(el.value || '').slice(0, 120);
    } else if (tag === 'select') {
      info.value = el.value || '';
      info.options = Array.from(el.options || []).slice(0, 25).map((o) => ({
        value: o.value,
        text: (o.text || '').trim().slice(0, 60),
      }));
    }
    elements.push(info);
    if (elements.length >= 80) break;
  }

  const bodyText = (document.body ? document.body.innerText : '')
    .replace(/\\s+/g, ' ')
    .trim()
    .slice(0, 2200);
  return { elements, bodyText, url: window.location.href };
}"""


@dataclass
class _WebformRuntime:
    stop_event: asyncio.Event = field(default_factory=asyncio.Event)
    resume_queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[None] | None = None
    awaiting_binding_approval: bool = False
    owner_approved_binding: bool = False
    submitted_final: bool = False
    total_pause_secs: float = 0.0
    display: str = ""
    filled_fields_only: list[str] = field(default_factory=list)


class WebformChannelDriver(ChannelDriver):
    """Autonomous public quote & booking webform driver using Playwright + Vision + DOM."""

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.WEBFORM

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def start_session(self, session: ManagedSession) -> None:
        validate_https_url(
            session.brief.target,
            allow_local_http=self._settings.webchat_allow_local_http,
        )
        runtime = _WebformRuntime()
        session.driver_context["webform_runtime"] = runtime
        session.set_state(
            SessionState.CONNECTING,
            detail=f"Opening public webform {session.brief.target}",
        )
        runtime.task = asyncio.create_task(
            self._run_session(session, runtime),
            name=f"webform-{session.status.session_id}",
        )

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        runtime: _WebformRuntime | None = session.driver_context.get("webform_runtime")
        if runtime is None:
            raise ValueError(f"Webform session {session.status.session_id!r} is not active.")
        payload = action_payload or {}
        if payload.get("approve_binding") or (
            runtime.awaiting_binding_approval
            and re.fullmatch(r"(?:go|approve|confirm)\s*[!.]*", instruction.strip(), re.IGNORECASE)
        ):
            runtime.owner_approved_binding = True
        if session.status.state == SessionState.NEEDS_USER_INPUT:
            session.status.pending_question = None
            session.set_state(
                SessionState.IN_CONVERSATION,
                detail="Resumed webform with owner instruction",
            )
        await runtime.resume_queue.put(instruction.strip() or "Proceed.")
        return "Instruction queued for webform session."

    async def end_session(
        self,
        session: ManagedSession,
        reason: str = "User requested termination",
    ) -> None:
        runtime: _WebformRuntime | None = session.driver_context.get("webform_runtime")
        if runtime is not None:
            runtime.stop_event.set()
            if runtime.task is not None and not runtime.task.done():
                runtime.task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await runtime.task
        if session.status.state not in TERMINAL_STATES:
            session.set_state(SessionState.CANCELLED, detail=reason)

    async def _run_session(self, session: ManagedSession, runtime: _WebformRuntime) -> None:
        from playwright.async_api import async_playwright

        if not self._settings.openai_api_key:
            session.status.error_message = "OPENAI_API_KEY is required for webform channel."
            session.set_state(SessionState.FAILED, detail=session.status.error_message)
            return

        browser = None
        xvfb: XvfbDisplay | None = None
        launch_env: dict[str, str] | None = None
        launch_headless = self._settings.webchat_headless
        if self._settings.webchat_handoff_enabled:
            if sys.platform == "darwin":
                launch_headless = False
            else:
                try:
                    xvfb = XvfbDisplay()
                    runtime.display = await xvfb.start()
                    launch_env = {**os.environ, "DISPLAY": runtime.display}
                    launch_headless = False
                except Exception as exc:
                    logger.debug(f"[Webform] Xvfb unavailable, falling back to headless: {exc}")
                    xvfb = None
                    runtime.display = ""
                    launch_headless = True

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=launch_headless, env=launch_env)
                context = await browser.new_context(
                    viewport={"width": 1280, "height": 900},
                    timezone_id=self._settings.gcal_timezone or "UTC",
                )
                await install_context_ssrf_guard(
                    context,
                    allow_local_http=self._settings.webchat_allow_local_http,
                    log_prefix="Webform",
                )
                page = await context.new_page()

                resp = await page.goto(
                    session.brief.target,
                    wait_until="domcontentloaded",
                    timeout=30_000,
                )
                with contextlib.suppress(Exception):
                    await page.wait_for_load_state("networkidle", timeout=5_000)
                await dismiss_cookie_banner(page)

                if resp is not None and resp.status >= 400:
                    msg = f"Webform URL returned HTTP {resp.status}."
                    session.status.error_message = msg
                    session.set_state(SessionState.FAILED, detail=msg)
                    return

                session.set_state(
                    SessionState.IN_CONVERSATION,
                    detail=f"Loaded webform ({page.url})",
                )
                await self._agent_loop(session, runtime, page)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(f"[Webform] Session {session.status.session_id} failed: {exc}")
            session.status.error_message = str(exc)
            if session.status.state not in TERMINAL_STATES:
                session.set_state(SessionState.FAILED, detail=str(exc))
        finally:
            if browser is not None:
                with contextlib.suppress(Exception):
                    await browser.close()
            if xvfb is not None:
                with contextlib.suppress(Exception):
                    await xvfb.stop()

    async def _detect_blockers(self, page: Any) -> str | None:
        """Check main page and iframes for CAPTCHA/Turnstile or WAF blocks (never bypass)."""
        with contextlib.suppress(Exception):
            waf = await detect_waf_block(page)
            if waf:
                return f"WAF_BLOCKED: {waf}"
        with contextlib.suppress(Exception):
            captcha = await detect_captcha_or_bot_gate(page)
            if captcha:
                return f"CAPTCHA_BLOCKED: {captcha}"
        for frame in page.frames[:12]:
            url = (frame.url or "").lower()
            if _CAPTCHA_IFRAME_RE.search(url):
                return f"CAPTCHA_BLOCKED: Detected anti-bot challenge frame ({url[:80]})"
            with contextlib.suppress(Exception):
                html_snippet = await frame.evaluate(
                    "() => document.documentElement ? document.documentElement.innerHTML.slice(0, 8000) : ''"
                )
                if _CAPTCHA_IFRAME_RE.search(html_snippet):
                    return (
                        "CAPTCHA_BLOCKED: Detected CAPTCHA / human verification challenge on page."
                    )
        return None

    async def _snapshot_page(
        self, page: Any
    ) -> tuple[list[dict[str, Any]], dict[str, Any], str, str]:
        """Index interactive elements across main page + embedded iframes and capture screenshot."""
        all_elements: list[dict[str, Any]] = []
        id_to_frame: dict[str, Any] = {}
        texts: list[str] = []

        for idx, frame in enumerate(page.frames[:12]):
            if frame.is_detached():
                continue
            prefix = f"f{idx}"
            try:
                snap = await frame.evaluate(_INDEX_FRAME_JS, prefix)
            except Exception:
                continue
            for el in snap.get("elements") or []:
                all_elements.append(el)
                id_to_frame[el["id"]] = (frame, el)
            bt = (snap.get("bodyText") or "").strip()
            if bt:
                texts.append(f"[Frame {prefix} | {snap.get('url', '')}]\n{bt}")

        jpeg_bytes = await page.screenshot(type="jpeg", quality=65, full_page=False)
        b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
        return all_elements, id_to_frame, "\n\n".join(texts)[:4500], b64_img

    async def _save_proof_screenshot(self, session: ManagedSession, page: Any, tag: str) -> str:
        try:
            rec_dir = Path(self._settings.recordings_dir).expanduser()
            rec_dir.mkdir(parents=True, exist_ok=True)
            out = rec_dir / f"webform_{session.status.session_id}_{tag}.jpg"
            await page.screenshot(path=str(out), type="jpeg", quality=75, full_page=True)
            with contextlib.suppress(OSError):
                os.chmod(out, 0o600)
            session.record_action("screenshot_saved", str(out))
            return str(out)
        except Exception as exc:
            logger.debug(f"[Webform] Failed saving screenshot: {exc}")
            return ""

    async def _agent_loop(
        self,
        session: ManagedSession,
        runtime: _WebformRuntime,
        page: Any,
    ) -> None:
        system_prompt = build_webform_system_instructions(session.brief)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        abort_on_captcha = (
            str(session.brief.context_facts.get("abort_on_captcha", "")).lower() == "true"
        )

        async with AsyncOpenAI(api_key=self._settings.openai_api_key, timeout=45.0) as client:
            for step in range(1, _MAX_WEBFORM_STEPS + 1):
                if runtime.stop_event.is_set() or session.status.state in TERMINAL_STATES:
                    return

                blocker = await self._detect_blockers(page)
                if blocker:
                    session.record_action("captcha_or_waf_detected", blocker)
                    await self._save_proof_screenshot(session, page, "blocked")
                    if abort_on_captcha:
                        session.status.error_message = blocker
                        session.set_state(SessionState.FAILED, detail=blocker)
                        return
                    session.status.pending_question = (
                        f"{blocker} Please advise how to proceed or cancel."
                    )
                    session.set_state(SessionState.NEEDS_USER_INPUT, detail=blocker)
                    try:
                        reply = await asyncio.wait_for(runtime.resume_queue.get(), timeout=300.0)
                    except TimeoutError:
                        session.status.error_message = f"{blocker} (timed out waiting for user)"
                        session.set_state(SessionState.FAILED, detail=session.status.error_message)
                        return
                    messages.append({"role": "user", "content": f"[OWNER REPLY]: {reply}"})
                    continue

                # PCI-safe payment handoff: NEVER screenshot or snapshot a card/payment screen
                payment_reason = await detect_payment_screen(page)
                if payment_reason:
                    session.record_action("payment_handoff_paused", payment_reason)
                    gateway: WebchatHandoffGateway | None = None
                    handoff_url = ""
                    if self._settings.webchat_handoff_enabled and runtime.display:
                        try:
                            gateway = WebchatHandoffGateway(
                                display=runtime.display,
                                company_name=session.brief.company_name,
                                reason=f"Payment screen ({payment_reason})",
                                public_base_url=self._settings.webchat_handoff_base_url,
                                ssh_host=self._settings.webchat_handoff_ssh_host,
                                gateway_host=self._settings.webchat_handoff_host,
                                gateway_port=self._settings.webchat_handoff_port,
                            )
                            handoff_url = await gateway.start()
                            session.record_action(
                                "webform_payment_handoff_started",
                                redact_handoff_url(handoff_url),
                            )
                        except Exception as exc:
                            logger.warning(f"[Webform] noVNC payment handoff failed: {exc}")
                            gateway = None
                    if handoff_url:
                        question = (
                            f"Payment screen reached at {session.brief.company_name} "
                            f"({payment_reason}). Open live browser to enter your card details, "
                            f"click Pay, and tap Done once confirmed: {handoff_url}"
                        )
                    else:
                        question = (
                            f"Payment screen reached at {session.brief.company_name} "
                            f"({payment_reason}, URL: {page.url}). Screenshots and DOM capture "
                            "are paused for privacy. Complete payment and reply DONE (or CANCEL)."
                        )
                    session.status.pending_question = question
                    session.set_state(SessionState.NEEDS_USER_INPUT, detail=payment_reason)
                    remaining_pause = max(30.0, _MAX_TOTAL_PAUSE_SECS - runtime.total_pause_secs)
                    t0 = asyncio.get_running_loop().time()
                    try:
                        if gateway is not None:
                            gw_task = asyncio.create_task(gateway.resume_event.wait())
                            q_task = asyncio.create_task(runtime.resume_queue.get())
                            done, pending = await asyncio.wait(
                                {gw_task, q_task},
                                timeout=remaining_pause,
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            for p_task in pending:
                                p_task.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await p_task
                            if not done:
                                raise TimeoutError()
                            reply = q_task.result() if q_task in done else "done"
                        else:
                            reply = await asyncio.wait_for(
                                runtime.resume_queue.get(), timeout=remaining_pause
                            )
                    except TimeoutError:
                        session.status.error_message = (
                            f"Timed out waiting for payment handoff ({payment_reason})"
                        )
                        session.set_state(SessionState.FAILED, detail=session.status.error_message)
                        return
                    finally:
                        runtime.total_pause_secs += asyncio.get_running_loop().time() - t0
                        if gateway is not None:
                            await gateway.stop()
                    if str(reply).strip().lower() in ("cancel", "abort", "stop", "no"):
                        session.status.error_message = "Owner cancelled payment handoff."
                        session.set_state(SessionState.CANCELLED, detail="Owner cancelled payment")
                        return
                    session.status.pending_question = None
                    session.set_state(
                        SessionState.IN_CONVERSATION,
                        detail="Resumed webform after owner payment handoff",
                    )
                    await page.wait_for_timeout(1500)
                    if await detect_payment_screen(page):
                        continue
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[SYSTEM] Owner completed payment via browser handoff. "
                                "Inspect the confirmation page and call mark_submitted with any "
                                "receipt or booking reference."
                            ),
                        }
                    )
                    continue

                elements, id_to_frame, visible_text, b64_img = await self._snapshot_page(page)
                safe_text = re.sub(
                    r"</untrusted_webpage>",
                    r"<\/untrusted_webpage>",
                    visible_text,
                    flags=re.IGNORECASE,
                )
                safe_els = re.sub(
                    r"</untrusted_webpage>",
                    r"<\/untrusted_webpage>",
                    json.dumps(elements, ensure_ascii=False),
                    flags=re.IGNORECASE,
                )
                obs_text = (
                    f"Step {step}/{_MAX_WEBFORM_STEPS} | Current URL: {page.url}\n"
                    f"<untrusted_webpage>\n"
                    f"Visible text:\n{safe_text}\n\n"
                    f"Interactive elements ({len(elements)}):\n{safe_els}\n"
                    f"</untrusted_webpage>"
                )
                # Keep only the latest screenshot in history to bound token cost
                step_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": obs_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    },
                ]

                resp = await create_tool_completion(
                    client,
                    model=self._settings.mission_model,
                    messages=step_messages,
                    tools=WEBFORM_TOOLS,
                )
                msg = resp.choices[0].message
                tool_calls = msg.tool_calls or []
                if not tool_calls:
                    content = (msg.content or "").strip()
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": "Please invoke one of the provided tools to act on the form, request user input, or finish.",
                        }
                    )
                    continue

                # Persist compact assistant tool call turn
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except Exception:
                        args = {}
                    result_str, done = await self._execute_tool(
                        session=session,
                        runtime=runtime,
                        page=page,
                        name=name,
                        args=args,
                        id_to_frame=id_to_frame,
                        visible_text=visible_text,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_str,
                        }
                    )
                    if done:
                        return

                with contextlib.suppress(Exception):
                    await page.wait_for_load_state("networkidle", timeout=3_000)

        msg_timeout = f"Webform exceeded max steps ({_MAX_WEBFORM_STEPS}) without confirmation."
        session.status.error_message = msg_timeout
        session.set_state(SessionState.FAILED, detail=msg_timeout)

    def _check_current_url_safe(self, page: Any) -> str | None:
        """Re-validate current page URL after any redirect to prevent SSRF / internal origin fill."""
        try:
            validate_https_url(
                page.url,
                allow_local_http=self._settings.webchat_allow_local_http,
            )
            return None
        except SafetyError as exc:
            return f"Blocked navigation/redirect to disallowed URL {page.url!r}: {exc}"

    async def _execute_tool(
        self,
        *,
        session: ManagedSession,
        runtime: _WebformRuntime,
        page: Any,
        name: str,
        args: dict[str, Any],
        id_to_frame: dict[str, Any],
        visible_text: str,
    ) -> tuple[str, bool]:
        if name in ("fill_fields", "select_option", "upload_file", "click_element"):
            url_err = self._check_current_url_safe(page)
            if url_err:
                session.status.error_message = url_err
                session.set_state(SessionState.FAILED, detail=url_err)
                return url_err, True

        if name == "fill_fields":
            results: list[str] = []
            for item in args.get("fields") or []:
                eid = str(item.get("element_id", ""))
                val = str(item.get("value", ""))
                entry = id_to_frame.get(eid)
                if entry is None:
                    results.append(f"{eid}: not found")
                    continue
                frame, meta = entry
                field_desc = " ".join(
                    str(meta.get(k) or "") for k in ("type", "name", "label", "role")
                )
                if meta.get("type") == "password" or _SENSITIVE_FIELD_RE.search(field_desc):
                    results.append(f"{eid}: blocked (sensitive credential/payment field)")
                    continue
                try:
                    loc = frame.locator(f'[data-ss-wf="{eid}"]').first
                    await loc.fill(val, timeout=5_000)
                    label = meta.get("label") or meta.get("name") or eid
                    if label not in runtime.filled_fields_only:
                        runtime.filled_fields_only.append(label)
                    results.append(f"{eid} ({label}): filled")
                except Exception as exc:
                    results.append(f"{eid}: error ({exc})")
            session.record_action("webform_fill", "; ".join(results)[:300])
            return "; ".join(results) or "No fields provided.", False

        if name == "select_option":
            eid = str(args.get("element_id", ""))
            val = str(args.get("value", ""))
            entry = id_to_frame.get(eid)
            if entry is None:
                return f"Element {eid} not found.", False
            frame, meta = entry
            loc = frame.locator(f'[data-ss-wf="{eid}"]').first
            try:
                try:
                    await loc.select_option(value=val, timeout=5_000)
                except Exception:
                    await loc.select_option(label=val, timeout=5_000)
                label = meta.get("label") or meta.get("name") or eid
                if label not in runtime.filled_fields_only:
                    runtime.filled_fields_only.append(label)
                session.record_action("webform_select", f"{label}={val}")
                return f"Selected {val!r} on {eid}.", False
            except Exception as exc:
                return f"Failed selecting {val!r} on {eid}: {exc}", False

        if name == "upload_file":
            eid = str(args.get("element_id", ""))
            raw_path = str(args.get("file_path", "")).strip()
            entry = id_to_frame.get(eid)
            if entry is None:
                return f"Element {eid} not found.", False
            allowed_resolved = {
                str(Path(p).expanduser().resolve()) for p in session.brief.attachments
            }
            try:
                validated = validate_attachment_paths(
                    [raw_path],
                    max_bytes=DEFAULT_MAX_WEBCHAT_ATTACHMENT_BYTES,
                    allowed_dirs=self._settings.attachment_allowed_dirs,
                    extra_blocked_paths=[
                        self._settings.profile_path,
                        self._settings.recordings_dir,
                    ],
                )
            except SafetyError as exc:
                return f"Attachment rejected by safety policy: {exc}", False
            if validated[0] not in allowed_resolved:
                return (
                    "Attachment rejected: path is not in session brief's authorized attachments.",
                    False,
                )
            frame, _meta = entry
            try:
                await frame.locator(f'[data-ss-wf="{eid}"]').first.set_input_files(
                    validated[0], timeout=5_000
                )
                session.record_action("webform_upload", Path(validated[0]).name)
                return f"Uploaded {Path(validated[0]).name} to {eid}.", False
            except Exception as exc:
                return f"Upload failed on {eid}: {exc}", False

        if name == "click_element":
            eid = str(args.get("element_id", ""))
            is_final_submit = bool(args.get("is_final_submit", False))
            is_binding_or_paid = bool(args.get("is_binding_or_paid", False))
            entry = id_to_frame.get(eid)
            if entry is None:
                return f"Element {eid} not found.", False
            frame, meta = entry
            btn_label = str(meta.get("label") or "")
            looks_like_submit = is_final_submit or bool(_FINAL_SUBMIT_BUTTON_RE.search(btn_label))

            # Code-enforced duplicate submission guard (allows retry ONLY if a validation error is visible)
            if (
                looks_like_submit
                and runtime.submitted_final
                and not _VALIDATION_ERROR_RE.search(visible_text)
            ):
                return (
                    "Duplicate submission blocked: final submit was already clicked with no "
                    "validation errors visible. Call mark_submitted if confirmation is shown."
                ), False

            # Code-enforced guardrail: block payment / deposit / binding clicks without per-click owner GO
            if (
                is_binding_or_paid
                or _PAYMENT_OR_BINDING_RE.search(btn_label)
                or (looks_like_submit and _PAYMENT_OR_BINDING_RE.search(visible_text))
            ) and not runtime.owner_approved_binding:
                remaining_pause = max(30.0, _MAX_TOTAL_PAUSE_SECS - runtime.total_pause_secs)
                if not await detect_payment_screen(page):
                    await self._save_proof_screenshot(session, page, "payment_gate")
                question = (
                    f"Webform at {session.brief.company_name} requires a paid/binding action "
                    f"({btn_label or 'final confirmation'}). Reply GO to approve or CANCEL to abort."
                )
                session.status.pending_question = question
                session.record_action("payment_gate_paused", question)
                runtime.awaiting_binding_approval = True
                session.set_state(SessionState.NEEDS_USER_INPUT, detail=question)
                t0 = asyncio.get_running_loop().time()
                try:
                    reply = await asyncio.wait_for(
                        runtime.resume_queue.get(), timeout=min(300.0, remaining_pause)
                    )
                except TimeoutError:
                    runtime.awaiting_binding_approval = False
                    session.status.error_message = (
                        "Timed out waiting for owner approval on paid/binding webform."
                    )
                    session.set_state(SessionState.FAILED, detail=session.status.error_message)
                    return "Timed out waiting for owner approval.", True
                runtime.total_pause_secs += asyncio.get_running_loop().time() - t0
                if not runtime.owner_approved_binding:
                    runtime.awaiting_binding_approval = False
                    return f"Owner replied (not approved yet): {reply}", False

            # Code-enforced dry_run interception on final Submit buttons
            if session.brief.dry_run and looks_like_submit:
                shot = await self._save_proof_screenshot(session, page, "dry_run_ready")
                summary = (
                    f"[DRY RUN] Filled webform for {session.brief.company_name} and stopped before "
                    f"clicking {btn_label!r}. Fields filled: {', '.join(runtime.filled_fields_only)}"
                )
                if shot:
                    summary += f" (screenshot: {shot})"
                session.record_action("dry_run_ready_to_submit", btn_label or eid)
                session.status.outcome_summary = summary
                session.set_state(SessionState.RESOLVED, detail="Dry run ready to submit")
                return summary, True

            try:
                await frame.locator(f'[data-ss-wf="{eid}"]').first.click(timeout=5_000)
                # Consume single-use binding approval immediately after executing the click
                if runtime.owner_approved_binding:
                    runtime.owner_approved_binding = False
                    runtime.awaiting_binding_approval = False
                if looks_like_submit:
                    runtime.submitted_final = True
                session.record_action("webform_click", f"{eid} ({btn_label[:60]})")
                await asyncio.sleep(0.6)
                return f"Clicked {eid} ({btn_label}).", False
            except Exception as exc:
                return f"Click failed on {eid}: {exc}", False

        if name == "scroll_page":
            direction = str(args.get("direction", "down"))
            delta = 650 if direction == "down" else -650
            await page.mouse.wheel(0, delta)
            await asyncio.sleep(0.3)
            return f"Scrolled {direction}.", False

        if name == "request_user_input":
            question = str(args.get("question", "")).strip() or "Owner input required on webform."
            await self._save_proof_screenshot(session, page, "needs_input")
            session.status.pending_question = question
            session.set_state(SessionState.NEEDS_USER_INPUT, detail=question)
            try:
                reply = await asyncio.wait_for(runtime.resume_queue.get(), timeout=300.0)
            except TimeoutError:
                session.status.error_message = "Timed out waiting for owner input."
                session.set_state(SessionState.FAILED, detail=session.status.error_message)
                return "Timed out waiting for owner input.", True
            return f"Owner replied: {reply}", False

        if name == "mark_submitted":
            summary = str(args.get("summary", "")).strip() or "Webform submitted."
            ref = str(args.get("confirmation_reference", "")).strip()
            shot = await self._save_proof_screenshot(session, page, "confirmed")
            if ref:
                session.record_action("confirmation_reference", ref)
                summary = f"{summary} (Ref: {ref})"
            if shot:
                summary = f"{summary} [screenshot: {shot}]"
            session.status.outcome_summary = summary
            session.add_transcript("system", f"Webform submitted: {summary}")
            session.set_state(SessionState.RESOLVED, detail=summary)
            return "Marked submitted.", True

        if name == "mark_failed":
            reason = str(args.get("reason", "")).strip() or "Webform could not be completed."
            await self._save_proof_screenshot(session, page, "failed")
            session.status.error_message = reason
            session.set_state(SessionState.FAILED, detail=reason)
            return "Marked failed.", True

        return f"Unknown tool: {name}", False
