"""Enterprise webchat widget adapters, CAPTCHA gate detection, and DOM MutationObserver."""

from __future__ import annotations

import asyncio
import contextlib
import re
import socket
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from loguru import logger

from unhold.core.safety import SafetyError, is_disallowed_ip, validate_https_url


class CaptchaDetectedError(RuntimeError):
    """Raised when a CAPTCHA or anti-bot human verification gate blocks automation."""


@dataclass(frozen=True)
class WidgetAdapter:
    """CSS selector profile for a known enterprise webchat widget or generic fallback."""

    name: str
    frame_url_patterns: tuple[str, ...]
    launcher_selectors: tuple[str, ...]
    messages_container_selectors: tuple[str, ...]
    remote_message_selectors: tuple[str, ...]
    input_selectors: tuple[str, ...]
    send_button_selectors: tuple[str, ...]
    quick_reply_selectors: tuple[str, ...]


KNOWN_WIDGET_ADAPTERS: tuple[WidgetAdapter, ...] = (
    WidgetAdapter(
        name="zendesk",
        frame_url_patterns=("zendesk.com", "zdassets.com", "webWidget"),
        launcher_selectors=(
            "button[aria-label*='chat' i]",
            "button[aria-label*='help' i]",
            "button[aria-label*='support' i]",
            "button:has-text('Send a message')",
            "a:has-text('Send a message')",
            "button:has-text('Message us')",
            "a:has-text('Message us')",
            "[data-testid='launcher']",
        ),
        messages_container_selectors=(
            "[role='log']",
            "[data-testid='conversation-log']",
            ".conversation-log",
        ),
        remote_message_selectors=(
            "[data-testid='message-bubble'][data-sender='agent']",
            "[data-testid='message-bubble'][data-sender='bot']",
            ".message-incoming",
            "[role='log'] [data-garden-id*='message']",
        ),
        input_selectors=(
            "textarea[data-testid='composer-textarea']",
            "textarea[placeholder*='message' i]",
            "textarea",
        ),
        send_button_selectors=(
            "button[data-testid='send-button']",
            "button[aria-label*='send' i]",
            "button[type='submit']",
        ),
        quick_reply_selectors=(
            "[data-testid='quick-reply'] button",
            "button[data-testid*='reply']",
        ),
    ),
    WidgetAdapter(
        name="intercom",
        frame_url_patterns=("intercom.io", "intercomcdn.com", "intercom-frame"),
        launcher_selectors=(
            ".intercom-launcher",
            "button[aria-label*='Intercom' i]",
            "[data-testid='launcher']",
        ),
        messages_container_selectors=(
            ".intercom-conversation-body",
            "[role='log']",
        ),
        remote_message_selectors=(
            ".intercom-comment-container-admin",
            ".intercom-part-admin",
            "[data-sender='admin']",
        ),
        input_selectors=(
            "textarea[name='message']",
            "textarea[placeholder*='reply' i]",
            "[contenteditable='true']",
        ),
        send_button_selectors=(
            "button[aria-label*='send' i]",
            ".intercom-composer-send-button",
        ),
        quick_reply_selectors=(
            ".intercom-quick-reply-button",
            "button[data-testid='quick-reply']",
        ),
    ),
    WidgetAdapter(
        name="genesys",
        frame_url_patterns=("mypurecloud", "genesys.cloud", "genesys"),
        launcher_selectors=(
            "#genesys-mxg-launcher",
            "button[aria-label*='message' i]",
            "button[aria-label*='chat' i]",
            "button:has-text('Message us')",
            "a:has-text('Message us')",
            "button:has-text('Live Chat')",
            "a:has-text('Live Chat')",
        ),
        messages_container_selectors=(
            ".cx-transcript",
            "[role='log']",
            ".messenger-transcript",
        ),
        remote_message_selectors=(
            ".cx-message.cx-them",
            "[data-sender='agent']",
            "[data-sender='bot']",
        ),
        input_selectors=(
            "textarea.cx-message-input",
            "textarea[aria-label*='message' i]",
            "textarea",
        ),
        send_button_selectors=(
            "button.cx-send",
            "button[aria-label*='send' i]",
        ),
        quick_reply_selectors=(
            ".cx-quick-replies button",
            "button.cx-quick-reply",
            "[role='log'] button",
        ),
    ),
    WidgetAdapter(
        name="salesforce",
        frame_url_patterns=(
            "salesforce.com",
            "force.com",
            "embeddedservice",
            "my.site.com",
            "/esw",
        ),
        launcher_selectors=(
            ".embeddedServiceHelpButton button",
            "button.helpButtonEnabled",
            "button[aria-label*='chat' i]",
        ),
        messages_container_selectors=(
            ".messageArea",
            ".embeddedMessagingConversation",
            "[role='log']",
            "body",
        ),
        remote_message_selectors=(
            ".chatMessage.agent",
            ".embeddedMessagingConversationMessage.agent",
            ".embeddedMessagingConversationMessage",
            ".embeddedMessagingChatMessage",
            "[role='log'] [role='listitem']",
            "embeddedmessaging-chat-message",
        ),
        input_selectors=(
            "textarea.chasitorText",
            "textarea[placeholder*='type your message' i]",
            "textarea",
        ),
        send_button_selectors=(
            "button[title*='send' i]",
            "button[aria-label*='send' i]",
        ),
        quick_reply_selectors=(
            ".quickReplyButton",
            "button[data-quick-reply]",
        ),
    ),
    WidgetAdapter(
        name="liveperson",
        frame_url_patterns=(),
        launcher_selectors=(
            ".LPMimage",
            ".LPMcontainer",
            "button:has-text('Chat now')",
            "a:has-text('Chat now')",
            "button:has-text('Chat online')",
            "a:has-text('Chat online')",
            "button[aria-label*='chat' i]",
        ),
        messages_container_selectors=(
            "[data-lp-point='lines_area']",
            ".lpc_transcript",
            "[data-lp-cust-id='transcriptArea']",
            ".lp_transcript",
            "[role='log']",
        ),
        remote_message_selectors=(
            "[data-lp-cust-id='transcript_bubble_agent_text']",
            ".lpc_message__text_agent",
            ".lp_agent_line",
            ".lp_system_line",
        ),
        input_selectors=(
            "textarea.lpview_form_textarea",
            "textarea[data-lp-point='chat_input']",
            ".lp_input_area textarea",
        ),
        send_button_selectors=(
            "button.lp_send_button",
            "button[aria-label*='send' i]",
        ),
        quick_reply_selectors=(
            ".lp-json-pollock-element-button",
            "button[data-quick-reply]",
        ),
    ),
    WidgetAdapter(
        name="livechatinc",
        frame_url_patterns=("livechatinc.com",),
        launcher_selectors=(
            "button[aria-label*='chat' i]",
            "button[aria-label*='livechat' i]",
        ),
        messages_container_selectors=(
            "[role='main'] [role='grid']",
            "[role='grid']",
            "[data-testid='messages-list']",
            "[role='log']",
        ),
        remote_message_selectors=(
            "[role='grid'] [role='row']",
            "[role='log'] [data-author-type='agent']",
            "[role='log'] [data-author-type='bot']",
            "[role='log'] [data-author-type='system']",
            "[data-testid='message-bubble']:not([data-author-type='customer'])",
        ),
        input_selectors=(
            "textarea[aria-label*='message' i]",
            "textarea[placeholder*='message' i]",
            "textarea",
        ),
        send_button_selectors=(
            "button[aria-label*='send' i]",
            "button[type='submit']",
        ),
        quick_reply_selectors=(
            "[data-testid='quick-reply'] button",
            "button[data-testid*='quick-reply']",
            "[role='main'] button",
            "[role='log'] button",
        ),
    ),
    WidgetAdapter(
        name="generic",
        frame_url_patterns=(),
        launcher_selectors=(
            "button[data-chat-launcher]",
            "#inside_liveChatTab",
            "div[id*='liveChat' i]",
            "button[aria-label*='chat' i]",
            "button[aria-label*='support' i]",
            "button[aria-label*='help' i]",
            "button:has-text('Message us')",
            "a:has-text('Message us')",
            "button:has-text('Send a message')",
            "a:has-text('Send a message')",
            "button:has-text('Chat with us')",
            "a:has-text('Chat with us')",
            "button:has-text('Chat now')",
            "a:has-text('Chat now')",
            "button:has-text('Chat online')",
            "a:has-text('Chat online')",
            "button:has-text('Live Chat')",
            "a:has-text('Live Chat')",
            "button:has-text('Start Chat')",
            "button:has-text('Start chat')",
            "button:has-text('Chat')",
        ),
        messages_container_selectors=(
            "[role='log']",
            ".frame-content",
            "[aria-live='polite']",
            "[aria-live='assertive']",
            "[aria-live]",
            "[data-chat-messages]",
            ".chat-messages",
            "#chat-messages",
            ".messages",
        ),
        remote_message_selectors=(
            "[data-sender='remote']",
            "[data-sender='agent']",
            "[data-sender='bot']",
            "[data-sender='system']",
            ".message.remote",
            ".message.agent",
            ".message.bot",
            ".message.incoming",
            ".chat-message.remote",
            ".workflowMessage",
            ".messageContent",
            ".operator",
        ),
        input_selectors=(
            "textarea[data-chat-input]",
            "input[data-chat-input]",
            "textarea[aria-label*='message' i]",
            "input[aria-label*='message' i]",
            "textarea[placeholder*='message' i]",
            "input[placeholder*='message' i]",
            "textarea[placeholder*='type' i]",
            "input[placeholder*='type' i]",
            "input[placeholder*='ask' i]",
            "input[placeholder*='chat' i]",
            "input[placeholder*='question' i]",
            "[contenteditable='true'][role='textbox']",
            "textarea",
        ),
        send_button_selectors=(
            "button[data-chat-send]",
            "button[aria-label*='send' i]",
            "button[type='submit']",
            "button:has-text('Send')",
        ),
        quick_reply_selectors=(
            "[data-quick-replies] button",
            "[data-quick-reply]",
            ".quick-replies button",
            ".quick-reply",
            ".picklistOption",
            ".frame-content button",
        ),
    ),
)

_CAPTCHA_IFRAME_SELECTORS: tuple[tuple[str, str], ...] = (
    ("iframe[src*='recaptcha']", "Google reCAPTCHA"),
    ("iframe[src*='hcaptcha.com']", "hCaptcha"),
    ("iframe[src*='challenges.cloudflare.com']", "Cloudflare Turnstile"),
    (".g-recaptcha", "Google reCAPTCHA"),
    (".h-captcha", "hCaptcha"),
    (".cf-turnstile", "Cloudflare Turnstile"),
    ("[data-sitekey]", "CAPTCHA widget"),
)

_CAPTCHA_TEXT_RE = re.compile(
    r"(?:verify you are human|complete the security check|i(?:'m| am) not a robot|"
    r"human verification required|checking your browser before accessing)",
    re.IGNORECASE,
)

_WAF_TITLE_RE = re.compile(
    r"^(?:access denied|403 forbidden|attention required!?|request blocked)\b",
    re.IGNORECASE,
)

_WAF_BODY_RE = re.compile(
    r"(?:you don't have permission to access [^\n]{0,120} on this server|"
    r"access to this page has been denied|"
    r"reference #\d+\.[0-9a-f]+\.\d+\.[0-9a-f]+)",
    re.IGNORECASE,
)


async def detect_waf_block(page: Any) -> str | None:
    """Return a description if the page is an edge WAF / bot-manager block (e.g. Akamai Access Denied)."""
    try:
        title = (await page.title() or "").strip()
    except Exception:
        title = ""

    if title and _WAF_TITLE_RE.search(title):
        return f"Edge WAF / bot-protection block detected (page title: {title!r})"

    try:
        body_text = await page.evaluate(
            "() => (document.body && document.body.innerText) ? "
            "document.body.innerText.slice(0, 2000) : ''"
        )
        if isinstance(body_text, str) and _WAF_BODY_RE.search(body_text):
            return "Edge WAF / bot-protection block detected (Access Denied)"
    except Exception:
        pass

    return None


@dataclass
class ChatSurface:
    """Resolved live Playwright Frame + CSS selectors for an active webchat widget."""

    adapter_name: str
    frame: Any  # playwright.async_api.Frame
    messages_selector: str
    remote_message_selector: str
    input_selector: str | None
    send_button_selector: str | None
    quick_reply_selector: str


async def detect_captcha_or_bot_gate(page: Any) -> str | None:
    """Return a human-readable description if any frame contains a CAPTCHA or anti-bot gate.

    This strictly detects gates so the agent can pause (`NEEDS_USER_INPUT`) and report the
    block to the user—it never attempts to solve, click, or bypass any challenge.
    """
    frames = list(getattr(page, "frames", [page]))
    for frame in frames:
        try:
            frame_url = (frame.url or "").lower()
        except Exception:
            frame_url = ""
        if any(
            marker in frame_url
            for marker in ("challenges.cloudflare.com", "recaptcha", "hcaptcha.com")
        ):
            # Ignore passive invisible reCAPTCHA v3 background badges (e.g. on normal login pages)
            if "recaptcha" in frame_url and "size=invisible" in frame_url:
                continue
            return f"Anti-bot verification iframe detected ({frame_url})"

        for selector, label in _CAPTCHA_IFRAME_SELECTORS:
            try:
                loc = frame.locator(selector)
                count = await loc.count()
                if count > 0:
                    first = loc.first
                    if hasattr(first, "is_visible") and not await first.is_visible():
                        continue
                    # Ignore invisible reCAPTCHA v3 badge iframes (size=invisible / .grecaptcha-badge)
                    if "recaptcha" in selector.lower() and hasattr(first, "get_attribute"):
                        src_attr = str(await first.get_attribute("src") or "").lower()
                        if "size=invisible" in src_attr:
                            continue
                    return f"{label} challenge detected on page"
            except Exception:
                continue

        try:
            body_text = await frame.evaluate(
                "() => (document.body && document.body.innerText) ? "
                "document.body.innerText.slice(0, 4000) : ''"
            )
            if isinstance(body_text, str) and _CAPTCHA_TEXT_RE.search(body_text):
                return "Human verification / anti-bot prompt detected on page"
        except Exception:
            continue

    return None


async def _first_visible_selector(frame: Any, selectors: tuple[str, ...]) -> str | None:
    for selector in selectors:
        try:
            loc = frame.locator(selector).first
            if await loc.count() > 0 and await loc.is_visible():
                return selector
        except Exception:
            continue
    return None


async def _first_existing_selector(frame: Any, selectors: tuple[str, ...]) -> str | None:
    for selector in selectors:
        try:
            if await frame.locator(selector).count() > 0:
                return selector
        except Exception:
            continue
    return None


_LAUNCHER_DISMISS_RE = re.compile(
    r"\b(?:close|minimi[sz]e|dismiss|collapse|hide|end|exit)\b",
    re.IGNORECASE,
)


async def _try_click_launcher(page: Any, *, child_frames_only: bool = False) -> bool:
    """Attempt to click a visible chat launcher button on the main page or child frames."""
    main_frame = getattr(page, "main_frame", None)
    frames = [
        f
        for f in list(page.frames)
        if not child_frames_only or (main_frame is not None and f is not main_frame)
    ]
    for adapter in KNOWN_WIDGET_ADAPTERS:
        for frame in frames:
            for selector in adapter.launcher_selectors:
                try:
                    loc = frame.locator(selector)
                    count = await loc.count()
                    for idx in range(min(count, 4)):
                        cand = loc.nth(idx) if hasattr(loc, "nth") else loc.first
                        if not await cand.is_visible():
                            continue
                        label_text = ""
                        if hasattr(cand, "evaluate"):
                            with contextlib.suppress(Exception):
                                label_text = str(
                                    await cand.evaluate(
                                        "el => ((el.getAttribute('aria-label') || '') + ' ' + (el.innerText || el.textContent || '')).trim()"
                                    )
                                    or ""
                                )
                        if label_text and _LAUNCHER_DISMISS_RE.search(label_text):
                            continue
                        await cand.click(timeout=3000)
                        logger.info(
                            f"[Webchat] Clicked launcher {selector!r} via adapter {adapter.name!r}"
                        )
                        return True
                except Exception:
                    continue
    return False


@dataclass
class PreChatFormResult:
    """Outcome of inspecting and optionally filling a pre-chat verification form."""

    status: str  # "none" | "submitted" | "missing_fields"
    filled_fields: dict[str, str]
    missing_labels: list[str]


_PRECHAT_INSPECT_JS = r"""
() => {
    const submitBtns = Array.from(document.querySelectorAll('button[type="submit"], button'))
        .filter(b => {
            if (b.offsetParent === null || b.disabled) return false;
            const txt = (b.innerText || b.textContent || '').trim().toLowerCase();
            return /(start.*chat|begin.*chat|let'?s chat|chat now|connect|continue|submit|start conversation)/.test(txt);
        });
    if (submitBtns.length === 0) return null;

    const btn = submitBtns[0];
    btn.setAttribute('data-ss-prechat-submit', '1');
    const form = btn.closest('form') || document.body;
    const rawInputs = Array.from(form.querySelectorAll('input, select'))
        .filter(el => {
            if (el.offsetParent === null || el.disabled) return false;
            const t = (el.type || 'text').toLowerCase();
            return !['hidden', 'submit', 'button', 'checkbox', 'radio'].includes(t);
        });

    if (rawInputs.length === 0) return null;

    const fields = rawInputs.map((el, idx) => {
        el.setAttribute('data-ss-prechat-idx', String(idx));
        let labelText = '';
        if (el.id) {
            const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
            if (lbl) labelText = (lbl.innerText || lbl.textContent || '').trim();
        }
        if (!labelText) {
            const parentLabel = el.closest('label');
            if (parentLabel) labelText = (parentLabel.innerText || parentLabel.textContent || '').trim();
        }
        if (!labelText && el.parentElement) {
            const prev = el.previousElementSibling || el.parentElement.previousElementSibling;
            if (prev) labelText = (prev.innerText || prev.textContent || '').trim();
        }
        return {
            index: idx,
            tagName: el.tagName.toLowerCase(),
            id: el.id || '',
            name: el.name || '',
            type: (el.type || 'text').toLowerCase(),
            placeholder: el.placeholder || '',
            ariaLabel: el.getAttribute('aria-label') || '',
            label: labelText,
            required: Boolean(el.required),
        };
    });

    return {
        submitText: (btn.innerText || btn.textContent || '').trim(),
        fields,
    };
}
"""


def _match_prechat_field_value(field_info: dict[str, Any], brief: Any) -> str | None:
    """Match a pre-chat form input label/name/type to an authorized fact in `brief`."""
    facts: dict[str, str] = {
        k.lower().strip(): v.strip()
        for k, v in (getattr(brief, "context_facts", None) or {}).items()
        if isinstance(v, str) and v.strip()
    }
    hint = " ".join(
        str(field_info.get(k) or "")
        for k in ("label", "ariaLabel", "placeholder", "name", "id", "type")
    ).lower()

    def _first_of(*keys: str) -> str | None:
        for k in keys:
            if k in facts and facts[k]:
                return facts[k]
        return None

    if "email" in hint or "e-mail" in hint or field_info.get("type") == "email":
        return _first_of("account_email", "email", "e-mail", "email_address")
    if "birth" in hint or "dob" in hint or "dd/mm/yyyy" in hint:
        return _first_of("date_of_birth", "dob", "birth_date")
    if "phone" in hint or "mobile" in hint or "tel" in hint:
        return _first_of("mobile_phone", "phone", "mobile", "contact_number", "landline_phone")
    if "account" in hint or "customer" in hint or "member" in hint or "service id" in hint:
        return _first_of(
            "customer_id", "account_number", "account_id", "member_number", "service_id"
        )
    if "postcode" in hint or "zip" in hint:
        return _first_of("postcode", "zip")
    if "address" in hint:
        return _first_of("service_address", "street_address", "address")
    if "name" in hint:
        return _first_of("full_name", "name", "preferred_name") or (
            getattr(brief, "caller_name", None) or None
        )
    if "question" in hint or "message" in hint or "help" in hint or "topic" in hint:
        return getattr(brief, "routing_goal", None) or getattr(brief, "resolution_goal", None)

    return None


async def _select_prechat_option(loc: Any, val: str) -> None:
    """Select an option on a `<select>` element by label, value, or case-insensitive match."""
    try:
        await loc.select_option(label=val)
        return
    except Exception:
        pass
    try:
        await loc.select_option(value=val)
        return
    except Exception:
        pass

    matched_value = await loc.evaluate(
        """(el, target) => {
            const lower = target.trim().toLowerCase();
            for (const opt of Array.from(el.options || [])) {
                const txt = (opt.textContent || '').trim().toLowerCase();
                const ov = (opt.value || '').trim().toLowerCase();
                if (txt === lower || ov === lower || txt.includes(lower) || lower.includes(txt)) {
                    return opt.value;
                }
            }
            return null;
        }""",
        val,
    )
    if matched_value is not None:
        await loc.select_option(value=str(matched_value))


async def detect_and_fill_prechat_form(page: Any, brief: Any) -> PreChatFormResult:
    """Detect a pre-chat identity/triage form in any frame, fill authorized facts, and submit."""
    ordered_frames = sorted(
        list(page.frames),
        key=lambda f: 0 if f != page.main_frame else 1,
    )

    for frame in ordered_frames:
        try:
            form_info = await frame.evaluate(_PRECHAT_INSPECT_JS)
        except Exception:
            continue
        if not form_info or not form_info.get("fields"):
            continue

        fields = list(form_info["fields"])
        has_explicit_required = any(bool(f.get("required")) for f in fields)
        filled: dict[str, str] = {}
        missing: list[str] = []
        values_to_fill: list[tuple[dict[str, Any], str]] = []

        for field_info in fields:
            display_label = (
                (
                    field_info.get("label")
                    or field_info.get("placeholder")
                    or field_info.get("ariaLabel")
                    or field_info.get("name")
                    or f"field_{field_info.get('index')}"
                )
                .strip()
                .rstrip(":")
            )
            val = _match_prechat_field_value(field_info, brief)
            if val:
                filled[display_label] = val
                values_to_fill.append((field_info, val))
            else:
                is_optional = (
                    (has_explicit_required and not field_info.get("required"))
                    or "optional" in display_label.lower()
                    or "optional" in str(field_info.get("placeholder") or "").lower()
                )
                if not is_optional:
                    missing.append(display_label)

        if missing:
            logger.info(
                f"[Webchat] Pre-chat form in {frame.url!r} requires missing fields: {missing}"
            )
            return PreChatFormResult(
                status="missing_fields",
                filled_fields=filled,
                missing_labels=missing,
            )

        for field_info, val in values_to_fill:
            idx = field_info.get("index")
            loc = frame.locator(f"[data-ss-prechat-idx='{idx}']").first
            if field_info.get("tagName") == "select":
                await _select_prechat_option(loc, val)
            else:
                await loc.fill(val)

        submit_btn = frame.locator("[data-ss-prechat-submit='1']").first
        if await submit_btn.count() == 0 or not await submit_btn.is_visible():
            submit_btn = frame.locator("button[type='submit']").first
        await submit_btn.click(timeout=5000)
        logger.info(
            f"[Webchat] Submitted pre-chat form ({list(filled.keys())}) in frame={frame.url!r}"
        )
        return PreChatFormResult(
            status="submitted",
            filled_fields=filled,
            missing_labels=[],
        )

    return PreChatFormResult(status="none", filled_fields={}, missing_labels=[])


async def discover_chat_surface(
    page: Any, *, allow_click_launcher: bool = True
) -> ChatSurface | None:
    """Locate an active chat widget across the main frame and child iframes."""
    surface = await _scan_frames_for_surface(page)
    if surface is not None:
        return surface

    if allow_click_launcher:
        clicked = await _try_click_launcher(page)
        if clicked:
            await page.wait_for_timeout(800)
            surface = await _scan_frames_for_surface(page)
            if surface is not None:
                return surface

    return None


_NON_CHAT_FRAME_URL_RE = re.compile(
    r"(?:medallia|qualtrics|surveymonkey|typeform|doubleclick|googletagmanager|facebook\.com|twitter\.com|adsrvr|demdex)",
    re.IGNORECASE,
)


async def _scan_frames_for_surface(page: Any) -> ChatSurface | None:
    frames = list(page.frames)

    # Prefer child iframes first when matching known adapters, then main frame
    ordered_frames = sorted(
        frames,
        key=lambda f: 0 if f != page.main_frame else 1,
    )

    for adapter in KNOWN_WIDGET_ADAPTERS:
        for frame in ordered_frames:
            frame_url = (frame.url or "").lower()
            if frame != page.main_frame and _NON_CHAT_FRAME_URL_RE.search(frame_url):
                continue
            if adapter.frame_url_patterns and not any(
                pat.lower() in frame_url for pat in adapter.frame_url_patterns
            ):
                continue

            input_sel = await _first_visible_selector(frame, adapter.input_selectors)
            if not input_sel and adapter.name == "generic" and frame != page.main_frame:
                input_sel = await _first_visible_selector(frame, ("input[type='text']",))
            msg_sel = await _first_visible_selector(
                frame, adapter.messages_container_selectors
            ) or await _first_existing_selector(frame, adapter.messages_container_selectors)
            has_menu_only = (
                not input_sel
                and msg_sel is not None
                and frame != page.main_frame
                and bool(await _first_visible_selector(frame, adapter.quick_reply_selectors))
            )
            if msg_sel and (input_sel or has_menu_only):
                send_sel = await _first_visible_selector(frame, adapter.send_button_selectors)
                remote_sel = ", ".join(adapter.remote_message_selectors)
                qr_sel = ", ".join(adapter.quick_reply_selectors)
                logger.info(
                    f"[Webchat] Discovered chat surface using adapter={adapter.name!r} "
                    f"in frame={frame.url!r} (menu_only={has_menu_only})"
                )
                return ChatSurface(
                    adapter_name=adapter.name,
                    frame=frame,
                    messages_selector=msg_sel,
                    remote_message_selector=remote_sel,
                    input_selector=input_sel,
                    send_button_selector=send_sel,
                    quick_reply_selector=qr_sel,
                )

    return None


_OBSERVER_JS = r"""
({ messagesSelector, remoteSelector, quickReplySelector, callbackName }) => {
    const deepQuerySelectorAll = (root, selector) => {
        const out = [];
        if (!root || !selector) return out;
        const walk = (node) => {
            try {
                if (node.querySelectorAll) {
                    for (const hit of node.querySelectorAll(selector)) out.push(hit);
                    for (const el of node.querySelectorAll('*')) {
                        if (el.shadowRoot) walk(el.shadowRoot);
                    }
                }
            } catch (_e) {}
        };
        walk(root);
        return out;
    };

    const deepQuerySelector = (root, selector) => {
        const all = deepQuerySelectorAll(root, selector);
        for (const el of all) {
            const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
            if (r && r.width > 0 && r.height > 0) return el;
        }
        return all[0] || null;
    };

    let container = deepQuerySelector(document, messagesSelector);
    if (!container) {
        container = document.body;
    } else {
        const cStyle = window.getComputedStyle ? window.getComputedStyle(container) : null;
        if (cStyle && (cStyle.display === 'none' || cStyle.visibility === 'hidden')) {
            container = document.body;
        }
    }
    if (!container) return { initialMessages: [], initialQuickReplies: [] };

    const emittedText = new WeakMap();
    const emittedLineSets = new WeakMap();
    const pendingTimers = new WeakMap();
    const SELF_SENDERS = new Set(['user', 'customer', 'visitor', 'self', 'me']);
    const SELF_CLASSES = [
        'user',
        'outgoing',
        'outbound',
        'chasitor',
        'enduser',
        'end-user',
        'customer',
        'visitor',
        'self',
        'cx-you',
        'lp_visitor',
        'lpc_message_visitor',
    ];
    const IGNORED_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEMPLATE', 'LINK', 'META']);
    const CHROME_BUTTON_RE = /^(?:show more|show less|close|close chat|go back|more actions|minimize|minimise|minimize chat pane|minimise chat pane|open the chat menu|minimize the chat window|send|attach|emoji|sound|print|like|dislike|end chat|end conversation)$/i;
    const STATUS_LINE_RE = /^(?:delivered|read|sent|sending|just now|show more|show less|\d{1,2}:\d{2}\s*(?:am|pm)?)$/i;

    const deepInnerText = (node) => {
        if (!node) return '';
        if (node.nodeType === 3) return node.nodeValue || '';
        if (node.nodeType !== 1 && node.nodeType !== 11) return '';
        if (node.nodeType === 1) {
            if (IGNORED_TAGS.has(node.tagName)) return '';
            try {
                const st = window.getComputedStyle(node);
                if (st && (st.display === 'none' || st.visibility === 'hidden')) return '';
            } catch (_e) {}
        }
        const parts = [];
        if (node.shadowRoot) {
            const srText = deepInnerText(node.shadowRoot);
            if (srText) parts.push(srText);
        }
        if (node.nodeType === 1 && node.tagName === 'SLOT' && typeof node.assignedNodes === 'function') {
            for (const assigned of node.assignedNodes({ flatten: true })) {
                const t = deepInnerText(assigned);
                if (t) parts.push(t);
            }
            return parts.join('\n');
        }
        if (node.childNodes && node.childNodes.length > 0) {
            for (const child of node.childNodes) {
                const t = deepInnerText(child);
                if (t) parts.push(t);
            }
        } else if (node.innerText) {
            parts.push(node.innerText);
        }
        return parts.join('\n');
    };

    const isSelfElement = (el) => {
        let cur = el;
        while (cur && cur !== container) {
            if (cur.getAttribute) {
                const ds = (cur.getAttribute('data-sender') || '').trim().toLowerCase();
                const dat = (cur.getAttribute('data-author-type') || '').trim().toLowerCase();
                if (SELF_SENDERS.has(ds) || SELF_SENDERS.has(dat)) return true;
            }
            if (cur.classList) {
                for (const cls of SELF_CLASSES) {
                    if (cur.classList.contains(cls)) return true;
                }
            }
            cur = cur.parentElement || (cur.getRootNode && cur.getRootNode().host) || null;
        }
        return false;
    };

    const isTypingPlaceholder = (text) => text === '...' || text === '…' || text === '•••';

    const normLine = (line) => line.replace(/\s+/g, ' ').trim();

    const getSentInfo = () => {
        const set = new Set();
        const recent = new Set();
        const now = Date.now();
        const perm = window.__serviceSeekerSentSet;
        if (Array.isArray(perm)) {
            for (const s of perm) {
                if (typeof s === 'string' && s.trim()) {
                    for (const part of s.split('\n')) {
                        const n = normLine(part);
                        if (n) set.add(n);
                    }
                }
            }
        }
        const arr = window.__serviceSeekerSentTexts;
        if (Array.isArray(arr)) {
            for (const item of arr) {
                if (item && typeof item.text === 'string' && item.text.trim()) {
                    const isRecent = typeof item.at === 'number' && (now - item.at) <= 4500;
                    for (const part of item.text.split('\n')) {
                        const n = normLine(part);
                        if (n) {
                            set.add(n);
                            if (isRecent) recent.add(n);
                        }
                    }
                }
            }
        }
        return { set, recent };
    };

    const extractRemoteText = (el, rawText) => {
        const { set: sentSet, recent: recentSentSet } = getSentInfo();
        const prevLines = emittedLineSets.get(el) || new Set();
        const rawLines = rawText.split('\n').map(normLine).filter(Boolean);
        const hasStatusMarker = rawLines.some((l) => STATUS_LINE_RE.test(l));
        const kept = [];
        for (const line of rawLines) {
            if (STATUS_LINE_RE.test(line)) continue;
            if (isTypingPlaceholder(line)) continue;
            if (prevLines.has(line)) continue;
            // Suppress exact echoes of our own sent messages; short replies (<= 12 chars)
            // are suppressed when sent within the last 4.5s or when accompanied by a receipt marker.
            if (recentSentSet.has(line)) continue;
            if (sentSet.has(line) && (hasStatusMarker || line.length > 12)) continue;
            kept.push(line);
        }
        return kept.join('\n').trim();
    };

    const rememberEmittedLines = (el, text) => {
        const prev = emittedLineSets.get(el) || new Set();
        for (const line of text.split('\n').map(normLine).filter(Boolean)) {
            prev.add(line);
        }
        emittedLineSets.set(el, prev);
    };

    const getSenderLabel = (el) => (
        (el.getAttribute && (el.getAttribute('data-sender') || el.getAttribute('data-author-type')))
        || 'remote'
    );

    const extractInitialMessage = (el) => {
        if (!el || isSelfElement(el)) return null;
        const raw = (deepInnerText(el) || el.innerText || '').trim();
        if (!raw || isTypingPlaceholder(raw)) return null;
        const clean = extractRemoteText(el, raw);
        emittedText.set(el, raw);
        if (!clean) return null;
        rememberEmittedLines(el, clean);
        return { type: 'message', sender: getSenderLabel(el), text: clean };
    };

    const collectQuickReplies = () => {
        if (!quickReplySelector) return [];
        const btns = deepQuerySelectorAll(document, quickReplySelector);
        return btns
            .filter((b) => {
                const style = window.getComputedStyle(b);
                return style.display !== 'none' && style.visibility !== 'hidden' && !b.disabled;
            })
            .map((b) => (b.innerText || b.textContent || '').trim())
            .filter((t) => Boolean(t) && !CHROME_BUTTON_RE.test(t));
    };

    const collectCandidates = () => {
        if (remoteSelector) {
            const matched = deepQuerySelectorAll(container, remoteSelector);
            if (matched.length > 0) return matched;
        }
        return Array.from(container.children).filter((el) => !IGNORED_TAGS.has(el.tagName));
    };

    const initialMessages = [];
    for (const node of collectCandidates()) {
        const msg = extractInitialMessage(node);
        if (msg) initialMessages.push(msg);
    }

    let lastQuickRepliesJson = JSON.stringify(collectQuickReplies());

    const dispatch = (payload) => {
        try {
            if (typeof window[callbackName] === 'function') {
                window[callbackName](payload);
            } else if (window.top && typeof window.top[callbackName] === 'function') {
                window.top[callbackName](payload);
            }
        } catch (_err) {
            // Ignore cross-origin or teardown errors
        }
    };

    const scheduleNodeCheck = (node) => {
        if (!node || isSelfElement(node)) return;
        const text = (deepInnerText(node) || node.innerText || '').trim();
        if (!text || isTypingPlaceholder(text)) return;
        if (emittedText.get(node) === text) return;
        const prevTimer = pendingTimers.get(node);
        if (prevTimer) clearTimeout(prevTimer);
        pendingTimers.set(
            node,
            setTimeout(() => {
                pendingTimers.delete(node);
                if (!node.isConnected || isSelfElement(node)) return;
                const settled = (deepInnerText(node) || node.innerText || '').trim();
                if (!settled || isTypingPlaceholder(settled)) return;
                if (emittedText.get(node) === settled) return;
                emittedText.set(node, settled);
                const clean = extractRemoteText(node, settled);
                if (!clean) return;
                rememberEmittedLines(node, clean);
                dispatch({ type: 'message', sender: getSenderLabel(node), text: clean });
            }, 120)
        );
    };

    const observedRoots = new WeakSet();
    const attachShadowObservers = (root) => {
        if (!root || (root.nodeType !== 1 && root.nodeType !== 11 && root.nodeType !== 9)) return;
        if (root.shadowRoot) {
            attachShadowObservers(root.shadowRoot);
        }
        if ((root === document.body || root.nodeType === 11) && !observedRoots.has(root)) {
            observedRoots.add(root);
            try {
                observer.observe(root, {
                    childList: true,
                    subtree: true,
                    characterData: true,
                });
            } catch (_e) {}
        }
        try {
            if (root.querySelectorAll) {
                for (const el of root.querySelectorAll('*')) {
                    if (el.shadowRoot) attachShadowObservers(el.shadowRoot);
                }
            }
        } catch (_e) {}
    };

    let qrTimer = null;
    const observer = new MutationObserver((mutations) => {
        for (const m of mutations) {
            for (const added of m.addedNodes || []) {
                attachShadowObservers(added);
            }
        }
        for (const node of collectCandidates()) {
            scheduleNodeCheck(node);
        }
        if (!qrTimer) {
            qrTimer = setTimeout(() => {
                qrTimer = null;
                const qrs = collectQuickReplies();
                const qrsJson = JSON.stringify(qrs);
                if (qrsJson !== lastQuickRepliesJson) {
                    lastQuickRepliesJson = qrsJson;
                    if (qrs.length > 0) {
                        dispatch({ type: 'quick_replies', options: qrs });
                    }
                }
            }, 60);
        }
    });

    attachShadowObservers(document.body);

    window.__serviceSeekerObserver = observer;

    return {
        initialMessages,
        initialQuickReplies: JSON.parse(lastQuickRepliesJson),
    };
}
"""


async def attach_mutation_observer(
    surface: ChatSurface,
    *,
    callback_name: str = "__serviceSeekerOnEvent",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Inject a zero-token DOM MutationObserver into `surface.frame` and return initial items."""
    result = await surface.frame.evaluate(
        _OBSERVER_JS,
        {
            "messagesSelector": surface.messages_selector,
            "remoteSelector": surface.remote_message_selector,
            "quickReplySelector": surface.quick_reply_selector,
            "callbackName": callback_name,
        },
    )
    if not isinstance(result, dict):
        return [], []
    return list(result.get("initialMessages") or []), list(result.get("initialQuickReplies") or [])


async def _record_sent_text_in_surface(surface: ChatSurface, text: str) -> None:
    """Persistently record agent-sent messages & clicked quick replies to suppress self-echoes."""
    with contextlib.suppress(Exception):
        await surface.frame.evaluate(
            """(sentText) => {
                const trimmed = String(sentText || '').trim();
                if (!trimmed) return;
                const perm = (window.__serviceSeekerSentSet = window.__serviceSeekerSentSet || []);
                if (!perm.includes(trimmed)) {
                    perm.push(trimmed);
                    if (perm.length > 200) perm.shift();
                }
                const arr = (window.__serviceSeekerSentTexts = window.__serviceSeekerSentTexts || []);
                arr.push({ text: trimmed, at: Date.now() });
                if (arr.length > 200) arr.shift();
            }""",
            text,
        )


async def send_message_in_surface(surface: ChatSurface, text: str) -> None:
    """Type `text` into the chat input and submit it via send button or Enter key."""
    if not surface.input_selector:
        # Menu-first widgets may reveal the text composer only after clicking a topic option
        surface.input_selector = await _first_visible_selector(
            surface.frame,
            (
                "textarea",
                "input[type='text']",
                "[contenteditable='true'][role='textbox']",
                "[contenteditable='true']",
            ),
        )
        if not surface.input_selector:
            raise ValueError("Chat widget has no active text input (menu-only mode).")

    await _record_sent_text_in_surface(surface, text)

    input_loc = surface.frame.locator(surface.input_selector).first
    await input_loc.wait_for(state="visible", timeout=5000)

    tag_name = await input_loc.evaluate("el => el.tagName.toLowerCase()")
    if tag_name in ("textarea", "input"):
        await input_loc.fill(text)
    else:
        await input_loc.click()
        await input_loc.evaluate(
            "(el, val) => { el.textContent = val; el.dispatchEvent(new Event('input', {bubbles: true})); }",
            text,
        )

    if surface.send_button_selector:
        try:
            send_btn = surface.frame.locator(surface.send_button_selector).first
            if (
                await send_btn.count() > 0
                and await send_btn.is_visible()
                and await send_btn.is_enabled()
            ):
                await send_btn.click(timeout=3000)
                return
        except Exception:
            pass

    await input_loc.press("Enter")


async def click_quick_reply_in_surface(surface: ChatSurface, label: str) -> str:
    """Click a quick-reply button matching `label` (exact or case-insensitive substring)."""
    normalized = label.strip().lower()
    buttons = surface.frame.locator(surface.quick_reply_selector)
    count = await buttons.count()

    best_idx: int | None = None
    best_text = ""

    for idx in range(count):
        btn = buttons.nth(idx)
        try:
            if not await btn.is_visible():
                continue
            text = (await btn.inner_text()).strip()
        except Exception:
            continue

        if text.lower() == normalized:
            await _record_sent_text_in_surface(surface, text)
            await btn.click(timeout=3000)
            return text
        if best_idx is None and (normalized in text.lower() or text.lower() in normalized):
            best_idx = idx
            best_text = text

    if best_idx is not None:
        await _record_sent_text_in_surface(surface, best_text)
        await buttons.nth(best_idx).click(timeout=3000)
        return best_text

    raise ValueError(f"Quick-reply button matching {label!r} not found.")


_COOKIE_DISMISS_SELECTORS: tuple[str, ...] = (
    "#onetrust-accept-btn-handler",
    "#onetrust-reject-all-handler",
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
    "#CybotCookiebotDialogBodyButtonDecline",
    "#didomi-notice-agree-button",
    "button[data-testid='cookie-accept']",
    "button[aria-label*='accept cookies' i]",
    "button[aria-label*='reject cookies' i]",
)


async def dismiss_cookie_banner(page: Any) -> bool:
    """Conservatively dismiss common GDPR/cookie overlays that block chat/portal clicks."""
    for sel in _COOKIE_DISMISS_SELECTORS:
        try:
            loc = page.locator(sel).first
            if await loc.count() > 0 and await loc.is_visible():
                await loc.click(timeout=2000)
                await page.wait_for_timeout(300)
                logger.info(f"[Browser] Dismissed cookie overlay via {sel!r}")
                return True
        except Exception:
            continue
    return False


async def install_context_ssrf_guard(
    context: Any,
    *,
    allow_local_http: bool = False,
    log_prefix: str = "Browser",
) -> None:
    """Attach a navigation-request SSRF / DNS-rebinding route guard at the BrowserContext level."""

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
            validate_https_url(req_url, allow_local_http=allow_local_http)
        except SafetyError as exc:
            logger.warning(f"[{log_prefix}] Blocked unsafe navigation to {req_url!r}: {exc}")
            await route.abort("blockedbyclient")
            return

        parsed_req = urlparse(req_url)
        hostname = (parsed_req.hostname or "").lower().rstrip(".")
        if not (allow_local_http and hostname in {"127.0.0.1", "localhost", "::1"}):
            try:
                addr_infos = await asyncio.to_thread(socket.getaddrinfo, hostname, None)
            except OSError:
                addr_infos = []
            for info in addr_infos:
                resolved_ip = str(info[4][0]).split("%", 1)[0]
                try:
                    if is_disallowed_ip(resolved_ip):
                        logger.warning(
                            f"[{log_prefix}] Blocked SSRF redirect to private/internal IP "
                            f"{resolved_ip} ({req_url!r})"
                        )
                        await route.abort("blockedbyclient")
                        return
                except ValueError:
                    continue

        await route.continue_()

    await context.route("**/*", _ssrf_route_guard)
