"""Shared PCI-safe payment-screen and payment-link detection helpers.

Used across browser channels (Portal, Webchat, Webform) to ensure zero screenshots or DOM
dumps are ever sent to an LLM when payment card inputs or hosted payment gateways are visible,
and across Email/SMS channels to surface payment links cleanly to the owner.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

_PAYMENT_GATEWAY_HOST_FRAGMENTS: tuple[str, ...] = (
    "checkout.stripe.com",
    "js.stripe.com",
    "pay.stripe.com",
    "invoice.stripe.com",
    "paypal.com",
    "paypal.me",
    "squareup.com",
    "square.site",
    "braintreegateway.com",
    "adyen.com",
    "ewaypayments.com",
    "eway.io",
    "pinpayments.com",
    "windcave.com",
    "bpoint.com.au",
    "payway.com.au",
    "fatzebra.com.au",
    "commweb.com.au",
    "securepay.com.au",
    "afterpay.com",
    "zip.co",
)

_PAYMENT_INVOICE_HOST_FRAGMENTS: tuple[str, ...] = _PAYMENT_GATEWAY_HOST_FRAGMENTS + (
    "in.xero.com",
    "go.xero.com",
    "servicem8.com",
    "tradifyhq.com",
    "quickbooks.intuit.com",
    "app.squareup.com",
    "myob.com",
    "simprosuite.com",
)

_PAYMENT_PATH_RE = re.compile(
    r"/(?:checkout/pay|pay[-_]?invoice|payment[-_]?details|card[-_]?payment|pay[-_]?now)\b",
    re.IGNORECASE,
)

_PAYMENT_TEXT_CONTEXT_RE = re.compile(
    r"\b(?:pay\s+now|pay\s+online|payment\s+link|pay\s+(?:your\s+)?invoice|"
    r"pay\s+(?:the\s+)?deposit|complete\s+(?:your\s+)?payment|make\s+a\s+payment|"
    r"settle\s+(?:your\s+)?(?:invoice|balance)|click\s+(?:here\s+)?to\s+pay|"
    r"invoice\s+link)\b",
    re.IGNORECASE,
)

_HTTPS_URL_RE = re.compile(r"https://[^\s<>\"'()\[\]{}]+", re.IGNORECASE)

# Lightweight DOM metadata check — NEVER reads `.value` of any input!
_DETECT_PAYMENT_INPUTS_JS = """() => {
  const ccAuto = new Set(['cc-number', 'cc-csc', 'cc-exp', 'cc-exp-month', 'cc-exp-year']);
  const ccAttrRe = /(?:card[-_\\s]?num|credit[-_\\s]?card|debit[-_\\s]?card|cvv|cvc|security[-_\\s]?code|card[-_\\s]?exp|expiry[-_\\s]?date|bsb|iban|sort[-_\\s]?code|routing[-_\\s]?num)/i;
  const inputs = document.querySelectorAll('input, select');
  for (const el of inputs) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const ac = (el.getAttribute('autocomplete') || '').toLowerCase().trim();
    if (ccAuto.has(ac)) return 'autocomplete=' + ac;
    const meta = [
      el.getAttribute('name') || '',
      el.getAttribute('id') || '',
      el.getAttribute('placeholder') || '',
      el.getAttribute('aria-label') || '',
    ].join(' ');
    if (ccAttrRe.test(meta)) return 'card_input';
  }
  return '';
}"""


_STRIPE_BACKGROUND_FRAME_RE = re.compile(
    r"/(?:v\d+/)?(?:m-outer|controller|metrics-controller|hcaptcha-invisible)[^/]*\.html",
    re.IGNORECASE,
)


def _match_payment_gateway_url(url: str) -> str | None:
    """Return matching gateway host/path label if `url` is a hosted payment screen."""
    if not url:
        return None
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    if host == "js.stripe.com" and _STRIPE_BACKGROUND_FRAME_RE.search(path):
        return None
    for frag in _PAYMENT_GATEWAY_HOST_FRAGMENTS:
        if host == frag or host.endswith("." + frag):
            # Ignore generic marketing homepages unless it's a dedicated checkout/pay host
            if frag in ("paypal.com", "squareup.com", "adyen.com") and not re.search(
                r"/(?:checkout|pay|cgi-bin/webscr|invoice)", path, re.IGNORECASE
            ):
                continue
            return host
    if _PAYMENT_PATH_RE.search(path):
        return f"{host}{path[:40]}"
    return None


async def _is_iframe_hidden(frame: Any) -> bool:
    """Return True if `frame` is a hidden or tiny (0x0 / 1px telemetry) child iframe.

    Fails closed (returns False) for main frames, mocks without `frame_element`, or
    any Playwright error so real payment iframes are never skipped.
    """
    frame_element_fn = getattr(frame, "frame_element", None)
    if not callable(frame_element_fn):
        return False
    try:
        el = await frame_element_fn()
        if el is None:
            return False
        box = await el.bounding_box()
        if box is None:
            return True
        return float(box.get("width", 0)) < 40 or float(box.get("height", 0)) < 20
    except Exception:
        return False


async def detect_payment_screen(page: Any) -> str | None:
    """Return a non-empty reason if `page` (or any child iframe) shows a payment screen.

    Inspects only URLs and input metadata (`autocomplete`, `name`, `id`, `placeholder`,
    `aria-label`). Never reads `.value` or captures screenshots.
    """
    try:
        top_url = str(getattr(page, "url", "") or "")
        gw = _match_payment_gateway_url(top_url)
        if gw:
            return f"Payment gateway detected ({gw})"
    except Exception:
        pass

    main_frame = getattr(page, "main_frame", None)
    frames = list(getattr(page, "frames", []) or [page])
    for frame in frames:
        if frame is not main_frame and await _is_iframe_hidden(frame):
            continue
        try:
            f_url = str(getattr(frame, "url", "") or "")
            gw = _match_payment_gateway_url(f_url)
            if gw:
                return f"Payment gateway iframe detected ({gw})"
        except Exception:
            continue
        try:
            hit = await frame.evaluate(_DETECT_PAYMENT_INPUTS_JS)
            if hit:
                return f"Payment card form detected ({hit})"
        except Exception:
            continue
    return None


def extract_payment_urls(text: str) -> list[str]:
    """Extract deduplicated HTTPS payment/invoice links from an email or SMS body."""
    if not text:
        return []
    raw_urls = _HTTPS_URL_RE.findall(text)
    if not raw_urls:
        return []
    has_payment_context = bool(_PAYMENT_TEXT_CONTEXT_RE.search(text))
    found: list[str] = []
    seen: set[str] = set()
    for raw in raw_urls:
        cleaned = raw.rstrip(".,;:!?")
        if cleaned in seen:
            continue
        try:
            parsed = urlparse(cleaned)
        except Exception:
            continue
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            continue
        host = parsed.hostname.lower()
        is_known_host = any(
            host == frag or host.endswith("." + frag) for frag in _PAYMENT_INVOICE_HOST_FRAGMENTS
        )
        is_payment_path = bool(
            re.search(r"/(?:pay|payment|invoice|checkout|billing|receipt)", parsed.path, re.I)
        )
        if is_known_host or (has_payment_context and is_payment_path):
            seen.add(cleaned)
            found.append(cleaned)
    return found
