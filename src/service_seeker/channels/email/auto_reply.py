"""Zero-token email auto-responder filtering and ticket/reference number extraction."""

from __future__ import annotations

import re
from typing import Literal

import httpx
from loguru import logger

_GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

_AUTO_REPLY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bthis is an automated (?:email|message|reply|response|acknowledgement|acknowledgment)\b",
        r"\bplease do not reply to this (?:automated )?(?:email|message)\b",
        r"\bwe have received your (?:email|enquiry|inquiry|message|request)\b",
        r"\bthank you for (?:contacting|reaching out to|emailing) [^\n]{1,60}(?:we(?:'ve| have) received|your (?:ticket|request|enquiry|case))\b",
        r"\byour (?:request|ticket|case|enquiry|inquiry) (?:has been )?(?:received|logged|created|assigned)\b",
        r"\b(?:a member of our team|one of our (?:agents|specialists|representatives)) will (?:be in touch|get back to you|respond|reply)\b",
        r"\bout of office\b",
        r"\bautomatic reply\b",
    )
)

_TICKET_ID_RE = re.compile(
    r"\b(?:ticket|case|reference|ref|request|enquiry|inquiry)\s*"
    r"(?:id|no\.?|number|#)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9-]{3,20})\b",
    re.IGNORECASE,
)

_HUMAN_ACTION_HINT_RE = re.compile(
    r"\b(?:could you please|can you please|please provide|please confirm|"
    r"i(?:'ve| have) (?:processed|updated|checked|booked|cancelled|refunded|attached)|"
    r"happy to help|kind regards|warm regards|best regards)\b",
    re.IGNORECASE,
)


_BOUNCE_SENDER_RE = re.compile(
    r"(?:mailer-daemon|postmaster|mail-daemon|bounce)",
    re.IGNORECASE,
)

_BOUNCE_TEXT_RE = re.compile(
    r"(?:delivery status notification \(failure\)|address not found|"
    r"550[\s-]5\.1\.1|undeliverable|message not delivered|recipient address rejected|"
    r"user unknown|mailbox unavailable)",
    re.IGNORECASE,
)


def is_bounce_email(
    *,
    from_addr: str,
    subject: str,
    body: str,
    headers: dict[str, str] | None = None,
) -> bool:
    """Return True if an inbound message is a delivery failure / bounce notification."""
    if _BOUNCE_SENDER_RE.search(from_addr or ""):
        return True
    combined = f"{subject}\n{body}"
    return bool(_BOUNCE_TEXT_RE.search(combined))


def extract_ticket_reference(subject: str, body: str) -> str | None:
    """Extract a ticket/case/reference ID from an email subject or body if present."""
    for text in (subject, body):
        for match in _TICKET_ID_RE.finditer(text or ""):
            token = match.group(1).strip()
            if any(ch.isdigit() for ch in token):
                return token
    return None


def classify_email_reply_heuristic(
    *,
    subject: str,
    body: str,
    headers: dict[str, str] | None = None,
) -> Literal["auto_acknowledgement", "human_reply", "ambiguous"]:
    """Fast 0ms local triage distinguishing automated ticket acks from live human replies."""
    hdrs = {k.lower(): v.lower() for k, v in (headers or {}).items()}
    auto_submitted = hdrs.get("auto-submitted", "")
    if auto_submitted and auto_submitted != "no":
        return "auto_acknowledgement"
    if hdrs.get("x-autoreply") or hdrs.get("x-autorespond"):
        return "auto_acknowledgement"
    if "auto_reply" in hdrs.get("precedence", ""):
        return "auto_acknowledgement"

    combined = f"{subject}\n{body}".strip()
    if not combined:
        return "ambiguous"

    matches_auto = any(p.search(combined) for p in _AUTO_REPLY_PATTERNS)
    matches_human = bool(_HUMAN_ACTION_HINT_RE.search(body))

    if matches_auto and not matches_human:
        return "auto_acknowledgement"
    if matches_human and not matches_auto:
        return "human_reply"
    return "ambiguous"


async def classify_email_reply_with_decisions_api(
    *,
    subject: str,
    body: str,
    resolution_goal: str,
    api_key: str,
    model: str = "gemini-decision-1",
    timeout: float = 4.0,
) -> Literal["auto_acknowledgement", "human_reply"]:
    """Classify an ambiguous inbound email via Google's zero-output-token Decisions API."""
    if not api_key:
        return "human_reply"

    payload = {
        "model": model,
        "input": (
            f"Caller resolution goal: {resolution_goal}\n"
            f"Email Subject: {subject}\n"
            f"Email Body:\n{body[:2000]}"
        ),
        "questions": {
            "reply_type": {
                "type": "choice",
                "instructions": "Classify whether this inbound customer service email is an automated acknowledgement or a substantive human reply.",
                "criteria": {
                    "auto_acknowledgement": (
                        "Automated ticket receipt, out-of-office notice, or 'we received your "
                        "email and will respond in X business days' message requiring no reply."
                    ),
                    "human_reply": (
                        "Substantive response from a representative answering the question, "
                        "requesting verification/information, offering options, or confirming resolution."
                    ),
                },
            }
        },
    }
    try:
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.post(
                _GEMINI_DECISIONS_URL,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        choice = (
            str(data.get("answers", {}).get("reply_type", {}).get("choice", "")).strip().lower()
        )
        if choice == "auto_acknowledgement":
            return "auto_acknowledgement"
    except Exception as exc:
        logger.warning(f"[EmailAutoReply] Decisions API failed, treating as human_reply: {exc}")
    return "human_reply"
