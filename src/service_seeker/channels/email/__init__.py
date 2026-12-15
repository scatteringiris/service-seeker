"""Email channel driver (SMTP + IMAP), auto-responder filter, and prompts."""

from service_seeker.channels.email.auto_reply import (
    classify_email_reply_heuristic,
    classify_email_reply_with_decisions_api,
    extract_ticket_reference,
)
from service_seeker.channels.email.driver import EmailChannelDriver
from service_seeker.channels.email.prompts import (
    EMAIL_TOOLS,
    build_email_system_instructions,
)
from service_seeker.channels.email.transport import (
    EmailTransport,
    GmailSmtpImapTransport,
    InboundEmail,
    normalize_subject,
    strip_quoted_reply,
)

__all__ = [
    "EMAIL_TOOLS",
    "EmailChannelDriver",
    "EmailTransport",
    "GmailSmtpImapTransport",
    "InboundEmail",
    "build_email_system_instructions",
    "classify_email_reply_heuristic",
    "classify_email_reply_with_decisions_api",
    "extract_ticket_reference",
    "normalize_subject",
    "strip_quoted_reply",
]
