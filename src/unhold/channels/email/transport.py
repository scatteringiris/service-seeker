"""SMTP + IMAP email transport for Gmail (App Password) with RFC 5322 threading."""

from __future__ import annotations

import asyncio
import contextlib
import email
import imaplib
import mimetypes
import re
import smtplib
from dataclasses import dataclass, field
from email.header import decode_header
from email.message import EmailMessage
from email.utils import formataddr, make_msgid, parseaddr
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

_RE_PREFIX_RE = re.compile(r"^(?:(?:re|fwd|fw)\s*:\s*)+", re.IGNORECASE)
_QUOTE_SPLIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\nOn [^\n]+(?:\n[^\n]+)?wrote:\s*(?:\n|$)", re.IGNORECASE),
    re.compile(r"\n-{2,}\s*Original Message\s*-{2,}", re.IGNORECASE),
    re.compile(r"\nFrom:\s+.+\nSent:\s+", re.IGNORECASE),
)


@dataclass
class InboundEmail:
    """Normalized inbound email message fetched from IMAP."""

    uid: str
    message_id: str
    in_reply_to: str
    references: list[str]
    from_addr: str
    to_addr: str
    cc_addr: str
    subject: str
    body_text: str
    headers: dict[str, str] = field(default_factory=dict)
    date: str = ""
    attachments: list[tuple[str, bytes]] = field(default_factory=list)
    raw_body_text: str = ""
    auth_results: str = ""
    is_unread: bool = True


class EmailTransport(Protocol):
    """Protocol implemented by GmailSmtpImapTransport and test doubles."""

    async def send_email(
        self,
        *,
        to_addr: str,
        subject: str,
        body: str,
        cc_addr: str = "",
        in_reply_to: str = "",
        references: list[str] | None = None,
        attachments: list[str] | None = None,
    ) -> str:
        """Send an email and return its generated RFC 5322 Message-ID."""

    async def fetch_thread_replies(
        self,
        *,
        thread_message_ids: set[str],
        normalized_subject: str,
        remote_addr: str,
        seen_message_ids: set[str],
    ) -> list[InboundEmail]:
        """Fetch unseen inbound replies belonging to the specified email thread."""


def normalize_subject(subject: str) -> str:
    """Strip leading Re:/Fwd: prefixes and collapse whitespace for thread matching."""
    cleaned = _RE_PREFIX_RE.sub("", (subject or "").strip())
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    parts: list[str] = []
    for chunk, charset in decode_header(value):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(charset or "utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return "".join(parts).strip()


def strip_quoted_reply(text: str) -> str:
    """Remove quoted prior thread history so the LLM sees only the new reply."""
    cleaned = text.replace("\r\n", "\n")
    for pattern in _QUOTE_SPLIT_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            cleaned = cleaned[: match.start()]
    lines = [line for line in cleaned.splitlines() if not line.lstrip().startswith(">")]
    return "\n".join(lines).strip()


def _extract_attachments(msg: email.message.Message) -> list[tuple[str, bytes]]:
    """Extract (filename, payload_bytes) for any non-inline attachments."""
    items: list[tuple[str, bytes]] = []
    if not msg.is_multipart():
        return items
    for part in msg.walk():
        filename = part.get_filename()
        if not filename:
            continue
        decoded_name = _decode_mime_header(filename)
        payload = part.get_payload(decode=True)
        if decoded_name and isinstance(payload, bytes):
            items.append((decoded_name, payload))
    return items


def _extract_raw_body(msg: email.message.Message) -> str:
    """Extract plain text body WITHOUT stripping forwarded/quoted sections."""
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "").lower()
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").replace("\r\n", "\n").strip()
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if isinstance(payload, bytes):
                    charset = part.get_content_charset() or "utf-8"
                    html = payload.decode(charset, errors="replace")
                    plain = re.sub(r"<[^>]+>", " ", html)
                    return re.sub(r"\s+", " ", plain).strip()
        return ""

    payload = msg.get_payload(decode=True)
    if isinstance(payload, bytes):
        charset = msg.get_content_charset() or "utf-8"
        return payload.decode(charset, errors="replace").replace("\r\n", "\n").strip()
    return str(msg.get_payload() or "").replace("\r\n", "\n").strip()


def _extract_plain_body(msg: email.message.Message) -> str:
    return strip_quoted_reply(_extract_raw_body(msg))


class GmailSmtpImapTransport:
    """Standard SSL SMTP + IMAP transport using a Gmail App Password."""

    def __init__(
        self,
        *,
        username: str,
        app_password: str,
        sender_name: str = "Unhold Assistant",
        smtp_host: str = "smtp.gmail.com",
        smtp_port: int = 465,
        imap_host: str = "imap.gmail.com",
        imap_port: int = 993,
        case_attachments_dir: str = "",
    ) -> None:
        self._username = username.strip()
        self._app_password = app_password.replace(" ", "").strip()
        self._sender_name = sender_name.strip() or self._username
        self._smtp_host = smtp_host
        self._smtp_port = smtp_port
        self._imap_host = imap_host
        self._imap_port = imap_port
        self._case_attachments_dir = case_attachments_dir.strip()

    async def verify_connection(self) -> dict[str, bool]:
        """Verify both SMTP and IMAP authentication succeed."""
        return await asyncio.to_thread(self._verify_sync)

    @contextlib.contextmanager
    def _open_smtp(self, *, timeout: float = 15) -> Any:
        """Open an authenticated SMTP connection using SSL (port 465) or STARTTLS (port 587/other)."""
        if int(self._smtp_port) == 465:
            with smtplib.SMTP_SSL(self._smtp_host, self._smtp_port, timeout=timeout) as smtp:
                smtp.login(self._username, self._app_password)
                yield smtp
        else:
            with smtplib.SMTP(self._smtp_host, self._smtp_port, timeout=timeout) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                smtp.login(self._username, self._app_password)
                yield smtp

    def _verify_sync(self) -> dict[str, bool]:
        smtp_ok = False
        imap_ok = False
        with self._open_smtp(timeout=15):
            smtp_ok = True
        with imaplib.IMAP4_SSL(self._imap_host, self._imap_port) as imap:
            imap.login(self._username, self._app_password)
            imap.select("INBOX", readonly=True)
            imap_ok = True
        return {"smtp": smtp_ok, "imap": imap_ok}

    async def send_email(
        self,
        *,
        to_addr: str,
        subject: str,
        body: str,
        cc_addr: str = "",
        in_reply_to: str = "",
        references: list[str] | None = None,
        attachments: list[str] | None = None,
    ) -> str:
        """Send an outbound email over SMTP SSL (with optional attachments) and return its Message-ID."""
        return await asyncio.to_thread(
            self._send_sync,
            to_addr,
            subject,
            body,
            cc_addr,
            in_reply_to,
            references or [],
            attachments or [],
        )

    def _send_sync(
        self,
        to_addr: str,
        subject: str,
        body: str,
        cc_addr: str,
        in_reply_to: str,
        references: list[str],
        attachments: list[str] | None = None,
    ) -> str:
        domain = self._username.split("@", 1)[1] if "@" in self._username else "localhost"
        msg_id = make_msgid(domain=domain)

        msg = EmailMessage()
        msg["From"] = formataddr((self._sender_name, self._username))
        msg["To"] = to_addr
        if cc_addr and cc_addr.strip().lower() != to_addr.strip().lower():
            msg["Cc"] = cc_addr.strip()
        msg["Subject"] = subject.strip()
        msg["Message-ID"] = msg_id
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
        if references:
            msg["References"] = " ".join(references)
        msg.set_content(body.strip() + "\n")

        attached_names: list[str] = []
        if attachments:
            from unhold.core.safety import (
                DEFAULT_MAX_EMAIL_ATTACHMENT_BYTES,
                DEFAULT_MAX_TOTAL_ATTACHMENT_BYTES,
                validate_attachment_paths,
            )

            validated_paths = validate_attachment_paths(
                attachments,
                max_bytes=DEFAULT_MAX_EMAIL_ATTACHMENT_BYTES,
                max_total_bytes=DEFAULT_MAX_TOTAL_ATTACHMENT_BYTES,
                case_attachments_dir=self._case_attachments_dir or None,
            )
            total_b64_bytes = 0
            max_b64_total = 18 * 1024 * 1024
            for validated in validated_paths:
                file_path = Path(validated)
                raw_bytes = file_path.read_bytes()
                b64_size = ((len(raw_bytes) + 2) // 3) * 4
                total_b64_bytes += b64_size
                if total_b64_bytes > max_b64_total:
                    raise ValueError(
                        f"Total base64-encoded attachment size exceeds limit ({total_b64_bytes} bytes)"
                    )
                ctype, encoding = mimetypes.guess_type(str(file_path))
                if ctype is None or encoding is not None:
                    ctype = "application/octet-stream"
                maintype, subtype = ctype.split("/", 1)
                msg.add_attachment(
                    raw_bytes,
                    maintype=maintype,
                    subtype=subtype,
                    filename=file_path.name,
                )
                attached_names.append(file_path.name)

        with self._open_smtp(timeout=20) as smtp:
            smtp.send_message(msg)

        logger.info(
            f"[Email] Sent email to={to_addr!r} cc={cc_addr!r} subject={subject!r} "
            f"attachments={attached_names} id={msg_id}"
        )
        return msg_id

    async def fetch_thread_replies(
        self,
        *,
        thread_message_ids: set[str],
        normalized_subject: str,
        remote_addr: str,
        seen_message_ids: set[str],
    ) -> list[InboundEmail]:
        """Fetch unseen inbound replies matching our thread headers or subject/domain."""
        return await asyncio.to_thread(
            self._fetch_sync,
            thread_message_ids,
            normalized_subject,
            remote_addr,
            seen_message_ids,
        )

    def _fetch_sync(
        self,
        thread_message_ids: set[str],
        normalized_subject: str,
        remote_addr: str,
        seen_message_ids: set[str],
    ) -> list[InboundEmail]:
        replies: list[InboundEmail] = []
        own_lower = self._username.lower()
        remote_domain = remote_addr.split("@", 1)[1].lower() if "@" in remote_addr else ""

        with imaplib.IMAP4_SSL(self._imap_host, self._imap_port) as imap:
            imap.login(self._username, self._app_password)
            imap.select("INBOX", readonly=True)

            status, data = imap.uid("search", None, "ALL")
            if status != "OK" or not data or not data[0]:
                return []

            uids = data[0].split()[-40:]  # Inspect latest 40 inbox messages
            for raw_uid in uids:
                uid_str = raw_uid.decode("ascii", errors="ignore")
                f_status, msg_data = imap.uid("fetch", raw_uid, "(RFC822)")
                if f_status != "OK" or not msg_data:
                    continue
                raw_bytes = None
                for item in msg_data:
                    if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                        raw_bytes = item[1]
                        break
                if not raw_bytes:
                    continue

                parsed = email.message_from_bytes(raw_bytes)
                msg_id = (parsed.get("Message-ID") or f"<uid-{uid_str}>").strip()
                if msg_id in seen_message_ids or msg_id in thread_message_ids:
                    continue

                _, from_email = parseaddr(parsed.get("From") or "")
                from_lower = from_email.strip().lower()
                if not from_lower or from_lower == own_lower:
                    continue

                in_reply_to = (parsed.get("In-Reply-To") or "").strip()
                refs = [r.strip() for r in (parsed.get("References") or "").split() if r.strip()]
                subject = _decode_mime_header(parsed.get("Subject"))
                norm_subj = normalize_subject(subject)

                header_match = bool(
                    (in_reply_to and in_reply_to in thread_message_ids)
                    or any(r in thread_message_ids for r in refs)
                )
                subject_domain_match = bool(
                    normalized_subject
                    and norm_subj == normalized_subject
                    and (not remote_domain or from_lower.endswith(f"@{remote_domain}"))
                )
                if not (header_match or subject_domain_match):
                    continue

                hdrs = {
                    k: _decode_mime_header(v)
                    for k, v in parsed.items()
                    if k.lower()
                    in (
                        "auto-submitted",
                        "precedence",
                        "x-autoreply",
                        "x-autorespond",
                        "x-auto-response-suppress",
                    )
                }
                raw_body = _extract_raw_body(parsed)
                replies.append(
                    InboundEmail(
                        uid=uid_str,
                        message_id=msg_id,
                        in_reply_to=in_reply_to,
                        references=refs,
                        from_addr=from_lower,
                        to_addr=_decode_mime_header(parsed.get("To")),
                        cc_addr=_decode_mime_header(parsed.get("Cc")),
                        subject=subject,
                        body_text=strip_quoted_reply(raw_body),
                        headers=hdrs,
                        date=_decode_mime_header(parsed.get("Date")),
                        attachments=_extract_attachments(parsed),
                        raw_body_text=raw_body,
                        auth_results=_decode_mime_header(parsed.get("Authentication-Results")),
                    )
                )

        return replies

    async def fetch_inbox_messages(
        self,
        *,
        limit: int = 50,
        unseen_only: bool = False,
    ) -> list[InboundEmail]:
        """Fetch recent INBOX messages using BODY.PEEK[] (does not mark unread mail as read)."""
        return await asyncio.to_thread(self._fetch_inbox_sync, limit, unseen_only)

    def _fetch_inbox_sync(self, limit: int, unseen_only: bool) -> list[InboundEmail]:
        messages: list[InboundEmail] = []
        own_lower = self._username.lower()
        criteria = "UNSEEN" if unseen_only else "ALL"

        with imaplib.IMAP4_SSL(self._imap_host, self._imap_port) as imap:
            imap.login(self._username, self._app_password)
            imap.select("INBOX", readonly=True)

            status, data = imap.uid("search", None, criteria)
            if status != "OK" or not data or not data[0]:
                return []

            _, unseen_data = imap.uid("search", None, "UNSEEN")
            unseen_uids = set(unseen_data[0].split()) if unseen_data and unseen_data[0] else set()

            uids = data[0].split()[-max(1, limit) :]
            for raw_uid in uids:
                uid_str = raw_uid.decode("ascii", errors="ignore")
                f_status, msg_data = imap.uid("fetch", raw_uid, "(BODY.PEEK[])")
                if f_status != "OK" or not msg_data:
                    continue
                raw_bytes = None
                for item in msg_data:
                    if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], bytes):
                        raw_bytes = item[1]
                        break
                if not raw_bytes:
                    continue

                parsed = email.message_from_bytes(raw_bytes)
                msg_id = (parsed.get("Message-ID") or f"<uid-{uid_str}>").strip()
                _, from_email = parseaddr(parsed.get("From") or "")
                from_lower = from_email.strip().lower()
                if not from_lower or from_lower == own_lower:
                    continue

                in_reply_to = (parsed.get("In-Reply-To") or "").strip()
                refs = [r.strip() for r in (parsed.get("References") or "").split() if r.strip()]
                subject = _decode_mime_header(parsed.get("Subject"))
                raw_body = _extract_raw_body(parsed)
                hdrs = {
                    k: _decode_mime_header(v)
                    for k, v in parsed.items()
                    if k.lower()
                    in (
                        "auto-submitted",
                        "precedence",
                        "x-autoreply",
                        "x-autorespond",
                        "x-auto-response-suppress",
                        "reply-to",
                    )
                }
                auth_headers = [
                    _decode_mime_header(v) for v in (parsed.get_all("Authentication-Results") or [])
                ]
                top_auth_header = auth_headers[0] if auth_headers else ""
                messages.append(
                    InboundEmail(
                        uid=uid_str,
                        message_id=msg_id,
                        in_reply_to=in_reply_to,
                        references=refs,
                        from_addr=from_lower,
                        to_addr=_decode_mime_header(parsed.get("To")),
                        cc_addr=_decode_mime_header(parsed.get("Cc")),
                        subject=subject,
                        body_text=strip_quoted_reply(raw_body),
                        headers=hdrs,
                        date=_decode_mime_header(parsed.get("Date")),
                        attachments=_extract_attachments(parsed),
                        raw_body_text=raw_body,
                        auth_results=top_auth_header,
                        is_unread=raw_uid in unseen_uids,
                    )
                )

        return messages

    async def archive_messages(
        self,
        uids: list[str],
        *,
        label: str = "Unhold/Archived",
    ) -> int:
        """Archive Gmail INBOX messages into `label` + All Mail (archive-only, never deletes)."""
        cleaned = [u.strip() for u in uids if u and u.strip()]
        if not cleaned:
            return 0
        return await asyncio.to_thread(self._archive_sync, cleaned, label)

    def _archive_sync(self, uids: list[str], label: str) -> int:
        archived = 0
        safe_label = label.strip().replace('"', "")
        fallback_label = safe_label.replace("/", "-") if "/" in safe_label else ""
        active_label = safe_label
        with imaplib.IMAP4_SSL(self._imap_host, self._imap_port) as imap:
            imap.login(self._username, self._app_password)
            if active_label:
                try:
                    imap.create(f'"{active_label}"')
                except Exception:
                    pass  # Label already exists
            imap.select("INBOX", readonly=False)
            for uid_str in uids:
                try:
                    if active_label:
                        c_status, _ = imap.uid("COPY", uid_str, f'"{active_label}"')
                        if c_status != "OK" and fallback_label and active_label != fallback_label:
                            # Non-Gmail servers with '.' hierarchy delimiters reject '/' in folder names
                            try:
                                imap.create(f'"{fallback_label}"')
                            except Exception:
                                pass
                            c_status, _ = imap.uid("COPY", uid_str, f'"{fallback_label}"')
                            if c_status == "OK":
                                active_label = fallback_label
                        if c_status != "OK":
                            logger.warning(
                                f"[Email] Failed to apply label {active_label!r} to UID {uid_str}; skipping archive"
                            )
                            continue
                    imap.uid("STORE", uid_str, "+FLAGS", r"(\Seen \Deleted)")
                    archived += 1
                except Exception as exc:
                    logger.warning(f"[Email] Failed archiving UID {uid_str}: {exc}")
            if archived > 0:
                imap.expunge()
        logger.info(f"[Email] Archived {archived}/{len(uids)} message(s) to label={active_label!r}")
        return archived
