"""Tiered user notifications (Email for routine outcomes, SMS for urgent/input events)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from loguru import logger

from service_seeker.channels.email.transport import GmailSmtpImapTransport
from service_seeker.channels.voice.driver import create_twilio_client
from service_seeker.config import Settings

if TYPE_CHECKING:
    from service_seeker.core.session_manager import ManagedSession

NotifyEvent = Literal["completed", "needs_followup", "needs_input", "failed"]


def _load_profile_personal_contacts(profile_path: str) -> tuple[str, str]:
    """Return `(email, mobile_phone)` from `profile.yaml` if present, else `("", "")`."""
    if not profile_path:
        return ("", "")
    path = Path(profile_path).expanduser()
    if not path.is_file():
        return ("", "")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        section = data.get("identity") or data.get("personal") if isinstance(data, dict) else None
        if not isinstance(section, dict):
            return ("", "")
        email = str(section.get("email") or "").strip()
        mobile = str(section.get("mobile_phone") or "").strip()
        return (email, mobile)
    except Exception as exc:
        logger.debug(f"[Notifier] Could not read contacts from {path}: {exc}")
        return ("", "")


_SMS_MAX_CHARS = 1200
_SMS_UNICODE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u2014", "-"),
    ("\u2013", "-"),
    ("\u2026", "..."),
    ("\u2022", "-"),
    ("\u2192", "->"),
    ("\u00a0", " "),
)


def normalize_sms_text(text: str, *, max_chars: int = _SMS_MAX_CHARS) -> str:
    """Normalize common Unicode punctuation to GSM-7 ASCII and cap length cleanly."""
    cleaned = (text or "").strip()
    for src, dst in _SMS_UNICODE_REPLACEMENTS:
        cleaned = cleaned.replace(src, dst)
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


class UserNotifier:
    """Delivers session outcome emails (Gmail SMTP) and urgent SMS alerts (Twilio)."""

    def __init__(
        self,
        settings: Settings,
        *,
        email_transport: Any | None = None,
        twilio_client: Any | None = None,
    ) -> None:
        self._settings = settings
        self._email_transport = email_transport
        self._twilio_client = twilio_client
        self._sent_events: set[tuple[str, str]] = set()

    def resolve_email_recipient(self) -> str:
        """Resolve the user's notification email address."""
        if self._settings.notify_email.strip():
            return self._settings.notify_email.strip()
        if self._settings.email_cc_address.strip():
            return self._settings.email_cc_address.strip()
        prof_email, _ = _load_profile_personal_contacts(self._settings.profile_path)
        return prof_email

    def resolve_sms_recipient(self) -> str:
        """Resolve the user's notification mobile number."""
        if self._settings.notify_sms_to.strip():
            return self._settings.notify_sms_to.strip()
        _, prof_mobile = _load_profile_personal_contacts(self._settings.profile_path)
        return prof_mobile

    def _get_email_transport(self) -> GmailSmtpImapTransport | None:
        if self._email_transport is not None:
            return self._email_transport
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return None
        if not (self._settings.email_username and self._settings.email_app_password):
            return None
        self._email_transport = GmailSmtpImapTransport(
            smtp_host=self._settings.email_smtp_host,
            smtp_port=self._settings.email_smtp_port,
            imap_host=self._settings.email_imap_host,
            imap_port=self._settings.email_imap_port,
            username=self._settings.email_username,
            app_password=self._settings.email_app_password,
            sender_name=self._settings.email_sender_name,
            attachment_allowed_dirs=(
                [*self._settings.attachment_allowed_dirs, self._settings.case_attachments_dir]
                if self._settings.attachment_allowed_dirs and self._settings.case_attachments_dir
                else list(self._settings.attachment_allowed_dirs)
            ),
            case_attachments_dir=self._settings.case_attachments_dir,
        )
        return self._email_transport

    def _get_twilio_client(self) -> Any | None:
        if self._twilio_client is not None:
            return self._twilio_client
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return None
        has_auth = bool(
            self._settings.twilio_account_sid
            and (
                (self._settings.twilio_api_key_sid and self._settings.twilio_api_key_secret)
                or self._settings.twilio_auth_token
            )
        )
        if not (has_auth and self._settings.twilio_phone_number):
            return None
        self._twilio_client = create_twilio_client(self._settings)
        return self._twilio_client

    async def send_email(
        self,
        *,
        subject: str,
        body: str,
        attachments: list[str] | None = None,
    ) -> bool:
        """Send an outcome email to the user (optionally attaching downloaded files). Returns True if sent."""
        to_addr = self.resolve_email_recipient()
        transport = self._get_email_transport()
        if not to_addr or transport is None:
            logger.debug("[Notifier] Email not configured; skipping email notification.")
            return False
        try:
            if attachments:
                await transport.send_email(
                    to_addr=to_addr,
                    subject=subject,
                    body=body,
                    attachments=attachments,
                )
            else:
                await transport.send_email(to_addr=to_addr, subject=subject, body=body)
            logger.info(f"[Notifier] Sent email notification to {to_addr}: {subject!r}")
            return True
        except Exception as exc:
            if attachments:
                logger.warning(
                    f"[Notifier] Email with attachments failed ({exc}); retrying without attachments."
                )
                try:
                    await transport.send_email(to_addr=to_addr, subject=subject, body=body)
                    return True
                except Exception as exc2:
                    logger.warning(f"[Notifier] Failed to send email to {to_addr}: {exc2}")
                    return False
            logger.warning(f"[Notifier] Failed to send email to {to_addr}: {exc}")
            return False

    async def send_sms(self, *, body: str) -> bool:
        """Send a concise SMS alert to the user via Twilio. Returns True if sent."""
        to_num = self.resolve_sms_recipient()
        client = self._get_twilio_client()
        from_num = self._settings.twilio_phone_number.strip()
        if not to_num or not from_num or client is None:
            logger.debug("[Notifier] Twilio SMS not configured; skipping SMS notification.")
            return False
        trimmed = normalize_sms_text(body)
        try:
            await asyncio.to_thread(
                client.messages.create,
                from_=from_num,
                to=to_num,
                body=trimmed,
            )
            logger.info(f"[Notifier] Sent SMS notification to {to_num} ({len(trimmed)} chars)")
            return True
        except Exception as exc:
            logger.warning(f"[Notifier] Failed to send SMS to {to_num}: {exc}")
            return False

    def _channels_for(
        self,
        event: NotifyEvent,
        mode: Literal["auto", "email", "sms", "both", "none"],
    ) -> tuple[bool, bool]:
        """Return `(send_email, send_sms)` for a given event and notify mode."""
        if not self._settings.notify_enabled or mode == "none":
            return (False, False)
        if mode == "email":
            return (True, False)
        if mode == "sms":
            return (False, True)
        if mode == "both":
            return (True, True)
        # mode == "auto": routine completion -> email; urgent/input/followup/failure -> SMS + email
        if event == "completed":
            return (True, False)
        return (True, True)

    async def notify_session(
        self,
        session: ManagedSession,
        *,
        event: NotifyEvent,
    ) -> tuple[bool, bool]:
        """Send tiered notifications for a session lifecycle event (deduplicated per event)."""
        dedupe_key = (session.brief.session_id, event)
        if dedupe_key in self._sent_events:
            return (False, False)
        do_email, do_sms = self._channels_for(event, session.brief.notify_mode)
        if not (do_email or do_sms):
            return (False, False)
        self._sent_events.add(dedupe_key)

        company = session.brief.company_name
        sid = session.brief.session_id
        summary = (
            session.status.outcome_summary
            or session.status.pending_question
            or session.status.error_message
            or f"Session state: {session.status.state.value}"
        )

        event_labels = {
            "completed": "Completed",
            "needs_followup": "Follow-up Needed",
            "needs_input": "Input Needed",
            "failed": "Failed",
        }
        label = event_labels[event]

        email_sent = False
        sms_sent = False

        if do_sms:
            sms_labels = {
                "completed": "Done",
                "needs_followup": "Follow-up",
                "needs_input": "Action Needed",
                "failed": "Failed",
            }
            sms_body = f"[{sms_labels[event]}] {company}: {summary}"
            sms_sent = await self.send_sms(body=sms_body)

        if do_email:
            subject = f"[Service Seeker] {label}: {company}"
            transcript_lines = [
                f"[{t.speaker}] {t.text}"
                for t in session.status.transcript[-40:]
                if t.text.strip() and not t.metadata.get("filtered")
            ]
            body_parts = [
                f"Company: {company}",
                f"Channel: {session.brief.channel.value}",
                f"Status: {label} ({session.status.state.value})",
                f"Session ID: {sid}",
                f"Goal: {session.brief.resolution_goal}",
                "",
                f"Summary:\n{summary}",
            ]
            if session.status.pending_question:
                body_parts.append(f"\nPending / Follow-up:\n{session.status.pending_question}")
            if session.status.recording_path:
                body_parts.append(f"\nRecording: {session.status.recording_path}")
            if transcript_lines:
                body_parts.append("\nTranscript:\n" + "\n".join(transcript_lines))
            email_attachments: list[str] | None = None
            if event == "completed":
                raw_dl = session.driver_context.get("downloaded_files") or []
                existing_dl = [str(p) for p in raw_dl if p and Path(str(p)).is_file()][:5]
                if existing_dl:
                    email_attachments = existing_dl
            email_sent = await self.send_email(
                subject=subject,
                body="\n".join(body_parts),
                attachments=email_attachments,
            )

        return (email_sent, sms_sent)

    async def notify_missed_schedule(
        self,
        *,
        job_id: str,
        company_name: str,
        scheduled_for_iso: str,
        reason: str,
    ) -> tuple[bool, bool]:
        """Alert the user via SMS + email when a scheduled session was missed while offline."""
        if not self._settings.notify_enabled:
            return (False, False)
        sms_sent = await self.send_sms(
            body=f"[Missed] {company_name} ({scheduled_for_iso}): {reason}"
        )
        email_sent = await self.send_email(
            subject=f"[Service Seeker] Missed Scheduled Session: {company_name}",
            body=(
                f"Scheduled job {job_id} for {company_name} (scheduled for {scheduled_for_iso}) "
                f"was not launched: {reason}"
            ),
        )
        return (email_sent, sms_sent)
