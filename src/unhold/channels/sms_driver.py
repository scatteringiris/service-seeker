"""Outbound SMS channel driver for contacting tradies / businesses via Twilio SMS.

Strictly enforces:
- Target validation via `validate_voice_target` (blocks emergency/premium numbers)
- Hard per-session outbound SMS cap (`_MAX_OUTBOUND_SMS_PER_SESSION = 5`) to prevent loops/pumping
- Clean integration with `SessionManager` and `CaseStore` (waits in `WAITING_IN_QUEUE` for reply)
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from loguru import logger
from twilio.rest import Client

from unhold.channels.base import ChannelDriver
from unhold.config import Settings, get_settings
from unhold.core.models import TERMINAL_STATES, ChannelType, SessionState
from unhold.core.safety import validate_voice_target
from unhold.core.text_style import sanitize_written_text

if TYPE_CHECKING:
    from unhold.core.session_manager import ManagedSession

_MAX_OUTBOUND_SMS_PER_SESSION = 5
_MAX_SMS_PER_NUMBER_PER_DAY = 8
_DAY_SECS = 86400.0


class SmsChannelDriver(ChannelDriver):
    """Twilio-backed outbound SMS channel for tradies and SMS-friendly businesses."""

    @property
    def channel_type(self) -> ChannelType:
        return ChannelType.SMS

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._opted_out_numbers: set[str] = set()
        self._daily_sends_by_number: dict[str, list[float]] = {}

    def mark_opted_out(self, phone_e164: str) -> None:
        """Record a STOP/opt-out from a recipient so we never text them again."""
        if phone_e164:
            self._opted_out_numbers.add(phone_e164)

    def is_opted_out(self, phone_e164: str) -> bool:
        return phone_e164 in self._opted_out_numbers

    def _check_and_record_daily_limit(self, to_e164: str) -> None:
        if self.is_opted_out(to_e164):
            raise ValueError(f"Recipient {to_e164} has opted out (STOP); refusing to send SMS.")
        now = time.monotonic()
        recent = [
            ts for ts in self._daily_sends_by_number.get(to_e164, []) if (now - ts) < _DAY_SECS
        ]
        if len(recent) >= _MAX_SMS_PER_NUMBER_PER_DAY:
            raise ValueError(
                f"Daily outbound SMS cap ({_MAX_SMS_PER_NUMBER_PER_DAY}) reached for {to_e164}."
            )
        recent.append(now)
        self._daily_sends_by_number[to_e164] = recent

    def _build_initial_sms(self, session: ManagedSession) -> str:
        brief = session.brief
        raw_assistant = (self._settings.assistant_name or "an assistant").strip()
        assistant = raw_assistant.split()[0] if raw_assistant else "Assistant"
        caller = brief.caller_name or "my client"
        avail = brief.context_facts.get("availability", "").strip()
        suburb = (
            brief.context_facts.get("suburb")
            or brief.context_facts.get("city")
            or brief.context_facts.get("town")
            or brief.context_facts.get("postcode")
            or brief.context_facts.get("zip")
            or ""
        ).strip()
        has_prior_contact = (
            str(brief.context_facts.get("has_prior_outbound_contact", "")).strip().lower() == "true"
        )
        if has_prior_contact:
            intro = f"Hi there, following up for {caller} -"
        elif brief.disclose_ai:
            intro = f"Hi there, I'm {assistant}, {caller}'s automated assistant."
        else:
            intro = f"Hi there, I'm {assistant} helping {caller}."
        parts = [intro, brief.resolution_goal.strip()]
        if suburb:
            parts.append(f"Location: {suburb}.")
        if avail:
            parts.append(f"Availability: {avail}.")
        parts.append("Any chance you could share a rough quote and your next availability? Thanks!")
        return sanitize_written_text(" ".join(parts))[:450]

    def _send_twilio_sms_sync(self, to_e164: str, body: str) -> str:
        if not self._settings.twilio_phone_number:
            raise RuntimeError("TWILIO_PHONE_NUMBER is not configured for outbound SMS.")
        if self._settings.twilio_api_key_sid and self._settings.twilio_api_key_secret:
            client = Client(
                self._settings.twilio_api_key_sid,
                self._settings.twilio_api_key_secret,
                self._settings.twilio_account_sid,
            )
        elif self._settings.twilio_account_sid and self._settings.twilio_auth_token:
            client = Client(
                self._settings.twilio_account_sid,
                self._settings.twilio_auth_token,
            )
        else:
            raise RuntimeError("Twilio credentials are not configured for outbound SMS.")
        msg = client.messages.create(
            to=to_e164,
            from_=self._settings.twilio_phone_number,
            body=body,
        )
        return str(msg.sid)

    async def start_session(self, session: ManagedSession) -> None:
        to_e164 = validate_voice_target(
            session.brief.target,
            safe_mode=self._settings.safe_mode,
            allowed_numbers=self._settings.safe_mode_allowed_numbers,
            default_region=self._settings.default_region,
        )
        body = sanitize_written_text(
            session.brief.context_facts.get("initial_sms_body", "").strip()
            or self._build_initial_sms(session)
        )
        self._check_and_record_daily_limit(to_e164)
        session.set_state(SessionState.CONNECTING, detail=f"Sending SMS to {to_e164}")
        sid = await asyncio.to_thread(self._send_twilio_sms_sync, to_e164, body)
        session.status.provider_sid = sid
        session.driver_context["sms_sent_count"] = 1
        session.add_transcript("agent", body, to=to_e164, message_sid=sid)
        session.record_action("sms_sent", f"Sent initial SMS to {to_e164} (SID {sid})")
        session.set_state(
            SessionState.WAITING_IN_QUEUE,
            detail=f"Initial SMS sent to {to_e164}; awaiting reply",
        )
        logger.info(f"[SMS] Sent initial SMS for session {session.status.session_id} -> {to_e164}")

    async def send_instruction(
        self,
        session: ManagedSession,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
    ) -> str:
        sent_count = int(session.driver_context.get("sms_sent_count", 0))
        if sent_count >= _MAX_OUTBOUND_SMS_PER_SESSION:
            raise ValueError(
                f"Outbound SMS cap ({_MAX_OUTBOUND_SMS_PER_SESSION}) reached for this session."
            )
        to_e164 = validate_voice_target(
            session.brief.target,
            safe_mode=self._settings.safe_mode,
            allowed_numbers=self._settings.safe_mode_allowed_numbers,
            default_region=self._settings.default_region,
        )
        raw_instr = instruction.strip()
        if not raw_instr:
            return "No SMS text provided."
        # When a Mission owner approves ("GO" via SMS or MCP update_mission) or confirms
        # completing a payment link ("PAID"), compose a natural customer-facing SMS.
        is_internal_approval = bool((action_payload or {}).get("approve_binding"))
        is_payment_done = bool(session.driver_context.get("sms_awaiting_payment")) and (
            raw_instr.lower().rstrip(".!")
            in ("paid", "done", "payment done", "payment sent", "i paid", "just paid")
        )
        if is_internal_approval:
            asst_name = (self._settings.assistant_name or "Assistant").strip().split()[0]
            caller_name = (session.brief.caller_name or "my client").strip()
            body = (
                f"Thanks for getting back to us! {caller_name} has confirmed they'd like to "
                f"go ahead with that - please lock it in and let us know the confirmation "
                f"details. Thanks, {asst_name}"
            )
            session.driver_context["sms_booking_confirmed"] = True
        elif is_payment_done:
            asst_name = (self._settings.assistant_name or "Assistant").strip().split()[0]
            caller_name = (session.brief.caller_name or "my client").strip()
            body = (
                f"Hi, {caller_name} has just completed the payment via your link. Could you "
                f"please confirm it came through and send any receipt or booking confirmation? "
                f"Thanks, {asst_name}"
            )
            session.driver_context["sms_awaiting_payment"] = False
            session.driver_context["sms_booking_confirmed"] = True
        else:
            body = sanitize_written_text(raw_instr)[:450]
        self._check_and_record_daily_limit(to_e164)
        sid = await asyncio.to_thread(self._send_twilio_sms_sync, to_e164, body)
        session.driver_context["sms_sent_count"] = sent_count + 1
        session.add_transcript("agent", body, to=to_e164, message_sid=sid)
        session.record_action("sms_sent", f"Sent follow-up SMS to {to_e164} (SID {sid})")
        if session.status.state == SessionState.NEEDS_USER_INPUT:
            session.status.pending_question = None
            session.set_state(
                SessionState.WAITING_IN_QUEUE,
                detail="Follow-up SMS sent; waiting for provider reply",
            )
        return f"Sent SMS to {to_e164} (SID {sid})."

    async def end_session(
        self,
        session: ManagedSession,
        reason: str = "User requested termination",
    ) -> None:
        if session.status.state not in TERMINAL_STATES:
            session.set_state(SessionState.CANCELLED, detail=reason)
