"""Session lifecycle management and thread/task-safe status notifications."""

from __future__ import annotations

import asyncio
import re
import secrets
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

if TYPE_CHECKING:
    from unhold.core.notifier import UserNotifier

from unhold.channels.base import ChannelDriver
from unhold.config import Settings, get_settings
from unhold.core.case_store import CaseEvent, CaseNotFoundError, CaseStore
from unhold.core.loop_detector import TfidfLoopDetector
from unhold.core.models import (
    TERMINAL_STATES,
    ActionEvent,
    CaseBrief,
    ChannelType,
    SessionState,
    SessionStatus,
    TranscriptTurn,
    utc_now,
)
from unhold.core.profile import enrich_brief_from_profile
from unhold.core.safety import validate_target


class SessionNotFoundError(KeyError):
    """Raised when a requested session_id does not exist."""


class UnsupportedChannelError(ValueError):
    """Raised when no ChannelDriver is registered for a requested ChannelType."""


_CONTACT_HOURS_TIME_HINT_RE = re.compile(
    r"(?:\b24\s*/\s*7\b|\b24\s*hours?\b|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b)",
    re.IGNORECASE,
)
_CONTACT_HOURS_LABELED_RE = re.compile(
    r"\b(?:our\s+|office\s+|opening\s+|business\s+|operating\s+|contact\s+|support\s+|trading\s+|call\s+cent(?:re|er)\s+)hours\s*(?:are|:|-)\s*([^.!?\n]{4,140})",
    re.IGNORECASE,
)
_CONTACT_HOURS_OPEN_RE = re.compile(
    r"\b(?:open|available)\s+((?:(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?|weekdays?|weekends?|7\s*days|every\s*day|daily|24\s*/\s*7|24\s*hours?)[^.!?\n]{0,120})|(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)\s*(?:to|-|–)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)[^.!?\n]{0,80}))",
    re.IGNORECASE,
)


def company_hours_ref_key(company_name: str) -> str:
    """Return a normalized CaseStore reference key for a counterparty's published contact hours."""
    slug = re.sub(r"[^a-z0-9]+", "_", (company_name or "").strip().lower()).strip("_")
    return f"contact_hours:{slug}" if slug else "contact_hours"


def extract_contact_hours_from_text(text: str) -> str:
    """Extract a concise published contact/opening hours string from IVR/summary text, if present."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    for pattern in (_CONTACT_HOURS_LABELED_RE, _CONTACT_HOURS_OPEN_RE):
        m = pattern.search(cleaned)
        if not m:
            continue
        candidate = m.group(1).strip(" ,;:-")
        if candidate and _CONTACT_HOURS_TIME_HINT_RE.search(candidate):
            return candidate[:140]
    return ""


class ManagedSession:
    """Mutable runtime state wrapper for an active or completed customer service session."""

    def __init__(
        self,
        brief: CaseBrief,
        *,
        on_state_change: Callable[[ManagedSession, SessionState, SessionState], None] | None = None,
    ) -> None:
        now = utc_now()
        self.brief = brief
        self.status = SessionStatus(
            session_id=brief.session_id,
            channel=brief.channel,
            target=brief.target,
            company_name=brief.company_name,
            state=SessionState.INITIATING,
            created_at=now,
            updated_at=now,
        )
        self.ws_token: str = secrets.token_urlsafe(24)
        self._change_event: asyncio.Event = asyncio.Event()
        self._version: int = 0
        self.loop_detector = TfidfLoopDetector()
        self.driver_context: dict[str, Any] = {}
        self.awaiting_otp: bool = False
        self.otp_attempts: int = 0
        self._on_state_change = on_state_change

    @property
    def version(self) -> int:
        """Return the monotonic mutation counter for race-free change detection."""
        return self._version

    def _notify_change(self) -> None:
        self._version += 1
        self.status.updated_at = utc_now()
        current_event = self._change_event
        self._change_event = asyncio.Event()
        current_event.set()

    def set_state(self, new_state: SessionState, detail: str | None = None) -> None:
        """Transition the session state, track queue hold duration, and notify waiters."""
        now = utc_now()
        old_state = self.status.state

        if (
            old_state == SessionState.WAITING_IN_QUEUE
            and new_state != SessionState.WAITING_IN_QUEUE
        ):
            if self.status.queue_started_at is not None:
                elapsed = (now - self.status.queue_started_at).total_seconds()
                self.status.total_queue_seconds += max(0.0, elapsed)
                self.status.queue_started_at = None

        if (
            new_state == SessionState.WAITING_IN_QUEUE
            and old_state != SessionState.WAITING_IN_QUEUE
        ):
            self.status.queue_started_at = now

        self.status.state = new_state
        event_detail = f"{old_state.value} -> {new_state.value}"
        if detail:
            event_detail = f"{event_detail}: {detail}"

        self.status.actions.append(
            ActionEvent(timestamp=now, action_type="state_change", detail=event_detail)
        )
        self._notify_change()
        if self._on_state_change is not None and new_state != old_state:
            self._on_state_change(self, old_state, new_state)

    def add_transcript(
        self,
        speaker: Literal["agent", "remote_human", "remote_automation", "system"],
        text: str,
        **metadata: Any,
    ) -> None:
        """Append a transcript turn and notify waiters."""
        self.status.transcript.append(TranscriptTurn(speaker=speaker, text=text, metadata=metadata))
        self._notify_change()

    def record_action(self, action_type: str, detail: str) -> None:
        """Record an observable session action and notify waiters."""
        self.status.actions.append(ActionEvent(action_type=action_type, detail=detail))
        self._notify_change()

    def record_dtmf(self, digits: str) -> None:
        """Record DTMF tones sent to an IVR system."""
        self.status.dtmf_history.append(digits)
        self.status.actions.append(ActionEvent(action_type="dtmf", detail=f"Sent DTMF: {digits}"))
        self._notify_change()

    def record_hold_filtered(self, transcript: str) -> None:
        """Increment the filtered hold-announcement counter and record the filtered text."""
        self.status.hold_announcements_filtered += 1
        self.status.actions.append(ActionEvent(action_type="hold_loop_filtered", detail=transcript))
        self._notify_change()

    async def wait_for_update(
        self,
        timeout: float,
        since_version: int | None = None,
    ) -> SessionStatus:
        """Wait until the session version advances or timeout expires."""
        if since_version is not None and self._version > since_version:
            return self.status.model_copy(deep=True)

        event = self._change_event
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except TimeoutError:
            pass
        return self.status.model_copy(deep=True)


class SessionManager:
    """Registry and coordinator for multi-channel ManagedSession instances."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        notifier: UserNotifier | None = None,
        case_store: CaseStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._drivers: dict[ChannelType, ChannelDriver] = {}
        self._sessions: dict[str, ManagedSession] = {}
        self._notifier: UserNotifier | None = notifier
        self._case_store: CaseStore | None = case_store
        self._notify_tasks: set[asyncio.Task[Any]] = set()
        self._state_observers: list[
            Callable[[ManagedSession, SessionState, SessionState], None]
        ] = []

    def add_state_observer(
        self, observer: Callable[[ManagedSession, SessionState, SessionState], None]
    ) -> None:
        """Register a callback invoked on every session state transition."""
        if observer not in self._state_observers:
            self._state_observers.append(observer)

    @property
    def case_store(self) -> CaseStore | None:
        return self._case_store

    def set_case_store(self, case_store: CaseStore | None) -> None:
        """Attach or replace the persistent CaseStore for multi-channel issue tracking."""
        self._case_store = case_store

    def set_notifier(self, notifier: UserNotifier | None) -> None:
        """Attach or replace the UserNotifier used for automatic lifecycle notifications."""
        self._notifier = notifier

    def _handle_session_state_change(
        self,
        session: ManagedSession,
        _old_state: SessionState,
        new_state: SessionState,
    ) -> None:
        # Automatically record terminal session outcomes onto linked persistent Case
        if self._case_store is not None and session.brief.case_id and new_state in TERMINAL_STATES:
            summary = (
                session.status.outcome_summary
                or session.status.error_message
                or f"{session.brief.channel.value} session ended ({new_state.value})"
            )
            try:
                downloaded = [
                    str(p) for p in (session.driver_context.get("downloaded_files") or []) if p
                ]
                extracted_hours = extract_contact_hours_from_text(summary)
                if not extracted_hours:
                    for turn in reversed(session.status.transcript[-20:]):
                        if turn.speaker in ("remote_automation", "remote_human"):
                            extracted_hours = extract_contact_hours_from_text(turn.text)
                            if extracted_hours:
                                break
                if downloaded or extracted_hours:
                    hours_key = company_hours_ref_key(session.brief.company_name)
                    self._case_store.update_case(
                        session.brief.case_id,
                        attachments=downloaded if downloaded else None,
                        references={hours_key: extracted_hours} if extracted_hours else None,
                    )
                self._case_store.record_event(
                    session.brief.case_id,
                    CaseEvent(
                        event_type="session_completed",
                        channel=session.brief.channel.value,
                        direction="outbound",
                        session_id=session.status.session_id,
                        summary=summary[:500],
                        recording_path=session.status.recording_path or "",
                        metadata={
                            "final_state": new_state.value,
                            **({"attachments": downloaded} if downloaded else {}),
                        },
                    ),
                )
            except CaseNotFoundError:
                pass

        for observer in list(self._state_observers):
            try:
                observer(session, _old_state, new_state)
            except Exception:
                pass

        if self._notifier is None:
            return
        event: Literal["completed", "needs_followup", "needs_input", "failed"] | None = None
        if new_state == SessionState.RESOLVED:
            event = "needs_followup" if session.status.pending_question else "completed"
        elif new_state == SessionState.NEEDS_USER_INPUT:
            event = "needs_input"
        elif new_state == SessionState.FAILED:
            event = "failed"
        if event is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._notifier.notify_session(session, event=event))
        self._notify_tasks.add(task)
        task.add_done_callback(self._notify_tasks.discard)

    def register_driver(self, driver: ChannelDriver) -> None:
        """Register a ChannelDriver for its declared ChannelType."""
        self._drivers[driver.channel_type] = driver

    def _get_driver(self, channel: ChannelType) -> ChannelDriver:
        driver = self._drivers.get(channel)
        if driver is None:
            raise UnsupportedChannelError(f"No driver registered for channel {channel.value!r}.")
        return driver

    async def create_and_start_session(self, brief: CaseBrief) -> ManagedSession:
        """Validate the target, create a ManagedSession, and invoke its channel driver."""
        validated_target = validate_target(
            brief,
            safe_mode=self._settings.safe_mode,
            allowed_numbers=self._settings.safe_mode_allowed_numbers,
            allowed_emails=self._settings.safe_mode_allowed_emails,
            allow_local_http=self._settings.webchat_allow_local_http,
            default_region=self._settings.default_region,
        )
        driver = self._get_driver(brief.channel)

        if brief.session_id in self._sessions:
            raise ValueError(f"Session {brief.session_id!r} already exists.")

        normalized_brief = brief.model_copy(update={"target": validated_target})
        if self._case_store is not None and normalized_brief.case_id:
            from unhold.channels.voice.caller_verify import _org_match_score

            linked_case = self._case_store.get_case(normalized_brief.case_id)
            case_orgs = [linked_case.company_name, *linked_case.aliases]
            if not any(
                _org_match_score(org, normalized_brief.company_name) >= 0.5 for org in case_orgs
            ):
                raise ValueError(
                    f"Case {normalized_brief.case_id!r} ({linked_case.company_name!r}) does not "
                    f"match session company_name {normalized_brief.company_name!r}."
                )
            case_facts = self._case_store.build_case_context_facts(normalized_brief.case_id)
            merged_facts = {**case_facts, **normalized_brief.context_facts}
            normalized_brief = normalized_brief.model_copy(update={"context_facts": merged_facts})
        if self._settings.profile_path:
            normalized_brief = enrich_brief_from_profile(
                normalized_brief,
                profile_path=self._settings.profile_path,
            )
        session = ManagedSession(
            normalized_brief,
            on_state_change=self._handle_session_state_change,
        )
        self._sessions[session.status.session_id] = session
        if self._case_store is not None and normalized_brief.case_id:
            try:
                self._case_store.record_event(
                    normalized_brief.case_id,
                    CaseEvent(
                        event_type="session_started",
                        channel=normalized_brief.channel.value,
                        direction="outbound",
                        session_id=session.status.session_id,
                        summary=f"Started {normalized_brief.channel.value} contact to {normalized_brief.company_name}: {normalized_brief.resolution_goal[:240]}",
                    ),
                )
            except CaseNotFoundError:
                pass

        try:
            await driver.start_session(session)
        except Exception as exc:
            session.status.error_message = str(exc)
            if session.status.state not in TERMINAL_STATES:
                session.set_state(SessionState.FAILED, detail=str(exc))
            raise

        return session

    def get_session(self, session_id: str) -> ManagedSession:
        """Retrieve a ManagedSession by ID or raise SessionNotFoundError."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Session not found: {session_id!r}")
        return session

    def list_sessions(self) -> list[SessionStatus]:
        """Return snapshots of all managed sessions (with handoff tokens redacted in list views)."""
        results: list[SessionStatus] = []
        for session in self._sessions.values():
            snap = session.status.model_copy(deep=True)
            if snap.pending_question and "/handoff/" in snap.pending_question:
                snap.pending_question = re.sub(
                    r"(/handoff/)[^/\s]+(/?)",
                    r"\1<redacted>\2",
                    snap.pending_question,
                )
            results.append(snap)
        return results

    async def send_instruction(
        self,
        session_id: str,
        instruction: str,
        *,
        action_payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Forward a live user instruction or decision to the session's channel driver."""
        session = self.get_session(session_id)
        driver = self._get_driver(session.brief.channel)
        payload = action_payload if action_payload is not None else (kwargs or None)

        pq = (session.status.pending_question or "").upper()
        cleaned = (instruction or "").strip()
        looks_like_bare_otp = bool(re.fullmatch(r"(?:\d{4,8}|\d{3}[\s-]\d{3})", cleaned))
        is_otp_reply = (
            session.awaiting_otp
            or looks_like_bare_otp
            or (
                session.status.state == SessionState.NEEDS_USER_INPUT
                and ("2FA" in pq or "OTP" in pq or "VERIFICATION CODE" in pq)
            )
        )
        result = await driver.send_instruction(session, instruction, action_payload=payload)
        session.record_action(
            "instruction_injected",
            "<redacted OTP>" if is_otp_reply else instruction,
        )
        if session.status.state == SessionState.NEEDS_USER_INPUT:
            session.status.pending_question = None
        return result

    async def end_session(
        self,
        session_id: str,
        reason: str = "User requested termination",
    ) -> SessionStatus:
        """Terminate an active session via its channel driver and return final status."""
        session = self.get_session(session_id)
        driver = self._get_driver(session.brief.channel)
        await driver.end_session(session, reason=reason)
        if session.status.state not in TERMINAL_STATES:
            session.set_state(SessionState.CANCELLED, detail=reason)
        return session.status.model_copy(deep=True)

    async def shutdown(self, *, timeout_per_session: float = 5.0) -> None:
        """Best-effort teardown of active ephemeral sessions (voice/browser) on SIGTERM.

        Persisted async channels (`email` and `sms`) are left intact so threads resume cleanly
        after restart.
        """
        ephemeral = [
            s
            for s in list(self._sessions.values())
            if s.status.state not in TERMINAL_STATES
            and s.brief.channel not in (ChannelType.EMAIL, ChannelType.SMS)
        ]
        for sess in ephemeral:
            try:
                await asyncio.wait_for(
                    self.end_session(
                        sess.status.session_id,
                        reason="Server shutting down",
                    ),
                    timeout=timeout_per_session,
                )
            except Exception as exc:
                logger.warning(
                    f"[SessionManager] Shutdown cleanup error for {sess.status.session_id}: {exc}"
                )
