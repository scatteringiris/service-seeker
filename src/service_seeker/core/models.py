"""Core Pydantic models and enums for Service Seeker sessions."""

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class ChannelType(StrEnum):
    """Supported customer service communication channels."""

    VOICE = "voice"
    WEBCHAT = "webchat"
    EMAIL = "email"
    MESSAGING = "messaging"
    PORTAL = "portal"
    WEBFORM = "webform"
    SMS = "sms"


class SessionState(StrEnum):
    """Lifecycle states of an autonomous customer service session."""

    INITIATING = "initiating"
    CONNECTING = "connecting"
    NAVIGATING_AUTOMATION = "navigating_automation"
    WAITING_IN_QUEUE = "waiting_in_queue"
    IN_CONVERSATION = "in_conversation"
    NEEDS_USER_INPUT = "needs_user_input"
    RESOLVED = "resolved"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES: frozenset[SessionState] = frozenset(
    {
        SessionState.RESOLVED,
        SessionState.FAILED,
        SessionState.CANCELLED,
    }
)


class CaseBrief(BaseModel):
    """Structured brief defining the target, goals, facts, and guardrails for a session."""

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    case_id: str = ""
    channel: ChannelType = ChannelType.VOICE
    target: str
    company_name: str
    caller_name: str = ""
    routing_goal: str
    resolution_goal: str
    context_facts: dict[str, str] = Field(default_factory=dict)
    attachments: list[str] = Field(default_factory=list)
    allowed_decisions: list[str] = Field(default_factory=list)
    must_ask_user_for: list[str] = Field(default_factory=list)
    disclose_ai: bool = True
    max_hold_minutes: int = 120
    language: str = "en"
    carrier: Literal["auto", "twilio", "sip_bridge"] = "auto"
    voice_engine: Literal["auto", "live", "realtime"] = "auto"
    notify_mode: Literal["auto", "email", "sms", "both", "none"] = "auto"
    dry_run: bool = False


class TranscriptTurn(BaseModel):
    """A single utterance or system message recorded during a session."""

    timestamp: datetime = Field(default_factory=utc_now)
    speaker: Literal["agent", "remote_human", "remote_automation", "owner", "system"]
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ActionEvent(BaseModel):
    """An observable action or state transition executed during a session."""

    timestamp: datetime = Field(default_factory=utc_now)
    action_type: str
    detail: str


class SessionStatus(BaseModel):
    """Full status snapshot of an active or completed session."""

    session_id: str
    channel: ChannelType
    target: str
    company_name: str
    state: SessionState
    created_at: datetime
    updated_at: datetime
    queue_started_at: datetime | None = None
    total_queue_seconds: float = 0.0
    hold_announcements_filtered: int = 0
    dtmf_history: list[str] = Field(default_factory=list)
    pending_question: str | None = None
    outcome_summary: str | None = None
    error_message: str | None = None
    provider_sid: str | None = None
    recording_path: str | None = None
    transcript: list[TranscriptTurn] = Field(default_factory=list)
    actions: list[ActionEvent] = Field(default_factory=list)
