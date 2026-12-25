"""Configuration settings for Unhold."""

import os

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_api_key_sid: str = ""
    twilio_api_key_secret: str = ""
    twilio_phone_number: str = ""
    twilio_region: str = "us1"
    twilio_edge: str = ""
    # Optional Voice-only regional overrides (e.g. Voice in `au1`/`ie1` while SMS stays in `us1`):
    twilio_voice_region: str = ""
    twilio_voice_edge: str = ""
    twilio_voice_auth_token: str = ""
    twilio_voice_api_key_sid: str = ""
    twilio_voice_api_key_secret: str = ""

    openai_api_key: str = ""
    openai_realtime_model: str = "gpt-live-1.2"
    openai_realtime_fallback_model: str = "gpt-realtime-2.1"
    openai_live_delegation_model: str = "gpt-6-luna"
    openai_realtime_voice: str = "marin"
    openai_stt_model: str = "gpt-transcribe"
    openai_classifier_model: str = "gpt-6-luna"
    mission_model: str = "gpt-6.2-sol"

    gemini_api_key: str = ""
    gemini_decision_model: str = "gemini-decision-1"

    public_base_url: str = "https://your-vps.example.com/unhold"
    host: str = "127.0.0.1"
    port: int = 8765
    forwarded_allow_ips: str = "127.0.0.1,::1,172.16.0.0/12"
    mcp_bearer_token: str = ""
    mcp_oauth_passphrase: str = ""
    mcp_oauth_state_file: str = "~/.local/share/unhold/oauth_state.json"
    mcp_oauth_allowed_redirect_hosts: list[str] = Field(default_factory=list)
    allow_unauthenticated_http: bool = False
    allow_unauthenticated_webhooks: bool = False
    enable_test_loopback_routes: bool = False
    mcp_allowed_hosts: list[str] = Field(default_factory=list)
    unhold_remote_mcp_url: str = ""

    safe_mode: bool = False
    safe_mode_allowed_numbers: list[str] = Field(default_factory=list)
    safe_mode_allowed_emails: list[str] = Field(default_factory=list)
    default_max_hold_minutes: int = 120
    live_hold_switch_to_realtime_secs: int = 300

    sip_registrar: str = ""
    sip_port: int = 5060
    sip_username: str = ""
    sip_password: str = ""
    sip_caller_id: str = ""
    sip_dial_format: str = "auto"
    sip_bridge_control_url: str = "wss://your-vps.example.com/unhold/sip-bridge/control"

    webchat_headless: bool = True
    webchat_model: str = "gpt-6.2-sol"
    webchat_user_data_dir: str = ""
    webchat_allow_local_http: bool = False
    webchat_handoff_enabled: bool = True
    webchat_handoff_base_url: str = "https://your-vps.example.com/unhold/handoff"
    webchat_handoff_ssh_host: str = ""
    webchat_handoff_host: str = "127.0.0.1"
    webchat_handoff_port: int = 6080
    webchat_handoff_timeout_secs: float = 600.0
    profile_path: str = "~/.config/unhold/profile.yaml"
    attachment_allowed_dirs: list[str] = Field(default_factory=list)
    assistant_name: str = ""

    record_calls: bool = True
    recordings_dir: str = "~/.local/share/unhold/recordings"

    email_smtp_host: str = "smtp.gmail.com"
    email_smtp_port: int = 465
    email_imap_host: str = "imap.gmail.com"
    email_imap_port: int = 993
    email_trusted_authserv_ids: list[str] = Field(default_factory=list)
    email_username: str = ""
    email_app_password: str = ""
    email_sender_name: str = "Unhold Assistant"
    email_cc_address: str = ""
    email_model: str = "gpt-6.2-sol"
    email_poll_interval_secs: float = 60.0
    email_state_file: str = "~/.local/share/unhold/email_sessions.json"
    mailbox_monitor_enabled: bool = True
    mailbox_daily_sweep_hour: int = 9
    mailbox_state_file: str = "~/.local/share/unhold/mailbox_state.json"

    notify_enabled: bool = True
    notify_email: str = ""
    notify_sms_to: str = ""
    scheduler_state_file: str = "~/.local/share/unhold/scheduled_sessions.json"
    known_callers_file: str = "~/.local/share/unhold/known_callers.json"
    personal_contacts_file: str = "~/.local/share/unhold/personal_contacts.json"
    cases_state_file: str = "~/.local/share/unhold/cases.json"
    case_attachments_dir: str = "~/.local/share/unhold/case_attachments"
    missions_state_file: str = "~/.local/share/unhold/missions.json"

    gcal_token_file: str = "~/.config/unhold/gcal_token.json"
    gcal_calendar_id: str = "primary"
    gcal_freebusy_calendar_ids: list[str] = Field(default_factory=list)
    gcal_timezone: str = ""
    default_region: str = ""

    icloud_caldav_username: str = ""
    icloud_caldav_app_password: str = ""
    icloud_caldav_calendars: str = "Personal,Family"

    @model_validator(mode="after")
    def _derive_defaults(self) -> "Settings":
        """Auto-derive `webchat_handoff_base_url` and `gcal_timezone` when unconfigured."""
        pub = (self.public_base_url or "").strip().rstrip("/")
        handoff = (self.webchat_handoff_base_url or "").strip()
        is_real_pub = pub.startswith(("https://", "http://")) and "example.com" not in pub.lower()
        is_placeholder_handoff = not handoff or "your-vps.example.com" in handoff.lower()
        if is_real_pub and is_placeholder_handoff:
            self.webchat_handoff_base_url = f"{pub}/handoff"

        if not (self.gcal_timezone or "").strip():
            resolved_tz = ""
            # 1. Check profile.yaml identity.timezone (especially helpful inside UTC Docker containers)
            if (self.profile_path or "").strip():
                try:
                    from pathlib import Path

                    import yaml

                    p = Path(self.profile_path).expanduser()
                    if p.is_file():
                        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                        if isinstance(data, dict):
                            ident = data.get("identity") or {}
                            if isinstance(ident, dict):
                                ptz = str(ident.get("timezone") or "").strip()
                                if ptz and "/" in ptz and not ptz.startswith("<"):
                                    resolved_tz = ptz
                except Exception:
                    pass
            # 2. Check TZ env var or host /etc/timezone / /etc/localtime
            if not resolved_tz:
                env_tz = (os.environ.get("TZ") or "").strip()
                if env_tz and "/" in env_tz:
                    resolved_tz = env_tz
            if not resolved_tz:
                try:
                    with open("/etc/timezone", encoding="utf-8") as fh:
                        cand = fh.read().strip()
                        if cand and "/" in cand:
                            resolved_tz = cand
                except OSError:
                    pass
            if not resolved_tz:
                try:
                    localtime_target = os.path.realpath("/etc/localtime")
                    marker = "/zoneinfo/"
                    if marker in localtime_target:
                        resolved_tz = localtime_target.split(marker, 1)[1].strip()
                except OSError:
                    pass
            self.gcal_timezone = resolved_tz or "UTC"

        if not (self.default_region or "").strip():
            self.default_region = _infer_region_from_timezone(self.gcal_timezone)
        else:
            self.default_region = self.default_region.strip().upper()
        return self


_TZ_PREFIX_TO_REGION: tuple[tuple[str, str], ...] = (
    ("Australia/", "AU"),
    ("Pacific/Auckland", "NZ"),
    ("Pacific/Chatham", "NZ"),
    ("Europe/London", "GB"),
    ("Europe/Belfast", "GB"),
    ("Europe/Dublin", "IE"),
    ("Europe/Berlin", "DE"),
    ("Europe/Paris", "FR"),
    ("Europe/Amsterdam", "NL"),
    ("Europe/Madrid", "ES"),
    ("Europe/Rome", "IT"),
    ("Europe/Zurich", "CH"),
    ("Asia/Tokyo", "JP"),
    ("Asia/Singapore", "SG"),
    ("Asia/Kolkata", "IN"),
    ("Asia/Calcutta", "IN"),
    ("Africa/Johannesburg", "ZA"),
    ("America/Sao_Paulo", "BR"),
    ("America/Toronto", "CA"),
    ("America/Vancouver", "CA"),
    ("America/Edmonton", "CA"),
    ("America/Winnipeg", "CA"),
    ("America/Halifax", "CA"),
    ("America/Montreal", "CA"),
    ("America/St_Johns", "CA"),
    ("Canada/", "CA"),
    ("America/", "US"),
    ("US/", "US"),
    ("Pacific/Honolulu", "US"),
)


def _infer_region_from_timezone(tz_name: str) -> str:
    tz = (tz_name or "").strip()
    for prefix, region in _TZ_PREFIX_TO_REGION:
        if tz.startswith(prefix):
            return region
    return ""


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance, honoring UNHOLD_ENV_FILE if set."""
    env_file = os.environ.get("UNHOLD_ENV_FILE")
    if env_file:
        return Settings(_env_file=env_file)  # type: ignore[call-arg]
    return Settings()
