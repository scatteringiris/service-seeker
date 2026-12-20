"""Configuration settings for Service Seeker."""

import os

from pydantic import Field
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
    twilio_edge: str = "sydney"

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

    public_base_url: str = "https://your-vps.example.com/service-seeker"
    host: str = "127.0.0.1"
    port: int = 8765
    forwarded_allow_ips: str = "127.0.0.1,::1,172.16.0.0/12"
    mcp_bearer_token: str = ""
    mcp_oauth_passphrase: str = ""
    mcp_oauth_state_file: str = "~/.local/share/service-seeker/oauth_state.json"
    mcp_oauth_allowed_redirect_hosts: list[str] = Field(default_factory=list)
    allow_unauthenticated_http: bool = False
    allow_unauthenticated_webhooks: bool = False
    enable_test_loopback_routes: bool = False
    mcp_allowed_hosts: list[str] = Field(default_factory=list)
    service_seeker_remote_mcp_url: str = ""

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
    sip_bridge_control_url: str = "wss://your-vps.example.com/service-seeker/sip-bridge/control"

    webchat_headless: bool = True
    webchat_model: str = "gpt-6.2-sol"
    webchat_user_data_dir: str = ""
    webchat_allow_local_http: bool = False
    webchat_handoff_enabled: bool = True
    webchat_handoff_base_url: str = "https://your-vps.example.com/service-seeker/handoff"
    webchat_handoff_ssh_host: str = ""
    webchat_handoff_port: int = 6080
    webchat_handoff_timeout_secs: float = 600.0
    profile_path: str = "~/.config/service-seeker/profile.yaml"
    attachment_allowed_dirs: list[str] = Field(default_factory=list)
    assistant_name: str = ""

    record_calls: bool = True
    recordings_dir: str = "~/.local/share/service-seeker/recordings"

    email_smtp_host: str = "smtp.gmail.com"
    email_smtp_port: int = 465
    email_imap_host: str = "imap.gmail.com"
    email_imap_port: int = 993
    email_username: str = ""
    email_app_password: str = ""
    email_sender_name: str = "Service Seeker Assistant"
    email_cc_address: str = ""
    email_model: str = "gpt-6.2-sol"
    email_poll_interval_secs: float = 60.0
    email_state_file: str = "~/.local/share/service-seeker/email_sessions.json"
    mailbox_monitor_enabled: bool = True
    mailbox_daily_sweep_hour: int = 9
    mailbox_state_file: str = "~/.local/share/service-seeker/mailbox_state.json"

    notify_enabled: bool = True
    notify_email: str = ""
    notify_sms_to: str = ""
    scheduler_state_file: str = "~/.local/share/service-seeker/scheduled_sessions.json"
    known_callers_file: str = "~/.local/share/service-seeker/known_callers.json"
    cases_state_file: str = "~/.local/share/service-seeker/cases.json"
    case_attachments_dir: str = "~/.local/share/service-seeker/case_attachments"
    missions_state_file: str = "~/.local/share/service-seeker/missions.json"

    gcal_token_file: str = "~/.config/service-seeker/gcal_token.json"
    gcal_calendar_id: str = "primary"
    gcal_freebusy_calendar_ids: list[str] = Field(default_factory=list)
    gcal_timezone: str = "Australia/Sydney"


def get_settings() -> Settings:
    """Return a freshly loaded Settings instance, honoring SERVICE_SEEKER_ENV_FILE if set."""
    env_file = os.environ.get("SERVICE_SEEKER_ENV_FILE")
    if env_file:
        return Settings(_env_file=env_file)  # type: ignore[call-arg]
    return Settings()
