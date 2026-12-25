"""Shared pytest fixtures for isolating tests from local `.env` and user state files."""

from pathlib import Path

import pytest

from unhold.config import Settings


@pytest.fixture(autouse=True)
def _isolate_settings_and_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent tests from reading or mutating the developer's local `.env`, profile, or live state."""
    monkeypatch.delenv("UNHOLD_ENV_FILE", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("PROFILE_PATH", "")
    state_dir = tmp_path / "_isolated_unhold_state"
    state_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("SCHEDULER_STATE_FILE", str(state_dir / "scheduled_sessions.json"))
    monkeypatch.setenv("CASES_STATE_FILE", str(state_dir / "cases.json"))
    monkeypatch.setenv("CASE_ATTACHMENTS_DIR", str(state_dir / "case_attachments"))
    monkeypatch.setenv("MISSIONS_STATE_FILE", str(state_dir / "missions.json"))
    monkeypatch.setenv("EMAIL_STATE_FILE", str(state_dir / "email_sessions.json"))
    monkeypatch.setenv("MAILBOX_STATE_FILE", str(state_dir / "mailbox_state.json"))
    monkeypatch.setenv("KNOWN_CALLERS_FILE", str(state_dir / "known_callers.json"))
    monkeypatch.setenv("PERSONAL_CONTACTS_FILE", str(state_dir / "personal_contacts.json"))
    monkeypatch.setenv("MCP_OAUTH_STATE_FILE", str(state_dir / "oauth_state.json"))
    monkeypatch.setenv("RECORDINGS_DIR", str(state_dir / "recordings"))
    monkeypatch.setenv("GCAL_TOKEN_FILE", str(state_dir / "gcal_token.json"))
    monkeypatch.setenv("WEBCHAT_USER_DATA_DIR", "")
    from unhold.channels.voice import caller_verify

    caller_verify._global_verify_timestamps.clear()
    caller_verify._tier3_task_failures.clear()
