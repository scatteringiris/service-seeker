"""Shared pytest fixtures for isolating tests from local `.env` and user profile files."""

import pytest

from service_seeker.config import Settings


@pytest.fixture(autouse=True)
def _isolate_settings_and_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading the developer's local `.env` or personal `profile.yaml`."""
    monkeypatch.delenv("SERVICE_SEEKER_ENV_FILE", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("PROFILE_PATH", "")
