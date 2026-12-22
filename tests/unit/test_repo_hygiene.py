"""Automated repo hygiene contract tests.

Keeps Settings, `.env.example`, `docker-compose.yml`, proxy templates (`deploy/Caddyfile`,
`deploy/apache/unhold.conf`), and `docs/SETUP.md` permanently in sync in CI at $0 cost.
"""

from __future__ import annotations

import re
from pathlib import Path

from unhold.config import Settings
from unhold.doctor import validate_profile_schema

REPO_ROOT = Path(__file__).resolve().parents[2]

# Internal / advanced Settings fields intentionally omitted from `.env.example`
_ENV_EXAMPLE_EXEMPT: frozenset[str] = frozenset(
    {
        "forwarded_allow_ips",
        "live_hold_switch_to_realtime_secs",
        "openai_realtime_fallback_model",
        "openai_live_delegation_model",
        "sip_bridge_control_url",
        "webchat_handoff_host",
        "case_attachments_dir",
        "missions_state_file",
    }
)


def test_settings_documented_in_env_example() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    documented = {
        m.group(1).lower()
        for m in re.finditer(r"^\s*#?\s*([A-Z][A-Z0-9_]+)\s*=", env_example, re.MULTILINE)
    }
    missing = sorted(
        name
        for name in Settings.model_fields
        if name not in documented and name not in _ENV_EXAMPLE_EXEMPT
    )
    assert not missing, (
        f"Settings fields missing from .env.example: {missing}. "
        "Document them in .env.example or add to _ENV_EXAMPLE_EXEMPT if internal."
    )


def test_stateful_settings_persisted_in_docker_compose() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    state_fields = [
        name
        for name in Settings.model_fields
        if name.endswith(("_state_file", "_token_file", "recordings_dir", "case_attachments_dir"))
        or name in ("known_callers_file", "profile_path")
    ]
    missing = sorted(name for name in state_fields if f"{name.upper()}:" not in compose_text)
    assert not missing, (
        f"Persistent state/config fields missing from docker-compose.yml: {missing}. "
        "Map them onto /data or /config so container rebuilds don't lose data."
    )


def test_proxy_templates_cover_all_public_route_prefixes() -> None:
    caddy = (REPO_ROOT / "deploy/Caddyfile").read_text(encoding="utf-8")
    apache = (REPO_ROOT / "deploy/apache/unhold.conf").read_text(encoding="utf-8")

    # Every public prefix must be proxied in Caddyfile (root-domain)
    caddy_required = [
        "/mcp",
        "/.well-known/*",
        "/oauth/*",
        "/twilio/*",
        "/twiml/*",
        "/ws/*",
        "/status-callback/*",
        "/sip-bridge/*",
        "/attachments/*",
        "/handoff/*",
    ]
    for route in caddy_required:
        assert route in caddy, f"Missing route {route!r} in deploy/Caddyfile"

    # Every WebSocket & root OAuth discovery route must be present in Apache template
    apache_required = [
        "^/unhold/ws/(.*)$",
        "^/unhold/sip-bridge/(.*)$",
        "^/unhold/handoff/(.*)$",
        "^/unhold/twilio/voice-ws/(.*)$",
        "^/unhold/twilio/owner-leg-ws/(.*)$",
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
        "ProxyPass /unhold/handoff/",
        "ProxyPass /unhold/",
    ]
    for rule in apache_required:
        assert rule in apache, f"Missing rule {rule!r} in deploy/apache/unhold.conf"
    # Ensure $1 was not stripped by shell expansion
    assert "$1" in apache


def test_profile_example_and_setup_doc_yaml_pass_schema_validation(tmp_path: Path) -> None:
    # 1. profile.example.yaml itself must pass doctor's schema validator
    chk_example = validate_profile_schema(str(REPO_ROOT / "profile.example.yaml"))
    assert chk_example.status == "PASS", f"profile.example.yaml invalid: {chk_example.detail}"

    # 2. The profile.yaml YAML block in docs/SETUP.md must also pass doctor's schema validator
    setup_md = (REPO_ROOT / "docs/SETUP.md").read_text(encoding="utf-8")
    yaml_blocks = re.findall(r"```yaml\n(.*?)```", setup_md, re.DOTALL)
    assert yaml_blocks, "Expected at least one ```yaml block in docs/SETUP.md"
    doc_profile = tmp_path / "doc_profile.yaml"
    doc_profile.write_text(yaml_blocks[0], encoding="utf-8")
    chk_doc = validate_profile_schema(str(doc_profile))
    assert chk_doc.status == "PASS", f"docs/SETUP.md profile.yaml snippet invalid: {chk_doc.detail}"
