"""Unit & integration tests for the built-in single-user MCP OAuth 2.1 + PKCE + DCR server."""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from service_seeker.app import create_app
from service_seeker.config import Settings
from service_seeker.core.oauth import OAuthStateStore, is_allowed_redirect_uri


def _s256(verifier: str) -> str:
    return (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    )


def test_mcp_oauth21_full_pkce_dcr_and_refresh_flow(tmp_path: Path) -> None:
    oauth_file = tmp_path / "oauth_state.json"
    cases_file = tmp_path / "cases.json"
    settings = Settings(
        public_base_url="https://portal.example.com/service-seeker",
        mcp_bearer_token="static-local-token",
        mcp_oauth_passphrase="correct-horse-battery-staple",
        mcp_oauth_state_file=str(oauth_file),
        cases_state_file=str(cases_file),
        scheduler_state_file="",
        email_state_file="",
        profile_path="",
        mailbox_monitor_enabled=False,
    )
    app = create_app(settings=settings)
    with TestClient(app, base_url="https://testserver") as client:
        # 1. Unauthenticated /mcp returns 401 with RFC 9728 WWW-Authenticate resource_metadata
        r_unauth = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert r_unauth.status_code == 401
        www_auth = r_unauth.headers.get("www-authenticate", "")
        assert (
            'resource_metadata="https://portal.example.com/.well-known/oauth-protected-resource"'
            in www_auth
        )

        # 2. Protected Resource Metadata & Authorization Server Metadata
        prm = client.get("/.well-known/oauth-protected-resource")
        assert prm.status_code == 200
        assert prm.json()["resource"] == "https://portal.example.com/service-seeker/mcp"
        assert prm.json()["authorization_servers"] == ["https://portal.example.com/service-seeker"]

        as_meta = client.get("/.well-known/oauth-authorization-server")
        assert as_meta.status_code == 200
        assert as_meta.json()["code_challenge_methods_supported"] == ["S256"]
        assert (
            as_meta.json()["registration_endpoint"]
            == "https://portal.example.com/service-seeker/oauth/register"
        )

        # 3. DCR rejects untrusted redirect hosts, accepts Claude / ChatGPT / Gemini
        bad_dcr = client.post(
            "/oauth/register",
            json={"client_name": "Evil", "redirect_uris": ["https://evil.attacker.test/cb"]},
        )
        assert bad_dcr.status_code == 400

        dcr = client.post(
            "/oauth/register",
            json={
                "client_name": "Claude Web",
                "redirect_uris": ["https://claude.ai/api/mcp/auth_callback"],
            },
        )
        assert dcr.status_code == 201
        client_id = dcr.json()["client_id"]

        # 4. GET /oauth/authorize enforces PKCE S256 and sets CSRF cookie
        verifier = "verifier_with_high_entropy_0123456789abcdef"
        challenge = _s256(verifier)
        auth_get = client.get(
            "/oauth/authorize",
            params={
                "client_id": client_id,
                "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                "response_type": "code",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": "xyz_state_123",
                "resource": "https://portal.example.com/service-seeker/mcp",
            },
        )
        assert auth_get.status_code == 200
        assert "Claude Web" in auth_get.text
        assert auth_get.headers.get("x-frame-options") == "DENY"
        assert "frame-ancestors 'none'" in auth_get.headers.get("content-security-policy", "")
        assert auth_get.headers.get("cache-control") == "no-store"
        assert auth_get.headers.get("referrer-policy") == "no-referrer"
        assert "Secure" in auth_get.headers.get("set-cookie", "")
        csrf_match = re.search(r'name="csrf"\s+value="([^"]+)"', auth_get.text)
        assert csrf_match is not None
        csrf = csrf_match.group(1)

        # Wrong passphrase rejected
        bad_post = client.post(
            "/oauth/authorize",
            data={
                "csrf": csrf,
                "client_id": client_id,
                "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                "code_challenge": challenge,
                "state": "xyz_state_123",
                "resource": "https://portal.example.com/service-seeker/mcp",
                "passphrase": "wrong-password",
            },
            follow_redirects=False,
        )
        assert bad_post.status_code == 403

        # Correct passphrase -> 302 redirect with single-use code, state, and RFC 9207 iss
        ok_post = client.post(
            "/oauth/authorize",
            data={
                "csrf": csrf,
                "client_id": client_id,
                "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                "code_challenge": challenge,
                "state": "xyz_state_123",
                "resource": "https://portal.example.com/service-seeker/mcp",
                "passphrase": "correct-horse-battery-staple",
            },
            follow_redirects=False,
        )
        assert ok_post.status_code == 302
        loc = ok_post.headers["location"]
        assert loc.startswith("https://claude.ai/api/mcp/auth_callback?")
        qs = parse_qs(urlparse(loc).query)
        assert qs["state"] == ["xyz_state_123"]
        assert qs["iss"] == ["https://portal.example.com/service-seeker"]
        code = qs["code"][0]

        # 5. Exchange code with valid PKCE verifier succeeds; replay fails
        tok_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": client_id,
                "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                "code_verifier": verifier,
            },
        )
        assert tok_resp.status_code == 200
        tok_data = tok_resp.json()
        access_token = tok_data["access_token"]
        refresh_token = tok_data["refresh_token"]
        assert tok_data["token_type"] == "Bearer"

        replay = client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": client_id,
                "redirect_uri": "https://claude.ai/api/mcp/auth_callback",
                "code_verifier": verifier,
            },
        )
        assert replay.status_code == 400

        # Raw tokens are NEVER stored in oauth_state.json (only SHA-256 hashes!)
        raw_disk = oauth_file.read_text(encoding="utf-8")
        assert access_token not in raw_disk
        assert refresh_token not in raw_disk

        # 6. Refresh token rotates cleanly and invalidates the old refresh token
        ref_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
            },
        )
        assert ref_resp.status_code == 200
        new_access = ref_resp.json()["access_token"]
        assert new_access != access_token

        old_ref_retry = client.post(
            "/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
            },
        )
        assert old_ref_retry.status_code == 400

        # 7. Both OAuth access token AND static MCP_BEARER_TOKEN pass _MCPBearerAuthMiddleware
        r_oauth = client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {new_access}",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r_oauth.status_code == 200

        r_static = client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer static-local-token",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r_static.status_code == 200

        # 8. Refresh without client_id fails, and /oauth/revoke invalidates active tokens
        new_refresh = ref_resp.json()["refresh_token"]
        no_cid_ref = client.post(
            "/oauth/token",
            data={"grant_type": "refresh_token", "refresh_token": new_refresh},
        )
        assert no_cid_ref.status_code == 400

        rev = client.post("/oauth/revoke", data={"token": new_access})
        assert rev.status_code == 200
        r_after_revoke = client.post(
            "/mcp",
            headers={
                "Authorization": f"Bearer {new_access}",
                "Accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r_after_revoke.status_code == 401


def test_oauth_startup_rejects_whitespace_and_short_passphrase(tmp_path: Path) -> None:
    base_kwargs = dict(
        public_base_url="https://portal.example.com/service-seeker",
        mcp_bearer_token="",
        mcp_oauth_state_file=str(tmp_path / "oauth.json"),
        cases_state_file=str(tmp_path / "cases.json"),
        scheduler_state_file="",
        email_state_file="",
        profile_path="",
        mailbox_monitor_enabled=False,
        allow_unauthenticated_http=False,
    )
    # Whitespace-only passphrase must fail closed
    with pytest.raises(RuntimeError, match="MCP_BEARER_TOKEN or MCP_OAUTH_PASSPHRASE"):
        create_app(settings=Settings(mcp_oauth_passphrase="   ", **base_kwargs))

    # Short passphrase (< 16 chars) must be rejected
    with pytest.raises(RuntimeError, match="at least 16 characters"):
        create_app(settings=Settings(mcp_oauth_passphrase="too-short", **base_kwargs))


def test_oauth_redirect_prefix_and_security_hardening(tmp_path: Path) -> None:
    # Exact prefix enforcement for Claude/ChatGPT; arbitrary paths on those hosts rejected
    assert is_allowed_redirect_uri("https://claude.ai/api/mcp/auth_callback")
    assert not is_allowed_redirect_uri("https://claude.ai/evil/open-redirect")
    assert is_allowed_redirect_uri("https://chatgpt.com/connector_platform_oauth_redirect")
    assert not is_allowed_redirect_uri("https://chatgpt.com/other")
    assert not is_allowed_redirect_uri("https://accounts.google.com/cb")
    assert is_allowed_redirect_uri("https://gemini.google.com/mcp/cb")

    # Per-IP passphrase lockout does not lock out a different IP
    store = OAuthStateStore(tmp_path / "oauth_lock.json")
    for _ in range(5):
        ok, locked = store.check_and_record_passphrase_attempt(
            "wrong", "super-secret-passphrase-1234", client_ip="203.0.113.10"
        )
        assert not ok and not locked
    ok_6, locked_6 = store.check_and_record_passphrase_attempt(
        "super-secret-passphrase-1234", "super-secret-passphrase-1234", client_ip="203.0.113.10"
    )
    assert not ok_6 and locked_6

    # Different IP (e.g. owner) still succeeds
    ok_owner, locked_owner = store.check_and_record_passphrase_attempt(
        "super-secret-passphrase-1234", "super-secret-passphrase-1234", client_ip="198.51.100.42"
    )
    assert ok_owner and not locked_owner

    # Non-ASCII code_verifier returns None cleanly (400, not 500)
    code = store.create_auth_code(
        client_id="mcp_test",
        redirect_uri="https://claude.ai/api/mcp/auth_callback",
        code_challenge=_s256("a" * 48),
        resource="https://portal.example.com/service-seeker/mcp",
        scope="mcp:tools",
    )
    assert (
        store.exchange_auth_code(
            code=code,
            client_id="mcp_test",
            redirect_uri="https://claude.ai/api/mcp/auth_callback",
            code_verifier="é" * 48,
        )
        is None
    )

    # DCR eviction preserves clients with active refresh tokens
    active_client = store.register_client(
        client_name="Owner Claude",
        redirect_uris=["https://claude.ai/api/mcp/auth_callback"],
    )
    store._issue_token_pair(
        client_id=active_client["client_id"],
        scope="mcp:tools",
        resource="https://portal.example.com/service-seeker/mcp",
    )
    for idx in range(55):
        store.register_client(
            client_name=f"Flood {idx}",
            redirect_uris=["https://claude.ai/api/mcp/auth_callback"],
        )
    assert store.get_client(active_client["client_id"]) is not None
