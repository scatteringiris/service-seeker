"""E2E test: Full OAuth 2.1 DCR -> Authorize -> PKCE Token -> Authenticated /mcp -> Refresh."""

from __future__ import annotations

import base64
import hashlib
import re
import secrets
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from service_seeker.app import create_app

from .conftest import make_e2e_settings, mcp_call_tool, mcp_jsonrpc


@pytest.mark.asyncio
async def test_oauth21_pkce_dcr_to_authenticated_mcp_http_e2e(tmp_path: Path) -> None:
    """Walk the exact remote MCP OAuth 2.1 flow used by Claude / ChatGPT / Gemini."""
    settings = make_e2e_settings(
        tmp_path,
        mcp_bearer_token="",  # Exercise pure OAuth 2.1 mode
        mcp_oauth_passphrase="very-strong-e2e-passphrase-9999",
        public_base_url="https://vps.example.com/service-seeker",
    )
    app = create_app(settings=settings)

    async with app.router.lifespan_context(app):
        asgi = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=asgi,
            base_url="https://vps.example.com",
            follow_redirects=False,
        ) as client:
            # 1. Unauthenticated /mcp must fail closed with 401 + WWW-Authenticate
            unauth = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
            assert unauth.status_code == 401
            assert "Bearer" in unauth.headers.get("www-authenticate", "")

            # 2. Discovery metadata
            prm = await client.get("/.well-known/oauth-protected-resource")
            assert prm.status_code == 200
            assert prm.json()["resource"] == "https://vps.example.com/service-seeker/mcp"

            asm = await client.get("/.well-known/oauth-authorization-server")
            assert asm.status_code == 200
            meta = asm.json()
            assert meta["issuer"] == "https://vps.example.com/service-seeker"
            assert "S256" in meta["code_challenge_methods_supported"]

            # 3. Dynamic Client Registration (DCR)
            redirect_uri = "https://claude.ai/api/mcp/auth_callback"
            reg = await client.post(
                "/oauth/register",
                json={"client_name": "Claude E2E", "redirect_uris": [redirect_uri]},
            )
            assert reg.status_code == 201
            client_id = reg.json()["client_id"]

            # 4. PKCE S256 challenge + GET /oauth/authorize (verify security headers & Secure cookie)
            verifier = secrets.token_urlsafe(48)
            challenge = (
                base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
                .decode("ascii")
                .rstrip("=")
            )
            auth_get = await client.get(
                "/oauth/authorize",
                params={
                    "response_type": "code",
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "state": "e2e-state-123",
                },
            )
            assert auth_get.status_code == 200
            assert auth_get.headers.get("x-frame-options") == "DENY"
            assert "no-store" in auth_get.headers.get("cache-control", "")
            assert "Secure" in auth_get.headers.get("set-cookie", "")
            csrf_match = re.search(r'name="csrf"\s+value="([^"]+)"', auth_get.text)
            assert csrf_match is not None
            csrf_token = csrf_match.group(1)

            # 5. POST /oauth/authorize with owner passphrase -> 302 redirect with single-use code
            auth_post = await client.post(
                "/oauth/authorize",
                data={
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "state": "e2e-state-123",
                    "scope": "mcp",
                    "csrf": csrf_token,
                    "passphrase": settings.mcp_oauth_passphrase,
                },
            )
            assert auth_post.status_code == 302
            loc = urlparse(auth_post.headers["location"])
            qs = parse_qs(loc.query)
            assert qs["state"] == ["e2e-state-123"]
            code = qs["code"][0]

            # 6. Exchange code + PKCE verifier at /oauth/token
            tok = await client.post(
                "/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "code": code,
                    "code_verifier": verifier,
                },
            )
            assert tok.status_code == 200
            tok_data = tok.json()
            access_token = tok_data["access_token"]
            refresh_token = tok_data["refresh_token"]

            # 7. Call /mcp with the OAuth access token (initialize + tools/list + create_case + list_cases)
            init_res = await mcp_jsonrpc(
                client,
                method="initialize",
                params={
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "claude-e2e", "version": "1.0"},
                },
                token=access_token,
                req_id=1,
            )
            assert "result" in init_res

            created = await mcp_call_tool(
                client,
                name="create_case",
                arguments={
                    "company_name": "E2E Utility",
                    "title": "Bill check",
                    "overall_goal": "Verify credit",
                },
                token=access_token,
                req_id=2,
            )
            assert created["company_name"] == "E2E Utility"

            # 8. Refresh token rotation works and new access token is accepted on /mcp
            ref = await client.post(
                "/oauth/token",
                data={
                    "grant_type": "refresh_token",
                    "client_id": client_id,
                    "refresh_token": refresh_token,
                },
            )
            assert ref.status_code == 200
            new_access = ref.json()["access_token"]
            assert new_access != access_token
            cases = await mcp_call_tool(
                client,
                name="list_cases",
                arguments={"open_only": True},
                token=new_access,
                req_id=3,
            )
            if isinstance(cases, dict):
                cases = [cases]
            assert any(c["case_id"] == created["case_id"] for c in cases)
