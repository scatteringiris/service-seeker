"""Minimal single-user MCP OAuth 2.1 Authorization Server (PKCE + DCR + RFC 9728/8414/8707).

Enables consumer remote MCP clients (Claude Web/Mobile, ChatGPT Web/Mobile, Gemini Web/Mobile)
to authenticate securely to `POST /mcp` over Streamable HTTP without any third-party IdP:

- RFC 9728 Protected Resource Metadata (`/.well-known/oauth-protected-resource`)
- RFC 8414 Authorization Server Metadata (`/.well-known/oauth-authorization-server`)
- RFC 7591 Dynamic Client Registration (`POST /oauth/register`) with strict redirect_uri allowlist
- OAuth 2.1 Authorization Code + mandatory S256 PKCE (`GET/POST /oauth/authorize`) gated by
  owner passphrase + CSRF cookie + brute-force rate limiting
- Token issuance & rotating 30-day refresh tokens (`POST /oauth/token`)
- Only SHA-256 token hashes are persisted to disk (`0600` atomic write + `fcntl.flock`).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import fcntl
import hashlib
import html
import ipaddress
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from loguru import logger

from service_seeker.config import Settings, get_settings

_ACCESS_TOKEN_TTL_SECS = 3600  # 1 hour
_REFRESH_TOKEN_TTL_SECS = 30 * 24 * 3600  # 30 days (rotating on every refresh)
_AUTH_CODE_TTL_SECS = 60  # 1 minute, single-use
_MAX_DCR_CLIENTS = 50
_DCR_RATE_WINDOW_SECS = 3600.0  # 1 hour
_DCR_MAX_PER_IP = 10
_AUTH_FAIL_WINDOW_SECS = 900.0  # 15 minutes
_AUTH_MAX_FAILURES_PER_IP = 5
_AUTH_MAX_FAILURES_GLOBAL = 30
MIN_OAUTH_PASSPHRASE_LENGTH = 16

_PKCE_VERIFIER_RE = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")

# Exact HTTPS callback URI prefixes for known consumer MCP clients.
DEFAULT_ALLOWED_REDIRECT_PREFIXES: tuple[str, ...] = (
    "https://claude.ai/api/mcp/auth_callback",
    "https://chatgpt.com/connector_platform_oauth_redirect",
    "https://chatgpt.com/connector/oauth/",
    "https://chat.openai.com/connector_platform_oauth_redirect",
    "https://chat.openai.com/connector/oauth/",
)

# Google consumer MCP redirect hosts (exact callback paths may vary across surfaces/regions).
DEFAULT_ALLOWED_REDIRECT_HOSTS: frozenset[str] = frozenset(
    {
        "gemini.google.com",
        "vertexaisearch.cloud.google.com",
        "oauth-redirect.googleusercontent.com",
        "oauth-redirect-sandbox.googleusercontent.com",
        "oauth-redirect-test.googleusercontent.com",
    }
)


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _safe_compare_digest(a: str, b: str) -> bool:
    """Constant-time string comparison safe for arbitrary Unicode inputs."""
    return secrets.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def _clean_log_text(value: str, *, max_len: int = 120) -> str:
    return _CTRL_RE.sub(" ", value or "").strip()[:max_len]


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    is_trusted_proxy = peer in ("127.0.0.1", "::1", "testclient")
    if not is_trusted_proxy:
        try:
            addr = ipaddress.ip_address(peer)
            is_trusted_proxy = addr.is_loopback or addr.is_private
        except ValueError:
            is_trusted_proxy = False
    if is_trusted_proxy:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            first = xff.split(",", 1)[0].strip()
            if first:
                return first
    return peer


def _pkce_s256(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def is_allowed_redirect_uri(
    uri: str,
    *,
    extra_allowed_hosts: list[str] | None = None,
    allow_localhost: bool = False,
) -> bool:
    """Validate an OAuth redirect_uri against exact prefixes and trusted consumer AI hosts."""
    cleaned = (uri or "").strip()
    if not cleaned or len(cleaned) > 512:
        return False
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if not host or parsed.fragment:
        return False
    if host in ("localhost", "127.0.0.1", "::1"):
        return allow_localhost and parsed.scheme in ("http", "https")
    if parsed.scheme != "https":
        return False

    for prefix in DEFAULT_ALLOWED_REDIRECT_PREFIXES:
        if prefix.endswith("/"):
            if cleaned.startswith(prefix):
                return True
        elif cleaned == prefix or cleaned.startswith(prefix + "?"):
            return True

    allowed_hosts = set(DEFAULT_ALLOWED_REDIRECT_HOSTS)
    for extra in extra_allowed_hosts or []:
        entry = extra.strip()
        if not entry:
            continue
        if entry.startswith("https://"):
            if entry.endswith("/") and cleaned.startswith(entry):
                return True
            if cleaned == entry or cleaned.startswith(entry + "?"):
                return True
        else:
            allowed_hosts.add(entry.lower())
    return host in allowed_hosts


@dataclass
class _AuthCodeRecord:
    code_hash: str
    client_id: str
    redirect_uri: str
    code_challenge: str
    resource: str
    scope: str
    expires_at: float


class OAuthStateStore:
    """Thread-safe & process-safe (`flock`) store for DCR clients and hashed OAuth tokens."""

    def __init__(self, state_file: str | Path) -> None:
        self._path = Path(state_file).expanduser()
        self._lock_path = self._path.with_suffix(".lock")
        self._lock = threading.RLock()
        self._clients: dict[str, dict[str, Any]] = {}
        self._access_tokens: dict[str, dict[str, Any]] = {}
        self._refresh_tokens: dict[str, dict[str, Any]] = {}
        self._auth_codes: dict[str, _AuthCodeRecord] = {}
        self._failed_attempts_by_ip: dict[str, list[float]] = {}
        self._failed_attempts_global: list[float] = []
        self._dcr_attempts_by_ip: dict[str, list[float]] = {}
        self._last_loaded_mtime_ns: int = -1
        self._load()

    @contextlib.contextmanager
    def _file_lock(self) -> Any:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            now = time.time()
            self._clients = {
                str(k): v for k, v in (raw.get("clients") or {}).items() if isinstance(v, dict)
            }
            self._access_tokens = {
                str(k): v
                for k, v in (raw.get("access_tokens") or {}).items()
                if isinstance(v, dict) and float(v.get("expires_at", 0)) > now
            }
            self._refresh_tokens = {
                str(k): v
                for k, v in (raw.get("refresh_tokens") or {}).items()
                if isinstance(v, dict) and float(v.get("expires_at", 0)) > now
            }
            with contextlib.suppress(OSError):
                self._last_loaded_mtime_ns = self._path.stat().st_mtime_ns
        except Exception as exc:
            backup = self._path.with_name(f"{self._path.name}.corrupt.{int(time.time())}")
            with contextlib.suppress(OSError):
                self._path.replace(backup)
            logger.warning(f"[OAuth] Corrupt state file moved to {backup} ({exc}); starting fresh.")

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            now = time.time()
            payload = {
                "clients": self._clients,
                "access_tokens": {
                    k: v
                    for k, v in self._access_tokens.items()
                    if float(v.get("expires_at", 0)) > now
                },
                "refresh_tokens": {
                    k: v
                    for k, v in self._refresh_tokens.items()
                    if float(v.get("expires_at", 0)) > now
                },
            }
            encoded = json.dumps(payload, indent=2).encode("utf-8")
            tmp = self._path.with_name(f".{self._path.name}.{secrets.token_hex(4)}.tmp")
            fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, encoded)
                os.fsync(fd)
            finally:
                os.close(fd)
            tmp.replace(self._path)
            with contextlib.suppress(OSError):
                os.chmod(self._path, 0o600)
                self._last_loaded_mtime_ns = self._path.stat().st_mtime_ns
        except Exception as exc:
            logger.warning(f"[OAuth] Failed saving state to {self._path}: {exc}")

    def check_dcr_rate_limit(self, client_ip: str) -> bool:
        """Return True if this IP is allowed to register a new DCR client."""
        now = time.monotonic()
        key = client_ip or "unknown"
        with self._lock:
            recent = [
                ts
                for ts in self._dcr_attempts_by_ip.get(key, [])
                if (now - ts) < _DCR_RATE_WINDOW_SECS
            ]
            if len(recent) >= _DCR_MAX_PER_IP:
                self._dcr_attempts_by_ip[key] = recent
                return False
            recent.append(now)
            self._dcr_attempts_by_ip[key] = recent
            return True

    def register_client(self, *, client_name: str, redirect_uris: list[str]) -> dict[str, Any]:
        with self._lock, self._file_lock():
            self._load()
            if len(self._clients) >= _MAX_DCR_CLIENTS:
                # Prefer evicting the oldest client that has NO active refresh tokens
                # so an actively linked owner client is never evicted by a DCR flood.
                now = time.time()
                active_client_ids = {
                    str(v.get("client_id", ""))
                    for v in self._refresh_tokens.values()
                    if float(v.get("expires_at", 0)) > now
                }
                evict_candidates = [
                    kv for kv in self._clients.items() if kv[0] not in active_client_ids
                ] or list(self._clients.items())
                oldest = sorted(evict_candidates, key=lambda kv: float(kv[1].get("created_at", 0)))[
                    0
                ][0]
                self._clients.pop(oldest, None)
            client_id = f"mcp_{secrets.token_urlsafe(16)}"
            rec = {
                "client_id": client_id,
                "client_name": _clean_log_text(client_name or "MCP Client", max_len=120)
                or "MCP Client",
                "redirect_uris": list(redirect_uris),
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "created_at": time.time(),
            }
            self._clients[client_id] = rec
            self._save()
            return dict(rec)

    def get_client(self, client_id: str) -> dict[str, Any] | None:
        with self._lock, self._file_lock():
            self._load()
            rec = self._clients.get(client_id)
            return dict(rec) if rec else None

    def check_and_record_passphrase_attempt(
        self, provided: str, expected: str, *, client_ip: str = "unknown"
    ) -> tuple[bool, bool]:
        """Return (ok, locked_out). Uses constant-time SHA-256 comparison + per-IP & global caps."""
        now = time.monotonic()
        ip_key = client_ip or "unknown"
        with self._lock:
            self._failed_attempts_global = [
                ts for ts in self._failed_attempts_global if (now - ts) < _AUTH_FAIL_WINDOW_SECS
            ]
            ip_recent = [
                ts
                for ts in self._failed_attempts_by_ip.get(ip_key, [])
                if (now - ts) < _AUTH_FAIL_WINDOW_SECS
            ]
            if len(ip_recent) >= _AUTH_MAX_FAILURES_PER_IP:
                self._failed_attempts_by_ip[ip_key] = ip_recent
                return False, True
            ok = bool(expected) and secrets.compare_digest(
                _sha256_hex(provided), _sha256_hex(expected)
            )
            if ok:
                return True, False
            if len(self._failed_attempts_global) >= _AUTH_MAX_FAILURES_GLOBAL:
                self._failed_attempts_by_ip[ip_key] = ip_recent
                return False, True
            ip_recent.append(now)
            self._failed_attempts_by_ip[ip_key] = ip_recent
            self._failed_attempts_global.append(now)
            return False, False

    def create_auth_code(
        self,
        *,
        client_id: str,
        redirect_uri: str,
        code_challenge: str,
        resource: str,
        scope: str,
    ) -> str:
        raw_code = secrets.token_urlsafe(32)
        code_hash = _sha256_hex(raw_code)
        now = time.time()
        with self._lock:
            # Prune expired codes
            self._auth_codes = {k: v for k, v in self._auth_codes.items() if v.expires_at > now}
            self._auth_codes[code_hash] = _AuthCodeRecord(
                code_hash=code_hash,
                client_id=client_id,
                redirect_uri=redirect_uri,
                code_challenge=code_challenge,
                resource=resource,
                scope=scope,
                expires_at=now + _AUTH_CODE_TTL_SECS,
            )
        return raw_code

    def exchange_auth_code(
        self,
        *,
        code: str,
        client_id: str,
        redirect_uri: str,
        code_verifier: str,
        resource: str = "",
    ) -> dict[str, Any] | None:
        code_hash = _sha256_hex(code)
        now = time.time()
        with self._lock:
            rec = self._auth_codes.pop(code_hash, None)
        if rec is None or rec.expires_at <= now:
            return None
        if not _safe_compare_digest(rec.client_id, client_id):
            return None
        if not _safe_compare_digest(rec.redirect_uri, redirect_uri):
            return None
        if not _PKCE_VERIFIER_RE.match(code_verifier or ""):
            return None
        if not _safe_compare_digest(_pkce_s256(code_verifier), rec.code_challenge):
            return None
        if resource and rec.resource and resource.rstrip("/") != rec.resource.rstrip("/"):
            return None
        return self._issue_token_pair(
            client_id=rec.client_id,
            scope=rec.scope or "mcp:tools",
            resource=rec.resource or resource,
        )

    def refresh_tokens(self, *, refresh_token: str, client_id: str) -> dict[str, Any] | None:
        if not refresh_token or not client_id:
            return None
        rt_hash = _sha256_hex(refresh_token)
        now = time.time()
        with self._lock, self._file_lock():
            self._load()
            rec = self._refresh_tokens.pop(rt_hash, None)
            if rec is None or float(rec.get("expires_at", 0)) <= now:
                self._save()
                return None
            if not _safe_compare_digest(str(rec.get("client_id", "")), client_id):
                self._save()
                return None
            self._save()
        return self._issue_token_pair(
            client_id=str(rec.get("client_id", "")),
            scope=str(rec.get("scope", "mcp:tools")),
            resource=str(rec.get("resource", "")),
        )

    def revoke_token(self, token: str) -> bool:
        """Revoke an access or refresh token by SHA-256 hash."""
        if not token:
            return False
        tok_hash = _sha256_hex(token)
        with self._lock, self._file_lock():
            self._load()
            removed = False
            if self._access_tokens.pop(tok_hash, None) is not None:
                removed = True
            if self._refresh_tokens.pop(tok_hash, None) is not None:
                removed = True
            if removed:
                self._save()
            return removed

    def _issue_token_pair(self, *, client_id: str, scope: str, resource: str) -> dict[str, Any]:
        access_tok = secrets.token_urlsafe(32)
        refresh_tok = secrets.token_urlsafe(32)
        now = time.time()
        with self._lock, self._file_lock():
            self._load()
            self._access_tokens[_sha256_hex(access_tok)] = {
                "client_id": client_id,
                "scope": scope,
                "resource": resource,
                "expires_at": now + _ACCESS_TOKEN_TTL_SECS,
            }
            self._refresh_tokens[_sha256_hex(refresh_tok)] = {
                "client_id": client_id,
                "scope": scope,
                "resource": resource,
                "expires_at": now + _REFRESH_TOKEN_TTL_SECS,
            }
            self._save()
        return {
            "access_token": access_tok,
            "token_type": "Bearer",
            "expires_in": _ACCESS_TOKEN_TTL_SECS,
            "refresh_token": refresh_tok,
            "scope": scope,
        }

    def validate_access_token(self, token: str) -> bool:
        if not token:
            return False
        tok_hash = _sha256_hex(token)
        now = time.time()
        with self._lock:
            rec = self._access_tokens.get(tok_hash)
            if rec is not None and float(rec.get("expires_at", 0)) > now:
                return True
        # Only reload from disk if another process actually modified the state file
        try:
            current_mtime_ns = self._path.stat().st_mtime_ns
        except OSError:
            return False
        if current_mtime_ns == self._last_loaded_mtime_ns:
            return False
        with self._lock, self._file_lock():
            self._load()
            rec = self._access_tokens.get(tok_hash)
            return rec is not None and float(rec.get("expires_at", 0)) > now


def create_oauth_router(
    *,
    oauth_store: OAuthStateStore,
    settings: Settings | None = None,
    notifier: Any | None = None,
) -> APIRouter:
    """Create FastAPI router for MCP OAuth 2.1 discovery, DCR, authorize, token, and revoke."""
    resolved = settings or get_settings()
    router = APIRouter(tags=["oauth"])

    pub_base = resolved.public_base_url.rstrip("/")
    parsed_pub = urlparse(pub_base)
    origin = f"{parsed_pub.scheme}://{parsed_pub.netloc}" if parsed_pub.netloc else pub_base
    resource_url = f"{pub_base}/mcp"
    passphrase_expected = (resolved.mcp_oauth_passphrase or "").strip()
    last_failure_alert_ts: list[float] = [0.0]

    def _ensure_enabled() -> None:
        if not passphrase_expected:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="MCP OAuth is not configured.",
            )

    def _prm_payload() -> dict[str, Any]:
        return {
            "resource": resource_url,
            "authorization_servers": [pub_base],
            "scopes_supported": ["mcp:tools"],
            "bearer_methods_supported": ["header"],
        }

    def _as_metadata_payload() -> dict[str, Any]:
        return {
            "issuer": pub_base,
            "authorization_endpoint": f"{pub_base}/oauth/authorize",
            "token_endpoint": f"{pub_base}/oauth/token",
            "registration_endpoint": f"{pub_base}/oauth/register",
            "revocation_endpoint": f"{pub_base}/oauth/revoke",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
            "scopes_supported": ["mcp:tools"],
        }

    # RFC 9728 Protected Resource Metadata (root and path-suffixed variants)
    @router.get("/.well-known/oauth-protected-resource")
    @router.get("/.well-known/oauth-protected-resource/{rest:path}")
    async def oauth_protected_resource(rest: str = "") -> JSONResponse:
        _ = rest
        _ensure_enabled()
        return JSONResponse(_prm_payload())

    # RFC 8414 Authorization Server Metadata (root, sub-path, and OIDC discovery aliases)
    @router.get("/.well-known/oauth-authorization-server")
    @router.get("/.well-known/oauth-authorization-server/{rest:path}")
    @router.get("/.well-known/openid-configuration")
    @router.get("/.well-known/openid-configuration/{rest:path}")
    async def oauth_authorization_server(rest: str = "") -> JSONResponse:
        _ = rest
        _ensure_enabled()
        return JSONResponse(_as_metadata_payload())

    # RFC 7591 Dynamic Client Registration
    @router.post("/oauth/register", status_code=201)
    async def oauth_register(request: Request) -> JSONResponse:
        _ensure_enabled()
        ip = _client_ip(request)
        if not oauth_store.check_dcr_rate_limit(ip):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many client registration requests; try again later.",
            )
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Expected JSON object")

        raw_uris = body.get("redirect_uris")
        if not isinstance(raw_uris, list) or not raw_uris:
            raise HTTPException(status_code=400, detail="redirect_uris must be a non-empty list")

        cleaned_uris: list[str] = []
        for u in raw_uris[:5]:
            s = str(u).strip()
            if not is_allowed_redirect_uri(
                s,
                extra_allowed_hosts=resolved.mcp_oauth_allowed_redirect_hosts,
                allow_localhost=resolved.allow_unauthenticated_http,
            ):
                logger.warning(
                    f"[OAuth] Rejected DCR redirect_uri from {ip}: {_clean_log_text(s, max_len=200)!r}"
                )
                raise HTTPException(
                    status_code=400,
                    detail=f"redirect_uri is not in the allowed MCP client list: {s!r}",
                )
            cleaned_uris.append(s)

        client_name = _clean_log_text(str(body.get("client_name") or "MCP Client"))
        rec = oauth_store.register_client(client_name=client_name, redirect_uris=cleaned_uris)
        logger.info(
            f"[OAuth] Registered DCR client {rec['client_id']} ({rec['client_name']}) from {ip}"
        )
        return JSONResponse(rec, status_code=201)

    @router.get("/oauth/authorize", response_class=HTMLResponse)
    async def oauth_authorize_get(
        request: Request,
        client_id: str = "",
        redirect_uri: str = "",
        response_type: str = "",
        code_challenge: str = "",
        code_challenge_method: str = "",
        state: str = "",
        scope: str = "mcp:tools",
        resource: str = "",
    ) -> HTMLResponse:
        _ensure_enabled()
        if response_type != "code":
            raise HTTPException(status_code=400, detail="Unsupported response_type (expected code)")
        if code_challenge_method != "S256" or not code_challenge:
            raise HTTPException(status_code=400, detail="PKCE S256 code_challenge is required")

        client = oauth_store.get_client(client_id)
        if client is None or redirect_uri not in client.get("redirect_uris", []):
            raise HTTPException(
                status_code=400, detail="Unknown client_id or unregistered redirect_uri"
            )
        if not is_allowed_redirect_uri(
            redirect_uri,
            extra_allowed_hosts=resolved.mcp_oauth_allowed_redirect_hosts,
            allow_localhost=resolved.allow_unauthenticated_http,
        ):
            raise HTTPException(status_code=400, detail="Disallowed redirect_uri")

        csrf = secrets.token_urlsafe(24)
        client_label = html.escape(str(client.get("client_name") or client_id))
        redir_host = html.escape(urlparse(redirect_uri).netloc)
        action_url = html.escape(f"{pub_base}/oauth/authorize")

        page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Authorize Service Seeker MCP</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #111318; color: #f3f4f6; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; padding: 16px; }}
    .card {{ background: #1c1f26; border: 1px solid #2d3340; border-radius: 12px; padding: 24px; max-width: 420px; width: 100%; }}
    h1 {{ font-size: 18px; margin: 0 0 8px; }}
    p {{ font-size: 14px; color: #9aa4b2; line-height: 1.45; }}
    input[type=password] {{ width: 100%; box-sizing: border-box; padding: 11px 12px; margin: 12px 0 16px; border-radius: 8px; border: 1px solid #374151; background: #111318; color: #fff; font-size: 15px; }}
    button {{ width: 100%; background: #2563eb; color: #fff; border: 0; border-radius: 8px; padding: 12px; font-size: 15px; font-weight: 600; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Connect {client_label}</h1>
    <p><strong>{client_label}</strong> (redirect: <code>{redir_host}</code>) is requesting access to your <strong>Service Seeker</strong> MCP server.</p>
    <form method="POST" action="{action_url}">
      <input type="hidden" name="csrf" value="{html.escape(csrf)}" />
      <input type="hidden" name="client_id" value="{html.escape(client_id)}" />
      <input type="hidden" name="redirect_uri" value="{html.escape(redirect_uri)}" />
      <input type="hidden" name="code_challenge" value="{html.escape(code_challenge)}" />
      <input type="hidden" name="state" value="{html.escape(state)}" />
      <input type="hidden" name="scope" value="{html.escape(scope)}" />
      <input type="hidden" name="resource" value="{html.escape(resource)}" />
      <label for="passphrase">Owner Passphrase</label>
      <input id="passphrase" name="passphrase" type="password" autocomplete="current-password" required autofocus />
      <button type="submit">Approve Connection</button>
    </form>
  </div>
</body>
</html>"""
        resp = HTMLResponse(
            page,
            headers={
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "frame-ancestors 'none'",
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
            },
        )
        resp.set_cookie(
            key="ss_oauth_csrf",
            value=csrf,
            httponly=True,
            secure=origin.startswith("https://"),
            samesite="lax",
            max_age=300,
        )
        return resp

    @router.post("/oauth/authorize")
    async def oauth_authorize_post(request: Request) -> Response:
        _ensure_enabled()
        form = await request.form()
        csrf_form = str(form.get("csrf") or "")
        csrf_cookie = str(request.cookies.get("ss_oauth_csrf") or "")
        if not csrf_form or not csrf_cookie or not _safe_compare_digest(csrf_form, csrf_cookie):
            raise HTTPException(status_code=403, detail="Invalid CSRF token")

        client_id = str(form.get("client_id") or "")
        redirect_uri = str(form.get("redirect_uri") or "")
        code_challenge = str(form.get("code_challenge") or "")
        state = str(form.get("state") or "")
        scope = str(form.get("scope") or "mcp:tools")
        resource = str(form.get("resource") or "")
        passphrase = str(form.get("passphrase") or "").strip()

        client = oauth_store.get_client(client_id)
        if client is None or redirect_uri not in client.get("redirect_uris", []):
            raise HTTPException(status_code=400, detail="Unknown client_id or redirect_uri")
        if not is_allowed_redirect_uri(
            redirect_uri,
            extra_allowed_hosts=resolved.mcp_oauth_allowed_redirect_hosts,
            allow_localhost=resolved.allow_unauthenticated_http,
        ):
            raise HTTPException(status_code=400, detail="Disallowed redirect_uri")

        ip = _client_ip(request)
        ok, locked_out = oauth_store.check_and_record_passphrase_attempt(
            passphrase, passphrase_expected, client_ip=ip
        )
        if locked_out:
            logger.warning(
                f"[OAuth] Passphrase lockout triggered from {ip} (client={_clean_log_text(client_id, max_len=64)})"
            )
            raise HTTPException(
                status_code=429, detail="Too many failed passphrase attempts; try again later."
            )
        if not ok:
            logger.warning(
                f"[OAuth] Failed owner passphrase attempt from {ip} (client={_clean_log_text(client_id, max_len=64)})"
            )
            now_mono = time.monotonic()
            if (
                notifier is not None
                and hasattr(notifier, "send_email")
                and (now_mono - last_failure_alert_ts[0]) >= 300.0
            ):
                last_failure_alert_ts[0] = now_mono
                with contextlib.suppress(RuntimeError):
                    asyncio.get_running_loop().create_task(
                        notifier.send_email(
                            subject="[Service Seeker] Failed MCP OAuth Sign-In Attempt",
                            body=(
                                f"A failed owner passphrase attempt was recorded on /oauth/authorize.\n"
                                f"Source IP: {ip}\n"
                                f"Client: {_clean_log_text(str(client.get('client_name') or client_id))}\n"
                            ),
                        )
                    )
            raise HTTPException(status_code=403, detail="Invalid owner passphrase.")

        code = oauth_store.create_auth_code(
            client_id=client_id,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            resource=resource or resource_url,
            scope=scope,
        )
        params: dict[str, str] = {"code": code, "iss": pub_base}
        if state:
            params["state"] = state
        sep = "&" if "?" in redirect_uri else "?"
        dest = f"{redirect_uri}{sep}{urlencode(params)}"
        resp = RedirectResponse(url=dest, status_code=302)
        resp.delete_cookie("ss_oauth_csrf")
        return resp

    @router.post("/oauth/token")
    async def oauth_token(request: Request) -> JSONResponse:
        _ensure_enabled()
        content_type = (request.headers.get("content-type") or "").lower()
        if "application/json" in content_type:
            raw = await request.json()
            data = {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        else:
            form = await request.form()
            data = {str(k): str(v) for k, v in form.items()}

        grant_type = data.get("grant_type", "").strip()
        if grant_type == "authorization_code":
            tokens = oauth_store.exchange_auth_code(
                code=data.get("code", ""),
                client_id=data.get("client_id", ""),
                redirect_uri=data.get("redirect_uri", ""),
                code_verifier=data.get("code_verifier", ""),
                resource=data.get("resource", ""),
            )
            if tokens is None:
                return JSONResponse(
                    {"error": "invalid_grant", "error_description": "Invalid or expired code/PKCE"},
                    status_code=400,
                )
            return JSONResponse(tokens, headers={"Cache-Control": "no-store"})

        if grant_type == "refresh_token":
            tokens = oauth_store.refresh_tokens(
                refresh_token=data.get("refresh_token", ""),
                client_id=data.get("client_id", ""),
            )
            if tokens is None:
                return JSONResponse(
                    {
                        "error": "invalid_grant",
                        "error_description": "Invalid or expired refresh token",
                    },
                    status_code=400,
                )
            return JSONResponse(tokens, headers={"Cache-Control": "no-store"})

        return JSONResponse(
            {"error": "unsupported_grant_type"},
            status_code=400,
        )

    @router.post("/oauth/revoke")
    async def oauth_revoke(request: Request) -> JSONResponse:
        """RFC 7009 token revocation endpoint."""
        _ensure_enabled()
        content_type = (request.headers.get("content-type") or "").lower()
        if "application/json" in content_type:
            raw = await request.json()
            data = {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        else:
            form = await request.form()
            data = {str(k): str(v) for k, v in form.items()}
        token = data.get("token", "").strip()
        if token:
            oauth_store.revoke_token(token)
        return JSONResponse({"revoked": True}, status_code=200)

    return router
