"""Shared fixtures and helpers for hermetic full-stack E2E tests (`tests/e2e/`).

All E2E tests use a realistic `<tmp_path>/service-seeker/` data directory so
path-based safety guards (such as `_SENSITIVE_DIR_PARTS = {"service-seeker"}`)
are exercised identically to production.
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from service_seeker.channels.email.transport import InboundEmail
from service_seeker.config import Settings


@pytest.fixture(autouse=True)
def _isolate_e2e_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent ambient developer env vars or ~/.config files from leaking into hermetic E2E runs."""
    import os

    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ:
        default_pw_cache = Path.home() / ".cache" / "ms-playwright"
        if default_pw_cache.exists():
            monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(default_pw_cache))
    monkeypatch.delenv("SERVICE_SEEKER_ENV_FILE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))


VALID_OWNER_AUTH = (
    "mx.google.com; dkim=pass header.i=@example.com; spf=pass "
    "(google.com: domain of owner@example.com); dmarc=pass (p=NONE) header.from=example.com"
)


def make_e2e_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Create realistic Settings rooted under `<tmp_path>/service-seeker/`."""
    data_dir = tmp_path / "service-seeker"
    data_dir.mkdir(parents=True, exist_ok=True)
    defaults: dict[str, Any] = {
        "allow_unauthenticated_http": False,
        "allow_unauthenticated_webhooks": False,
        "mcp_bearer_token": "e2e-bearer-token-0123456789abcdef",
        "mcp_oauth_passphrase": "e2e-strong-passphrase-0123456789",
        "mcp_oauth_state_file": str(data_dir / "oauth_state.json"),
        "public_base_url": "https://vps.example.com/service-seeker",
        "email_username": "assistant@example.com",
        "email_app_password": "app-password-e2e",
        "email_sender_name": "Alex Assistant",
        "email_cc_address": "owner@example.com",
        "notify_email": "owner@example.com",
        "notify_sms_to": "+61400111222",
        "twilio_account_sid": "AC_E2E_TEST_SID",
        "twilio_auth_token": "e2e_twilio_auth_token_secret",
        "twilio_phone_number": "+61485000999",
        "email_state_file": str(data_dir / "email_sessions.json"),
        "mailbox_state_file": str(data_dir / "mailbox_state.json"),
        "scheduler_state_file": str(data_dir / "scheduled_sessions.json"),
        "known_callers_file": str(data_dir / "known_callers.json"),
        "cases_state_file": str(data_dir / "cases.json"),
        "case_attachments_dir": str(data_dir / "case_attachments"),
        "missions_state_file": str(data_dir / "missions.json"),
        "recordings_dir": str(data_dir / "recordings"),
        "profile_path": "",
        "mailbox_monitor_enabled": True,
        "openai_api_key": "",
        "gemini_api_key": "",
        "webchat_allow_local_http": True,
        "webchat_handoff_enabled": False,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)  # type: ignore[call-arg]


class InMemoryEmailTransport:
    """In-memory SMTP/IMAP transport for hermetic E2E email + MailboxMonitor tests."""

    def __init__(self, inbox: list[InboundEmail] | None = None) -> None:
        self.inbox: list[InboundEmail] = list(inbox or [])
        self.sent: list[dict[str, Any]] = []
        self.archived: list[tuple[list[str], str]] = []

    async def send_email(
        self,
        *,
        to_addr: str,
        subject: str,
        body: str,
        cc_addr: str = "",
        in_reply_to: str = "",
        references: list[str] | None = None,
        attachments: list[str] | None = None,
    ) -> str:
        from service_seeker.core.safety import validate_attachment_paths

        validated = validate_attachment_paths(attachments) if attachments else []
        msg_id = f"<e2e-{secrets.token_hex(4)}@example.com>"
        self.sent.append(
            {
                "id": msg_id,
                "to": to_addr,
                "cc": cc_addr,
                "subject": subject,
                "body": body,
                "in_reply_to": in_reply_to,
                "references": list(references or []),
                "attachments": validated,
            }
        )
        return msg_id

    async def fetch_thread_replies(
        self,
        *,
        thread_message_ids: set[str],
        normalized_subject: str,
        remote_addr: str,
        seen_message_ids: set[str],
    ) -> list[InboundEmail]:
        return []

    async def fetch_inbox_messages(
        self,
        *,
        limit: int = 50,
        unseen_only: bool = False,
    ) -> list[InboundEmail]:
        return list(self.inbox)

    async def archive_messages(
        self,
        uids: list[str],
        *,
        label: str = "ServiceSeeker/Archived",
    ) -> int:
        self.archived.append((list(uids), label))
        return len(uids)


class ScriptedToolAndJsonLLM:
    """Deterministic AsyncOpenAI replacement supporting both chat completions and Responses API."""

    def __init__(
        self,
        *,
        json_replies: list[dict[str, Any]] | None = None,
        tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
    ) -> None:
        self._json_replies = list(json_replies or [])
        self._tool_calls = list(tool_calls or [])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.responses = SimpleNamespace(create=self._responses_create)

    async def __aenter__(self) -> ScriptedToolAndJsonLLM:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        return None

    async def _chat_create(self, **kwargs: Any) -> Any:
        if kwargs.get("tools") and self._tool_calls:
            fn_name, fn_args = self._tool_calls.pop(0)
            tc = SimpleNamespace(
                id=f"call_{secrets.token_hex(4)}",
                type="function",
                function=SimpleNamespace(name=fn_name, arguments=json.dumps(fn_args)),
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
            )
        payload = self._json_replies.pop(0) if self._json_replies else {}
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload), tool_calls=None)
                )
            ]
        )

    async def _responses_create(self, **kwargs: Any) -> Any:
        if self._tool_calls:
            fn_name, fn_args = self._tool_calls.pop(0)
            item = SimpleNamespace(
                type="function_call",
                call_id=f"call_{secrets.token_hex(4)}",
                name=fn_name,
                arguments=json.dumps(fn_args),
            )
            return SimpleNamespace(output=[item], output_text="")
        payload = self._json_replies.pop(0) if self._json_replies else {}
        return SimpleNamespace(output=[], output_text=json.dumps(payload))


async def mcp_jsonrpc(
    client: httpx.AsyncClient,
    *,
    method: str,
    params: dict[str, Any] | None = None,
    token: str,
    req_id: int = 1,
) -> dict[str, Any]:
    """Send a StreamableHTTP JSON-RPC request to `/mcp` and parse the JSON/SSE response."""
    resp = await client.post(
        "/mcp",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        json={
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        },
    )
    assert resp.status_code == 200, f"MCP {method} failed ({resp.status_code}): {resp.text}"
    ctype = resp.headers.get("content-type", "")
    if "text/event-stream" in ctype:
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw:
                    return json.loads(raw)
        raise AssertionError(f"Empty SSE response for {method}: {resp.text!r}")
    return resp.json()


async def mcp_call_tool(
    client: httpx.AsyncClient,
    *,
    name: str,
    arguments: dict[str, Any],
    token: str,
    req_id: int = 2,
) -> Any:
    """Invoke an MCP tool over HTTP `/mcp` and return its decoded JSON payload."""
    body = await mcp_jsonrpc(
        client,
        method="tools/call",
        params={"name": name, "arguments": arguments},
        token=token,
        req_id=req_id,
    )
    assert "error" not in body, f"MCP tool {name} returned JSON-RPC error: {body['error']}"
    result = body["result"]
    assert not result.get("isError"), f"MCP tool {name} returned isError: {result}"
    contents = result.get("content") or []
    texts = [c.get("text", "") for c in contents if c.get("type") == "text"]
    if len(texts) == 1:
        try:
            return json.loads(texts[0])
        except json.JSONDecodeError:
            return texts[0]
    parsed = []
    for t in texts:
        try:
            parsed.append(json.loads(t))
        except json.JSONDecodeError:
            parsed.append(t)
    return parsed
