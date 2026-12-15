#!/usr/bin/env python3
"""One-time Google Calendar OAuth 2.0 setup for Service Seeker.

Usage:
    python scripts/setup_gcal_oauth.py --client-secret-file ~/Downloads/client_secret_xxx.json

Works both locally and over headless SSH:
1. Prints a Google OAuth 2.0 authorization URL for your assistant's Gmail account.
2. Open the URL in any browser (Mac/phone), sign in as the assistant account, and approve.
3. Your browser will redirect to `http://127.0.0.1:8769/callback?code=...` (it's fine if
   the browser shows "can't connect" on a remote machine — just copy the full URL from the
   address bar and paste it back here!).
4. Exchanges the code for a refresh token, writes `~/.config/service-seeker/gcal_token.json`
   (`chmod 600`), and verifies live calendar read access.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from service_seeker.config import get_settings
from service_seeker.core.calendar import (
    GOOGLE_CALENDAR_SCOPE,
    GOOGLE_OAUTH_TOKEN_URL,
    GoogleCalendarClient,
)

REDIRECT_URI = "http://127.0.0.1:8769/callback"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"


def _load_client_creds(args: argparse.Namespace) -> tuple[str, str]:
    if args.client_secret_file:
        raw = json.loads(Path(args.client_secret_file).expanduser().read_text(encoding="utf-8"))
        block = raw.get("installed") or raw.get("web") or raw
        return str(block["client_id"]).strip(), str(block["client_secret"]).strip()
    if args.client_id and args.client_secret:
        return args.client_id.strip(), args.client_secret.strip()
    raise SystemExit(
        "Provide --client-secret-file /path/to/client_secret.json (or --client-id and --client-secret)."
    )


async def _verify_live(token_path: Path) -> None:
    settings = get_settings()
    settings = settings.model_copy(update={"gcal_token_file": str(token_path)})
    client = GoogleCalendarClient(settings)
    events = await client.list_events(days_ahead=14, max_results=5)
    print(f"\nVerified live Google Calendar access! Found {len(events)} upcoming event(s):")
    for ev in events:
        print(f"  - {ev['start']} | {ev['summary']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Authorize Service Seeker for Google Calendar.")
    parser.add_argument("--client-secret-file", default="", help="Google Desktop OAuth JSON file")
    parser.add_argument("--client-id", default="", help="OAuth Client ID (if not using JSON file)")
    parser.add_argument("--client-secret", default="", help="OAuth Client Secret")
    parser.add_argument(
        "--output",
        default="~/.config/service-seeker/gcal_token.json",
        help="Output token path (chmod 600)",
    )
    args = parser.parse_args()

    client_id, client_secret = _load_client_creds(args)
    state = secrets.token_urlsafe(16)
    auth_url = f"{GOOGLE_AUTH_URL}?" + urlencode(
        {
            "client_id": client_id,
            "redirect_uri": REDIRECT_URI,
            "response_type": "code",
            "scope": GOOGLE_CALENDAR_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
        }
    )
    print("\n1. Open this URL in your browser (sign in as the assistant's Gmail account):\n")
    print(auth_url)
    print(
        "\n2. After approving, copy the full redirected URL from your browser's address bar\n"
        "   (starting with http://127.0.0.1:8769/callback?...) and paste it below:\n"
    )
    pasted = input("Redirected URL (or bare code): ").strip()
    if pasted.startswith("http"):
        qs = parse_qs(urlparse(pasted).query)
        code = (qs.get("code") or [""])[0]
        returned_state = (qs.get("state") or [""])[0]
        if returned_state and not secrets.compare_digest(returned_state, state):
            raise SystemExit("OAuth state mismatch — aborting.")
    else:
        code = pasted
    if not code:
        raise SystemExit("No authorization code provided.")

    resp = httpx.post(
        GOOGLE_OAUTH_TOKEN_URL,
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": REDIRECT_URI,
            "grant_type": "authorization_code",
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    tok = resp.json()
    refresh_token = str(tok.get("refresh_token") or "")
    if not refresh_token:
        raise SystemExit(
            "Google did not return a refresh_token. Revoke prior app access and re-run."
        )

    out_path = Path(args.output).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": refresh_token,
        "access_token": str(tok.get("access_token") or ""),
        "expires_at": time.time() + float(tok.get("expires_in", 3600)),
    }
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(out_path, 0o600)
    print(f"\nSaved OAuth refresh token to {out_path} (chmod 600).")

    asyncio.run(_verify_live(out_path))


if __name__ == "__main__":
    main()
