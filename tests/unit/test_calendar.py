"""Unit tests for GoogleCalendarClient, availability parsing, event creation, and safety."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from unhold.config import Settings
from unhold.core.calendar import CalendarNotConfiguredError, GoogleCalendarClient
from unhold.core.safety import SafetyError, validate_attachment_paths


def _write_token_file(path: Path, *, expired: bool = False) -> None:
    path.write_text(
        json.dumps(
            {
                "client_id": "test-client-id",
                "client_secret": "test-client-secret",
                "refresh_token": "test-refresh-token",
                "access_token": "old-token" if expired else "valid-token",
                "expires_at": (time.time() - 10) if expired else (time.time() + 3600),
            }
        ),
        encoding="utf-8",
    )
    os.chmod(path, 0o600)


@pytest.mark.asyncio
async def test_gcal_token_refresh_explicit_availability_and_create_event(tmp_path: Path) -> None:
    token_file = tmp_path / "gcal_token.json"
    _write_token_file(token_file, expired=True)

    tz = ZoneInfo("Australia/Sydney")
    tomorrow = (datetime.now(tz) + timedelta(days=1)).replace(
        hour=9, minute=0, second=0, microsecond=0
    )
    created_payloads: list[dict[str, Any]] = []
    refreshed = {"count": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "oauth2.googleapis.com/token" in url:
            refreshed["count"] += 1
            return httpx.Response(
                200, json={"access_token": "fresh-access-tok", "expires_in": 3600}
            )
        if "/events" in url and request.method == "GET":
            assert request.headers["Authorization"] == "Bearer fresh-access-tok"
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "ev1",
                            "summary": "Available: Termite Inspection",
                            "start": {"dateTime": tomorrow.isoformat()},
                            "end": {"dateTime": (tomorrow + timedelta(hours=3)).isoformat()},
                        },
                        {
                            "id": "ev2",
                            "summary": "Available: Plumber",
                            "start": {"dateTime": (tomorrow + timedelta(days=1)).isoformat()},
                            "end": {
                                "dateTime": (tomorrow + timedelta(days=1, hours=2)).isoformat()
                            },
                        },
                        {
                            "id": "ev3",
                            "summary": "Dentist Appointment",
                            "start": {"dateTime": (tomorrow + timedelta(hours=4)).isoformat()},
                            "end": {"dateTime": (tomorrow + timedelta(hours=5)).isoformat()},
                        },
                    ]
                },
            )
        if "/events" in url and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            created_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "created_123",
                    "summary": body["summary"],
                    "htmlLink": "https://calendar.google.com/event?eid=123",
                },
            )
        return httpx.Response(404)

    settings = Settings(
        gcal_token_file=str(token_file),
        gcal_calendar_id="primary",
        gcal_timezone="Australia/Sydney",
        profile_path="",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        gcal = GoogleCalendarClient(settings, http_client=http_client)
        assert gcal.is_configured

        # 1. Explicit topic-matching availability prioritizes Termite Inspection window
        avail = await gcal.get_availability(days_ahead=7, topic="Termite Inspection")
        assert refreshed["count"] == 1
        assert avail["source"] == "explicit_windows"
        assert len(avail["explicit_windows"]) == 1
        assert "Termite Inspection" in avail["availability_summary"]

        # Token refresh persisted cleanly on disk
        disk = json.loads(token_file.read_text(encoding="utf-8"))
        assert disk["access_token"] == "fresh-access-tok"

        # 2. Creating an appointment event sends attendee invite & strips control chars
        ev = await gcal.create_event(
            summary="Termite Inspection — Illawarra Pest\r\nInjected",
            start_iso=tomorrow.isoformat(),
            end_iso=(tomorrow + timedelta(hours=2)).isoformat(),
            description="Ref: QT-2026-4812",
            location="12 Harbour St, Wollongong",
            attendee_emails=["owner@example.com"],
        )
        assert ev["id"] == "created_123"
        assert "\r" not in created_payloads[0]["summary"]
        assert created_payloads[0]["attendees"] == [{"email": "owner@example.com"}]


@pytest.mark.asyncio
async def test_gcal_unconfigured_and_attachment_denylist(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    gcal = GoogleCalendarClient(Settings(gcal_token_file=str(missing), profile_path=""))
    assert not gcal.is_configured
    with pytest.raises(CalendarNotConfiguredError):
        await gcal.list_events()

    # gcal_token.json MUST be blocked by attachment deny-list
    tok = tmp_path / "gcal_token.json"
    tok.write_text('{"refresh_token":"secret"}', encoding="utf-8")
    with pytest.raises(SafetyError, match="sensitive file"):
        validate_attachment_paths([str(tok)])


@pytest.mark.asyncio
async def test_gcal_service_account_json_jwt_auth_and_create_event(tmp_path: Path) -> None:
    """Service Account JSON key signs RS256 JWT assertion, caches token, and omits attendees."""
    from urllib.parse import parse_qs

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")

    sa_file = tmp_path / "gcal_sa.json"
    sa_file.write_text(
        json.dumps(
            {
                "type": "service_account",
                "project_id": "demo-project",
                "client_email": "unhold-cal@demo-project.iam.gserviceaccount.com",
                "private_key": pem,
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(sa_file, 0o600)

    seen: dict[str, Any] = {"token_calls": 0, "created": None}
    tz = ZoneInfo("Australia/Sydney")
    tomorrow = (datetime.now(tz) + timedelta(days=1)).replace(
        hour=10, minute=0, second=0, microsecond=0
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "oauth2.googleapis.com/token" in url:
            seen["token_calls"] += 1
            form = parse_qs(request.content.decode("utf-8"))
            assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]
            assert len(form["assertion"][0].split(".")) == 3
            return httpx.Response(200, json={"access_token": "sa-tok-123", "expires_in": 3600})
        if "/events" in url and request.method == "GET":
            assert request.headers["Authorization"] == "Bearer sa-tok-123"
            return httpx.Response(200, json={"items": []})
        if "/events" in url and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            seen["created"] = body
            return httpx.Response(200, json={"id": "sa_ev_1", "summary": body["summary"]})
        return httpx.Response(404)

    settings = Settings(
        gcal_token_file=str(sa_file),
        gcal_calendar_id="assistant@example.com",
        gcal_timezone="Australia/Sydney",
        profile_path="",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        gcal = GoogleCalendarClient(settings, http_client=http_client)
        assert gcal.is_configured
        assert gcal.is_service_account

        events = await gcal.list_events(days_ahead=7)
        assert events == []
        ev = await gcal.create_event(
            summary="Inspection",
            start_iso=tomorrow.isoformat(),
            end_iso=(tomorrow + timedelta(hours=1)).isoformat(),
            attendee_emails=["owner@example.com"],
        )
        assert ev["id"] == "sa_ev_1"
        assert seen["token_calls"] == 1  # cached in memory across both API calls
        assert "attendees" not in seen["created"]
