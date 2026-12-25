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


@pytest.mark.asyncio
async def test_icloud_caldav_read_only_merges_busy_blocks_and_caveat(tmp_path: Path) -> None:
    """Read-only iCloud Personal/Family events block freebusy windows and emit work-diary caveat."""
    from unhold.core.calendar import ICloudCalDAVClient, _parse_ics_vevents

    tz = ZoneInfo("Australia/Sydney")
    # Pick the next weekday >= tomorrow so business-hours window is guaranteed included
    day = (datetime.now(tz) + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    busy_start = day.replace(hour=10, minute=0)
    busy_end = day.replace(hour=12, minute=0)
    ics_payload = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:ev-busy-1\r\n"
        "SUMMARY:Dentist\\, Dr Smith\r\n"
        f"DTSTART;TZID=Australia/Sydney:{busy_start.strftime('%Y%m%dT%H%M%S')}\r\n"
        f"DTEND;TZID=Australia/Sydney:{busy_end.strftime('%Y%m%dT%H%M%S')}\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:ev-allday-1\r\n"
        "SUMMARY:Public Holiday\r\n"
        f"DTSTART;VALUE=DATE:{day.strftime('%Y%m%d')}\r\n"
        "END:VEVENT\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:ev-cancel-1\r\n"
        "SUMMARY:Cancelled Dinner\r\n"
        "STATUS:CANCELLED\r\n"
        f"DTSTART;TZID=Australia/Sydney:{busy_start.strftime('%Y%m%dT%H%M%S')}\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    parsed = _parse_ics_vevents(ics_payload, tz=tz, calendar_label="iCloud: Personal")
    assert len(parsed) == 2
    assert parsed[0]["summary"] == "Dentist, Dr Smith"
    assert parsed[0]["is_busy"] is True
    assert parsed[1]["summary"] == "Public Holiday"
    assert parsed[1]["is_busy"] is False  # all-day event without OPAQUE does not block full day

    token_file = tmp_path / "gcal_token.json"
    _write_token_file(token_file, expired=False)

    def _gcal_handler(request: httpx.Request) -> httpx.Response:
        if "/events" in str(request.url) and request.method == "GET":
            return httpx.Response(200, json={"items": []})
        return httpx.Response(404)

    def _icloud_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "PROPFIND" and url.rstrip("/") == "https://caldav.icloud.com":
            return httpx.Response(
                207,
                text='<d:multistatus xmlns:d="DAV:"><d:response><d:propstat><d:prop>'
                "<d:current-user-principal><d:href>/123/principal/</d:href></d:current-user-principal>"
                "</d:prop></d:propstat></d:response></d:multistatus>",
            )
        if request.method == "PROPFIND" and "/principal/" in url:
            return httpx.Response(
                207,
                text='<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                "<d:response><d:propstat><d:prop><c:calendar-home-set>"
                "<d:href>https://p60-caldav.icloud.com/123/calendars/</d:href>"
                "</c:calendar-home-set></d:prop></d:propstat></d:response></d:multistatus>",
            )
        if request.method == "PROPFIND" and url.endswith("/calendars/"):
            return httpx.Response(
                207,
                text='<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                "<d:response><d:href>/123/calendars/personal/</d:href><d:propstat><d:prop>"
                "<d:displayname>Personal</d:displayname>"
                "<d:resourcetype><d:collection/><c:calendar/></d:resourcetype>"
                '<c:supported-calendar-component-set><c:comp name="VEVENT"/></c:supported-calendar-component-set>'
                "</d:prop></d:propstat></d:response>"
                "<d:response><d:href>/123/calendars/other/</d:href><d:propstat><d:prop>"
                "<d:displayname>Other</d:displayname>"
                "<d:resourcetype><d:collection/><c:calendar/></d:resourcetype>"
                '<c:supported-calendar-component-set><c:comp name="VEVENT"/></c:supported-calendar-component-set>'
                "</d:prop></d:propstat></d:response></d:multistatus>",
            )
        if request.method == "REPORT" and "/personal/" in url:
            return httpx.Response(
                207,
                text='<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                "<d:response><d:propstat><d:prop>"
                f"<c:calendar-data>{ics_payload}</c:calendar-data>"
                "</d:prop></d:propstat></d:response></d:multistatus>",
            )
        return httpx.Response(404)

    settings = Settings(
        gcal_token_file=str(token_file),
        gcal_calendar_id="primary",
        gcal_timezone="Australia/Sydney",
        icloud_caldav_username="owner@example.com",
        icloud_caldav_app_password="xxxx-xxxx-xxxx-xxxx",
        icloud_caldav_calendars="Personal,Family",
        profile_path="",
    )
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(_gcal_handler)) as g_http,
        httpx.AsyncClient(transport=httpx.MockTransport(_icloud_handler)) as i_http,
    ):
        icloud = ICloudCalDAVClient(settings, http_client=i_http)
        gcal = GoogleCalendarClient(settings, http_client=g_http, icloud_client=icloud)

        all_events = await gcal.list_events(days_ahead=7)
        assert any(e["summary"] == "Dentist, Dr Smith" and e["read_only"] for e in all_events)

        avail = await gcal.get_availability(days_ahead=7)
        assert avail["personal_calendars_checked"] == ["Personal"]
        # Busy 10:00-12:00 must split that weekday into 8:00-10:00 and 12:00-17:00
        day_slots = [
            w for w in avail["freebusy_windows"] if w["start"].startswith(day.strftime("%Y-%m-%d"))
        ]
        assert any("8:00 AM" in s["label"] and "10:00 AM" in s["label"] for s in day_slots)
        assert any("12:00 PM" in s["label"] and "5:00 PM" in s["label"] for s in day_slots)


def test_caldav_and_google_url_guards_and_ics_duration() -> None:
    from unhold.core.calendar import (
        _parse_ics_duration,
        _parse_ics_vevents,
        _validate_google_token_url,
        _validate_icloud_caldav_url,
    )

    # iCloud CalDAV URL guard allows iCloud shard hosts and rejects external/non-HTTPS URLs
    assert (
        _validate_icloud_caldav_url("https://p60-caldav.icloud.com/123/calendars/")
        == "https://p60-caldav.icloud.com/123/calendars/"
    )
    with pytest.raises(ValueError, match="non-iCloud"):
        _validate_icloud_caldav_url("https://attacker.example/steal")
    with pytest.raises(ValueError, match="non-iCloud"):
        _validate_icloud_caldav_url("http://caldav.icloud.com/123/")

    # Google Service Account token_uri guard
    assert (
        _validate_google_token_url("https://oauth2.googleapis.com/token")
        == "https://oauth2.googleapis.com/token"
    )
    with pytest.raises(ValueError, match="untrusted Google"):
        _validate_google_token_url("https://evil.example/token")

    # RFC 5545 DURATION parsing
    assert _parse_ics_duration("PT2H30M") == timedelta(hours=2, minutes=30)
    assert _parse_ics_duration("P2D") == timedelta(days=2)
    assert _parse_ics_duration("P1W") == timedelta(weeks=1)
    assert _parse_ics_duration("-PT1H") is None

    tz = ZoneInfo("Australia/Sydney")
    ics = (
        "BEGIN:VCALENDAR\r\n"
        "BEGIN:VEVENT\r\n"
        "UID:dur-1\r\n"
        "SUMMARY:Long Workshop\r\n"
        "DTSTART;TZID=Australia/Sydney:20261223T090000\r\n"
        "DURATION:PT3H30M\r\n"
        "END:VEVENT\r\n"
        "END:VCALENDAR\r\n"
    )
    events = _parse_ics_vevents(ics, tz=tz, calendar_label="iCloud: Personal")
    assert len(events) == 1
    assert datetime.fromisoformat(events[0]["end"]) - datetime.fromisoformat(
        events[0]["start"]
    ) == timedelta(hours=3, minutes=30)


@pytest.mark.asyncio
async def test_google_calendar_update_and_delete_event() -> None:
    """Verify PATCH update_event and DELETE delete_event (including 404/410 & validation)."""
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    import httpx

    from unhold.config import Settings
    from unhold.core.calendar import GoogleCalendarClient

    settings = Settings(
        gcal_timezone="Australia/Sydney",
        gcal_calendar_id="assistant@example.com",
    )
    gcal = GoogleCalendarClient(settings)
    gcal._get_access_token = AsyncMock(return_value="fake-token")  # type: ignore[method-assign]

    requests_seen: list[tuple[str, str, dict | None]] = []

    class _FakeHTTP:
        async def patch(self, url: str, *, headers: dict, json: dict) -> httpx.Response:
            assert headers["Authorization"] == "Bearer fake-token"
            requests_seen.append(("PATCH", url, json))
            return httpx.Response(
                200,
                json={
                    "id": "evt_123",
                    "summary": json.get("summary", "Updated"),
                    "start": json.get("start", {"dateTime": "2027-01-12T08:00:00+11:00"}),
                    "end": json.get("end", {"dateTime": "2027-01-12T16:00:00+11:00"}),
                    "location": json.get("location", ""),
                    "htmlLink": "https://www.google.com/calendar/event?eid=abc",
                },
                request=httpx.Request("PATCH", url),
            )

        async def delete(self, url: str, *, headers: dict) -> httpx.Response:
            assert headers["Authorization"] == "Bearer fake-token"
            requests_seen.append(("DELETE", url, None))
            status = 410 if url.endswith("/evt_gone") else 204
            return httpx.Response(status, request=httpx.Request("DELETE", url))

    @asynccontextmanager
    async def _fake_http():
        yield _FakeHTTP()

    gcal._http = _fake_http  # type: ignore[method-assign]

    # Validation errors
    with pytest.raises(ValueError, match="Invalid Google Calendar event_id"):
        await gcal.delete_event("../bad")
    with pytest.raises(ValueError, match="At least one field"):
        await gcal.update_event("evt_123")
    with pytest.raises(ValueError, match="Both start_iso and end_iso"):
        await gcal.update_event("evt_123", start_iso="2027-01-12T08:00:00+11:00")

    # Happy-path PATCH
    updated = await gcal.update_event(
        "evt_123",
        summary="Available: Car drop-off",
        start_iso="2027-01-12T08:00:00+11:00",
        end_iso="2027-01-12T16:00:00+11:00",
    )
    assert updated["updated"] is True
    assert updated["id"] == "evt_123"
    assert updated["summary"] == "Available: Car drop-off"
    assert requests_seen[0][0] == "PATCH"
    assert requests_seen[0][1].endswith("/calendars/assistant%40example.com/events/evt_123")

    # Happy-path DELETE (204) and already-deleted (410)
    deleted = await gcal.delete_event("evt_123")
    assert deleted == {"id": "evt_123", "deleted": True}
    gone = await gcal.delete_event("evt_gone")
    assert gone == {"id": "evt_gone", "deleted": False, "reason": "not_found"}
