"""Lightweight async Google Calendar API v3 client (OAuth 2.0 refresh token, zero heavy SDKs).

Supports two-way assistant calendar integration:
1. Reading explicit `Available` / `Free` windows placed on the assistant's shared calendar,
   plus optional Free/Busy computation across shared owner calendars.
2. Creating booked appointment events on the assistant's calendar (and inviting the owner)
   so confirmed bookings appear automatically on phone and Mac.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import re
import secrets
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import httpx
import jwt
from loguru import logger

from unhold.config import Settings, get_settings

GOOGLE_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3"
GOOGLE_CALENDAR_SCOPE = "https://www.googleapis.com/auth/calendar.events https://www.googleapis.com/auth/calendar.readonly"
ICLOUD_CALDAV_BASE = "https://caldav.icloud.com/"

_AVAIL_PREFIX_RE = re.compile(r"^(?:available|free)(?:\s*[:\-–]\s*(.*))?$", re.IGNORECASE)
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _clean_text(text: str, *, max_len: int = 240, single_line: bool = True) -> str:
    if single_line:
        return _CTRL_RE.sub(" ", text or "").strip()[:max_len]
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", text or "")
    return cleaned.strip()[:max_len]


def _parse_iso_dt(raw: str, tz: ZoneInfo) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            # All-day date (YYYY-MM-DD)
            dt = datetime.fromisoformat(s)
            return dt.replace(tzinfo=tz)
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return dt.astimezone(tz)
    except ValueError:
        return None


def _fmt_slot(start: datetime, end: datetime) -> str:
    day = start.strftime("%a %d %b")
    s_time = start.strftime("%-I:%M %p")
    e_time = end.strftime("%-I:%M %p")
    return f"{day} {s_time}–{e_time}"


class CalendarNotConfiguredError(RuntimeError):
    """Raised when Google Calendar OAuth token file is missing or incomplete."""


def _unfold_ics_lines(ics_text: str) -> list[str]:
    """Unfold RFC 5545 folded lines (CRLF/LF followed by space or tab)."""
    unfolded: list[str] = []
    for raw_line in ics_text.replace("\r\n", "\n").split("\n"):
        if raw_line.startswith((" ", "\t")) and unfolded:
            unfolded[-1] += raw_line[1:]
        else:
            unfolded.append(raw_line)
    return unfolded


def _unescape_ics_text(val: str) -> str:
    return (
        val.replace("\\n", "\n")
        .replace("\\N", "\n")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
    )


def _parse_ics_dt(value: str, params: str, default_tz: ZoneInfo) -> tuple[datetime | None, bool]:
    """Parse an RFC 5545 DTSTART/DTEND value into (tz-aware datetime, is_all_day)."""
    s = value.strip()
    if not s:
        return None, False
    # All-day date: YYYYMMDD
    if len(s) == 8 and s.isdigit():
        try:
            dt = datetime(int(s[0:4]), int(s[4:6]), int(s[6:8]), tzinfo=default_tz)
            return dt, True
        except ValueError:
            return None, False
    # UTC timestamp: YYYYMMDDTHHMMSSZ
    if len(s) >= 16 and s.endswith("Z") and "T" in s:
        try:
            dt = datetime.strptime(s[:15], "%Y%m%dT%H%M%S").replace(tzinfo=UTC)
            return dt.astimezone(default_tz), False
        except ValueError:
            return None, False
    # Floating or TZID timestamp: YYYYMMDDTHHMMSS
    if len(s) >= 15 and "T" in s:
        tz = default_tz
        m_tz = re.search(r"TZID=([^;:]+)", params or "", re.IGNORECASE)
        if m_tz:
            with contextlib.suppress(Exception):
                tz = ZoneInfo(m_tz.group(1).strip().strip('"'))
        try:
            dt = datetime.strptime(s[:15], "%Y%m%dT%H%M%S").replace(tzinfo=tz)
            return dt.astimezone(default_tz), False
        except ValueError:
            return None, False
    return None, False


_ICS_DURATION_RE = re.compile(
    r"^(?P<sign>[+-])?P(?:(?P<weeks>\d+)W|(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?)$",
    re.IGNORECASE,
)


def _parse_ics_duration(raw: str) -> timedelta | None:
    """Parse an RFC 5545 DURATION value (e.g. PT2H30M, P2D, P1W) into a positive timedelta."""
    val = (raw or "").strip()
    if not val:
        return None
    m = _ICS_DURATION_RE.match(val)
    if not m or m.group("sign") == "-":
        return None
    delta = timedelta(
        weeks=int(m.group("weeks") or 0),
        days=int(m.group("days") or 0),
        hours=int(m.group("hours") or 0),
        minutes=int(m.group("minutes") or 0),
        seconds=int(m.group("seconds") or 0),
    )
    return delta if delta > timedelta(0) else None


def _validate_icloud_caldav_url(url: str) -> str:
    """Ensure every CalDAV URL (including resolved hrefs and redirects) stays on https://*.icloud.com."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "icloud.com" or host.endswith(".icloud.com")):
        raise ValueError(f"Refusing non-iCloud CalDAV URL: {url!r}")
    return url


def _validate_google_token_url(url: str) -> str:
    """Ensure Service Account token_uri targets https://*.googleapis.com."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (
        host == "oauth2.googleapis.com" or host.endswith(".googleapis.com")
    ):
        raise ValueError(f"Refusing untrusted Google OAuth token_uri: {url!r}")
    return url


def _parse_ics_vevents(
    ics_text: str,
    *,
    tz: ZoneInfo,
    calendar_label: str,
) -> list[dict[str, Any]]:
    """Parse VEVENT blocks from an iCalendar payload (already expanded by CalDAV)."""
    events: list[dict[str, Any]] = []
    in_vevent = False
    cur: dict[str, tuple[str, str]] = {}

    for line in _unfold_ics_lines(ics_text):
        upper = line.strip().upper()
        if upper == "BEGIN:VEVENT":
            in_vevent = True
            cur = {}
            continue
        if upper == "END:VEVENT":
            if in_vevent:
                status_val = cur.get("STATUS", ("", ""))[0].strip().upper()
                if status_val != "CANCELLED":
                    st_raw, st_params = cur.get("DTSTART", ("", ""))
                    en_raw, en_params = cur.get("DTEND", ("", ""))
                    st_dt, is_all_day = _parse_ics_dt(st_raw, st_params, tz)
                    en_dt, _ = _parse_ics_dt(en_raw, en_params, tz)
                    if st_dt is not None:
                        if en_dt is None or en_dt <= st_dt:
                            dur_raw = cur.get("DURATION", ("", ""))[0]
                            dur_td = _parse_ics_duration(dur_raw)
                            if dur_td is not None:
                                en_dt = st_dt + dur_td
                            else:
                                en_dt = st_dt + (
                                    timedelta(days=1) if is_all_day else timedelta(hours=1)
                                )
                        transp = cur.get("TRANSP", ("", ""))[0].strip().upper()
                        # Respect TRANSP:TRANSPARENT; also treat all-day events without explicit
                        # OPAQUE as non-blocking (birthdays/holidays shouldn't wipe out a full day).
                        is_busy = transp != "TRANSPARENT" and not (
                            is_all_day and transp != "OPAQUE"
                        )
                        events.append(
                            {
                                "id": cur.get("UID", ("", ""))[0].strip(),
                                "summary": _unescape_ics_text(
                                    cur.get("SUMMARY", ("(no title)", ""))[0].strip()
                                    or "(no title)"
                                ),
                                "start": st_dt.isoformat(),
                                "end": en_dt.isoformat(),
                                "location": _unescape_ics_text(
                                    cur.get("LOCATION", ("", ""))[0].strip()
                                ),
                                "description": _unescape_ics_text(
                                    cur.get("DESCRIPTION", ("", ""))[0].strip()
                                )[:300],
                                "html_link": "",
                                "is_busy": is_busy,
                                "calendar": calendar_label,
                                "read_only": True,
                            }
                        )
            in_vevent = False
            cur = {}
            continue
        if not in_vevent or ":" not in line:
            continue
        left, val = line.split(":", 1)
        if ";" in left:
            prop_name, params = left.split(";", 1)
        else:
            prop_name, params = left, ""
        key = prop_name.strip().upper()
        if key in (
            "UID",
            "SUMMARY",
            "DTSTART",
            "DTEND",
            "DURATION",
            "LOCATION",
            "DESCRIPTION",
            "STATUS",
            "TRANSP",
        ):
            cur[key] = (val, params)

    return events


class ICloudCalDAVClient:
    """Strictly read-only async Apple iCloud CalDAV client (PROPFIND + REPORT only)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._external_http = http_client
        self._cached_calendars: list[tuple[str, str]] | None = None
        self._discover_lock = asyncio.Lock()

    @property
    def is_configured(self) -> bool:
        return bool(
            (self._settings.icloud_caldav_username or "").strip()
            and (self._settings.icloud_caldav_app_password or "").strip()
        )

    @contextlib.asynccontextmanager
    async def _http(self) -> Any:
        if self._external_http is not None:
            yield self._external_http
        else:
            auth = (
                self._settings.icloud_caldav_username.strip(),
                self._settings.icloud_caldav_app_password.strip(),
            )

            async def _enforce_icloud_host(request: httpx.Request) -> None:
                _validate_icloud_caldav_url(str(request.url))

            async with httpx.AsyncClient(
                auth=auth,
                follow_redirects=True,
                timeout=15.0,
                event_hooks={"request": [_enforce_icloud_host]},
            ) as client:
                yield client

    async def _discover_calendars(self, client: httpx.AsyncClient) -> list[tuple[str, str]]:
        if self._cached_calendars is not None:
            return self._cached_calendars
        async with self._discover_lock:
            if self._cached_calendars is not None:
                return self._cached_calendars
            headers = {"Depth": "0", "Content-Type": "application/xml; charset=utf-8"}
            r1 = await client.request(
                "PROPFIND",
                ICLOUD_CALDAV_BASE,
                headers=headers,
                content=(
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<d:propfind xmlns:d="DAV:"><d:prop><d:current-user-principal/></d:prop></d:propfind>'
                ),
            )
            r1.raise_for_status()
            principal = ET.fromstring(r1.text).findtext(
                ".//{DAV:}current-user-principal/{DAV:}href"
            )
            if not principal:
                return []

            r2 = await client.request(
                "PROPFIND",
                _validate_icloud_caldav_url(urljoin(str(r1.url), principal)),
                headers=headers,
                content=(
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                    "<d:prop><c:calendar-home-set/></d:prop></d:propfind>"
                ),
            )
            r2.raise_for_status()
            home = ET.fromstring(r2.text).findtext(
                ".//{urn:ietf:params:xml:ns:caldav}calendar-home-set/{DAV:}href"
            )
            if not home:
                return []

            r3 = await client.request(
                "PROPFIND",
                _validate_icloud_caldav_url(urljoin(str(r2.url), home)),
                headers={"Depth": "1", "Content-Type": "application/xml; charset=utf-8"},
                content=(
                    '<?xml version="1.0" encoding="utf-8"?>'
                    '<d:propfind xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
                    "<d:prop><d:displayname/><d:resourcetype/>"
                    "<c:supported-calendar-component-set/></d:prop></d:propfind>"
                ),
            )
            r3.raise_for_status()
            wanted = {
                c.strip().lower()
                for c in (self._settings.icloud_caldav_calendars or "").split(",")
                if c.strip()
            }
            discovered: list[tuple[str, str]] = []
            for resp in ET.fromstring(r3.text).findall("{DAV:}response"):
                if resp.find(".//{urn:ietf:params:xml:ns:caldav}calendar") is None:
                    continue
                comps = {
                    e.attrib.get("name", "").upper()
                    for e in resp.findall(".//{urn:ietf:params:xml:ns:caldav}comp")
                }
                if comps and "VEVENT" not in comps:
                    continue
                name = (resp.findtext(".//{DAV:}displayname") or "").strip()
                href = (resp.findtext("{DAV:}href") or "").strip()
                if not href:
                    continue
                if wanted and name.lower() not in wanted:
                    continue
                discovered.append(
                    (name or "iCloud", _validate_icloud_caldav_url(urljoin(str(r3.url), href)))
                )

            self._cached_calendars = discovered
            return discovered

    async def list_events(self, *, days_ahead: int = 14) -> tuple[list[dict[str, Any]], list[str]]:
        """Fetch read-only expanded events across configured iCloud calendars."""
        if not self.is_configured:
            return [], []
        tz = ZoneInfo(self._settings.gcal_timezone or "UTC")
        now = datetime.now(UTC)
        end = now + timedelta(days=max(1, min(int(days_ahead), 60)))
        start_s = now.strftime("%Y%m%dT%H%M%SZ")
        end_s = end.strftime("%Y%m%dT%H%M%SZ")
        report_body = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<c:calendar-query xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">'
            "<d:prop><d:getetag/><c:calendar-data>"
            f'<c:expand start="{start_s}" end="{end_s}"/>'
            "</c:calendar-data></d:prop>"
            '<c:filter><c:comp-filter name="VCALENDAR"><c:comp-filter name="VEVENT">'
            f'<c:time-range start="{start_s}" end="{end_s}"/>'
            "</c:comp-filter></c:comp-filter></c:filter></c:calendar-query>"
        )
        all_events: list[dict[str, Any]] = []
        cal_names: list[str] = []
        async with self._http() as client:
            cals = await self._discover_calendars(client)
            for name, url in cals:
                cal_names.append(name)
                r = await client.request(
                    "REPORT",
                    url,
                    headers={"Depth": "1", "Content-Type": "application/xml; charset=utf-8"},
                    content=report_body,
                )
                r.raise_for_status()
                for cd in ET.fromstring(r.text).findall(
                    ".//{urn:ietf:params:xml:ns:caldav}calendar-data"
                ):
                    if cd.text:
                        all_events.extend(
                            _parse_ics_vevents(cd.text, tz=tz, calendar_label=f"iCloud: {name}")
                        )
        all_events.sort(key=lambda ev: ev.get("start", ""))
        return all_events, cal_names


class GoogleCalendarClient:
    """Async Google Calendar REST v3 client backed by a `0600` OAuth refresh token file."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        icloud_client: ICloudCalDAVClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._token_path = Path(self._settings.gcal_token_file).expanduser()
        self._lock_path = self._token_path.with_suffix(".lock")
        self._lock = threading.RLock()
        self._refresh_lock = asyncio.Lock()
        self._external_http = http_client
        self._icloud = icloud_client or ICloudCalDAVClient(self._settings)
        self._sa_access_token: str = ""
        self._sa_expires_at: float = 0.0

    @staticmethod
    def _is_service_account_data(data: dict[str, Any]) -> bool:
        return bool(
            data.get("type") == "service_account"
            and data.get("client_email")
            and data.get("private_key")
        )

    @property
    def is_service_account(self) -> bool:
        if not self._token_path.is_file():
            return False
        try:
            data = json.loads(self._token_path.read_text(encoding="utf-8"))
            return isinstance(data, dict) and self._is_service_account_data(data)
        except Exception:
            return False

    @property
    def is_configured(self) -> bool:
        if not self._token_path.is_file():
            return False
        try:
            data = json.loads(self._token_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
            if self._is_service_account_data(data):
                return True
            return bool(
                data.get("client_id") and data.get("client_secret") and data.get("refresh_token")
            )
        except Exception:
            return False

    @contextlib.contextmanager
    def _file_lock(self) -> Any:
        self._token_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _load_token_data(self) -> dict[str, Any]:
        if not self._token_path.is_file():
            raise CalendarNotConfiguredError(
                f"Google Calendar token file not found at {self._token_path}. "
                "Run `python scripts/setup_gcal_oauth.py` once to authorize."
            )
        data = json.loads(self._token_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or (
            not self._is_service_account_data(data) and not data.get("refresh_token")
        ):
            raise CalendarNotConfiguredError(
                f"Invalid Google Calendar credentials file at {self._token_path}."
            )
        return data

    def _save_token_data(self, data: dict[str, Any]) -> None:
        self._token_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(data, indent=2).encode("utf-8")
        tmp = self._token_path.with_name(f".{self._token_path.name}.{secrets.token_hex(4)}.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, encoded)
            os.fsync(fd)
        finally:
            os.close(fd)
        tmp.replace(self._token_path)
        with contextlib.suppress(OSError):
            os.chmod(self._token_path, 0o600)

    async def _get_access_token(self, client: httpx.AsyncClient) -> str:
        # Fast path: check in-memory Service Account cache or on-disk OAuth cache
        now = time.time()
        if self._sa_access_token and self._sa_expires_at > (now + 60.0):
            return self._sa_access_token

        with self._lock, self._file_lock():
            data = self._load_token_data()
            if not self._is_service_account_data(data):
                cached = str(data.get("access_token") or "")
                expires_at = float(data.get("expires_at") or 0)
                if cached and expires_at > (now + 60.0):
                    return cached

        # Serialize concurrent refreshes via asyncio.Lock; hold file lock only for disk I/O.
        async with self._refresh_lock:
            now = time.time()
            if self._sa_access_token and self._sa_expires_at > (now + 60.0):
                return self._sa_access_token

            with self._lock, self._file_lock():
                data = self._load_token_data()
                is_sa = self._is_service_account_data(data)
                if is_sa:
                    token_url = _validate_google_token_url(
                        str(data.get("token_uri") or GOOGLE_OAUTH_TOKEN_URL).strip()
                    )
                    assertion = jwt.encode(
                        {
                            "iss": str(data["client_email"]).strip(),
                            "scope": GOOGLE_CALENDAR_SCOPE,
                            "aud": token_url,
                            "iat": int(now),
                            "exp": int(now) + 3600,
                        },
                        str(data["private_key"]),
                        algorithm="RS256",
                    )
                    refresh_payload = {
                        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                        "assertion": assertion,
                    }
                else:
                    cached = str(data.get("access_token") or "")
                    expires_at = float(data.get("expires_at") or 0)
                    if cached and expires_at > (now + 60.0):
                        return cached
                    token_url = GOOGLE_OAUTH_TOKEN_URL
                    refresh_payload = {
                        "client_id": data["client_id"],
                        "client_secret": data["client_secret"],
                        "refresh_token": data["refresh_token"],
                        "grant_type": "refresh_token",
                    }

            resp = await client.post(
                token_url,
                data=refresh_payload,
                timeout=15.0,
            )
            resp.raise_for_status()
            tok = resp.json()
            access_token = str(tok["access_token"])
            expires_in = float(tok.get("expires_in", 3600))
            if is_sa:
                self._sa_access_token = access_token
                self._sa_expires_at = time.time() + expires_in
                return access_token

            with self._lock, self._file_lock():
                fresh_data = self._load_token_data()
                fresh_data["access_token"] = access_token
                fresh_data["expires_at"] = time.time() + expires_in
                self._save_token_data(fresh_data)
            return access_token

    @contextlib.asynccontextmanager
    async def _http(self) -> Any:
        if self._external_http is not None:
            yield self._external_http
        else:
            async with httpx.AsyncClient(timeout=20.0) as client:
                yield client

    async def list_events(
        self,
        *,
        days_ahead: int = 14,
        max_results: int = 50,
        calendar_id: str | None = None,
        include_icloud: bool = True,
    ) -> list[dict[str, Any]]:
        """List upcoming single-expanded events on the assistant's Google Calendar."""
        cal_id = quote(
            (calendar_id or self._settings.gcal_calendar_id or "primary").strip(), safe=""
        )
        now = datetime.now(UTC)
        end = now + timedelta(days=max(1, min(int(days_ahead), 60)))
        async with self._http() as client:
            token = await self._get_access_token(client)
            resp = await client.get(
                f"{GOOGLE_CALENDAR_API_BASE}/calendars/{cal_id}/events",
                headers={"Authorization": f"Bearer {token}"},
                params={
                    "timeMin": now.isoformat(),
                    "timeMax": end.isoformat(),
                    "singleEvents": "true",
                    "orderBy": "startTime",
                    "maxResults": max(1, min(int(max_results), 100)),
                },
            )
            resp.raise_for_status()
            raw_items = resp.json().get("items") or []

        tz = ZoneInfo(self._settings.gcal_timezone or "UTC")
        events: list[dict[str, Any]] = []
        for item in raw_items:
            if item.get("status") == "cancelled":
                continue
            transparent = str(item.get("transparency") or "").strip().lower() == "transparent"
            self_declined = any(
                isinstance(att, dict)
                and att.get("self")
                and str(att.get("responseStatus") or "").strip().lower() == "declined"
                for att in (item.get("attendees") or [])
            )
            is_busy = not (transparent or self_declined)
            start_obj = item.get("start") or {}
            end_obj = item.get("end") or {}
            start_raw = str(start_obj.get("dateTime") or start_obj.get("date") or "")
            end_raw = str(end_obj.get("dateTime") or end_obj.get("date") or "")
            st_dt = _parse_iso_dt(start_raw, tz)
            en_dt = _parse_iso_dt(end_raw, tz)
            events.append(
                {
                    "id": str(item.get("id") or ""),
                    "summary": str(item.get("summary") or "(no title)"),
                    "start": st_dt.isoformat() if st_dt else start_raw,
                    "end": en_dt.isoformat() if en_dt else end_raw,
                    "location": str(item.get("location") or ""),
                    "description": str(item.get("description") or "")[:300],
                    "html_link": str(item.get("htmlLink") or ""),
                    "is_busy": is_busy,
                    "calendar": "Assistant",
                    "read_only": False,
                }
            )
        if include_icloud and self._icloud.is_configured:
            try:
                ic_events, _ = await self._icloud.list_events(days_ahead=days_ahead)
                events.extend(ic_events)
            except Exception as exc:
                logger.warning(f"[iCloudCalDAV] Read-only calendar fetch failed: {exc}")
        events.sort(key=lambda ev: ev.get("start", ""))
        return events[: max(1, min(int(max_results), 100))]

    async def get_availability(
        self,
        *,
        days_ahead: int = 14,
        topic: str = "",
        business_start_hour: int = 8,
        business_end_hour: int = 17,
    ) -> dict[str, Any]:
        """Return explicit `Available:` blocks on Imogen's calendar plus Free/Busy open windows."""
        tz = ZoneInfo(self._settings.gcal_timezone or "UTC")
        events = await self.list_events(
            days_ahead=days_ahead, max_results=100, include_icloud=False
        )

        icloud_events: list[dict[str, Any]] = []
        icloud_calendars: list[str] = []
        if self._icloud.is_configured:
            try:
                icloud_events, icloud_calendars = await self._icloud.list_events(
                    days_ahead=days_ahead
                )
            except Exception as exc:
                logger.warning(f"[iCloudCalDAV] Read-only availability fetch failed: {exc}")

        explicit_slots: list[dict[str, Any]] = []
        topic_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", (topic or "").lower())}
        for ev in events:
            m = _AVAIL_PREFIX_RE.match(ev["summary"].strip())
            if not m:
                continue
            st = _parse_iso_dt(ev["start"], tz)
            en = _parse_iso_dt(ev["end"], tz)
            if not st or not en or en <= st:
                continue
            label = (m.group(1) or "").strip()
            label_tokens = set(re.findall(r"[a-z0-9]{3,}", label.lower()))
            matches_topic = bool(topic_tokens and (topic_tokens & label_tokens))
            # Never expose private trailing labels from non-matching fallback blocks
            # (e.g. "Available: Medical appt" when booking a plumber); only keep the label when
            # it explicitly matched the requested topic.
            explicit_slots.append(
                {
                    "start": st.isoformat(),
                    "end": en.isoformat(),
                    "label": _fmt_slot(st, en)
                    + (f" ({label})" if (label and matches_topic) else ""),
                    "topic_match": matches_topic,
                }
            )

        # Prioritize topic-matching explicit availability windows if any exist
        topic_matches = [s for s in explicit_slots if s["topic_match"]]
        selected_explicit = topic_matches or explicit_slots

        # Compute Free/Busy open weekday business-hours slots across primary + configured owner calendars
        freebusy_slots: list[dict[str, str]] = []
        cal_ids = [self._settings.gcal_calendar_id or "primary"]
        for extra in self._settings.gcal_freebusy_calendar_ids:
            cleaned = extra.strip()
            if cleaned and cleaned not in cal_ids:
                cal_ids.append(cleaned)

        now_local = datetime.now(tz)
        end_local = now_local + timedelta(days=max(1, min(int(days_ahead), 30)))
        busy_intervals: list[tuple[datetime, datetime]] = []

        # Treat opaque, non-declined, non-`Available:` events on Imogen's calendar + iCloud as busy
        for ev in [*events, *icloud_events]:
            if not ev.get("is_busy", True):
                continue
            if not ev.get("read_only") and _AVAIL_PREFIX_RE.match(ev["summary"].strip()):
                continue
            st = _parse_iso_dt(ev["start"], tz)
            en = _parse_iso_dt(ev["end"], tz)
            if st and en and en > st:
                busy_intervals.append((st, en))

        if self._settings.gcal_freebusy_calendar_ids:
            try:
                async with self._http() as client:
                    token = await self._get_access_token(client)
                    fb_resp = await client.post(
                        f"{GOOGLE_CALENDAR_API_BASE}/freeBusy",
                        headers={"Authorization": f"Bearer {token}"},
                        json={
                            "timeMin": now_local.isoformat(),
                            "timeMax": end_local.isoformat(),
                            "timeZone": str(tz),
                            "items": [{"id": cid} for cid in cal_ids],
                        },
                    )
                    fb_resp.raise_for_status()
                    cals_data = fb_resp.json().get("calendars") or {}
                    for cid in cal_ids:
                        for b in (cals_data.get(cid) or {}).get("busy") or []:
                            bst = _parse_iso_dt(str(b.get("start") or ""), tz)
                            ben = _parse_iso_dt(str(b.get("end") or ""), tz)
                            if bst and ben and ben > bst:
                                busy_intervals.append((bst, ben))
            except Exception as exc:
                logger.warning(f"[GCal] Free/Busy query failed: {exc}")

        busy_intervals.sort(key=lambda pair: pair[0])
        for day_offset in range(0, min(int(days_ahead), 14)):
            day_date = (now_local + timedelta(days=day_offset)).date()
            if day_date.weekday() >= 5:  # Skip Sat/Sun for default business-hours fallback
                continue
            win_start = datetime(
                day_date.year, day_date.month, day_date.day, business_start_hour, 0, tzinfo=tz
            )
            win_end = datetime(
                day_date.year, day_date.month, day_date.day, business_end_hour, 0, tzinfo=tz
            )
            if day_offset == 0 and now_local > win_start:
                # Round up to next half-hour
                mins = 30 if now_local.minute < 30 else 60
                win_start = now_local.replace(minute=0, second=0, microsecond=0) + timedelta(
                    minutes=mins
                )
            if win_start >= win_end:
                continue

            cursor = win_start
            for bst, ben in busy_intervals:
                if ben <= cursor:
                    continue
                if bst >= win_end:
                    break
                if bst > cursor and (bst - cursor) >= timedelta(hours=1):
                    freebusy_slots.append(
                        {
                            "start": cursor.isoformat(),
                            "end": bst.isoformat(),
                            "label": _fmt_slot(cursor, bst),
                        }
                    )
                cursor = max(cursor, min(ben, win_end))
            if (win_end - cursor) >= timedelta(hours=1):
                freebusy_slots.append(
                    {
                        "start": cursor.isoformat(),
                        "end": win_end.isoformat(),
                        "label": _fmt_slot(cursor, win_end),
                    }
                )
            if len(freebusy_slots) >= 10:
                break

        if selected_explicit:
            summary = "Explicit availability windows: " + "; ".join(
                s["label"] for s in selected_explicit[:6]
            )
            source = "explicit_windows"
        elif freebusy_slots:
            summary = "Open weekday business-hours windows: " + "; ".join(
                s["label"] for s in freebusy_slots[:6]
            )
            source = "freebusy"
        else:
            summary = "No open availability windows found."
            source = "none"

        result: dict[str, Any] = {
            "source": source,
            "timezone": str(tz),
            "explicit_windows": selected_explicit,
            "freebusy_windows": freebusy_slots,
            "availability_summary": summary,
        }
        if icloud_calendars:
            result["personal_calendars_checked"] = icloud_calendars
            result["personal_events"] = [
                {
                    "summary": ev["summary"],
                    "start": ev["start"],
                    "end": ev["end"],
                    "calendar": ev.get("calendar", "iCloud"),
                    "is_busy": ev.get("is_busy", True),
                }
                for ev in icloud_events[:25]
            ]
        return result

    async def create_event(
        self,
        *,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
        location: str = "",
        attendee_emails: list[str] | None = None,
        calendar_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a booked appointment event on the assistant's Google Calendar."""
        tz_name = self._settings.gcal_timezone or "UTC"
        tz = ZoneInfo(tz_name)
        st = _parse_iso_dt(start_iso, tz)
        en = _parse_iso_dt(end_iso, tz)
        if st is None or en is None or en <= st:
            raise ValueError(
                f"Invalid event start/end timestamps: start={start_iso!r}, end={end_iso!r}"
            )

        body: dict[str, Any] = {
            "summary": _clean_text(summary, max_len=180),
            "description": _clean_text(description, max_len=1500, single_line=False),
            "location": _clean_text(location, max_len=240),
            "start": {"dateTime": st.isoformat(), "timeZone": tz_name},
            "end": {"dateTime": en.isoformat(), "timeZone": tz_name},
        }
        # Service accounts without Workspace Domain-Wide Delegation cannot invite attendees (403);
        # writing directly to the shared calendar already displays the event for the owner.
        attendees = (
            []
            if self.is_service_account
            else [
                {"email": addr.strip()}
                for addr in (attendee_emails or [])
                if addr and "@" in addr.strip()
            ]
        )
        if attendees:
            body["attendees"] = attendees

        cal_id = quote(
            (calendar_id or self._settings.gcal_calendar_id or "primary").strip(), safe=""
        )
        params = {"sendUpdates": "all"} if attendees else {}
        async with self._http() as client:
            token = await self._get_access_token(client)
            resp = await client.post(
                f"{GOOGLE_CALENDAR_API_BASE}/calendars/{cal_id}/events",
                headers={"Authorization": f"Bearer {token}"},
                params=params,
                json=body,
            )
            resp.raise_for_status()
            created = resp.json()

        logger.info(
            f"[GCal] Created event {created.get('id')!r}: {body['summary']!r} ({st.isoformat()})"
        )
        return {
            "id": str(created.get("id") or ""),
            "summary": str(created.get("summary") or body["summary"]),
            "start": st.isoformat(),
            "end": en.isoformat(),
            "location": body["location"],
            "html_link": str(created.get("htmlLink") or ""),
        }

    @staticmethod
    def _validate_event_id(event_id: str) -> str:
        clean_id = (event_id or "").strip()
        if (
            not clean_id
            or len(clean_id) > 256
            or "/" in clean_id
            or "\\" in clean_id
            or ".." in clean_id
            or any(ch.isspace() for ch in clean_id)
        ):
            raise ValueError(f"Invalid Google Calendar event_id: {event_id!r}")
        return clean_id

    async def update_event(
        self,
        event_id: str,
        *,
        summary: str | None = None,
        start_iso: str | None = None,
        end_iso: str | None = None,
        description: str | None = None,
        location: str | None = None,
        calendar_id: str | None = None,
    ) -> dict[str, Any]:
        """Patch an existing event on the assistant's Google Calendar."""
        clean_id = self._validate_event_id(event_id)
        tz_name = self._settings.gcal_timezone or "UTC"
        tz = ZoneInfo(tz_name)

        body: dict[str, Any] = {}
        if summary is not None:
            body["summary"] = _clean_text(summary, max_len=180)
        if description is not None:
            body["description"] = _clean_text(description, max_len=1500, single_line=False)
        if location is not None:
            body["location"] = _clean_text(location, max_len=240)

        if start_iso is not None or end_iso is not None:
            if not (start_iso and end_iso):
                raise ValueError(
                    "Both start_iso and end_iso must be provided when rescheduling an event."
                )
            st = _parse_iso_dt(start_iso, tz)
            en = _parse_iso_dt(end_iso, tz)
            if st is None or en is None or en <= st:
                raise ValueError(
                    f"Invalid event start/end timestamps: start={start_iso!r}, end={end_iso!r}"
                )
            body["start"] = {"dateTime": st.isoformat(), "timeZone": tz_name}
            body["end"] = {"dateTime": en.isoformat(), "timeZone": tz_name}

        if not body:
            raise ValueError(
                "At least one field (summary, start_iso+end_iso, description, location) "
                "must be provided to update an event."
            )

        cal_id = quote(
            (calendar_id or self._settings.gcal_calendar_id or "primary").strip(), safe=""
        )
        ev_id = quote(clean_id, safe="")
        async with self._http() as client:
            token = await self._get_access_token(client)
            resp = await client.patch(
                f"{GOOGLE_CALENDAR_API_BASE}/calendars/{cal_id}/events/{ev_id}",
                headers={"Authorization": f"Bearer {token}"},
                json=body,
            )
            resp.raise_for_status()
            updated = resp.json()

        start_obj = updated.get("start") or {}
        end_obj = updated.get("end") or {}
        logger.info(
            f"[GCal] Updated event {updated.get('id') or clean_id!r}: {updated.get('summary')!r}"
        )
        return {
            "id": str(updated.get("id") or clean_id),
            "summary": str(updated.get("summary") or body.get("summary") or ""),
            "start": str(start_obj.get("dateTime") or start_obj.get("date") or ""),
            "end": str(end_obj.get("dateTime") or end_obj.get("date") or ""),
            "location": str(updated.get("location") or ""),
            "html_link": str(updated.get("htmlLink") or ""),
            "updated": True,
        }

    async def delete_event(
        self,
        event_id: str,
        *,
        calendar_id: str | None = None,
    ) -> dict[str, Any]:
        """Delete an event from the assistant's Google Calendar."""
        clean_id = self._validate_event_id(event_id)
        cal_id = quote(
            (calendar_id or self._settings.gcal_calendar_id or "primary").strip(), safe=""
        )
        ev_id = quote(clean_id, safe="")
        async with self._http() as client:
            token = await self._get_access_token(client)
            resp = await client.delete(
                f"{GOOGLE_CALENDAR_API_BASE}/calendars/{cal_id}/events/{ev_id}",
                headers={"Authorization": f"Bearer {token}"},
            )
            if resp.status_code in (404, 410):
                logger.info(f"[GCal] Event {clean_id!r} already absent ({resp.status_code})")
                return {"id": clean_id, "deleted": False, "reason": "not_found"}
            resp.raise_for_status()

        logger.info(f"[GCal] Deleted event {clean_id!r}")
        return {"id": clean_id, "deleted": True}
