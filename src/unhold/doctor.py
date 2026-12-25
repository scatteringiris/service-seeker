"""Read-only self-diagnostic CLI (`unhold --doctor`) for humans and AI harnesses.

Validates local configuration, file permissions, `profile.yaml` schema, OS binaries,
and (unless `--offline`) live API/channel readiness without contacting real businesses.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import stat
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import yaml
from openai import AsyncOpenAI

from unhold.config import Settings, get_settings
from unhold.core.safety import format_sip_dial_string


@dataclass
class DoctorCheck:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL" | "SKIP"
    detail: str
    remediation: str = ""


def _check_file_permissions(path: Path, label: str) -> DoctorCheck:
    if not path.exists():
        return DoctorCheck(label, "SKIP", f"{path} not found")
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        return DoctorCheck(
            label,
            "WARN",
            f"{path} has loose permissions ({oct(mode)})",
            f"Run: chmod 600 {path}",
        )
    return DoctorCheck(label, "PASS", f"{path} permissions {oct(mode)} ok")


def validate_profile_schema(profile_path: str) -> DoctorCheck:
    """Validate `profile.yaml` structure to catch silent schema mistakes."""
    raw_path = (profile_path or "").strip()
    if not raw_path:
        return DoctorCheck("profile.yaml schema", "SKIP", "PROFILE_PATH is empty (disabled)")
    path = Path(raw_path).expanduser()
    if not path.exists():
        return DoctorCheck(
            "profile.yaml schema",
            "WARN",
            f"Profile file not found at {path}",
            f"Copy profile.example.yaml to {path} && chmod 600 {path}",
        )
    if path.is_dir():
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"{path} is a directory (often created by Docker when profile.yaml is missing on first boot)",
            f"Run: rm -rf {path} && cp profile.example.yaml {path} && chmod 600 {path}",
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"Invalid YAML in {path}: {exc}",
            "Fix YAML syntax in profile.yaml.",
        )
    if not isinstance(data, dict):
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"Root of {path} must be a YAML mapping, got {type(data).__name__}",
            "Follow profile.example.yaml structure (identity:, guardrails:, accounts:).",
        )

    known_top = {"identity", "guardrails", "accounts", "contacts"}
    unknown = sorted(set(data.keys()) - known_top)
    if unknown:
        hint = "Use top-level keys: identity, guardrails, accounts, contacts (see profile.example.yaml)."
        if "owner" in unknown or "personal" in unknown:
            hint = (
                "Rename top-level 'owner:'/'personal:' to 'identity:' (see profile.example.yaml)."
            )
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"Unknown top-level key(s) in {path}: {', '.join(unknown)}",
            hint,
        )

    contacts = data.get("contacts")
    if contacts is not None and not isinstance(contacts, list):
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"'contacts' in {path} must be a YAML list, got {type(contacts).__name__}",
            "Format contacts as a list of {name, relationship, phone} entries (see profile.example.yaml).",
        )

    accounts = data.get("accounts")
    if accounts is not None and not isinstance(accounts, dict):
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"'accounts' in {path} must be a YAML mapping (dict), got {type(accounts).__name__}",
            "Format accounts as a dict keyed by company slug (see profile.example.yaml), not a list.",
        )

    ident = data.get("identity")
    if ident is not None and not isinstance(ident, dict):
        return DoctorCheck(
            "profile.yaml schema",
            "FAIL",
            f"'identity' in {path} must be a YAML mapping (dict)",
            "See profile.example.yaml.",
        )

    acct_count = len(accounts) if isinstance(accounts, dict) else 0
    return DoctorCheck(
        "profile.yaml schema",
        "PASS",
        f"Valid schema ({acct_count} account block(s))",
    )


def _check_security_flags(settings: Settings) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    bad_flags = []
    if settings.allow_unauthenticated_http:
        bad_flags.append("ALLOW_UNAUTHENTICATED_HTTP=true")
    if settings.allow_unauthenticated_webhooks:
        bad_flags.append("ALLOW_UNAUTHENTICATED_WEBHOOKS=true")
    if settings.enable_test_loopback_routes:
        bad_flags.append("ENABLE_TEST_LOOPBACK_ROUTES=true")
    if bad_flags:
        checks.append(
            DoctorCheck(
                "Security flags",
                "WARN",
                f"Dev-only flags enabled: {', '.join(bad_flags)}",
                "Disable these in production .env.",
            )
        )
    else:
        checks.append(DoctorCheck("Security flags", "PASS", "Production auth & webhook guards on"))

    pub = (settings.public_base_url or "").strip()
    if pub.endswith("/"):
        checks.append(
            DoctorCheck(
                "PUBLIC_BASE_URL",
                "WARN",
                f"Trailing slash in PUBLIC_BASE_URL ({pub!r}) breaks Twilio HMAC signatures",
                "Remove trailing slash from PUBLIC_BASE_URL in .env.",
            )
        )
    elif "example.com" in pub:
        checks.append(
            DoctorCheck(
                "PUBLIC_BASE_URL",
                "WARN",
                f"Placeholder PUBLIC_BASE_URL ({pub!r}) — fine for local-only stdio, required for Twilio/Remote MCP",
            )
        )
    else:
        checks.append(DoctorCheck("PUBLIC_BASE_URL", "PASS", pub))
    return checks


def _check_binaries(settings: Settings) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    # Verify Playwright Chromium binary is installed (skip cleanly if playwright not installed)
    try:
        from playwright._impl._driver import compute_driver_executable  # noqa: F401
        from playwright.sync_api import sync_playwright

        # Check cached Playwright browser directories without launching Chromium
        pw_candidates = [
            Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"])
            if os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
            else Path.home() / ".cache" / "ms-playwright",
            Path.home() / "Library" / "Caches" / "ms-playwright",
            Path("/ms-playwright"),
        ]
        has_chromium = any(d.is_dir() and any(d.glob("chromium-*")) for d in pw_candidates)
        _ = sync_playwright
        if has_chromium:
            checks.append(
                DoctorCheck("Playwright Chromium", "PASS", "Chromium browser binary installed")
            )
        else:
            checks.append(
                DoctorCheck(
                    "Playwright Chromium",
                    "WARN",
                    "Playwright Chromium browser binary not found",
                    "Run `uv run playwright install chromium` (skip if using Voice/Email only).",
                )
            )
    except Exception:
        checks.append(
            DoctorCheck(
                "Playwright Chromium",
                "WARN",
                "Playwright package not available",
                "Install Playwright + Chromium for portal/webchat/webform channels.",
            )
        )

    if shutil.which("pdftotext"):
        checks.append(DoctorCheck("PDF text extraction", "PASS", "pdftotext available"))
    else:
        checks.append(
            DoctorCheck(
                "PDF text extraction",
                "WARN",
                "pdftotext not found (falling back to pypdf)",
                "Install poppler-utils for faster/cleaner PDF extraction.",
            )
        )

    if settings.webchat_handoff_enabled:
        if sys.platform == "darwin":
            checks.append(
                DoctorCheck(
                    "noVNC handoff binaries",
                    "PASS",
                    "macOS native desktop window handoff (Xvfb/noVNC not required)",
                )
            )
        else:
            missing = [b for b in ("Xvfb", "x11vnc", "websockify") if not shutil.which(b)]
            if missing:
                checks.append(
                    DoctorCheck(
                        "noVNC handoff binaries",
                        "WARN",
                        f"Missing: {', '.join(missing)}",
                        "Install xvfb x11vnc novnc websockify (or set WEBCHAT_HANDOFF_ENABLED=false).",
                    )
                )
            else:
                checks.append(
                    DoctorCheck("noVNC handoff binaries", "PASS", "Xvfb, x11vnc, websockify found")
                )
    return checks


async def _check_openai(settings: Settings) -> DoctorCheck:
    if not settings.openai_api_key:
        return DoctorCheck(
            "OpenAI API",
            "FAIL",
            "OPENAI_API_KEY is not set",
            "Set OPENAI_API_KEY in .env.",
        )
    expected = {
        m
        for m in (
            settings.openai_realtime_model,
            settings.openai_realtime_fallback_model,
            settings.openai_live_delegation_model,
            settings.openai_stt_model,
            settings.email_model,
            settings.webchat_model,
            settings.mission_model,
            settings.openai_classifier_model,
        )
        if m
    }
    try:
        async with AsyncOpenAI(api_key=settings.openai_api_key, timeout=15.0) as client:
            page = await client.models.list()
            available = {m.id for m in page.data}
        missing = sorted(expected - available)
        if missing:
            return DoctorCheck(
                "OpenAI API",
                "FAIL",
                f"API key lacks access to configured model(s): {', '.join(missing)}",
                "Update model names in .env to models available on your OpenAI org.",
            )
        return DoctorCheck("OpenAI API", "PASS", f"Verified {', '.join(sorted(expected))}")
    except Exception as exc:
        return DoctorCheck("OpenAI API", "FAIL", f"{type(exc).__name__}: {exc}")


async def _check_email(settings: Settings) -> DoctorCheck:
    if not (settings.email_username and settings.email_app_password):
        return DoctorCheck("Email (SMTP/IMAP)", "SKIP", "Not configured")
    try:
        from unhold.channels.email.transport import GmailSmtpImapTransport

        transport = GmailSmtpImapTransport(
            username=settings.email_username,
            app_password=settings.email_app_password,
            sender_name=settings.email_sender_name,
            smtp_host=settings.email_smtp_host,
            smtp_port=settings.email_smtp_port,
            imap_host=settings.email_imap_host,
            imap_port=settings.email_imap_port,
        )
        res = await transport.verify_connection()
        if res.get("smtp") and res.get("imap"):
            return DoctorCheck(
                "Email (SMTP/IMAP)",
                "PASS",
                f"{settings.email_smtp_host} & {settings.email_imap_host} ok",
            )
        return DoctorCheck("Email (SMTP/IMAP)", "FAIL", f"Incomplete auth: {res}")
    except Exception as exc:
        return DoctorCheck("Email (SMTP/IMAP)", "FAIL", f"{type(exc).__name__}: {exc}")


async def _check_sip(settings: Settings) -> DoctorCheck:
    if not (settings.sip_registrar and settings.sip_username):
        return DoctorCheck("Local SIP trunk", "SKIP", "Not configured")
    host = settings.sip_registrar
    port = settings.sip_port
    sample = format_sip_dial_string(
        "+14155550100",
        dial_format=settings.sip_dial_format,
        sip_registrar=host,
        sip_caller_id=settings.sip_caller_id,
    )

    def _probe() -> str:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(4.0)
        try:
            sock.connect((host, port))
            ip, lport = sock.getsockname()
            msg = (
                f"OPTIONS sip:{host} SIP/2.0\r\n"
                f"Via: SIP/2.0/UDP {ip}:{lport};rport;branch=z9hG4bK{uuid.uuid4().hex[:10]}\r\n"
                f"Max-Forwards: 70\r\n"
                f"From: <sip:{settings.sip_username}@{host}>;tag=doc1\r\n"
                f"To: <sip:{host}>\r\n"
                f"Call-ID: {uuid.uuid4().hex}@unhold-doctor\r\n"
                f"CSeq: 1 OPTIONS\r\nContent-Length: 0\r\n\r\n"
            ).encode()
            sock.send(msg)
            data = sock.recv(4096).decode(errors="replace")
            return data.splitlines()[0] if data else "<empty>"
        finally:
            sock.close()

    try:
        reply = await asyncio.to_thread(_probe)
        return DoctorCheck(
            "Local SIP trunk",
            "PASS",
            f"{host}:{port} -> {reply} (dial_format={settings.sip_dial_format}, sample={sample})",
        )
    except Exception as exc:
        return DoctorCheck(
            "Local SIP trunk",
            "FAIL",
            f"UDP OPTIONS to {host}:{port} failed: {exc}",
            "Check SIP_REGISTRAR, SIP_PORT, and outbound UDP firewall.",
        )


async def _check_twilio(settings: Settings) -> DoctorCheck:
    from unhold.channels.voice.driver import (
        has_twilio_voice_credentials,
        resolve_twilio_voice_credentials,
    )

    has_global_api_key = bool(settings.twilio_api_key_sid and settings.twilio_api_key_secret)
    has_global_auth = bool(settings.twilio_auth_token)
    has_global_creds = bool(settings.twilio_account_sid and (has_global_auth or has_global_api_key))
    has_voice_creds = has_twilio_voice_credentials(settings)
    if not (has_global_creds or has_voice_creds):
        return DoctorCheck("Twilio webhooks", "SKIP", "Not configured")
    if not settings.twilio_phone_number:
        return DoctorCheck(
            "Twilio webhooks",
            "WARN",
            "TWILIO_PHONE_NUMBER is not set",
            "Set TWILIO_PHONE_NUMBER in .env.",
        )

    vc = resolve_twilio_voice_credentials(settings)
    global_region = (settings.twilio_region or "us1").strip().lower()
    voice_region = (vc["region"] or global_region).strip().lower()
    split_voice_region = voice_region != global_region

    if split_voice_region and not (settings.twilio_voice_auth_token or "").strip():
        return DoctorCheck(
            "Twilio webhooks",
            "WARN",
            f"TWILIO_VOICE_REGION={voice_region!r} is set without TWILIO_VOICE_AUTH_TOKEN",
            f"Set TWILIO_VOICE_AUTH_TOKEN to your {voice_region.upper()} Regional Auth Token so inbound voice X-Twilio-Signature checks pass.",
        )

    def _api_base(region: str, edge: str) -> str:
        if region and region != "us1" and edge:
            return f"https://api.{edge}.{region}.twilio.com"
        if region and edge:
            return f"https://api.{edge}.{region}.twilio.com"
        return "https://api.twilio.com"

    try:
        base = settings.public_base_url.rstrip("/")
        exp_voice = f"{base}/twilio/voice-inbound"
        exp_sms = f"{base}/twilio/sms"
        mismatches: list[str] = []

        async with httpx.AsyncClient(timeout=10.0) as client:
            if has_global_creds:
                sms_host = _api_base(global_region, (settings.twilio_edge or "").strip())
                sms_url = (
                    f"{sms_host}/2010-04-01/Accounts/"
                    f"{settings.twilio_account_sid}/IncomingPhoneNumbers.json"
                )
                sms_auth = (
                    (settings.twilio_api_key_sid, settings.twilio_api_key_secret)
                    if has_global_api_key and not has_global_auth
                    else (settings.twilio_account_sid, settings.twilio_auth_token)
                )
                r = await client.get(
                    sms_url,
                    auth=sms_auth,
                    params={"PhoneNumber": settings.twilio_phone_number},
                )
                r.raise_for_status()
                nums = r.json().get("incoming_phone_numbers") or []
                if not nums:
                    return DoctorCheck(
                        "Twilio webhooks",
                        "WARN",
                        f"Number {settings.twilio_phone_number} not found in Twilio ({global_region}) account",
                    )
                num = nums[0]
                if "example.com" not in base:
                    got_sms = str(num.get("sms_url") or "")
                    if got_sms != exp_sms:
                        mismatches.append(f"sms_url={got_sms!r} (expected {exp_sms!r})")
                    if not split_voice_region:
                        got_voice = str(num.get("voice_url") or "")
                        if got_voice != exp_voice:
                            mismatches.append(f"voice_url={got_voice!r} (expected {exp_voice!r})")

            if split_voice_region or not has_global_creds:
                if not has_voice_creds:
                    return DoctorCheck(
                        "Twilio webhooks",
                        "FAIL",
                        f"No valid {voice_region.upper()} Voice credentials configured",
                        "Set TWILIO_VOICE_API_KEY_SID/SECRET (or TWILIO_VOICE_AUTH_TOKEN) in .env.",
                    )
                v_host = _api_base(voice_region, vc["edge"])
                v_url = (
                    f"{v_host}/2010-04-01/Accounts/"
                    f"{settings.twilio_account_sid}/IncomingPhoneNumbers.json"
                )
                v_auth = (
                    (vc["api_key_sid"], vc["api_key_secret"])
                    if (vc["api_key_sid"] and vc["api_key_secret"])
                    else (settings.twilio_account_sid, vc["auth_token"])
                )
                vr = await client.get(
                    v_url,
                    auth=v_auth,
                    params={"PhoneNumber": settings.twilio_phone_number},
                )
                vr.raise_for_status()
                v_nums = vr.json().get("incoming_phone_numbers") or []
                if not v_nums:
                    return DoctorCheck(
                        "Twilio webhooks",
                        "WARN",
                        f"Number {settings.twilio_phone_number} not found in Twilio ({voice_region}) region",
                    )
                if "example.com" not in base:
                    got_voice = str(v_nums[0].get("voice_url") or "")
                    if got_voice != exp_voice:
                        mismatches.append(
                            f"{voice_region} voice_url={got_voice!r} (expected {exp_voice!r})"
                        )

        if mismatches:
            return DoctorCheck(
                "Twilio webhooks",
                "FAIL",
                "Webhook URL mismatch: " + "; ".join(mismatches),
                "Update Voice/SMS webhook URLs in Twilio Console to match PUBLIC_BASE_URL.",
            )
        region_note = (
            f" (Voice: {voice_region}/{vc['edge']}, SMS: {global_region})"
            if split_voice_region
            else ""
        )
        return DoctorCheck(
            "Twilio webhooks",
            "PASS",
            f"{settings.twilio_phone_number} Voice & SMS URLs match PUBLIC_BASE_URL{region_note}",
        )
    except Exception as exc:
        return DoctorCheck("Twilio webhooks", "FAIL", f"{type(exc).__name__}: {exc}")


async def _check_calendar(settings: Settings) -> DoctorCheck:
    from unhold.core.calendar import GoogleCalendarClient

    cal = GoogleCalendarClient(settings)
    if not cal.is_configured:
        return DoctorCheck("Calendar (Google/iCloud)", "SKIP", "Not configured")
    try:
        avail = await cal.get_availability(days_ahead=3)
        cals = avail.get("personal_calendars_checked") or []
        extra = f", iCloud={cals}" if cals else ""
        return DoctorCheck(
            "Calendar (Google/iCloud)",
            "PASS",
            f"3d availability ok ({len(avail.get('freebusy_windows') or [])} freebusy windows{extra})",
        )
    except Exception as exc:
        return DoctorCheck("Calendar (Google/iCloud)", "FAIL", f"{type(exc).__name__}: {exc}")


async def _check_public_endpoints(settings: Settings) -> DoctorCheck:
    base = (settings.public_base_url or "").strip().rstrip("/")
    if not base or "example.com" in base:
        return DoctorCheck("Public HTTPS/OAuth proxy", "SKIP", "PUBLIC_BASE_URL not configured")
    parsed = urlparse(base)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            h = await client.get(f"{base}/health")
            prm = await client.get(f"{origin}/.well-known/oauth-protected-resource")
        if h.status_code == 200:
            return DoctorCheck(
                "Public HTTPS/OAuth proxy",
                "PASS",
                f"/health=200, /.well-known/oauth-protected-resource={prm.status_code}",
            )
        if h.status_code == 404 and prm.status_code == 200:
            return DoctorCheck(
                "Public HTTPS/OAuth proxy",
                "PASS",
                "/.well-known/oauth-protected-resource=200 (/health intentionally internal-only)",
            )
        return DoctorCheck(
            "Public HTTPS/OAuth proxy",
            "WARN",
            f"{base}/health returned HTTP {h.status_code} (oauth-prm={prm.status_code})",
            "Ensure Unhold HTTP daemon and reverse proxy are running.",
        )
    except Exception as exc:
        return DoctorCheck(
            "Public HTTPS/OAuth proxy",
            "WARN",
            f"Could not reach {base}: {exc}",
            "Start unhold HTTP service and verify reverse proxy / SSH tunnel.",
        )


async def run_doctor(
    settings: Settings | None = None,
    *,
    offline: bool = False,
) -> list[DoctorCheck]:
    """Run all read-only diagnostic checks and return structured results."""
    s = settings or get_settings()
    checks: list[DoctorCheck] = []
    checks.extend(_check_security_flags(s))
    checks.append(_check_file_permissions(Path(".env"), ".env permissions"))
    if s.profile_path:
        checks.append(
            _check_file_permissions(Path(s.profile_path).expanduser(), "profile.yaml permissions")
        )
    if s.gcal_token_file:
        checks.append(
            _check_file_permissions(
                Path(s.gcal_token_file).expanduser(), "gcal_token.json permissions"
            )
        )
    checks.append(validate_profile_schema(s.profile_path))
    checks.extend(_check_binaries(s))

    if not offline:
        live_results: list[Any] = await asyncio.gather(
            _check_openai(s),
            _check_email(s),
            _check_sip(s),
            _check_twilio(s),
            _check_calendar(s),
            _check_public_endpoints(s),
        )
        checks.extend(live_results)

    return checks


def print_doctor_report(checks: list[DoctorCheck]) -> int:
    """Print human/harness-readable report and return exit code (0 if no FAIL, else 1)."""
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "SKIP": 0}
    for chk in checks:
        counts[chk.status] = counts.get(chk.status, 0) + 1
        print(f"[{chk.status:4s}] {chk.name}: {chk.detail}")
        if chk.remediation:
            print(f"       -> {chk.remediation}")
    print(
        f"\nDoctor summary: {counts['PASS']} passed, {counts['WARN']} warnings, "
        f"{counts['FAIL']} failed, {counts['SKIP']} skipped."
    )
    return 1 if counts["FAIL"] > 0 else 0
