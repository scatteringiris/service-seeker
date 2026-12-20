"""Live-API End-to-End Smoke Suite for Service Seeker.

Runs safe, non-intrusive checks against real configured services (never contacts real
businesses):
  1. Local daemon `/health` and OAuth 2.1 `.well-known` discovery endpoints
  2. Live Gmail SMTP + IMAP authentication (`verify_connection`)
  3. Live Google Calendar read-only availability query (`get_availability`)
  4. Live OpenAI API model access (`gpt-live-1.2`, `gpt-6-luna`, `gpt-6.2-sol`)
  5. Live full-duplex `gpt-live-1.2` + `gpt-6-luna` simulated voice call (unless `--quick`)

Usage:
    .venv/bin/python scripts/run_live_e2e_suite.py --quick
    .venv/bin/python scripts/run_live_e2e_suite.py --full
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx
from openai import AsyncOpenAI

from service_seeker.channels.email.transport import GmailSmtpImapTransport
from service_seeker.config import get_settings
from service_seeker.core.calendar import GoogleCalendarClient


@dataclass
class CheckResult:
    name: str
    passed: bool
    elapsed_secs: float
    detail: str


async def _check_daemon_health(base_url: str) -> str:
    async with httpx.AsyncClient(timeout=5.0) as client:
        h = await client.get(f"{base_url}/health")
        h.raise_for_status()
        data = h.json()
        if data.get("status") != "ok":
            raise RuntimeError(f"Unexpected /health payload: {data}")
        prm = await client.get(f"{base_url}/.well-known/oauth-protected-resource")
        if prm.status_code not in (200, 404):
            raise RuntimeError(f"Unexpected OAuth discovery status: {prm.status_code}")
        return f"status=ok, oauth_discovery={prm.status_code}"


async def _check_gmail_connection() -> str:
    settings = get_settings()
    if not (settings.email_username and settings.email_app_password):
        raise RuntimeError("EMAIL_USERNAME / EMAIL_APP_PASSWORD not configured")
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
    if not (res.get("smtp") and res.get("imap")):
        raise RuntimeError(f"Email verification incomplete: {res}")
    return "SMTP=ok, IMAP=ok"


async def _check_google_calendar() -> str:
    settings = get_settings()
    cal = GoogleCalendarClient(settings)
    if not cal.is_configured:
        raise RuntimeError("Google Calendar OAuth token not configured")
    avail = await cal.get_availability(days_ahead=7)
    free_count = len(avail.get("free_windows") or [])
    explicit_count = len(avail.get("explicit_available_slots") or [])
    return f"7d availability ok ({explicit_count} explicit slots, {free_count} free windows)"


async def _check_openai_models() -> str:
    settings = get_settings()
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY not configured")
    expected = {
        settings.openai_realtime_model,
        settings.openai_live_delegation_model,
        settings.webchat_model,
    }
    async with AsyncOpenAI(api_key=settings.openai_api_key, timeout=15.0) as client:
        models_page = await client.models.list()
        available = {m.id for m in models_page.data}
    missing = sorted(expected - available)
    if missing:
        raise RuntimeError(f"Missing expected OpenAI models: {missing}")
    return f"verified {', '.join(sorted(expected))}"


async def _check_live_voice_sim() -> str:
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_realtime_sim_scenarios import build_scenarios

    from service_seeker.testing.realtime_rep_sim import run_simulated_call

    scenarios = build_scenarios()
    sc = scenarios["live_refresh"]
    result: Any = await run_simulated_call(
        persona=sc["persona"],
        brief=sc["brief"],
        settings=get_settings(),
        driver_context_overrides=sc.get("driver_context_overrides"),
    )
    final_state = result.state.value if hasattr(result.state, "value") else str(result.state)
    outcome = (result.outcome_summary or "").strip()
    if final_state != "resolved":
        raise RuntimeError(f"Voice sim ended in state={final_state!r}: {outcome[:160]}")
    if "90421" not in outcome.replace("-", "").replace(" ", ""):
        raise RuntimeError(f"Expected reference REF-90421 in outcome, got: {outcome[:160]}")
    return f"state=resolved ({result.elapsed_secs:.1f}s), ref=REF-90421 verified"


async def _run_check(name: str, coro: Any) -> CheckResult:
    t0 = time.monotonic()
    try:
        detail = await coro
        return CheckResult(
            name=name, passed=True, elapsed_secs=time.monotonic() - t0, detail=detail
        )
    except Exception as exc:
        return CheckResult(
            name=name,
            passed=False,
            elapsed_secs=time.monotonic() - t0,
            detail=f"{type(exc).__name__}: {exc}",
        )


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    base_url = args.base_url or f"http://{settings.host}:{settings.port}"

    checks: list[tuple[str, Any]] = [
        ("Daemon /health & OAuth discovery", _check_daemon_health(base_url)),
        ("Gmail SMTP + IMAP auth", _check_gmail_connection()),
        ("Google Calendar availability (7d)", _check_google_calendar()),
        ("OpenAI API model access", _check_openai_models()),
    ]
    if args.full and not args.quick:
        checks.append(("Live gpt-live-1.2 voice sim", _check_live_voice_sim()))

    results: list[CheckResult] = []
    for name, coro in checks:
        print(f"Running: {name}...", flush=True)
        res = await _run_check(name, coro)
        results.append(res)
        status_str = "PASS" if res.passed else "FAIL"
        print(f"  [{status_str}] ({res.elapsed_secs:.1f}s) {res.detail}", flush=True)

    passed_count = sum(1 for r in results if r.passed)
    print(f"\nLive E2E Summary: {passed_count}/{len(results)} passed.")
    return 0 if passed_count == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Service Seeker live-API E2E smoke suite.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip the ~90s live voice sim call and run fast infra/API checks only.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run all live checks including the full-duplex gpt-live-1.2 voice sim call.",
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="Override local daemon base URL (default: http://<host>:<port>).",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
