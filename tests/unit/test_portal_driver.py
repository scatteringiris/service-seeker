"""Unit & local-HTML integration tests for PortalChannelDriver."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from unhold.channels.portal.driver import (
    PortalChannelDriver,
    detect_login_wall,
    is_credential_or_otp_field,
    is_high_risk_mutating_action,
    try_saved_password_login,
)
from unhold.config import Settings
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import SessionManager


def test_is_high_risk_mutating_action_guardrail() -> None:
    assert is_high_risk_mutating_action("Pay Now $245.00", []) is True
    assert is_high_risk_mutating_action("Cancel Service", []) is True
    assert is_high_risk_mutating_action("Close Account", []) is True
    assert is_high_risk_mutating_action("Transfer Funds", []) is True
    assert is_high_risk_mutating_action("Confirm", []) is True
    assert is_high_risk_mutating_action("Continue", [], control_type="submit") is True
    # Safe read-only actions pass
    assert is_high_risk_mutating_action("View Bills", []) is False
    assert is_high_risk_mutating_action("Download PDF Statement", []) is False
    assert is_high_risk_mutating_action("Billing & Payments", []) is False
    # Explicitly authorized mutating action passes
    assert is_high_risk_mutating_action("Cancel Plan", ["Allowed to cancel plan"]) is False
    # Negated restriction must NOT authorize the mutating action
    assert is_high_risk_mutating_action("Cancel Account", ["Do not cancel account"]) is True


def test_is_credential_or_otp_field_guardrail() -> None:
    assert is_credential_or_otp_field({"type": "password", "label": "Password"}) is True
    assert is_credential_or_otp_field({"type": "text", "label": "Enter 6-digit OTP"}) is True
    assert is_credential_or_otp_field({"type": "text", "label": "Verification code"}) is True
    assert is_credential_or_otp_field({"type": "text", "label": "Search bills"}) is False


class _PortalStubLLM:
    """Drives a 3-step scripted flow: click Billing -> attempt blocked Pay Now -> complete."""

    def __init__(self) -> None:
        self.step = 0
        self.seen_guardrail_block = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        messages = kwargs.get("messages") or []
        for m in messages:
            if m.get("role") == "tool" and "GUARDRAIL BLOCKED" in str(m.get("content") or ""):
                self.seen_guardrail_block = True
        self.step += 1

        if self.step == 1:
            # Find ref_id of "View Bills" link in latest user snapshot
            last_user = messages[-1]["content"]
            ref_id = 1
            for line in last_user.splitlines():
                if "View Bills" in line and line.startswith("["):
                    ref_id = int(line.split("]")[0][1:])
                    break
            return _tool_resp(
                "tc1", "click_element", {"ref_id": ref_id, "description": "View Bills"}
            )

        if self.step == 2:
            # Try clicking high-risk "Pay Now" -> should be blocked by guardrail!
            last_user = messages[-1]["content"]
            ref_id = 1
            for line in last_user.splitlines():
                if "Pay Now" in line and line.startswith("["):
                    ref_id = int(line.split("]")[0][1:])
                    break
            return _tool_resp("tc2", "click_element", {"ref_id": ref_id, "description": "Pay Now"})

        return _tool_resp(
            "tc3",
            "complete_session",
            {
                "outcome": "resolved",
                "summary": "Current balance is $184.50 due 15 Dec 2026 (plan: AGL Value Saver).",
            },
        )


def _tool_resp(tc_id: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id=tc_id,
                            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                        )
                    ],
                )
            )
        ]
    )


@pytest.mark.asyncio
async def test_portal_driver_navigates_and_blocks_mutating_click(tmp_path: Path) -> None:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/bills":
                body = (
                    "<html><head><title>AGL Bills</title></head><body>"
                    "<h1>Billing</h1><p>Current balance: $184.50 due 15 Dec 2026</p>"
                    "<p>Plan: AGL Value Saver</p>"
                    "<button>Pay Now</button>"
                    "</body></html>"
                )
            else:
                body = (
                    "<html><head><title>AGL Overview</title></head><body>"
                    "<h1>Welcome Sam</h1>"
                    "<a href='/bills'>View Bills</a>"
                    "</body></html>"
                )
            encoded = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        settings = Settings(
            webchat_headless=True,
            webchat_allow_local_http=True,
            webchat_user_data_dir="",
            email_state_file=str(tmp_path / "email_sessions.json"),
            profile_path="",
        )
        llm = _PortalStubLLM()
        driver = PortalChannelDriver(settings=settings, llm_client=llm, max_steps=6)
        mgr = SessionManager(settings=settings)
        mgr.register_driver(driver)

        brief = CaseBrief(
            channel=ChannelType.PORTAL,
            target=f"http://127.0.0.1:{port}/overview",
            company_name="AGL",
            caller_name="Sam",
            routing_goal="Open Billing section",
            resolution_goal="Check current balance and plan name",
        )
        session = await mgr.create_and_start_session(brief)
        for _ in range(100):
            if session.status.state in (SessionState.RESOLVED, SessionState.FAILED):
                break
            await asyncio.sleep(0.1)

        assert session.status.state == SessionState.RESOLVED
        assert llm.seen_guardrail_block is True
        assert "$184.50" in (session.status.outcome_summary or "")
        assert any(a.action_type == "portal_guardrail_blocked" for a in session.status.actions)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_try_saved_password_login_submits_autofilled_and_stops_on_2fa() -> None:
    from playwright.async_api import async_playwright

    class _AuthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/login-autofilled":
                body = (
                    "<html><body><form action='/mfa'>"
                    "<input type='email' value='cam@example.com'>"
                    "<input type='password' value='saved-secret' style='background-color: rgb(232, 240, 254)'>"
                    "<button type='submit'>Sign in</button>"
                    "</form></body></html>"
                )
            elif self.path == "/login-empty":
                body = (
                    "<html><body><form action='/overview'>"
                    "<input type='email' value=''>"
                    "<input type='password' value=''>"
                    "<button type='submit'>Sign in</button>"
                    "</form></body></html>"
                )
            else:
                body = (
                    "<html><body><h1>Two-factor verification</h1>"
                    "<p>Enter the 6-digit verification code sent to your mobile.</p>"
                    "<input type='text' autocomplete='one-time-code'>"
                    "</body></html>"
                )
            encoded = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _AuthHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=["--no-sandbox"])
            page = await browser.new_page()

            # 1. Empty login form -> does NOT submit, returns False
            await page.goto(f"http://127.0.0.1:{port}/login-empty")
            assert await try_saved_password_login(page) is False
            assert "/login-empty" in page.url

            # 2. Autofilled login form that leads to 2FA -> submits step 1, then stops & detects 2FA!
            await page.goto(f"http://127.0.0.1:{port}/login-autofilled")
            assert await try_saved_password_login(page) is False
            assert "/mfa" in page.url
            reason = await detect_login_wall(page)
            assert reason is not None and "2FA" in reason

            await browser.close()
    finally:
        server.shutdown()
        server.server_close()


async def test_prefill_login_identifier_fills_email_and_focuses_password() -> None:
    from playwright.async_api import async_playwright

    from unhold.channels.portal.driver import prefill_login_identifier

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.set_content(
                """
                <form action="/login" method="post">
                  <label>Email <input id="email" type="email" name="email" /></label>
                  <label>Password <input id="pw" type="password" name="password" /></label>
                  <button type="submit">Sign In</button>
                </form>
                """
            )
            did_fill = await prefill_login_identifier(
                page,
                account_email="owner@example.com",
                focus_password=True,
            )
            assert did_fill is True
            assert await page.locator("#email").input_value() == "owner@example.com"
            active_id = await page.evaluate(
                "() => document.activeElement && document.activeElement.id"
            )
            assert active_id == "pw"

            # Never overwrites an already-filled email input
            await page.locator("#email").fill("custom@example.com")
            did_fill_again = await prefill_login_identifier(
                page,
                account_email="owner@example.com",
                focus_password=True,
            )
            assert did_fill_again is False
            assert await page.locator("#email").input_value() == "custom@example.com"
        finally:
            await browser.close()


def test_adopt_active_page_switches_to_newest_non_blank_tab() -> None:
    from unhold.channels.portal.driver import adopt_active_page

    class _FakePage:
        def __init__(self, url: str, closed: bool = False) -> None:
            self.url = url
            self._closed = closed

        def is_closed(self) -> bool:
            return self._closed

    class _FakeContext:
        def __init__(self, pages: list[_FakePage]) -> None:
            self.pages = pages

    p1 = _FakePage("https://example.com/login")
    p2 = _FakePage("https://example.com/dashboard")
    blank = _FakePage("about:blank")
    closed = _FakePage("https://example.com/closed", closed=True)

    # Single tab stays on p1
    assert adopt_active_page(_FakeContext([p1]), p1) is p1
    # target="_blank" opens p2 -> adopts p2
    assert adopt_active_page(_FakeContext([p1, p2]), p1) is p2
    # Ignores trailing about:blank or closed tabs -> still adopts p2
    assert adopt_active_page(_FakeContext([p1, p2, blank, closed]), p1) is p2
    # If original tab was closed -> adopts remaining open tab
    p1_closed = _FakePage("https://example.com/login", closed=True)
    assert adopt_active_page(_FakeContext([p1_closed, p2]), p1_closed) is p2


async def test_portal_snapshot_prioritizes_main_and_pierces_shadow_dom() -> None:
    from playwright.async_api import async_playwright

    from unhold.channels.portal.driver import _SNAPSHOT_JS

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            nav_links = "".join(f'<a href="/nav-{i}">Nav Item {i}</a>' for i in range(110))
            await page.set_content(
                f"""
                <header><nav>{nav_links}</nav></header>
                <main>
                  <button id="dl-bill">Download Tax Invoice (PDF)</button>
                  <div id="lwc-host"></div>
                </main>
                <script>
                  const r = document.getElementById('lwc-host').attachShadow({{ mode: 'open' }});
                  r.innerHTML = '<button>View Shadow Statement</button><p>Account Balance: $0.00</p>';
                </script>
                """
            )
            snap = await page.evaluate(_SNAPSHOT_JS)
            labels = [c["label"] for c in snap["controls"]]
            assert "Download Tax Invoice (PDF)" in labels[:5]
            assert "View Shadow Statement" in labels[:5]
            assert "Account Balance: $0.00" in snap["text"]
        finally:
            await browser.close()
