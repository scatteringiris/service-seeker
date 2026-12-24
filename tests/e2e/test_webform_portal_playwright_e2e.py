"""E2E test: Real Playwright Chromium WebformChannelDriver against a local HTTP form server."""

from __future__ import annotations

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from unhold.channels.webform.driver import WebformChannelDriver
from unhold.core.models import CaseBrief, ChannelType, SessionState
from unhold.core.session_manager import ManagedSession

from .conftest import ScriptedToolAndJsonLLM, make_e2e_settings

_FORM_HTML = """\
<!doctype html>
<html>
<head><title>Coastal Pest Quote Form</title></head>
<body>
  <h1>Request a Termite Inspection Quote</h1>
  <form id="quoteForm" method="POST" action="/submit" enctype="multipart/form-data">
    <label for="name">Full Name</label>
    <input id="name" name="name" type="text" required />
    <label for="email">Email</label>
    <input id="email" name="email" type="email" required />
    <label for="notes">Details</label>
    <textarea id="notes" name="notes"></textarea>
    <label for="doc">Attach Plan PDF</label>
    <input id="doc" name="doc" type="file" />
    <button id="submitBtn" type="submit">Request Quote</button>
  </form>
</body>
</html>
"""

_CONFIRM_HTML = """\
<!doctype html>
<html>
<head><title>Quote Received</title></head>
<body>
  <h1>Thank you!</h1>
  <p>Your termite inspection quote request has been received. Reference: #WF-7788</p>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_webform_real_playwright_fills_uploads_case_pdf_and_submits_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drive real Playwright Chromium through a local form, uploading a held Case PDF."""
    received_posts: list[bytes] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_FORM_HTML.encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            received_posts.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_CONFIRM_HTML.encode("utf-8"))

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        settings = make_e2e_settings(
            tmp_path,
            openai_api_key="sk-e2e-scripted",
            webchat_headless=True,
            webchat_allow_local_http=True,
        )
        # Save a real PDF under .../unhold/case_attachments/<case_id>/
        case_att_dir = Path(settings.case_attachments_dir) / "case_e2e_wf"
        case_att_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = case_att_dir / "site_plan.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 e2e site plan content")

        monkeypatch.setattr("unhold.config.get_settings", lambda: settings)

        scripted_llm = ScriptedToolAndJsonLLM(
            tool_calls=[
                (
                    "fill_fields",
                    {
                        "fields": [
                            {"element_id": "f0_1", "value": "Sam Taylor"},
                            {"element_id": "f0_2", "value": "assistant@example.com"},
                            {"element_id": "f0_3", "value": "Annual termite inspection please."},
                        ]
                    },
                ),
                (
                    "upload_file",
                    {
                        "element_id": "f0_4",
                        "file_path": str(pdf_path),
                    },
                ),
                (
                    "click_element",
                    {
                        "element_id": "f0_5",
                        "description": "Click Request Quote button",
                        "is_final_submit": True,
                        "is_binding_or_paid": False,
                    },
                ),
                (
                    "mark_submitted",
                    {
                        "summary": "Submitted termite quote request to Coastal Pest (Ref #WF-7788).",
                        "reference_number": "WF-7788",
                    },
                ),
            ]
        )

        # Patch AsyncOpenAI inside webform driver so no external API calls are made
        monkeypatch.setattr(
            "unhold.channels.webform.driver.AsyncOpenAI",
            lambda **_kw: scripted_llm,
        )

        driver = WebformChannelDriver(settings=settings)
        session = ManagedSession(
            CaseBrief(
                channel=ChannelType.WEBFORM,
                target=f"http://127.0.0.1:{port}/quote",
                company_name="Coastal Pest",
                caller_name="Sam Taylor",
                routing_goal="Quote form",
                resolution_goal="Submit termite inspection quote request",
                attachments=[str(pdf_path)],
                allowed_decisions=["Submit free quote request"],
            )
        )
        await driver.start_session(session)

        # Wait up to 25s for Playwright Chromium to fill, upload, submit, and resolve
        for _ in range(125):
            if session.status.state in (SessionState.RESOLVED, SessionState.FAILED):
                break
            await asyncio.sleep(0.2)

        assert session.status.state == SessionState.RESOLVED, (
            f"Expected RESOLVED, got {session.status.state} (error={session.status.error_message})"
        )
        assert "WF-7788" in (session.status.outcome_summary or "")
        assert len(received_posts) == 1
        post_blob = received_posts[0]
        assert b"Sam Taylor" in post_blob
        assert b"site_plan.pdf" in post_blob
        assert b"%PDF-1.4 e2e site plan content" in post_blob
    finally:
        server.shutdown()
        server.server_close()


_PORTAL_LOGIN_HTML = """\
<!doctype html>
<html>
<head><title>Acme Portal - Sign In</title></head>
<body>
  <main>
    <h1>Sign in to Acme Portal</h1>
    <form method="POST" action="/login">
      <label for="email">Email</label>
      <input id="email" name="email" type="email" />
      <button id="signin" type="submit">Send Verification Code</button>
    </form>
  </main>
</body>
</html>
"""

_PORTAL_OTP_HTML = """\
<!doctype html>
<html>
<head><title>Acme Portal - Verification Code</title></head>
<body>
  <main>
    <h1>Enter your 6-digit SMS verification code</h1>
    <form method="POST" action="/verify-otp">
      <label for="otp">Verification code</label>
      <input id="otp" name="otp" type="text" autocomplete="one-time-code" />
      <button id="verify" type="submit">Verify Code</button>
    </form>
  </main>
</body>
</html>
"""

_PORTAL_DASHBOARD_HTML = """\
<!doctype html>
<html>
<head><title>Acme Portal - Dashboard</title></head>
<body>
  <main>
    <h1>Welcome back, Sam</h1>
    <p>Account Balance: $0.00</p>
    <a id="dlPdf" href="/statement.pdf" download="acme_statement.pdf">Download Statement PDF</a>
  </main>
</body>
</html>
"""


@pytest.mark.asyncio
async def test_portal_real_playwright_login_otp_and_pdf_download_e2e(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real Playwright Chromium PortalChannelDriver: login -> SMS OTP pause/resume -> PDF download."""
    from urllib.parse import parse_qs

    from unhold.channels.portal.driver import PortalChannelDriver
    from unhold.core.case_store import CaseStore

    seen_otp: list[str] = []

    class _PortalHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/statement.pdf":
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", 'attachment; filename="acme_statement.pdf"')
                self.end_headers()
                self.wfile.write(b"%PDF-1.4 Acme Portal Statement Q4")
                return
            if self.path == "/otp":
                body = _PORTAL_OTP_HTML
            elif self.path == "/dashboard":
                body = _PORTAL_DASHBOARD_HTML
            else:
                body = _PORTAL_LOGIN_HTML
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
            fields = parse_qs(raw)
            if self.path == "/login":
                self.send_response(302)
                self.send_header("Location", "/otp")
                self.end_headers()
                return
            if self.path == "/verify-otp":
                seen_otp.append((fields.get("otp") or [""])[0])
                self.send_response(302)
                self.send_header("Location", "/dashboard")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, _fmt: str, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), _PortalHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        settings = make_e2e_settings(
            tmp_path,
            openai_api_key="sk-e2e-scripted",
            webchat_headless=True,
            webchat_handoff_enabled=False,
            webchat_allow_local_http=True,
        )
        case_store = CaseStore(settings.cases_state_file)
        case = case_store.create_case(
            company_name="Acme Portal",
            title="Download statement",
            overall_goal="Download Q4 PDF statement",
        )
        monkeypatch.setattr("unhold.config.get_settings", lambda: settings)

        # Step 1 (otp page): PortalChannelDriver auto-detects 2FA challenge -> pauses in NEEDS_USER_INPUT ->
        # send_instruction("842910") runs submit_otp_code -> submits /verify-otp -> redirects to /dashboard
        # Step 2 (dashboard): click_element (ref_id=1) Download Statement PDF -> complete_session
        scripted_llm = ScriptedToolAndJsonLLM(
            tool_calls=[
                ("click_element", {"ref_id": 1, "description": "Download Statement PDF"}),
                (
                    "complete_session",
                    {
                        "outcome": "resolved",
                        "summary": "Verified OTP and downloaded acme_statement.pdf.",
                    },
                ),
            ]
        )
        monkeypatch.setattr(
            "unhold.channels.portal.driver.AsyncOpenAI",
            lambda **_kw: scripted_llm,
        )

        driver = PortalChannelDriver(settings=settings)
        session = ManagedSession(
            CaseBrief(
                channel=ChannelType.PORTAL,
                target=f"http://127.0.0.1:{port}/otp",
                company_name="Acme Portal",
                caller_name="Sam Taylor",
                case_id=case.case_id,
                routing_goal="Customer portal",
                resolution_goal="Complete 2FA verification and download statement PDF",
                allowed_decisions=["Download Statement PDF"],
                notify_mode="none",
            )
        )
        await driver.start_session(session)

        # Wait for OTP pause, deliver OTP via send_user_instruction, then wait for RESOLVED
        otp_sent = False
        for _ in range(150):
            if session.status.state == SessionState.NEEDS_USER_INPUT and not otp_sent:
                otp_sent = True
                await driver.send_instruction(session, "842910")
            if session.status.state in (SessionState.RESOLVED, SessionState.FAILED):
                break
            await asyncio.sleep(0.2)

        assert otp_sent is True
        assert seen_otp == ["842910"]
        assert session.status.state == SessionState.RESOLVED, (
            f"Expected RESOLVED, got {session.status.state} (error={session.status.error_message})"
        )
        att_dir = Path(settings.case_attachments_dir) / case.case_id
        saved_pdfs = list(att_dir.glob("*acme_statement*.pdf"))
        assert len(saved_pdfs) == 1
        assert b"%PDF-1.4 Acme Portal Statement Q4" in saved_pdfs[0].read_bytes()
    finally:
        server.shutdown()
        server.server_close()


def test_handoff_app_resume_signals_event_and_rejects_bad_token_e2e() -> None:
    """Exercise /handoff/{token}/ wrapper and POST /handoff/{token}/resume token validation."""
    from fastapi.testclient import TestClient

    from unhold.channels.webchat.handoff import build_handoff_app

    resume_ev = asyncio.Event()
    app = build_handoff_app(
        token="valid-handoff-tok-123",
        reason="Solve CAPTCHA",
        company_name="Acme Portal",
        websockify_port=6081,
        resume_event=resume_ev,
    )
    client = TestClient(app)

    assert client.get("/handoff/wrong-token/").status_code in (403, 404)
    assert client.post("/handoff/wrong-token/resume").status_code in (403, 404)

    page = client.get("/handoff/valid-handoff-tok-123/")
    assert page.status_code == 200
    assert "Acme Portal" in page.text

    resumed = client.post("/handoff/valid-handoff-tok-123/resume")
    assert resumed.status_code == 200
    assert resume_ev.is_set()
