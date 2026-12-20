"""E2E test: Real Playwright Chromium WebformChannelDriver against a local HTTP form server."""

from __future__ import annotations

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from service_seeker.channels.webform.driver import WebformChannelDriver
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.session_manager import ManagedSession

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
        # Save a real PDF under .../service-seeker/case_attachments/<case_id>/
        case_att_dir = Path(settings.case_attachments_dir) / "case_e2e_wf"
        case_att_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = case_att_dir / "site_plan.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 e2e site plan content")

        monkeypatch.setattr("service_seeker.config.get_settings", lambda: settings)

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
            "service_seeker.channels.webform.driver.AsyncOpenAI",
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
