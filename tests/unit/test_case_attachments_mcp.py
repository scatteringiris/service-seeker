"""Unit tests for safe Case/Portal attachment listing, retrieval, and signed HTTPS download."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from service_seeker.app import create_app
from service_seeker.config import Settings
from service_seeker.core.attachments import (
    AttachmentTokenStore,
    list_safe_case_attachments,
    resolve_safe_case_attachment,
)
from service_seeker.core.safety import SafetyError


def test_resolve_safe_case_attachment_blocks_traversal_and_sensitive_files(tmp_path) -> None:
    root = tmp_path / "service-seeker" / "case_attachments"
    portal_dir = root / "portal"
    portal_dir.mkdir(parents=True)
    pdf = portal_dir / "sess123_receipt.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    secret = tmp_path / "service-seeker" / "cases.json"
    secret.write_text("{}")

    # Valid lookups: full path, relative path, and basename
    assert resolve_safe_case_attachment(str(pdf), str(root)) == pdf.resolve()
    assert resolve_safe_case_attachment("portal/sess123_receipt.pdf", str(root)) == pdf.resolve()
    assert resolve_safe_case_attachment("sess123_receipt.pdf", str(root)) == pdf.resolve()

    # Path traversal and parent files must fail closed
    with pytest.raises(SafetyError):
        resolve_safe_case_attachment("../cases.json", str(root))
    with pytest.raises(SafetyError):
        resolve_safe_case_attachment(str(secret), str(root))
    with pytest.raises(SafetyError):
        resolve_safe_case_attachment("/etc/passwd", str(root))


def test_list_case_attachments_filters_by_session_and_case(tmp_path) -> None:
    root = tmp_path / "service-seeker" / "case_attachments"
    (root / "portal").mkdir(parents=True)
    (root / "case_abc").mkdir(parents=True)
    (root / "portal" / "sess1_amnesty.pdf").write_bytes(b"%PDF-1.4")
    (root / "case_abc" / "invoice.txt").write_text("Invoice #101")

    all_items = list_safe_case_attachments(str(root))
    assert len(all_items) == 2

    only_sess1 = list_safe_case_attachments(str(root), session_id="sess1")
    assert [i["filename"] for i in only_sess1] == ["sess1_amnesty.pdf"]

    only_case = list_safe_case_attachments(str(root), case_id="case_abc")
    assert [i["filename"] for i in only_case] == ["invoice.txt"]


def test_attachment_download_http_endpoint_enforces_token_and_filename(tmp_path) -> None:
    data_dir = tmp_path / "service-seeker"
    att_dir = data_dir / "case_attachments" / "portal"
    att_dir.mkdir(parents=True)
    pdf = att_dir / "abc_tax.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%Tax Receipt\n%%EOF\n")

    settings = Settings(
        _env_file=None,
        allow_unauthenticated_http=True,
        allow_unauthenticated_webhooks=True,
        case_attachments_dir=str(data_dir / "case_attachments"),
        public_base_url="https://example.com/service-seeker",
        cases_state_file=str(data_dir / "cases.json"),
        scheduler_state_file=str(data_dir / "sched.json"),
        missions_state_file=str(data_dir / "missions.json"),
        mailbox_state_file=str(data_dir / "mailbox.json"),
        email_state_file=str(data_dir / "email.json"),
    )
    app = create_app(settings=settings)
    # Issue a valid token via the app's MCP attachment token store
    store: AttachmentTokenStore = app.state.attachment_token_store
    tok, ttl = store.issue_token(pdf)
    assert ttl == 900

    client = TestClient(app)
    resp = client.get(f"/attachments/{tok}/abc_tax.pdf")
    assert resp.status_code == 200
    assert resp.content == b"%PDF-1.4\n%Tax Receipt\n%%EOF\n"
    assert "no-store" in resp.headers.get("cache-control", "")

    # Wrong filename or bogus token must 404
    assert client.get(f"/attachments/{tok}/wrong.pdf").status_code == 404
    assert client.get("/attachments/bogus-token/abc_tax.pdf").status_code == 404
