"""Unit tests for allowlisted attachments across Email and Webchat channels."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from service_seeker.channels.email.driver import EmailChannelDriver, _EmailRuntime
from service_seeker.channels.email.transport import GmailSmtpImapTransport
from service_seeker.channels.webchat.driver import WebchatChannelDriver, _WebchatRuntime
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType
from service_seeker.core.safety import (
    SafetyError,
    resolve_allowed_attachments,
    validate_attachment_paths,
)
from service_seeker.core.session_manager import ManagedSession


def test_attachment_validation_and_allowlist_enforcement(tmp_path: Path) -> None:
    bill = tmp_path / "agl_bill.pdf"
    bill.write_bytes(b"%PDF-1.4 fake bill")
    secret = tmp_path / "secret.key"
    secret.write_bytes(b"PRIVATE KEY")
    huge = tmp_path / "huge.bin"
    huge.write_bytes(b"x" * 2048)

    # Valid path resolves cleanly
    allowed = validate_attachment_paths([str(bill)])
    assert allowed == [str(bill.resolve())]

    # Missing file rejected
    with pytest.raises(SafetyError, match="not found"):
        validate_attachment_paths([str(tmp_path / "missing.pdf")])

    # Oversized file rejected
    with pytest.raises(SafetyError, match="exceeds limit"):
        validate_attachment_paths([str(huge)], max_bytes=1024)

    # Basename match against allowlist succeeds
    selected = resolve_allowed_attachments(["agl_bill.pdf"], allowed)
    assert selected == [str(bill.resolve())]

    # Unlisted file on disk is strictly blocked!
    with pytest.raises(SafetyError, match="not in the user-authorized"):
        resolve_allowed_attachments([str(secret)], allowed)

    # Sensitive filenames / directories are strictly blocked even if requested directly
    env_file = tmp_path / ".env"
    env_file.write_text("SECRET=1")
    with pytest.raises(SafetyError, match="blocked"):
        validate_attachment_paths([str(env_file)])

    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    ssh_key = ssh_dir / "id_ed25519"
    ssh_key.write_text("PRIVATE KEY")
    with pytest.raises(SafetyError, match="blocked"):
        validate_attachment_paths([str(ssh_key)])

    profile_yaml = tmp_path / "profile.yaml"
    profile_yaml.write_text("identity: {}")
    with pytest.raises(SafetyError, match="blocked"):
        validate_attachment_paths([str(profile_yaml)])

    # Total size cap & file count cap enforced
    f1 = tmp_path / "f1.pdf"
    f2 = tmp_path / "f2.pdf"
    f1.write_bytes(b"a" * 600)
    f2.write_bytes(b"b" * 600)
    with pytest.raises(SafetyError, match="Total attachment size"):
        validate_attachment_paths([str(f1), str(f2)], max_bytes=1000, max_total_bytes=1000)

    # Optional allowed_dirs confines attachments to configured roots
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    outside = other_dir / "doc.pdf"
    outside.write_bytes(b"pdf")
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    with pytest.raises(SafetyError, match="outside configured"):
        validate_attachment_paths([str(outside)], allowed_dirs=[str(allowed_dir)])


def test_gmail_transport_attaches_mime_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"%PDF-1.4 invoice content")
    sent_messages: list[Any] = []

    class _FakeSMTP:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeSMTP:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def login(self, _u: str, _p: str) -> None:
            return None

        def send_message(self, msg: Any) -> None:
            sent_messages.append(msg)

    monkeypatch.setattr("smtplib.SMTP_SSL", _FakeSMTP)
    transport = GmailSmtpImapTransport(
        username="assistant@example.com",
        app_password="app-password",
        sender_name="Assistant",
    )
    transport._send_sync(
        to_addr="support@provider.example.com",
        subject="Invoice query",
        body="Please see attached invoice.",
        cc_addr="",
        in_reply_to="",
        references=[],
        attachments=[str(pdf)],
    )
    assert len(sent_messages) == 1
    msg = sent_messages[0]
    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "invoice.pdf"
    assert attachments[0].get_payload(decode=True) == b"%PDF-1.4 invoice content"


@pytest.mark.asyncio
async def test_email_driver_auto_attaches_opening_and_blocks_unauthorized(tmp_path: Path) -> None:
    bill = tmp_path / "bill.pdf"
    bill.write_bytes(b"%PDF-1.4 bill")
    secret = tmp_path / "not_allowed.txt"
    secret.write_text("top secret")

    sent_calls: list[dict[str, Any]] = []

    class _FakeTransport:
        async def send_email(self, **kwargs: Any) -> str:
            sent_calls.append(kwargs)
            return f"<msg-{len(sent_calls)}@example.com>"

        async def fetch_thread_replies(self, **_kw: Any) -> list[Any]:
            return []

    driver = EmailChannelDriver(
        settings=Settings(allow_unauthenticated_http=True),
        transport=_FakeTransport(),
        enable_background_polling=False,
    )
    brief = CaseBrief(
        channel=ChannelType.EMAIL,
        target="support@provider.example.com",
        company_name="Example Energy",
        routing_goal="Dispute bill",
        resolution_goal="Send bill and request review",
        attachments=[str(bill)],
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    runtime = _EmailRuntime()

    # 1. LLM trying to attach an unauthorized file is blocked
    res_block, stop_block = await driver._execute_tool_call(
        session,
        runtime,
        "send_email",
        {"subject": "Test", "body": "See attached", "attachments": [str(secret)]},
    )
    assert "Blocked attachment request" in res_block
    assert stop_block is False
    assert sent_calls == []

    # 2. Opening email auto-attaches brief.attachments even if LLM omits attachments arg
    res_ok, stop_ok = await driver._execute_tool_call(
        session,
        runtime,
        "send_email",
        {"subject": "Bill review", "body": "Please review the attached bill."},
    )
    assert "Email sent" in res_ok
    assert stop_ok is True
    assert len(sent_calls) == 1
    assert sent_calls[0]["attachments"] == [str(bill.resolve())]


@pytest.mark.asyncio
async def test_webchat_driver_upload_attachment_allowlist_and_playwright_upload(
    tmp_path: Path,
) -> None:
    photo = tmp_path / "meter_photo.jpg"
    photo.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    secret = tmp_path / "private.env"
    secret.write_text("API_KEY=123")

    uploaded_files: list[str] = []

    class _FakeFileLocator:
        @property
        def first(self) -> _FakeFileLocator:
            return self

        async def count(self) -> int:
            return 1

        async def set_input_files(self, path: str) -> None:
            uploaded_files.append(path)

    class _FakePage:
        frames: list[Any] = []

        def locator(self, selector: str) -> Any:
            assert selector == "input[type='file']"
            return _FakeFileLocator()

        async def wait_for_timeout(self, _ms: int) -> None:
            return None

    surface = SimpleNamespace(frame=None, page=_FakePage())
    driver = WebchatChannelDriver(settings=Settings(allow_unauthenticated_http=True))
    brief = CaseBrief(
        channel=ChannelType.WEBCHAT,
        target="https://chat.example.com",
        company_name="Example",
        routing_goal="Send photo",
        resolution_goal="Upload meter photo",
        attachments=[str(photo)],
        notify_mode="none",
    )
    session = ManagedSession(brief=brief)
    runtime = _WebchatRuntime()

    # 1. Unauthorized file upload is blocked
    res_block, stop_block = await driver._execute_tool_call(
        session, runtime, surface, "upload_attachment", {"filename": str(secret)}
    )
    assert "Blocked attachment upload" in res_block
    assert stop_block is False
    assert uploaded_files == []

    # 2. Authorized basename uploads cleanly via set_input_files
    res_ok, stop_ok = await driver._execute_tool_call(
        session, runtime, surface, "upload_attachment", {"filename": "meter_photo.jpg"}
    )
    assert "Uploaded attachment: meter_photo.jpg" in res_ok
    assert stop_ok is True
    assert uploaded_files == [str(photo.resolve())]
    assert any(a.action_type == "webchat_attachment_uploaded" for a in session.status.actions)
