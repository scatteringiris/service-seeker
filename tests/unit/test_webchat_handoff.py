"""Unit tests for the token-gated on-demand Webchat human handoff gateway."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from service_seeker.channels.webchat.handoff import build_handoff_app


def test_handoff_app_enforces_token_and_triggers_resume(tmp_path: Path) -> None:
    (tmp_path / "vnc.html").write_text("<html>noVNC</html>", encoding="utf-8")
    resume_event = asyncio.Event()
    app = build_handoff_app(
        token="secret-token-123",
        company_name="Arlo",
        reason="Cloudflare verification required",
        websockify_port=6081,
        resume_event=resume_event,
        novnc_dir=tmp_path,
    )
    client = TestClient(app)

    # Wrong token is rejected with 403
    assert client.get("/service-seeker/handoff/wrong-token/").status_code == 403
    assert client.post("/service-seeker/handoff/wrong-token/resume").status_code == 403
    assert client.get("/service-seeker/handoff/wrong-token/novnc/vnc.html").status_code == 403

    # Valid token renders wrapper page with Resume button and serves noVNC asset
    res = client.get("/service-seeker/handoff/secret-token-123/")
    assert res.status_code == 200
    assert "Arlo" in res.text
    assert "Done — Resume Agent" in res.text
    assert "/service-seeker/handoff/secret-token-123/novnc/vnc.html" in res.text

    asset = client.get("/service-seeker/handoff/secret-token-123/novnc/vnc.html")
    assert asset.status_code == 200
    assert "noVNC" in asset.text

    # Path traversal blocked
    assert client.get(
        "/service-seeker/handoff/secret-token-123/novnc/../../etc/passwd"
    ).status_code in (400, 404)

    # Clicking Resume sets resume_event
    assert not resume_event.is_set()
    r = client.post("/service-seeker/handoff/secret-token-123/resume")
    assert r.status_code == 200
    assert r.json() == {"status": "resumed"}
    assert resume_event.is_set()
