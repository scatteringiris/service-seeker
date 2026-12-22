"""On-demand Xvfb + noVNC + ephemeral SSH tunnel human handoff for Webchat sessions.

When a webchat browser encounters a login wall, 2FA prompt, or WAF/human-verification
gate, `WebchatHandoffGateway` spins up an authenticated, one-time-token noVNC viewer
with a mobile-friendly "Done - Resume Agent" button and optionally tunnels it to a
remote HTTPS reverse proxy (e.g. `https://your-vps.example.com/unhold/handoff/<token>/`).
Everything tears down immediately when the user clicks Resume or the handoff times out.
"""

from __future__ import annotations

import asyncio
import contextlib
import html
import os
import secrets
import shutil
import socket
from pathlib import Path
from typing import Any

import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from loguru import logger

NOVNC_WEB_DIR = Path("/usr/share/novnc")
_HANDOFF_LOCK = asyncio.Lock()


def redact_handoff_url(url: str) -> str:
    """Redact the secret token segment from a handoff URL for safe logging/persistence."""
    if "/handoff/" not in url:
        return url
    prefix, _, _rest = url.partition("/handoff/")
    return f"{prefix}/handoff/<redacted>/"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _find_free_display(start: int = 99, end: int = 125) -> int:
    for disp in range(start, end + 1):
        if not Path(f"/tmp/.X11-unix/X{disp}").exists():
            return disp
    raise RuntimeError("No free Xvfb display numbers available.")


class XvfbDisplay:
    """Managed virtual X11 display (`Xvfb`) for headed Playwright on headless Linux servers."""

    def __init__(self, *, width: int = 1280, height: int = 800, depth: int = 24) -> None:
        self._width = width
        self._height = height
        self._depth = depth
        self._display_num: int | None = None
        self._proc: asyncio.subprocess.Process | None = None

    @property
    def display(self) -> str:
        if self._display_num is None:
            raise RuntimeError("XvfbDisplay has not been started.")
        return f":{self._display_num}"

    async def start(self) -> str:
        if not shutil.which("Xvfb"):
            raise RuntimeError("Xvfb is not installed.")
        disp_num = _find_free_display()
        self._proc = await asyncio.create_subprocess_exec(
            "Xvfb",
            f":{disp_num}",
            "-screen",
            "0",
            f"{self._width}x{self._height}x{self._depth}",
            "-nolisten",
            "tcp",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        sock_path = Path(f"/tmp/.X11-unix/X{disp_num}")
        for _ in range(40):
            if sock_path.exists():
                self._display_num = disp_num
                logger.info(f"[WebchatHandoff] Started Xvfb on {self.display}")
                return self.display
            if self._proc.returncode is not None:
                raise RuntimeError(f"Xvfb exited prematurely with code {self._proc.returncode}")
            await asyncio.sleep(0.05)
        await self.stop()
        raise RuntimeError(f"Timed out waiting for Xvfb socket {sock_path}")

    async def stop(self) -> None:
        if self._proc is not None:
            if self._proc.returncode is None:
                self._proc.terminate()
                with contextlib.suppress(TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                if self._proc.returncode is None:
                    self._proc.kill()
            self._proc = None
        self._display_num = None


def build_handoff_app(
    *,
    token: str,
    company_name: str,
    reason: str,
    websockify_port: int,
    resume_event: asyncio.Event,
    novnc_dir: Path = NOVNC_WEB_DIR,
) -> FastAPI:
    """Build the token-gated FastAPI app serving the noVNC wrapper, assets, and WS bridge."""
    app = FastAPI(title="Unhold Browser Handoff", docs_url=None, redoc_url=None)
    safe_company = html.escape(company_name)
    safe_reason = html.escape(reason)
    resolved_novnc = novnc_dir.resolve()

    def _check_token(candidate: str) -> None:
        if not secrets.compare_digest(candidate, token):
            raise HTTPException(status_code=403, detail="Invalid or expired handoff token.")

    @app.get("/handoff/{req_token}/", response_class=HTMLResponse)
    @app.get("/handoff/{req_token}", response_class=HTMLResponse)
    @app.get("/unhold/handoff/{req_token}/", response_class=HTMLResponse)
    @app.get("/unhold/handoff/{req_token}", response_class=HTMLResponse)
    async def handoff_page(request: Request, req_token: str) -> HTMLResponse:
        _check_token(req_token)
        base_path = request.url.path.rstrip("/")
        ws_path = f"{base_path.lstrip('/')}/websockify"
        vnc_src = f"{base_path}/novnc/vnc.html?autoconnect=1&resize=scale&path={ws_path}"
        page_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
  <title>Unhold Handoff — {safe_company}</title>
  <style>
    html, body {{ margin: 0; padding: 0; height: 100%; background: #111; color: #f5f5f5; font-family: -apple-system, BlinkMacSystemFont, sans-serif; display: flex; flex-direction: column; }}
    .bar {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 10px 14px; background: #1c1f26; border-bottom: 1px solid #2d3340; flex-wrap: wrap; }}
    .info {{ font-size: 14px; line-height: 1.3; }}
    .info strong {{ color: #fff; }}
    .info small {{ color: #9aa4b2; display: block; }}
    button {{ background: #16a34a; color: #fff; border: 0; border-radius: 8px; padding: 10px 16px; font-size: 15px; font-weight: 600; cursor: pointer; white-space: nowrap; }}
    button:disabled {{ background: #374151; cursor: default; }}
    iframe {{ flex: 1; width: 100%; border: 0; background: #000; }}
  </style>
</head>
<body>
  <div class="bar">
    <div class="info">
      <strong>{safe_company} — Human Verification</strong>
      <small>{safe_reason}</small>
    </div>
    <button id="resumeBtn" onclick="resumeAgent()">&#10003; Done — Resume Agent</button>
  </div>
  <iframe src="{vnc_src}" allow="clipboard-read; clipboard-write"></iframe>
  <script>
    async function resumeAgent() {{
      const btn = document.getElementById('resumeBtn');
      btn.disabled = true;
      btn.textContent = 'Resuming...';
      try {{
        const res = await fetch('{base_path}/resume', {{ method: 'POST' }});
        if (res.ok) {{
          btn.textContent = 'Resumed! You can close this tab.';
        }} else {{
          btn.disabled = false;
          btn.textContent = 'Retry Resume';
        }}
      }} catch (e) {{
        btn.disabled = false;
        btn.textContent = 'Retry Resume';
      }}
    }}
  </script>
</body>
</html>"""
        return HTMLResponse(page_html)

    @app.post("/handoff/{req_token}/resume")
    @app.post("/unhold/handoff/{req_token}/resume")
    async def resume_agent(req_token: str) -> dict[str, str]:
        _check_token(req_token)
        resume_event.set()
        return {"status": "resumed"}

    @app.get("/handoff/{req_token}/novnc/{asset_path:path}")
    @app.get("/unhold/handoff/{req_token}/novnc/{asset_path:path}")
    async def novnc_asset(req_token: str, asset_path: str) -> FileResponse:
        _check_token(req_token)
        target = (resolved_novnc / asset_path).resolve()
        if resolved_novnc not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(target)

    @app.websocket("/handoff/{req_token}/websockify")
    @app.websocket("/unhold/handoff/{req_token}/websockify")
    async def websockify_proxy(ws: WebSocket, req_token: str) -> None:
        if not secrets.compare_digest(req_token, token):
            await ws.close(code=1008)
            return
        requested_protos = [
            p.strip()
            for p in (ws.headers.get("sec-websocket-protocol") or "").split(",")
            if p.strip()
        ]
        subprotocol = "binary" if "binary" in requested_protos else None
        await ws.accept(subprotocol=subprotocol)
        upstream_url = f"ws://127.0.0.1:{websockify_port}"
        try:
            async with websockets.connect(
                upstream_url,
                subprotocols=["binary"],  # type: ignore[list-item]
                max_size=None,
            ) as upstream:

                async def _client_to_vnc() -> None:
                    try:
                        while True:
                            msg = await ws.receive()
                            if msg.get("type") == "websocket.disconnect":
                                break
                            if msg.get("bytes") is not None:
                                await upstream.send(msg["bytes"])
                            elif msg.get("text") is not None:
                                await upstream.send(msg["text"])
                    except WebSocketDisconnect:
                        pass

                async def _vnc_to_client() -> None:
                    async for frame in upstream:
                        if isinstance(frame, bytes):
                            await ws.send_bytes(frame)
                        else:
                            await ws.send_text(frame)

                t1 = asyncio.create_task(_client_to_vnc())
                t2 = asyncio.create_task(_vnc_to_client())
                await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for t in (t1, t2):
                    if not t.done():
                        t.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await t
        except Exception as exc:
            logger.debug(f"[WebchatHandoff] WebSocket proxy ended: {exc}")
        finally:
            with contextlib.suppress(Exception):
                await ws.close()

    return app


class WebchatHandoffGateway:
    """Ephemeral on-demand x11vnc + websockify + token-gated server + reverse SSH tunnel."""

    def __init__(
        self,
        *,
        display: str,
        company_name: str,
        reason: str,
        public_base_url: str,
        ssh_host: str = "",
        gateway_host: str = "127.0.0.1",
        gateway_port: int = 6080,
    ) -> None:
        self._display = display
        self._company_name = company_name
        self._reason = reason
        self._public_base_url = public_base_url.rstrip("/")
        self._ssh_host = ssh_host.strip()
        self._gateway_host = gateway_host.strip() or "127.0.0.1"
        self._gateway_port = gateway_port

        self.token = secrets.token_urlsafe(24)
        self.resume_event = asyncio.Event()
        self._x11vnc_proc: asyncio.subprocess.Process | None = None
        self._websockify_proc: asyncio.subprocess.Process | None = None
        self._ssh_proc: asyncio.subprocess.Process | None = None
        self._uvicorn_server: uvicorn.Server | None = None
        self._uvicorn_task: asyncio.Task[Any] | None = None

    @property
    def handoff_url(self) -> str:
        has_public_url = bool(
            self._public_base_url.startswith(("https://", "http://"))
            and "example.com" not in self._public_base_url.lower()
        )
        if self._ssh_host or has_public_url:
            return f"{self._public_base_url}/{self.token}/"
        return f"http://127.0.0.1:{self._gateway_port}/unhold/handoff/{self.token}/"

    async def start(self) -> str:
        """Start x11vnc, websockify, local token-gated server, and optional SSH reverse tunnel."""
        for tool in ("x11vnc", "websockify"):
            if not shutil.which(tool):
                raise RuntimeError(f"Required handoff binary {tool!r} is not installed.")
        if not NOVNC_WEB_DIR.is_dir():
            raise RuntimeError(f"noVNC assets directory missing at {NOVNC_WEB_DIR}")

        vnc_port = _find_free_port()
        ws_port = _find_free_port()

        try:
            self._x11vnc_proc = await asyncio.create_subprocess_exec(
                "x11vnc",
                "-display",
                self._display,
                "-localhost",
                "-rfbport",
                str(vnc_port),
                "-nopw",
                "-forever",
                "-shared",
                "-quiet",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self._websockify_proc = await asyncio.create_subprocess_exec(
                "websockify",
                f"127.0.0.1:{ws_port}",
                f"127.0.0.1:{vnc_port}",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

            app = build_handoff_app(
                token=self.token,
                company_name=self._company_name,
                reason=self._reason,
                websockify_port=ws_port,
                resume_event=self.resume_event,
            )
            config = uvicorn.Config(
                app,
                host=self._gateway_host,
                port=self._gateway_port,
                log_level="warning",
                access_log=False,
            )
            self._uvicorn_server = uvicorn.Server(config)
            self._uvicorn_task = asyncio.create_task(self._uvicorn_server.serve())

            # Wait briefly for local gateway to bind
            for _ in range(30):
                if self._uvicorn_server.started:
                    break
                await asyncio.sleep(0.05)

            if self._ssh_host:
                if "example.com" in self._public_base_url.lower():
                    raise RuntimeError(
                        f"Refusing remote handoff: webchat_handoff_base_url is still a placeholder ({self._public_base_url!r})."
                    )
                self._ssh_proc = await asyncio.create_subprocess_exec(
                    "ssh",
                    "-N",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=3",
                    "-R",
                    f"127.0.0.1:{self._gateway_port}:127.0.0.1:{self._gateway_port}",
                    "--",
                    self._ssh_host,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )
                await asyncio.sleep(1.2)
                if self._ssh_proc.returncode is not None:
                    err = ""
                    if self._ssh_proc.stderr is not None:
                        err = (await self._ssh_proc.stderr.read()).decode(errors="replace").strip()
                    raise RuntimeError(
                        f"Reverse SSH tunnel to {self._ssh_host!r} failed: {err or self._ssh_proc.returncode}"
                    )

            logger.info(
                f"[WebchatHandoff] Live handoff ready for {self._company_name} -> "
                f"{redact_handoff_url(self.handoff_url)}"
            )
            return self.handoff_url
        except Exception:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Tear down SSH tunnel, local gateway server, websockify, and x11vnc."""
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._uvicorn_task is not None:
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(self._uvicorn_task, timeout=3.0)
            self._uvicorn_task = None
        self._uvicorn_server = None

        for proc in (self._ssh_proc, self._websockify_proc, self._x11vnc_proc):
            if proc is not None and proc.returncode is None:
                proc.terminate()
                with contextlib.suppress(TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                if proc.returncode is None:
                    proc.kill()
        self._ssh_proc = None
        self._websockify_proc = None
        self._x11vnc_proc = None
        logger.info(f"[WebchatHandoff] Handoff gateway torn down for {self._company_name}")


def resolve_display_env(display: str) -> dict[str, str]:
    """Return a copy of the process environment with `DISPLAY` set."""
    env = dict(os.environ)
    env["DISPLAY"] = display
    return env
