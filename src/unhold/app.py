"""Unified ASGI application combining Voice webhooks, WebSocket streams, and MCP server."""

import argparse
import asyncio
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from unhold import __version__
from unhold.channels.email.driver import EmailChannelDriver
from unhold.channels.portal.driver import PortalChannelDriver
from unhold.channels.sms_driver import SmsChannelDriver
from unhold.channels.sms_webhook import create_sms_webhook_router
from unhold.channels.voice.driver import VoiceChannelDriver
from unhold.channels.voice.inbound import create_inbound_voice_router
from unhold.channels.voice.sip_bridge import SipBridgeClient, SipBridgeHub
from unhold.channels.voice.webhooks import create_voice_router
from unhold.channels.webchat.driver import WebchatChannelDriver
from unhold.channels.webform.driver import WebformChannelDriver
from unhold.config import Settings, get_settings
from unhold.core.attachments import AttachmentTokenStore
from unhold.core.case_store import CaseStore
from unhold.core.mission import MissionRunner, MissionStore
from unhold.core.models import TERMINAL_STATES
from unhold.core.notifier import UserNotifier
from unhold.core.oauth import (
    MIN_OAUTH_PASSPHRASE_LENGTH,
    OAuthStateStore,
    create_oauth_router,
)
from unhold.core.scheduler import SessionScheduler
from unhold.core.session_manager import SessionManager
from unhold.mcp.server import create_mcp_server
from unhold.testing.twilio_loopback_router import create_twilio_loopback_router


class _MCPBearerAuthMiddleware:
    """ASGI middleware protecting `/mcp` with static Bearer and/or OAuth 2.1 access tokens."""

    def __init__(
        self,
        app: ASGIApp,
        bearer_token: str = "",
        oauth_store: OAuthStateStore | None = None,
        resource_metadata_url: str = "",
    ) -> None:
        self.app = app
        self._bearer_token = bearer_token
        self._oauth_store = oauth_store
        self._resource_metadata_url = resource_metadata_url

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope.get("path", "")
            if path == "/mcp" or path.startswith("/mcp/"):
                headers = Headers(scope=scope)
                auth_header = headers.get("authorization", "")
                scheme, _, token = auth_header.partition(" ")
                authorized = False
                if scheme.lower() == "bearer" and token:
                    if self._bearer_token and secrets.compare_digest(
                        token.encode("utf-8"), self._bearer_token.encode("utf-8")
                    ):
                        authorized = True
                    elif self._oauth_store is not None and self._oauth_store.validate_access_token(
                        token
                    ):
                        authorized = True
                if not authorized:
                    www_auth = (
                        f'Bearer resource_metadata="{self._resource_metadata_url}", scope="mcp:tools"'
                        if self._resource_metadata_url
                        else "Bearer"
                    )
                    response = JSONResponse(
                        {"detail": "Unauthorized"},
                        status_code=401,
                        headers={"WWW-Authenticate": www_auth},
                    )
                    await response(scope, receive, send)
                    return

        await self.app(scope, receive, send)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _build_transport_security_settings(settings: Settings) -> TransportSecuritySettings:
    allowed_hosts = [
        "127.0.0.1",
        "127.0.0.1:*",
        "localhost",
        "localhost:*",
        "[::1]",
        "[::1]:*",
        "testserver",
        "testserver:*",
    ]
    allowed_origins = [
        "http://127.0.0.1",
        "http://127.0.0.1:*",
        "https://127.0.0.1",
        "https://127.0.0.1:*",
        "http://localhost",
        "http://localhost:*",
        "https://localhost",
        "https://localhost:*",
        "http://[::1]",
        "http://[::1]:*",
        "https://[::1]",
        "https://[::1]:*",
    ]

    parsed_pub = urlparse(settings.public_base_url)
    if parsed_pub.hostname:
        allowed_hosts.extend([parsed_pub.hostname, f"{parsed_pub.hostname}:*"])
    if parsed_pub.netloc:
        allowed_hosts.append(parsed_pub.netloc)
    if parsed_pub.scheme and parsed_pub.netloc:
        allowed_origins.append(f"{parsed_pub.scheme}://{parsed_pub.netloc}")

    for extra_host in settings.mcp_allowed_hosts:
        cleaned = extra_host.strip()
        if cleaned:
            allowed_hosts.append(cleaned)
            if ":" not in cleaned:
                allowed_hosts.append(f"{cleaned}:*")

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_dedupe_preserve_order(allowed_hosts),
        allowed_origins=_dedupe_preserve_order(allowed_origins),
    )


def create_app(
    settings: Settings | None = None,
    session_manager: SessionManager | None = None,
    sip_bridge_hub: SipBridgeHub | None = None,
) -> FastAPI:
    """Create the combined FastAPI + MCP Streamable HTTP ASGI application."""
    resolved_settings = settings or get_settings()
    bearer_token = (resolved_settings.mcp_bearer_token or "").strip()
    oauth_passphrase = (resolved_settings.mcp_oauth_passphrase or "").strip()
    if oauth_passphrase and len(oauth_passphrase) < MIN_OAUTH_PASSPHRASE_LENGTH:
        raise RuntimeError(
            f"MCP_OAUTH_PASSPHRASE must be at least {MIN_OAUTH_PASSPHRASE_LENGTH} characters long."
        )
    if (
        not bearer_token
        and not oauth_passphrase
        and not resolved_settings.allow_unauthenticated_http
    ):
        raise RuntimeError(
            "MCP_BEARER_TOKEN or MCP_OAUTH_PASSPHRASE must be configured in HTTP mode "
            "(or set ALLOW_UNAUTHENTICATED_HTTP=true for local development only)."
        )

    resolved_hub = sip_bridge_hub or SipBridgeHub()

    notifier = UserNotifier(resolved_settings)
    case_store = CaseStore(resolved_settings.cases_state_file)
    if session_manager is None:
        session_manager = SessionManager(
            settings=resolved_settings, notifier=notifier, case_store=case_store
        )
        session_manager.register_driver(
            VoiceChannelDriver(settings=resolved_settings, sip_bridge_hub=resolved_hub)
        )
        session_manager.register_driver(WebchatChannelDriver(settings=resolved_settings))
        session_manager.register_driver(
            PortalChannelDriver(settings=resolved_settings, notifier=notifier)
        )
        session_manager.register_driver(WebformChannelDriver(settings=resolved_settings))
        session_manager.register_driver(SmsChannelDriver(settings=resolved_settings))
        email_driver = EmailChannelDriver(settings=resolved_settings)
        session_manager.register_driver(email_driver)
        email_driver.restore_persisted_sessions(session_manager)
    else:
        if session_manager._notifier is None:
            session_manager.set_notifier(notifier)
        if session_manager.case_store is None:
            session_manager.set_case_store(case_store)

    scheduler = SessionScheduler(
        session_manager=session_manager,
        settings=resolved_settings,
        notifier=notifier,
    )

    mission_store = MissionStore(resolved_settings.missions_state_file)
    mission_runner = MissionRunner(
        mission_store=mission_store,
        session_manager=session_manager,
        case_store=session_manager.case_store or case_store,
        scheduler=scheduler,
        notifier=notifier,
    )

    remote_mcp_url = (resolved_settings.unhold_remote_mcp_url or "").strip()
    remote_host = (urlparse(remote_mcp_url).hostname or "").lower()
    public_host = (urlparse(resolved_settings.public_base_url).hostname or "").lower()
    enable_remote_forwarding = bool(
        remote_mcp_url
        and remote_host not in ("127.0.0.1", "localhost", "::1")
        and (not public_host or remote_host != public_host)
    )

    from unhold.channels.email.mailbox_monitor import MailboxMonitor
    from unhold.core.models import ChannelType

    existing_email_driver = session_manager._drivers.get(ChannelType.EMAIL)
    mailbox_monitor: MailboxMonitor | None = None
    if isinstance(existing_email_driver, EmailChannelDriver):
        mailbox_monitor = MailboxMonitor(
            session_manager=session_manager,
            email_driver=existing_email_driver,
            notifier=notifier,
            scheduler=scheduler,
            settings=resolved_settings,
        )

    attachment_token_store = AttachmentTokenStore(
        secret=resolved_settings.mcp_oauth_passphrase or resolved_settings.mcp_bearer_token
    )

    mcp_server = create_mcp_server(
        session_manager=session_manager,
        settings=resolved_settings,
        enable_remote_forwarding=enable_remote_forwarding,
        scheduler=scheduler,
        notifier=notifier,
        mission_runner=mission_runner,
        mailbox_monitor=mailbox_monitor,
        attachment_token_store=attachment_token_store,
    )
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=_build_transport_security_settings(resolved_settings),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        scheduler.ensure_started()
        if mailbox_monitor is not None:
            mailbox_monitor.ensure_started()
        mission_runner.ensure_started()
        try:
            async with mcp_server.session_manager.run():
                yield
        finally:
            if mailbox_monitor is not None:
                await mailbox_monitor.stop()
            await mission_runner.stop()
            await scheduler.stop()
            await session_manager.shutdown()

    app = FastAPI(
        title="Unhold",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.session_manager = session_manager
    app.state.mission_runner = mission_runner
    app.state.mailbox_monitor = mailbox_monitor
    app.state.mcp_server = mcp_server
    app.state.sip_bridge_hub = resolved_hub
    app.state.attachment_token_store = attachment_token_store

    @app.get("/health")
    async def health_check() -> dict[str, object]:
        """Health endpoint returning service status, active sessions, and SIP bridge status."""
        active_sessions = sum(
            1 for s in session_manager.list_sessions() if s.state not in TERMINAL_STATES
        )
        return {
            "status": "ok",
            "version": __version__,
            "active_sessions": active_sessions,
            "sip_bridge_connected": resolved_hub.is_connected,
        }

    @app.get("/attachments/{token}/{filename}")
    async def download_case_attachment(token: str, filename: str) -> FileResponse:
        """Serve a case/portal attachment or call recording using a short-lived signed token."""
        resolved = attachment_token_store.resolve_token(
            token,
            case_attachments_dir=resolved_settings.case_attachments_dir,
            recordings_dir=resolved_settings.recordings_dir,
        )
        if resolved is None or resolved.name != filename:
            raise HTTPException(status_code=404, detail="Attachment link expired or not found.")
        return FileResponse(
            path=str(resolved),
            filename=resolved.name,
            headers={
                "Cache-Control": "no-store, private",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; sandbox",
            },
        )

    app.include_router(
        create_voice_router(
            session_manager=session_manager,
            settings=resolved_settings,
            sip_bridge_hub=resolved_hub,
        )
    )
    app.include_router(
        create_sms_webhook_router(
            session_manager=session_manager,
            settings=resolved_settings,
            scheduler=scheduler,
            notifier=notifier,
            mission_runner=mission_runner,
        )
    )
    app.include_router(
        create_inbound_voice_router(
            session_manager=session_manager,
            settings=resolved_settings,
            notifier=notifier,
        )
    )
    oauth_store: OAuthStateStore | None = None
    if oauth_passphrase:
        oauth_store = OAuthStateStore(resolved_settings.mcp_oauth_state_file)
        app.include_router(
            create_oauth_router(
                oauth_store=oauth_store,
                settings=resolved_settings,
                notifier=notifier,
            )
        )

    if resolved_settings.enable_test_loopback_routes:
        app.include_router(create_twilio_loopback_router(settings=resolved_settings))
    app.mount("/", mcp_app)

    if bearer_token or oauth_store is not None:
        parsed_pub = urlparse(resolved_settings.public_base_url.rstrip("/"))
        origin = (
            f"{parsed_pub.scheme}://{parsed_pub.netloc}"
            if parsed_pub.scheme and parsed_pub.netloc
            else resolved_settings.public_base_url.rstrip("/")
        )
        prm_url = (
            f"{origin}/.well-known/oauth-protected-resource" if oauth_store is not None else ""
        )
        app.add_middleware(
            _MCPBearerAuthMiddleware,
            bearer_token=bearer_token,
            oauth_store=oauth_store,
            resource_metadata_url=prm_url,
        )
    elif not resolved_settings.allow_unauthenticated_http:
        raise RuntimeError(
            "Refusing to start HTTP MCP endpoint without an active authentication layer."
        )

    return app


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint supporting `--transport http` (default) and `--transport stdio`."""
    parser = argparse.ArgumentParser(
        prog="unhold",
        description="Multi-channel autonomous customer service seeking agent & MCP server.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--transport",
        choices=["http", "stdio", "sip-bridge"],
        default="http",
        help=(
            "Transport mode: 'http' runs FastAPI + Streamable HTTP MCP; "
            "'stdio' runs stdio MCP; 'sip-bridge' runs the local SIP-to-WS bridge."
        ),
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Bind host for HTTP mode (defaults to Settings.host).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port for HTTP mode (defaults to Settings.port).",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run read-only setup/configuration self-diagnostics and exit.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="With --doctor, skip live network/API probes and run local checks only.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()

    if args.doctor:
        from unhold.doctor import print_doctor_report, run_doctor

        checks = asyncio.run(run_doctor(settings=settings, offline=args.offline))
        raise SystemExit(print_doctor_report(checks))

    if args.transport == "stdio":
        mcp_server = create_mcp_server(
            settings=settings,
            enable_remote_forwarding=bool(settings.unhold_remote_mcp_url),
        )
        mcp_server.run(transport="stdio")
        return

    if args.transport == "sip-bridge":
        client = SipBridgeClient(settings=settings)
        asyncio.run(client.run_forever())
        return

    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=args.host or settings.host,
        port=args.port or settings.port,
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
    )


if __name__ == "__main__":
    main()
