"""Stdio-to-Streamable-HTTP MCP proxy bridge for local Antigravity mcp_config.json."""

import asyncio
import os
import sys

import anyio
import httpx
from mcp.client.streamable_http import streamable_http_client
from mcp.server.stdio import stdio_server


async def run_proxy(remote_url: str, bearer_token: str = "") -> None:
    """Forward JSON-RPC messages bidirectionally between local stdio and remote Streamable HTTP."""
    headers = {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
    async with (
        httpx.AsyncClient(headers=headers, timeout=120.0) as http_client,
        streamable_http_client(remote_url, http_client=http_client) as (remote_read, remote_write),
        stdio_server() as (stdio_read, stdio_write),
    ):

        async def forward_stdio_to_remote() -> None:
            async for message in stdio_read:
                if isinstance(message, Exception):
                    continue
                await remote_write.send(message)

        async def forward_remote_to_stdio() -> None:
            async for message in remote_read:
                if isinstance(message, Exception):
                    continue
                await stdio_write.send(message)

        async with anyio.create_task_group() as tg:
            tg.start_soon(forward_stdio_to_remote)
            tg.start_soon(forward_remote_to_stdio)


def main() -> None:
    """Entrypoint for stdio proxy connecting to the VPS Streamable HTTP MCP server."""
    remote_url = os.environ.get(
        "SERVICE_SEEKER_MCP_URL", "https://your-vps.example.com/service-seeker/mcp"
    )
    bearer_token = os.environ.get("MCP_BEARER_TOKEN", "")
    try:
        asyncio.run(run_proxy(remote_url=remote_url, bearer_token=bearer_token))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
