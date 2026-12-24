"""Zero-dependency async SIP/RTP/RFC2833-to-Twilio-Media-Stream WebSocket bridge.

Runs in two halves:
- `SipBridgeHub` (server-side on remote VPS): accepts the outbound persistent WSS control
  tunnel from the local home host and dispatches `dial`, `dtmf`, and `hangup` commands.
- `SipBridgeClient` + `SipCallSession` (client-side on local host): registers over WSS
  to the remote VPS, places outbound SIP calls via the SIP trunk (`INVITE` -> `407`/`401` MD5
  Digest Auth -> `200 OK` -> `ACK`), and bridges G.711 μ-law (PCMU/8000) RTP + RFC 2833
  `telephone-event` DTMF to Twilio Media Stream WebSocket frames.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import ipaddress
import json
import random
import re
import secrets
import socket
import struct
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import websockets
from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger
from starlette.websockets import WebSocketState

from unhold import __version__
from unhold.config import Settings, get_settings
from unhold.core.models import TERMINAL_STATES, SessionState
from unhold.core.safety import format_sip_dial_string, is_disallowed_ip
from unhold.core.session_manager import ManagedSession, SessionManager, SessionNotFoundError

_DTMF_EVENT_CODES: dict[str, int] = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "*": 10,
    "#": 11,
    "A": 12,
    "B": 13,
    "C": 14,
    "D": 15,
}

_ULAW_SILENCE_20MS = b"\xff" * 160
_AUTH_PARAM_RE = re.compile(r'([a-zA-Z0-9_-]+)\s*=\s*(?:"([^"]*)"|([^,\s]*))')


@dataclass
class SipMessage:
    """Parsed SIP request or response."""

    is_response: bool
    status_code: int = 0
    reason: str = ""
    method: str = ""
    request_uri: str = ""
    headers: dict[str, list[str]] = field(default_factory=dict)
    body: str = ""

    def header(self, name: str, default: str = "") -> str:
        """Return the first value for a header name (case-insensitive)."""
        vals = self.headers.get(name.lower())
        return vals[0] if vals else default

    def all_headers(self, name: str) -> list[str]:
        """Return all values for a header name (case-insensitive)."""
        return list(self.headers.get(name.lower(), ()))


def parse_sip_message(raw: bytes) -> SipMessage:
    """Parse a raw UDP SIP datagram into a SipMessage."""
    text = raw.decode("utf-8", errors="replace")
    head, _, body = text.partition("\r\n\r\n")
    if not body and "\n\n" in text:
        head, _, body = text.partition("\n\n")
    lines = [ln for ln in head.replace("\r\n", "\n").split("\n") if ln]
    if not lines:
        return SipMessage(is_response=False)

    start = lines[0]
    headers: dict[str, list[str]] = {}
    for ln in lines[1:]:
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        headers.setdefault(k.strip().lower(), []).append(v.strip())

    # Map compact SIP header names to full lowercase names
    compact_map = {
        "v": "via",
        "f": "from",
        "t": "to",
        "i": "call-id",
        "m": "contact",
        "c": "content-type",
        "l": "content-length",
    }
    for short_k, full_k in compact_map.items():
        if short_k in headers and full_k not in headers:
            headers[full_k] = headers[short_k]

    if start.upper().startswith("SIP/2.0"):
        parts = start.split(" ", 2)
        code = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        reason = parts[2] if len(parts) > 2 else ""
        return SipMessage(
            is_response=True,
            status_code=code,
            reason=reason,
            headers=headers,
            body=body,
        )

    parts = start.split(" ", 2)
    method = parts[0].upper() if parts else ""
    req_uri = parts[1] if len(parts) > 1 else ""
    return SipMessage(
        is_response=False,
        method=method,
        request_uri=req_uri,
        headers=headers,
        body=body,
    )


def parse_auth_challenge(header_val: str) -> dict[str, str]:
    """Parse a SIP `Proxy-Authenticate` or `WWW-Authenticate` Digest challenge header."""
    cleaned = header_val.strip()
    if cleaned.lower().startswith("digest "):
        cleaned = cleaned[7:]
    result: dict[str, str] = {}
    for match in _AUTH_PARAM_RE.finditer(cleaned):
        key = match.group(1).lower()
        val = match.group(2) if match.group(2) is not None else match.group(3)
        result[key] = val
    return result


def build_digest_auth_header(
    *,
    username: str,
    password: str,
    method: str,
    uri: str,
    challenge: dict[str, str],
    nc: str = "00000001",
    cnonce: str | None = None,
) -> str:
    """Compute an RFC 2617/7616 Digest `Proxy-Authorization` / `Authorization` header value."""
    realm = challenge.get("realm", "")
    nonce = challenge.get("nonce", "")
    qop_raw = challenge.get("qop", "")
    opaque = challenge.get("opaque", "")
    algorithm = challenge.get("algorithm", "MD5")

    alg_norm = algorithm.strip().upper()
    if alg_norm in ("MD5", "MD5-SESS"):
        hash_fn = hashlib.md5
    elif alg_norm in ("SHA-256", "SHA-256-SESS"):
        hash_fn = hashlib.sha256
    else:
        raise ValueError(f"Unsupported SIP Digest algorithm: {algorithm!r}")

    is_sess = alg_norm.endswith("-SESS")
    qop_options = [opt.strip().lower() for opt in qop_raw.split(",") if opt.strip()]
    use_qop_auth = "auth" in qop_options
    resolved_cnonce = (cnonce or secrets.token_hex(8)) if (use_qop_auth or is_sess) else ""

    ha1_base = hash_fn(f"{username}:{realm}:{password}".encode()).hexdigest()
    ha1 = (
        hash_fn(f"{ha1_base}:{nonce}:{resolved_cnonce}".encode()).hexdigest()
        if is_sess
        else ha1_base
    )
    ha2 = hash_fn(f"{method}:{uri}".encode()).hexdigest()

    if use_qop_auth:
        response = hash_fn(f"{ha1}:{nonce}:{nc}:{resolved_cnonce}:auth:{ha2}".encode()).hexdigest()
        parts = [
            f'Digest username="{username}"',
            f'realm="{realm}"',
            f'nonce="{nonce}"',
            f'uri="{uri}"',
            f'response="{response}"',
            f"algorithm={algorithm}",
            "qop=auth",
            f"nc={nc}",
            f'cnonce="{resolved_cnonce}"',
        ]
    else:
        response = hash_fn(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
        parts = [
            f'Digest username="{username}"',
            f'realm="{realm}"',
            f'nonce="{nonce}"',
            f'uri="{uri}"',
            f'response="{response}"',
            f"algorithm={algorithm}",
        ]
        if is_sess:
            parts.append(f'cnonce="{resolved_cnonce}"')

    if opaque:
        parts.append(f'opaque="{opaque}"')

    return ", ".join(parts)


def sdp_supports_pcmu(sdp: str) -> bool:
    """Return True if an SDP body advertises RTP payload type 0 (PCMU) in an audio media line."""
    for raw_line in sdp.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if line.startswith("m=audio "):
            parts = line.split()
            if len(parts) >= 4 and "0" in parts[3:]:
                return True
    return False


def parse_sdp_remote_rtp(sdp: str) -> tuple[str, int, int]:
    """Extract `(remote_ip, remote_port, telephone_event_pt)` from an SDP answer/early-media body."""
    session_ip = ""
    audio_ip = ""
    audio_port = 0
    dtmf_pt = 101
    in_audio = False

    for raw_line in sdp.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("m="):
            in_audio = line.startswith("m=audio ")
            if in_audio:
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    audio_port = int(parts[1])
        elif line.startswith("c=IN IP4 "):
            ip_part = line[9:].strip().split("/")[0]
            if in_audio:
                audio_ip = ip_part
            else:
                session_ip = ip_part
        elif in_audio and line.startswith("a=rtpmap:"):
            # e.g. a=rtpmap:101 telephone-event/8000
            rest = line[9:].strip()
            parts = rest.split()
            if len(parts) >= 2 and parts[0].isdigit() and "telephone-event" in parts[1].lower():
                dtmf_pt = int(parts[0])

    remote_ip = audio_ip or session_ip
    if not remote_ip or audio_port <= 0:
        raise ValueError(f"Could not parse remote RTP endpoint from SDP: {sdp!r}")
    return remote_ip, audio_port, dtmf_pt


def extract_uri_from_header(header_val: str) -> str:
    """Extract the `sip:...` URI from a SIP Contact/From/To/Route header."""
    m = re.search(r"<(sips?:[^>]+)>", header_val, re.IGNORECASE)
    if m:
        return m.group(1)
    m2 = re.search(r"(sips?:[^\s;>]+)", header_val, re.IGNORECASE)
    return m2.group(1) if m2 else header_val.strip()


def extract_tag_from_header(header_val: str) -> str:
    """Extract the `;tag=...` parameter from a SIP From or To header."""
    m = re.search(r";\s*tag=([^;\s>]+)", header_val, re.IGNORECASE)
    return m.group(1) if m else ""


def build_sdp_offer(
    local_ip: str,
    local_rtp_port: int,
    session_id_int: int | None = None,
    *,
    session_version: int | None = None,
    direction: str = "sendrecv",
) -> str:
    """Build an SDP offer/answer supporting PCMU/8000 (PT 0) and RFC 2833 telephone-event (PT 101)."""
    sid = session_id_int if session_id_int is not None else int(time.time())
    ver = session_version if session_version is not None else sid
    lines = [
        "v=0",
        f"o=unhold {sid} {ver} IN IP4 {local_ip}",
        "s=Unhold",
        f"c=IN IP4 {local_ip}",
        "t=0 0",
        f"m=audio {local_rtp_port} RTP/AVP 0 101",
        "a=rtpmap:0 PCMU/8000",
        "a=rtpmap:101 telephone-event/8000",
        "a=fmtp:101 0-16",
        "a=ptime:20",
        f"a={direction}",
    ]
    return "\r\n".join(lines) + "\r\n"


def _sdp_answer_direction(offer_sdp: str) -> str:
    """Map an incoming SDP offer's media direction attribute to its RFC 3264 answer direction."""
    for raw_line in offer_sdp.splitlines():
        line = raw_line.strip().lower()
        if line == "a=sendonly":
            return "recvonly"
        if line == "a=inactive":
            return "inactive"
        if line == "a=recvonly":
            return "sendonly"
        if line == "a=sendrecv":
            return "sendrecv"
    return "sendrecv"


def strip_rtp_header(packet: bytes) -> tuple[int, bytes] | None:
    """Strip the RTP header (including CSRC/extension/padding) and return `(payload_type, payload)`."""
    if len(packet) < 12:
        return None
    v_p_x_cc = packet[0]
    version = (v_p_x_cc >> 6) & 0x03
    if version != 2:
        return None
    has_pad = bool(v_p_x_cc & 0x20)
    has_ext = bool(v_p_x_cc & 0x10)
    cc = v_p_x_cc & 0x0F
    pt = packet[1] & 0x7F

    offset = 12 + 4 * cc
    if len(packet) < offset:
        return None

    if has_ext:
        if len(packet) < offset + 4:
            return None
        ext_words = struct.unpack("!H", packet[offset + 2 : offset + 4])[0]
        offset += 4 + 4 * ext_words
        if len(packet) < offset:
            return None

    end = len(packet)
    if has_pad and end > offset:
        pad_len = packet[-1]
        if pad_len <= end - offset:
            end -= pad_len

    return pt, packet[offset:end]


def build_rtp_packet(
    *,
    payload_type: int,
    seq: int,
    timestamp: int,
    ssrc: int,
    payload: bytes,
    marker: bool = False,
) -> bytes:
    """Pack a 12-byte RTP v2 header and payload."""
    b0 = 0x80  # V=2, P=0, X=0, CC=0
    b1 = (0x80 if marker else 0x00) | (payload_type & 0x7F)
    header = struct.pack("!BBHII", b0, b1, seq & 0xFFFF, timestamp & 0xFFFFFFFF, ssrc & 0xFFFFFFFF)
    return header + payload


def build_rfc2833_dtmf_packets(
    digit: str,
    *,
    start_seq: int,
    timestamp: int,
    ssrc: int,
    payload_type: int = 101,
    duration_steps: int = 8,
    end_repeats: int = 3,
    volume: int = 10,
) -> list[bytes]:
    """Generate RFC 2833 / RFC 4733 RTP `telephone-event` packets for a single DTMF digit.

    Produces `duration_steps` active packets (incrementing duration by 160 samples / 20ms each,
    marker bit set on the first packet) followed by `end_repeats` end packets with the E-bit set.
    All packets for a single digit share the same RTP timestamp.
    """
    code = _DTMF_EVENT_CODES.get(digit.upper())
    if code is None:
        raise ValueError(f"Unsupported RFC 2833 DTMF digit: {digit!r}")

    packets: list[bytes] = []
    seq = start_seq
    vol_byte = volume & 0x3F

    for step in range(1, duration_steps + 1):
        duration = 160 * step
        payload = struct.pack("!BBH", code, vol_byte, duration)
        packets.append(
            build_rtp_packet(
                payload_type=payload_type,
                seq=seq,
                timestamp=timestamp,
                ssrc=ssrc,
                payload=payload,
                marker=(step == 1),
            )
        )
        seq = (seq + 1) & 0xFFFF

    final_duration = 160 * duration_steps
    end_vol_byte = 0x80 | vol_byte  # E=1, R=0, volume
    end_payload = struct.pack("!BBH", code, end_vol_byte, final_duration)
    for _ in range(end_repeats):
        packets.append(
            build_rtp_packet(
                payload_type=payload_type,
                seq=seq,
                timestamp=timestamp,
                ssrc=ssrc,
                payload=end_payload,
                marker=False,
            )
        )
        seq = (seq + 1) & 0xFFFF

    return packets


def _resolve_sip_peer_ips(remote_host: str, remote_port: int) -> tuple[str, str, set[str]]:
    """Resolve all IPv4 addresses for `remote_host` and determine our outbound local IP."""
    infos = socket.getaddrinfo(remote_host, remote_port, socket.AF_INET, socket.SOCK_DGRAM)
    allowed_ips = {str(info[4][0]) for info in infos if info[4]}
    remote_ip = str(infos[0][4][0])
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((remote_ip, remote_port))
        local_ip = str(sock.getsockname()[0])
    finally:
        sock.close()
    return local_ip, remote_ip, allowed_ips


def _detect_local_ip(remote_host: str, remote_port: int) -> tuple[str, str]:
    """Resolve `remote_host` to an IPv4 address and determine our outbound local IP."""
    local_ip, remote_ip, _ = _resolve_sip_peer_ips(remote_host, remote_port)
    return local_ip, remote_ip


def _extract_public_ipv4_dest(uri: str) -> tuple[str, int] | None:
    """Extract `(ip, port)` from a `sip:` URI only when host is a public IPv4 literal."""
    extracted = extract_uri_from_header(uri)
    m = re.match(r"^sips?:(?:[^@;>]+@)?([^:;>]+)(?::(\d+))?", extracted, re.IGNORECASE)
    if not m:
        return None
    host = m.group(1).strip()
    port = int(m.group(2)) if m.group(2) else 5060
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        return None
    if ip_obj.version != 4 or is_disallowed_ip(host):
        return None
    return host, port


def _parse_cseq_header(header_val: str) -> tuple[int, str]:
    parts = header_val.strip().split(None, 1)
    num = int(parts[0]) if parts and parts[0].isdigit() else 0
    method = parts[1].strip().upper() if len(parts) > 1 else ""
    return num, method


class _UDPQueueProtocol(asyncio.DatagramProtocol):
    """Asyncio DatagramProtocol that pushes received `(data, addr)` tuples into an asyncio.Queue."""

    def __init__(self, queue: asyncio.Queue[tuple[bytes, tuple[str, int]]]) -> None:
        self._queue = queue
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            self._queue.put_nowait((data, addr))
        except asyncio.QueueFull:
            pass


class InProcessServerWebSocket:
    """FastAPI/Starlette-compatible server-side WebSocket backed by in-process asyncio queues.

    Compatible with Pipecat's `FastAPIWebsocketTransport` (`FastAPIWebsocketClient` and
    `_WebSocketMessageIterator`) with zero network sockets or ephemeral ports.
    """

    def __init__(
        self,
        c2s: asyncio.Queue[str | bytes | None],
        s2c: asyncio.Queue[str | bytes | None],
    ) -> None:
        self._c2s = c2s
        self._s2c = s2c
        self.client_state: WebSocketState = WebSocketState.CONNECTED
        self.application_state: WebSocketState = WebSocketState.CONNECTED

    async def accept(self) -> None:
        """Mark both sides of the in-process WebSocket as connected."""
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED

    async def receive(self) -> dict[str, Any]:
        """Receive an ASGI-style WebSocket event dict from the client queue."""
        if self.client_state == WebSocketState.DISCONNECTED:
            return {"type": "websocket.disconnect", "code": 1000}
        item = await self._c2s.get()
        if item is None:
            self.client_state = WebSocketState.DISCONNECTED
            return {"type": "websocket.disconnect", "code": 1000}
        if isinstance(item, bytes):
            return {"type": "websocket.receive", "bytes": item}
        return {"type": "websocket.receive", "text": item}

    async def receive_text(self) -> str:
        """Receive the next text frame or raise WebSocketDisconnect on close."""
        msg = await self.receive()
        if msg["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(code=int(msg.get("code", 1000)))
        return str(msg.get("text", ""))

    async def iter_text(self) -> AsyncIterator[str]:
        """Yield text frames until the client disconnects."""
        while True:
            msg = await self.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "text" in msg and msg["text"] is not None:
                yield str(msg["text"])

    async def send_text(self, data: str) -> None:
        """Send a text frame to the in-process client."""
        if (
            self.application_state != WebSocketState.CONNECTED
            or self.client_state != WebSocketState.CONNECTED
        ):
            return
        await self._s2c.put(data)

    async def send_bytes(self, data: bytes) -> None:
        """Send a binary frame to the in-process client."""
        if (
            self.application_state != WebSocketState.CONNECTED
            or self.client_state != WebSocketState.CONNECTED
        ):
            return
        await self._s2c.put(data)

    async def close(self, code: int = 1000) -> None:
        """Close the server side and notify the in-process client."""
        _ = code
        if self.application_state != WebSocketState.DISCONNECTED:
            self.application_state = WebSocketState.DISCONNECTED
            self.client_state = WebSocketState.DISCONNECTED
            await self._s2c.put(None)
            await self._c2s.put(None)


class InProcessClientWebSocket:
    """`websockets`-compatible client-side WebSocket paired with `InProcessServerWebSocket`."""

    def __init__(
        self,
        c2s: asyncio.Queue[str | bytes | None],
        s2c: asyncio.Queue[str | bytes | None],
    ) -> None:
        self._c2s = c2s
        self._s2c = s2c
        self._closed = False

    async def __aenter__(self) -> InProcessClientWebSocket:
        return self

    async def __aexit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        await self.close()

    async def send(self, data: str | bytes) -> None:
        """Send a text or binary frame to the in-process server."""
        if self._closed:
            return
        await self._c2s.put(data)

    def __aiter__(self) -> InProcessClientWebSocket:
        return self

    async def __anext__(self) -> str | bytes:
        if self._closed:
            raise StopAsyncIteration
        item = await self._s2c.get()
        if item is None:
            self._closed = True
            raise StopAsyncIteration
        return item

    async def close(self) -> None:
        """Close the client side and signal disconnect to the server."""
        if not self._closed:
            self._closed = True
            await self._c2s.put(None)
            await self._s2c.put(None)


class InProcessWebSocketPair:
    """Linked in-process client/server WebSocket pair for zero-socket local SIP <-> Pipecat."""

    def __init__(self) -> None:
        c2s: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        s2c: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.server = InProcessServerWebSocket(c2s=c2s, s2c=s2c)
        self.client = InProcessClientWebSocket(c2s=c2s, s2c=s2c)


def extract_via_nat_address(via_header: str) -> tuple[str, int]:
    """Parse RFC 3581 `received=<ip>` and `rport=<port>` NAT mapping from a SIP Via header."""
    ip_str = ""
    port = 0
    m_ip = re.search(r";\s*received=([0-9a-fA-F:.]+)", via_header or "", re.IGNORECASE)
    if m_ip:
        cand = m_ip.group(1).strip()
        try:
            ip_str = str(ipaddress.ip_address(cand))
        except ValueError:
            ip_str = ""
    m_port = re.search(r";\s*rport=(\d+)", via_header or "", re.IGNORECASE)
    if m_port:
        try:
            cand_port = int(m_port.group(1))
            if 1 <= cand_port <= 65535:
                port = cand_port
        except ValueError:
            port = 0
    return ip_str, port


def apply_sip_call_status(session: ManagedSession, call_status: str, detail: str = "") -> None:
    """Apply a SIP call lifecycle status update to a ManagedSession."""
    normalized_status = call_status.lower()
    session.record_action("sip_call_status", f"status={normalized_status} ({detail})")

    if session.status.state not in TERMINAL_STATES:
        if normalized_status in ("busy", "no-answer", "failed"):
            session.status.error_message = f"SIP call failed: {detail or normalized_status}"
            session.set_state(
                SessionState.FAILED,
                detail=f"SIP {normalized_status}: {detail}",
            )
        elif normalized_status == "completed":
            if session.status.outcome_summary:
                session.set_state(
                    SessionState.RESOLVED,
                    detail="SIP call completed with outcome summary",
                )
            elif session.driver_context.get("pipeline_task") is not None and (
                session.status.transcript
            ):
                # Defer terminal classification to run_voice_pipeline's finally block so
                # summarize_voice_call() can classify a completed conversation before
                # failure notifications fire.
                session.driver_context["remote_hangup_detail"] = (
                    detail or "Remote party ended the SIP call before resolution was confirmed"
                )
            else:
                if not session.status.error_message:
                    session.status.error_message = (
                        detail or "Remote party ended the SIP call before resolution was confirmed"
                    )
                session.set_state(
                    SessionState.FAILED,
                    detail=detail
                    or "Remote party ended the SIP call before resolution was confirmed",
                )


class SipCallSession:
    """Manages a single outbound SIP/RTP call bridged to a Twilio Media Stream WebSocket."""

    # Keep NAT UDP pinhole open for in-dialog SIP BYE/re-INVITE from carrier SBCs
    SIP_KEEPALIVE_INTERVAL_SECS: float = 20.0
    # Fallback liveness probe when inbound RTP stops completely (e.g. lost BYE)
    RTP_INACTIVITY_PROBE_SECS: float = 12.0
    RTP_LIVENESS_TIMEOUT_SECS: float = 4.0
    RTP_LIVENESS_COOLDOWN_SECS: float = 15.0

    def __init__(
        self,
        *,
        session_id: str,
        target: str,
        ws_url: str = "",
        ws_token: str = "",
        call_sid: str,
        settings: Settings,
        status_callback: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        media_ws: Any | None = None,
        ring_timeout_secs: float = 60.0,
    ) -> None:
        self.session_id = session_id
        self.target = target
        self.ws_url = ws_url
        self.ws_token = ws_token
        self.call_sid = call_sid
        self.stream_sid = f"MZ_SIP_{secrets.token_hex(12)}"
        self._settings = settings
        self._status_callback = status_callback
        self._media_ws = media_ws
        self._ring_timeout_secs = ring_timeout_secs

        self._dial_digits = format_sip_dial_string(
            target,
            dial_format=settings.sip_dial_format,
            sip_registrar=settings.sip_registrar,
            sip_caller_id=settings.sip_caller_id,
            default_region=settings.default_region,
        )
        self._sip_call_id = f"{secrets.token_hex(12)}@unhold"
        self._from_tag = secrets.token_hex(6)
        self._to_tag = ""
        self._remote_contact_uri = ""
        self._route_set: list[str] = []
        self._cseq = 1
        self._invite_cseq = 1
        self._local_ip = ""
        self._public_sip_ip = ""
        self._public_sip_port = 0
        self._remote_sip_ip = ""
        self._allowed_sip_ips: set[str] = set()
        self._dialog_dest: tuple[str, int] | None = None
        self._local_sip_port = 0
        self._local_rtp_port = 0
        self._remote_rtp_addr: tuple[str, int] | None = None
        self._dtmf_pt = 101

        self._sip_queue: asyncio.Queue[tuple[bytes, tuple[str, int]]] = asyncio.Queue(maxsize=256)
        self._rtp_queue: asyncio.Queue[tuple[bytes, tuple[str, int]]] = asyncio.Queue(maxsize=512)
        self._sip_transport: asyncio.DatagramTransport | None = None
        self._rtp_transport: asyncio.DatagramTransport | None = None

        self._outbound_audio: deque[bytes] = deque(maxlen=3000)
        self._dtmf_queue: asyncio.Queue[str] = asyncio.Queue()
        self._stop_event = asyncio.Event()
        self._hangup_requested = asyncio.Event()
        self._hangup_done = asyncio.Event()
        self._running = False
        self._answered = False
        self._media_started = False
        self._media_task: asyncio.Task[None] | None = None
        self._last_invite_branch = ""
        self._last_invite_uri = f"sip:{self._dial_digits}@{self._settings.sip_registrar}"
        self._rtp_ssrc = random.getrandbits(32)
        self._rtp_seq = random.getrandbits(16)
        self._rtp_ts = random.getrandbits(32)
        self._sdp_session_id = int(time.time())
        self._sdp_version = self._sdp_session_id
        self._answered_at: float = 0.0
        self._last_sip_keepalive_at: float = 0.0
        self._last_rtp_rx_at: float = 0.0
        self._rtp_hold_inactive: bool = False
        self._liveness_probe_cseq: int | None = None
        self._liveness_probe_sent_at: float = 0.0
        self._liveness_probe_cooldown_until: float = 0.0

    async def _emit_status(self, status: str, detail: str = "") -> None:
        if self._status_callback is not None:
            try:
                await self._status_callback(
                    {
                        "type": "call_status",
                        "session_id": self.session_id,
                        "call_sid": self.call_sid,
                        "status": status,
                        "detail": detail,
                    }
                )
            except Exception as exc:
                logger.warning(f"[SIP {self.session_id}] Failed to emit status {status}: {exc}")

    def _from_header(self) -> str:
        user = self._settings.sip_username
        host = self._settings.sip_registrar
        if self._settings.sip_caller_id:
            return f'"{self._settings.sip_caller_id}" <sip:{user}@{host}>;tag={self._from_tag}'
        return f"<sip:{user}@{host}>;tag={self._from_tag}"

    def _to_header(self) -> str:
        base = f"<sip:{self._dial_digits}@{self._settings.sip_registrar}>"
        if self._to_tag:
            return f"{base};tag={self._to_tag}"
        return base

    def _learn_nat_contact(self, via_header: str) -> None:
        """Update advertised Contact IP:port from SBC Via received=/rport= parameters."""
        pub_ip, pub_port = extract_via_nat_address(via_header)
        changed = False
        if pub_ip and pub_ip != self._public_sip_ip:
            self._public_sip_ip = pub_ip
            changed = True
        if pub_port and pub_port != self._public_sip_port:
            self._public_sip_port = pub_port
            changed = True
        if changed:
            logger.info(
                f"[SIP {self.session_id}] Learned NAT Contact "
                f"{self._public_sip_ip or self._local_ip}:"
                f"{self._public_sip_port or self._local_sip_port} from Via"
            )

    def _contact_header(self) -> str:
        ip = self._public_sip_ip or self._local_ip
        port = self._public_sip_port or self._local_sip_port
        host = f"[{ip}]" if ":" in ip and not ip.startswith("[") else ip
        return f"<sip:{self._settings.sip_username}@{host}:{port}>"

    def _send_sip(self, raw_text: str, dest: tuple[str, int] | None = None) -> None:
        if self._sip_transport is None:
            return
        self._sip_transport.sendto(
            raw_text.encode("utf-8"),
            dest or (self._remote_sip_ip, self._settings.sip_port),
        )

    def _build_invite(
        self,
        *,
        cseq: int,
        branch: str,
        auth_header_name: str = "",
        auth_header_value: str = "",
    ) -> str:
        sdp = build_sdp_offer(
            self._local_ip,
            self._local_rtp_port,
            self._sdp_session_id,
            session_version=self._sdp_version,
        )
        uri = self._last_invite_uri
        lines = [
            f"INVITE {uri} SIP/2.0",
            f"Via: SIP/2.0/UDP {self._local_ip}:{self._local_sip_port};branch={branch};rport",
            "Max-Forwards: 70",
            f"From: {self._from_header()}",
            f"To: <{uri}>",
            f"Call-ID: {self._sip_call_id}",
            f"CSeq: {cseq} INVITE",
            f"Contact: {self._contact_header()}",
            "Allow: INVITE, ACK, CANCEL, BYE, OPTIONS, UPDATE",
            f"User-Agent: Unhold-SIPBridge/{__version__}",
        ]
        if auth_header_name and auth_header_value:
            lines.append(f"{auth_header_name}: {auth_header_value}")
        lines.extend(
            [
                "Content-Type: application/sdp",
                f"Content-Length: {len(sdp.encode('utf-8'))}",
                "",
                sdp,
            ]
        )
        return "\r\n".join(lines)

    def _build_ack(
        self,
        *,
        cseq: int,
        branch: str,
        request_uri: str,
        to_header: str,
        routes: list[str] | None = None,
    ) -> str:
        lines = [
            f"ACK {request_uri} SIP/2.0",
            f"Via: SIP/2.0/UDP {self._local_ip}:{self._local_sip_port};branch={branch};rport",
            "Max-Forwards: 70",
            f"From: {self._from_header()}",
            f"To: {to_header}",
            f"Call-ID: {self._sip_call_id}",
            f"CSeq: {cseq} ACK",
        ]
        for route in routes or []:
            lines.append(f"Route: {route}")
        lines.extend(["Content-Length: 0", "", ""])
        return "\r\n".join(lines)

    def _build_bye(self) -> str:
        self._cseq += 1
        branch = f"z9hG4bK{secrets.token_hex(8)}"
        request_uri = self._remote_contact_uri or self._last_invite_uri
        lines = [
            f"BYE {request_uri} SIP/2.0",
            f"Via: SIP/2.0/UDP {self._local_ip}:{self._local_sip_port};branch={branch};rport",
            "Max-Forwards: 70",
            f"From: {self._from_header()}",
            f"To: {self._to_header()}",
            f"Call-ID: {self._sip_call_id}",
            f"CSeq: {self._cseq} BYE",
        ]
        for route in self._route_set:
            lines.append(f"Route: {route}")
        lines.extend(["Content-Length: 0", "", ""])
        return "\r\n".join(lines)

    def _build_options(self) -> str:
        self._cseq += 1
        branch = f"z9hG4bK{secrets.token_hex(8)}"
        request_uri = self._remote_contact_uri or self._last_invite_uri
        lines = [
            f"OPTIONS {request_uri} SIP/2.0",
            f"Via: SIP/2.0/UDP {self._local_ip}:{self._local_sip_port};branch={branch};rport",
            "Max-Forwards: 70",
            f"From: {self._from_header()}",
            f"To: {self._to_header()}",
            f"Call-ID: {self._sip_call_id}",
            f"CSeq: {self._cseq} OPTIONS",
            f"Contact: {self._contact_header()}",
        ]
        for route in self._route_set:
            lines.append(f"Route: {route}")
        lines.extend(["Content-Length: 0", "", ""])
        return "\r\n".join(lines)

    def _build_cancel(self) -> str:
        lines = [
            f"CANCEL {self._last_invite_uri} SIP/2.0",
            f"Via: SIP/2.0/UDP {self._local_ip}:{self._local_sip_port};branch={self._last_invite_branch};rport",
            "Max-Forwards: 70",
            f"From: {self._from_header()}",
            f"To: <{self._last_invite_uri}>",
            f"Call-ID: {self._sip_call_id}",
            f"CSeq: {self._cseq} CANCEL",
            "Content-Length: 0",
            "",
            "",
        ]
        return "\r\n".join(lines)

    def _build_200_ok_for_request(self, req: SipMessage, *, sdp: str = "") -> str:
        lines = ["SIP/2.0 200 OK"]
        for via in req.all_headers("via"):
            lines.append(f"Via: {via}")
        lines.extend(
            [
                f"From: {req.header('from')}",
                f"To: {req.header('to')}",
                f"Call-ID: {req.header('call-id')}",
                f"CSeq: {req.header('cseq')}",
                f"Contact: {self._contact_header()}",
            ]
        )
        session_expires = req.header("session-expires")
        if session_expires:
            # Keep refresher=uac so the remote carrier/PBX remains responsible for refreshes.
            normalized_se = re.sub(
                r"refresher\s*=\s*uas", "refresher=uac", session_expires, flags=re.IGNORECASE
            )
            lines.append(f"Session-Expires: {normalized_se}")
        if sdp:
            lines.extend(
                [
                    "Content-Type: application/sdp",
                    f"Content-Length: {len(sdp.encode('utf-8'))}",
                    "",
                    sdp,
                ]
            )
        else:
            lines.extend(["Content-Length: 0", "", ""])
        return "\r\n".join(lines)

    def _handle_in_dialog_refresh(self, msg: SipMessage, addr: tuple[str, int]) -> None:
        """Respond 200 OK to in-dialog re-INVITE / UPDATE session refreshes and RTP updates."""
        answer_dir = "sendrecv"
        if msg.body:
            answer_dir = _sdp_answer_direction(msg.body)
            # If the remote explicitly placed the stream on hold (no remote RTP expected),
            # pause RTP-inactivity probing until media resumes.
            was_inactive = self._rtp_hold_inactive
            self._rtp_hold_inactive = answer_dir in ("inactive", "sendonly")
            if was_inactive and not self._rtp_hold_inactive:
                self._last_rtp_rx_at = time.monotonic()
            try:
                rtp_ip, rtp_port, dtmf_pt = parse_sdp_remote_rtp(msg.body)
                if rtp_ip and rtp_ip != "0.0.0.0" and rtp_port > 0:
                    new_addr = (rtp_ip, rtp_port)
                    if new_addr != self._remote_rtp_addr:
                        logger.info(
                            f"[SIP {self.session_id}] In-dialog {msg.method} updated "
                            f"remote RTP -> {rtp_ip}:{rtp_port} (dtmf_pt={dtmf_pt})"
                        )
                    self._remote_rtp_addr = new_addr
                    self._dtmf_pt = dtmf_pt
            except ValueError as exc:
                logger.warning(
                    f"[SIP {self.session_id}] Ignoring unparseable SDP in {msg.method}: {exc}"
                )
        reply_sdp = ""
        if msg.method == "INVITE" or bool(msg.body):
            self._sdp_version += 1
            reply_sdp = build_sdp_offer(
                self._local_ip,
                self._local_rtp_port,
                self._sdp_session_id,
                session_version=self._sdp_version,
                direction=answer_dir,
            )
        logger.info(
            f"[SIP {self.session_id}] Replying 200 OK to in-dialog {msg.method} (dir={answer_dir})"
        )
        self._send_sip(self._build_200_ok_for_request(msg, sdp=reply_sdp), dest=addr)

    async def send_dtmf(self, digits: str) -> None:
        """Queue RFC 2833 DTMF digits for transmission on this active SIP call."""
        logger.info(f"[SIP {self.session_id}] Queuing RFC 2833 DTMF: {digits!r}")
        await self._dtmf_queue.put(digits)

    async def hangup(self) -> None:
        """Terminate the SIP call cleanly with BYE (if answered) or CANCEL (if ringing)."""
        if self._stop_event.is_set() or self._hangup_requested.is_set():
            return
        logger.info(f"[SIP {self.session_id}] Local hangup requested (answered={self._answered})")
        self._hangup_requested.set()
        if not self._running:
            if self._sip_transport is not None:
                if self._answered:
                    self._send_sip(self._build_bye(), dest=self._dialog_dest)
                else:
                    self._send_sip(self._build_cancel())
            self._stop_event.set()
            self._hangup_done.set()
            return

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._hangup_done.wait(), timeout=2.5)
        self._stop_event.set()

    def _is_valid_sip_datagram(self, raw: bytes, addr: tuple[str, int]) -> SipMessage | None:
        if not raw.strip():
            # Ignore RFC 5626 CRLF keepalive pongs
            return None
        if self._allowed_sip_ips and addr[0] not in self._allowed_sip_ips:
            logger.debug(f"[SIP {self.session_id}] Ignoring packet from untrusted peer {addr[0]}")
            return None
        msg = parse_sip_message(raw)
        if msg.header("call-id") != self._sip_call_id:
            logger.debug(
                f"[SIP {self.session_id}] Ignoring packet with mismatched Call-ID {msg.header('call-id')!r}"
            )
            return None
        return msg

    async def _send_bye_with_retry(self) -> None:
        bye_pkt = self._build_bye()
        for _ in range(3):
            self._send_sip(bye_pkt, dest=self._dialog_dest)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                remaining = max(0.01, deadline - time.monotonic())
                try:
                    raw, addr = await asyncio.wait_for(self._sip_queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                msg = self._is_valid_sip_datagram(raw, addr)
                if msg is None:
                    continue
                if not msg.is_response and msg.method == "BYE":
                    self._send_sip(self._build_200_ok_for_request(msg), dest=addr)
                    return
                if msg.is_response:
                    _, resp_method = _parse_cseq_header(msg.header("cseq"))
                    if resp_method == "BYE" and msg.status_code in (200, 481):
                        return

    async def _send_cancel_with_retry(self) -> None:
        cancel_pkt = self._build_cancel()
        got_cancel_ok = False
        for _ in range(3):
            if not got_cancel_ok:
                self._send_sip(cancel_pkt)
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                remaining = max(0.01, deadline - time.monotonic())
                try:
                    raw, addr = await asyncio.wait_for(self._sip_queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                msg = self._is_valid_sip_datagram(raw, addr)
                if msg is None or not msg.is_response:
                    continue
                resp_cseq, resp_method = _parse_cseq_header(msg.header("cseq"))
                if resp_method == "CANCEL" and msg.status_code == 200:
                    got_cancel_ok = True
                elif (
                    resp_method == "INVITE"
                    and resp_cseq == self._invite_cseq
                    and msg.status_code == 487
                ):
                    ack_pkt = self._build_ack(
                        cseq=self._invite_cseq,
                        branch=self._last_invite_branch,
                        request_uri=self._last_invite_uri,
                        to_header=msg.header("to") or f"<{self._last_invite_uri}>",
                    )
                    self._send_sip(ack_pkt)
                    return
            if got_cancel_ok:
                return

    async def _execute_graceful_hangup(self) -> None:
        try:
            if self._answered:
                await self._send_bye_with_retry()
            else:
                await self._send_cancel_with_retry()
        finally:
            self._stop_event.set()
            self._hangup_done.set()

    def _punch_nat_rtp(self) -> None:
        if self._rtp_transport is not None and self._remote_rtp_addr is not None:
            for _ in range(5):
                pkt = build_rtp_packet(
                    payload_type=0,
                    seq=self._rtp_seq,
                    timestamp=self._rtp_ts,
                    ssrc=self._rtp_ssrc,
                    payload=_ULAW_SILENCE_20MS,
                )
                self._rtp_transport.sendto(pkt, self._remote_rtp_addr)
                self._rtp_seq = (self._rtp_seq + 1) & 0xFFFF
                self._rtp_ts = (self._rtp_ts + 160) & 0xFFFFFFFF

    async def run(self) -> None:
        """Execute the full SIP call lifecycle and RTP <-> WebSocket media bridge."""
        loop = asyncio.get_running_loop()
        self._running = True
        try:
            self._local_ip, self._remote_sip_ip, self._allowed_sip_ips = await asyncio.to_thread(
                _resolve_sip_peer_ips,
                self._settings.sip_registrar,
                self._settings.sip_port,
            )
            self._sip_transport, _ = await loop.create_datagram_endpoint(
                lambda: _UDPQueueProtocol(self._sip_queue),
                local_addr=("0.0.0.0", 0),
            )
            self._rtp_transport, _ = await loop.create_datagram_endpoint(
                lambda: _UDPQueueProtocol(self._rtp_queue),
                local_addr=("0.0.0.0", 0),
            )
            self._local_sip_port = int(self._sip_transport.get_extra_info("sockname")[1])
            self._local_rtp_port = int(self._rtp_transport.get_extra_info("sockname")[1])

            logger.info(
                f"[SIP {self.session_id}] Dialing {self._dial_digits} via "
                f"{self._settings.sip_registrar} ({self._remote_sip_ip}:{self._settings.sip_port}) "
                f"from {self._local_ip}:{self._local_sip_port} (RTP :{self._local_rtp_port})"
            )

            self._cseq = 1
            self._invite_cseq = 1
            self._last_invite_branch = f"z9hG4bK{secrets.token_hex(8)}"
            invite_pkt = self._build_invite(cseq=self._cseq, branch=self._last_invite_branch)
            self._send_sip(invite_pkt)

            auth_attempts = 0
            retransmits = 0
            got_any_response = False
            dial_started_at = time.monotonic()
            last_invite_sent_at = dial_started_at

            while not self._stop_event.is_set():
                if self._hangup_requested.is_set():
                    await self._execute_graceful_hangup()
                    break

                now = time.monotonic()
                if not self._answered:
                    remaining_ring = self._ring_timeout_secs - (now - dial_started_at)
                    if remaining_ring <= 0:
                        logger.error(
                            f"[SIP {self.session_id}] Ring timeout ({self._ring_timeout_secs:.0f}s)"
                        )
                        if got_any_response:
                            await self._send_cancel_with_retry()
                        await self._emit_status(
                            "no-answer",
                            f"SIP call timed out after {self._ring_timeout_secs:.0f}s",
                        )
                        self._stop_event.set()
                        self._hangup_done.set()
                        break
                    timeout = min(1.0 if not got_any_response else 2.0, remaining_ring)
                else:
                    # 1. Keep NAT UDP pinhole open so carrier SIP BYE / re-INVITE arrives immediately
                    if (now - self._last_sip_keepalive_at) >= self.SIP_KEEPALIVE_INTERVAL_SECS:
                        self._send_sip("\r\n\r\n", dest=self._dialog_dest)
                        self._last_sip_keepalive_at = now

                    # 2. Fallback liveness probe when inbound RTP stops completely
                    if self._liveness_probe_cseq is not None:
                        if (now - self._last_rtp_rx_at) < self.RTP_INACTIVITY_PROBE_SECS:
                            # RTP resumed while probe was in flight
                            self._liveness_probe_cseq = None
                        elif (now - self._liveness_probe_sent_at) >= self.RTP_LIVENESS_TIMEOUT_SECS:
                            logger.warning(
                                f"[SIP {self.session_id}] Remote RTP lost for "
                                f"{now - self._last_rtp_rx_at:.1f}s and in-dialog OPTIONS probe "
                                "timed out — terminating call"
                            )
                            await self._emit_status(
                                "completed",
                                "Remote party disconnected (RTP inactivity timeout)",
                            )
                            self._stop_event.set()
                            self._hangup_done.set()
                            break
                    elif (
                        not self._rtp_hold_inactive
                        and now >= self._liveness_probe_cooldown_until
                        and (now - self._last_rtp_rx_at) >= self.RTP_INACTIVITY_PROBE_SECS
                    ):
                        options_pkt = self._build_options()
                        self._liveness_probe_cseq = self._cseq
                        self._liveness_probe_sent_at = now
                        self._last_sip_keepalive_at = now
                        logger.info(
                            f"[SIP {self.session_id}] No inbound RTP for "
                            f"{now - self._last_rtp_rx_at:.1f}s; sending in-dialog OPTIONS "
                            f"liveness probe (CSeq {self._cseq})"
                        )
                        self._send_sip(options_pkt, dest=self._dialog_dest)

                    timeout = min(
                        2.0,
                        max(0.01, self.SIP_KEEPALIVE_INTERVAL_SECS),
                        max(0.01, self.RTP_INACTIVITY_PROBE_SECS),
                        max(0.01, self.RTP_LIVENESS_TIMEOUT_SECS / 2.0)
                        if self._liveness_probe_cseq is not None
                        else 2.0,
                    )

                get_task = asyncio.create_task(self._sip_queue.get())
                hangup_task = asyncio.create_task(self._hangup_requested.wait())
                done, pending = await asyncio.wait(
                    [get_task, hangup_task],
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)

                if self._hangup_requested.is_set():
                    await self._execute_graceful_hangup()
                    break

                if get_task not in done:
                    now_t = time.monotonic()
                    if (
                        not got_any_response
                        and retransmits < 3
                        and (now_t - last_invite_sent_at) >= 1.0
                    ):
                        retransmits += 1
                        last_invite_sent_at = now_t
                        logger.debug(
                            f"[SIP {self.session_id}] Retransmitting INVITE #{retransmits}"
                        )
                        self._send_sip(invite_pkt)
                        continue
                    if not got_any_response and retransmits >= 3:
                        logger.error(
                            f"[SIP {self.session_id}] SIP INVITE timed out with no response"
                        )
                        await self._emit_status("failed", "SIP INVITE timed out")
                        break
                    continue

                raw, addr = get_task.result()
                msg = self._is_valid_sip_datagram(raw, addr)
                if msg is None:
                    continue

                if not msg.is_response:
                    if msg.method == "BYE":
                        logger.info(f"[SIP {self.session_id}] Received remote BYE")
                        self._send_sip(self._build_200_ok_for_request(msg), dest=addr)
                        await self._emit_status("completed", "Remote party hung up (SIP BYE)")
                        self._stop_event.set()
                        self._hangup_done.set()
                        break
                    if msg.method == "OPTIONS":
                        self._send_sip(self._build_200_ok_for_request(msg), dest=addr)
                    elif msg.method in ("INVITE", "UPDATE"):
                        self._handle_in_dialog_refresh(msg, addr)
                    continue

                resp_cseq, resp_method = _parse_cseq_header(msg.header("cseq"))
                if resp_method == "OPTIONS":
                    if (
                        self._liveness_probe_cseq is not None
                        and resp_cseq == self._liveness_probe_cseq
                    ):
                        self._liveness_probe_cseq = None
                        if msg.status_code in (481, 404, 408, 410):
                            logger.info(
                                f"[SIP {self.session_id}] In-dialog OPTIONS returned "
                                f"SIP {msg.status_code} {msg.reason} — remote party hung up"
                            )
                            await self._emit_status(
                                "completed",
                                f"Remote party hung up (OPTIONS SIP {msg.status_code})",
                            )
                            self._stop_event.set()
                            self._hangup_done.set()
                            break
                        logger.debug(
                            f"[SIP {self.session_id}] In-dialog OPTIONS returned "
                            f"SIP {msg.status_code} {msg.reason}; call dialog still active"
                        )
                        self._liveness_probe_cooldown_until = (
                            time.monotonic() + self.RTP_LIVENESS_COOLDOWN_SECS
                        )
                    continue

                if resp_method == "INVITE" and resp_cseq != self._invite_cseq:
                    logger.debug(
                        f"[SIP {self.session_id}] Ignoring stale INVITE CSeq={resp_cseq} "
                        f"(current={self._invite_cseq})"
                    )
                    continue

                got_any_response = True
                code = msg.status_code
                logger.info(f"[SIP {self.session_id}] <- SIP {code} {msg.reason}")

                if code == 100:
                    continue

                if code in (180, 183):
                    await self._emit_status("ringing", f"SIP {code} {msg.reason}")
                    if code == 180 and not self._media_started:
                        logger.info(
                            f"[SIP {self.session_id}] Pre-warming media bridge during SIP 180 Ringing"
                        )
                        self._ringing_prewarm = True
                        self._start_media_bridge()
                    elif code == 183 and msg.body and not self._media_started:
                        if not sdp_supports_pcmu(msg.body):
                            logger.warning(
                                f"[SIP {self.session_id}] Early media SDP does not advertise PCMU (PT 0)"
                            )
                        try:
                            rip, rport, dtmf_pt = parse_sdp_remote_rtp(msg.body)
                            self._remote_rtp_addr = (rip, rport)
                            self._dtmf_pt = dtmf_pt
                            logger.info(
                                f"[SIP {self.session_id}] Early media (183) RTP -> {rip}:{rport} (DTMF PT={dtmf_pt})"
                            )
                            self._start_media_bridge()
                        except ValueError:
                            pass
                    continue

                if code in (401, 407) and resp_method == "INVITE" and auth_attempts < 2:
                    auth_attempts += 1
                    self._learn_nat_contact(msg.header("via"))
                    # Send ACK for the 401/407 using the same branch and CSeq
                    ack_pkt = self._build_ack(
                        cseq=self._cseq,
                        branch=self._last_invite_branch,
                        request_uri=self._last_invite_uri,
                        to_header=msg.header("to") or f"<{self._last_invite_uri}>",
                    )
                    self._send_sip(ack_pkt)

                    challenge_hdr = (
                        msg.header("proxy-authenticate")
                        if code == 407
                        else msg.header("www-authenticate")
                    )
                    challenge = parse_auth_challenge(challenge_hdr)
                    auth_val = build_digest_auth_header(
                        username=self._settings.sip_username,
                        password=self._settings.sip_password,
                        method="INVITE",
                        uri=self._last_invite_uri,
                        challenge=challenge,
                    )
                    auth_hdr_name = "Proxy-Authorization" if code == 407 else "Authorization"

                    self._cseq += 1
                    self._invite_cseq = self._cseq
                    self._last_invite_branch = f"z9hG4bK{secrets.token_hex(8)}"
                    invite_pkt = self._build_invite(
                        cseq=self._cseq,
                        branch=self._last_invite_branch,
                        auth_header_name=auth_hdr_name,
                        auth_header_value=auth_val,
                    )
                    got_any_response = False
                    retransmits = 0
                    dial_started_at = time.monotonic()
                    last_invite_sent_at = dial_started_at
                    self._send_sip(invite_pkt)
                    logger.info(
                        f"[SIP {self.session_id}] Sent authenticated INVITE (CSeq {self._cseq})"
                    )
                    continue

                if code == 200:
                    if resp_method != "INVITE":
                        # 200 OK to BYE or CANCEL
                        continue

                    self._to_tag = extract_tag_from_header(msg.header("to"))
                    contact_hdr = msg.header("contact")
                    if contact_hdr:
                        self._remote_contact_uri = extract_uri_from_header(contact_hdr)
                    rec_routes = msg.all_headers("record-route")
                    if rec_routes:
                        # Split comma-separated Record-Route entries and reverse for Route set
                        flat_routes: list[str] = []
                        for rr in rec_routes:
                            for part in rr.split(","):
                                if part.strip():
                                    flat_routes.append(part.strip())
                        self._route_set = list(reversed(flat_routes))

                    dest_uri = self._route_set[0] if self._route_set else self._remote_contact_uri
                    if dest_uri:
                        public_dest = _extract_public_ipv4_dest(dest_uri)
                        if public_dest is not None:
                            self._dialog_dest = public_dest
                            self._allowed_sip_ips.add(public_dest[0])

                    ack_branch = f"z9hG4bK{secrets.token_hex(8)}"
                    ack_uri = self._remote_contact_uri or self._last_invite_uri
                    ack_pkt = self._build_ack(
                        cseq=self._cseq,
                        branch=ack_branch,
                        request_uri=ack_uri,
                        to_header=msg.header("to") or self._to_header(),
                        routes=self._route_set,
                    )
                    self._send_sip(ack_pkt, dest=self._dialog_dest)

                    if not self._answered:
                        self._answered = True
                        now_ans = time.monotonic()
                        self._answered_at = now_ans
                        self._last_sip_keepalive_at = now_ans
                        self._last_rtp_rx_at = now_ans
                        prev_rtp_addr = self._remote_rtp_addr
                        if msg.body:
                            if not sdp_supports_pcmu(msg.body):
                                logger.warning(
                                    f"[SIP {self.session_id}] 200 OK SDP does not advertise PCMU (PT 0)"
                                )
                            rip, rport, dtmf_pt = parse_sdp_remote_rtp(msg.body)
                            self._remote_rtp_addr = (rip, rport)
                            self._dtmf_pt = dtmf_pt
                            logger.info(
                                f"[SIP {self.session_id}] Answered (200 OK) RTP -> {rip}:{rport} (DTMF PT={dtmf_pt})"
                            )
                        if self._media_started and self._remote_rtp_addr != prev_rtp_addr:
                            self._punch_nat_rtp()
                        await self._emit_status("answered", "SIP 200 OK")
                        self._start_media_bridge()
                    continue

                if code >= 300:
                    if resp_method == "INVITE":
                        ack_pkt = self._build_ack(
                            cseq=self._cseq,
                            branch=self._last_invite_branch,
                            request_uri=self._last_invite_uri,
                            to_header=msg.header("to") or f"<{self._last_invite_uri}>",
                        )
                        self._send_sip(ack_pkt)
                    logger.error(f"[SIP {self.session_id}] Call rejected: SIP {code} {msg.reason}")
                    status_name = "busy" if code == 486 else "failed"
                    await self._emit_status(status_name, f"SIP {code} {msg.reason}")
                    self._stop_event.set()
                    self._hangup_done.set()
                    break

        except Exception as exc:
            logger.exception(f"[SIP {self.session_id}] Call session error: {exc}")
            await self._emit_status("failed", str(exc))
        finally:
            self._running = False
            self._stop_event.set()
            self._hangup_done.set()
            if self._media_task is not None and not self._media_task.done():
                self._media_task.cancel()
                try:
                    await self._media_task
                except asyncio.CancelledError:
                    pass
            if self._sip_transport is not None:
                self._sip_transport.close()
            if self._rtp_transport is not None:
                self._rtp_transport.close()
            if self._media_ws is not None:
                try:
                    await self._media_ws.close()
                except Exception:
                    pass
            logger.info(f"[SIP {self.session_id}] Call session cleaned up")

    def _start_media_bridge(self) -> None:
        if self._media_started:
            return
        self._media_started = True
        self._media_task = asyncio.create_task(self._run_media_bridge())

    async def _run_media_bridge(self) -> None:
        """Bridge RTP <-> Twilio Media Streams WebSocket (in-process or remote VPS)."""
        # Immediately punch NAT hole and latch symmetric RTP on remote SIP SBC
        self._punch_nat_rtp()

        ws_cm: Any
        if self._media_ws is not None:
            logger.info(f"[SIP {self.session_id}] Connecting in-process local media WebSocket")
            ws_cm = self._media_ws
        else:
            logger.info(f"[SIP {self.session_id}] Connecting media WebSocket -> {self.ws_url}")
            ws_cm = websockets.connect(
                self.ws_url,
                ping_interval=20,
                ping_timeout=20,
            )

        try:
            async with ws_cm as ws:
                # Send Twilio Media Streams 'connected' and 'start' handshake
                await ws.send(
                    json.dumps(
                        {
                            "event": "connected",
                            "protocol": "Call",
                            "version": "1.0.0",
                        }
                    )
                )
                await ws.send(
                    json.dumps(
                        {
                            "event": "start",
                            "sequenceNumber": "1",
                            "streamSid": self.stream_sid,
                            "start": {
                                "streamSid": self.stream_sid,
                                "callSid": self.call_sid,
                                "tracks": ["inbound"],
                                "mediaFormat": {
                                    "encoding": "audio/x-mulaw",
                                    "sampleRate": 8000,
                                    "channels": 1,
                                },
                                "customParameters": {
                                    "token": self.ws_token,
                                    "call_sid": self.call_sid,
                                    "carrier": "sip_bridge",
                                },
                            },
                        }
                    )
                )

                inbound_task = asyncio.create_task(self._rtp_to_ws_loop(ws))
                ws_read_task = asyncio.create_task(self._ws_to_queue_loop(ws))
                outbound_task = asyncio.create_task(self._queue_to_rtp_loop())

                done, pending = await asyncio.wait(
                    [inbound_task, ws_read_task, outbound_task],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for t in done:
                    if not t.cancelled() and t.exception():
                        logger.debug(f"[SIP {self.session_id}] Media task ended: {t.exception()}")

                try:
                    await ws.send(
                        json.dumps(
                            {
                                "event": "stop",
                                "sequenceNumber": "999999",
                                "streamSid": self.stream_sid,
                                "stop": {"callSid": self.call_sid},
                            }
                        )
                    )
                except Exception:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[SIP {self.session_id}] Media WebSocket ended: {exc}")
        finally:
            if not self._stop_event.is_set():
                await self.hangup()

    async def _rtp_to_ws_loop(self, ws: Any) -> None:
        """Forward inbound PCMU RTP packets to remote endpoint as Twilio `media` JSON frames."""
        seq_num = 2
        chunk_num = 1
        start_mono = time.monotonic()
        last_audio_mono = start_mono
        last_frame_sent_mono = start_mono
        in_gap = False

        while not self._stop_event.is_set():
            # During SIP 180 Ringing pre-warm (before 200 OK and without 183 early media),
            # feed 20ms digital silence frames so gpt-live-1.2 completes WS handshake and
            # session.started before the callee answers.
            if (
                getattr(self, "_ringing_prewarm", False)
                and not self._answered
                and self._remote_rtp_addr is None
                and self._rtp_queue.empty()
            ):
                await asyncio.sleep(0.02)
                ts_ms = int((time.monotonic() - start_mono) * 1000)
                frame = {
                    "event": "media",
                    "sequenceNumber": str(seq_num),
                    "streamSid": self.stream_sid,
                    "media": {
                        "track": "inbound",
                        "chunk": str(chunk_num),
                        "timestamp": str(ts_ms),
                        "payload": base64.b64encode(_ULAW_SILENCE_20MS).decode("ascii"),
                    },
                }
                await ws.send(json.dumps(frame))
                seq_num += 1
                chunk_num += 1
                last_frame_sent_mono = time.monotonic()
                continue

            wait_secs = 0.02 if in_gap else (0.12 if chunk_num > 1 else 0.5)
            payload: bytes | None = None
            try:
                raw_pkt, _addr = await asyncio.wait_for(self._rtp_queue.get(), timeout=wait_secs)
            except TimeoutError:
                raw_pkt = None

            if raw_pkt is not None:
                parsed = strip_rtp_header(raw_pkt)
                if parsed is not None:
                    self._last_rtp_rx_at = time.monotonic()
                    pt, pkt_payload = parsed
                    if pt == 0 and pkt_payload:
                        payload = pkt_payload
                        now = time.monotonic()
                        last_audio_mono = now
                        last_frame_sent_mono = now
                        in_gap = False

            if payload is None:
                now = time.monotonic()
                if (
                    chunk_num > 1
                    and (now - last_audio_mono) >= 0.12
                    and (now - last_frame_sent_mono) >= 0.018
                ):
                    in_gap = True
                    payload = b"\xff" * 160
                    last_frame_sent_mono = now
                else:
                    continue

            ts_ms = int((time.monotonic() - start_mono) * 1000)
            frame = {
                "event": "media",
                "sequenceNumber": str(seq_num),
                "streamSid": self.stream_sid,
                "media": {
                    "track": "inbound",
                    "chunk": str(chunk_num),
                    "timestamp": str(ts_ms),
                    "payload": base64.b64encode(payload).decode("ascii"),
                },
            }
            await ws.send(json.dumps(frame))
            seq_num += 1
            chunk_num += 1

    async def _ws_to_queue_loop(self, ws: Any) -> None:
        """Read outbound Twilio Media Stream JSON frames from remote endpoint."""
        async for raw_msg in ws:
            if self._stop_event.is_set():
                break
            if not isinstance(raw_msg, str):
                continue
            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue

            event = data.get("event")
            if event == "media":
                media = data.get("media") or {}
                b64 = media.get("payload")
                if b64:
                    ulaw_bytes = base64.b64decode(b64)
                    for idx in range(0, len(ulaw_bytes), 160):
                        chunk = ulaw_bytes[idx : idx + 160]
                        if len(chunk) < 160:
                            chunk = chunk + b"\xff" * (160 - len(chunk))
                        self._outbound_audio.append(chunk)
            elif event == "clear":
                self._outbound_audio.clear()
            elif event == "dtmf_out":
                digits = str(data.get("digits") or "")
                if digits:
                    await self._dtmf_queue.put(digits)

    async def _pace_next_tick(self, next_tick: float) -> float:
        next_tick += 0.02
        delay = next_tick - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        elif delay < -0.2:
            next_tick = time.monotonic()
        return next_tick

    async def _queue_to_rtp_loop(self) -> None:
        """Send 20ms-paced PCMU RTP packets and RFC 2833 DTMF packets to the remote SIP SBC."""
        next_tick = time.monotonic()

        while not self._stop_event.is_set():
            if self._rtp_transport is None or self._remote_rtp_addr is None:
                await asyncio.sleep(0.02)
                next_tick = time.monotonic()
                continue

            # Prioritize pending RFC 2833 DTMF digits
            if not self._dtmf_queue.empty():
                digits = self._dtmf_queue.get_nowait()
                for ch in digits:
                    if self._stop_event.is_set():
                        break
                    if ch.lower() == "w":
                        for _ in range(25):  # 500ms pause
                            pkt = build_rtp_packet(
                                payload_type=0,
                                seq=self._rtp_seq,
                                timestamp=self._rtp_ts,
                                ssrc=self._rtp_ssrc,
                                payload=_ULAW_SILENCE_20MS,
                            )
                            self._rtp_transport.sendto(pkt, self._remote_rtp_addr)
                            self._rtp_seq = (self._rtp_seq + 1) & 0xFFFF
                            self._rtp_ts = (self._rtp_ts + 160) & 0xFFFFFFFF
                            next_tick = await self._pace_next_tick(next_tick)
                        continue

                    if ch.upper() not in _DTMF_EVENT_CODES:
                        continue

                    dtmf_packets = build_rfc2833_dtmf_packets(
                        ch,
                        start_seq=self._rtp_seq,
                        timestamp=self._rtp_ts,
                        ssrc=self._rtp_ssrc,
                        payload_type=self._dtmf_pt,
                        duration_steps=8,
                        end_repeats=3,
                    )
                    # Send active packets paced at 20ms, then 3 end packets immediately
                    active_count = len(dtmf_packets) - 3
                    for idx, dtmf_pkt in enumerate(dtmf_packets):
                        self._rtp_transport.sendto(dtmf_pkt, self._remote_rtp_addr)
                        self._rtp_seq = (self._rtp_seq + 1) & 0xFFFF
                        if idx < active_count:
                            next_tick = await self._pace_next_tick(next_tick)
                    self._rtp_ts = (self._rtp_ts + 160 * active_count) & 0xFFFFFFFF

                    # 80ms inter-digit silence gap
                    for _ in range(4):
                        pkt = build_rtp_packet(
                            payload_type=0,
                            seq=self._rtp_seq,
                            timestamp=self._rtp_ts,
                            ssrc=self._rtp_ssrc,
                            payload=_ULAW_SILENCE_20MS,
                        )
                        self._rtp_transport.sendto(pkt, self._remote_rtp_addr)
                        self._rtp_seq = (self._rtp_seq + 1) & 0xFFFF
                        self._rtp_ts = (self._rtp_ts + 160) & 0xFFFFFFFF
                        next_tick = await self._pace_next_tick(next_tick)
                continue

            payload = self._outbound_audio.popleft() if self._outbound_audio else _ULAW_SILENCE_20MS
            pkt = build_rtp_packet(
                payload_type=0,
                seq=self._rtp_seq,
                timestamp=self._rtp_ts,
                ssrc=self._rtp_ssrc,
                payload=payload,
            )
            self._rtp_transport.sendto(pkt, self._remote_rtp_addr)
            self._rtp_seq = (self._rtp_seq + 1) & 0xFFFF
            self._rtp_ts = (self._rtp_ts + 160) & 0xFFFFFFFF
            next_tick = await self._pace_next_tick(next_tick)


class SipBridgeClient:
    """Persistent outbound WSS client on the local host bridging commands from remote VPS to SIP."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._calls: dict[str, SipCallSession] = {}
        self._call_tasks: set[asyncio.Task[None]] = set()
        self._active_send_json: Callable[[dict[str, Any]], Awaitable[None]] | None = None
        self._stop_event = asyncio.Event()

    async def _forward_status(self, payload: dict[str, Any]) -> None:
        sender = self._active_send_json
        if sender is not None:
            await sender(payload)

    async def stop(self) -> None:
        """Stop the bridge client and hang up any active calls."""
        self._stop_event.set()
        for call in list(self._calls.values()):
            await call.hangup()
        if self._call_tasks:
            await asyncio.gather(*list(self._call_tasks), return_exceptions=True)

    async def run_forever(self) -> None:
        """Maintain a persistent WSS connection to remote VPS with exponential backoff."""
        backoff = 1.0
        headers: dict[str, str] = {}
        if self._settings.mcp_bearer_token:
            headers["Authorization"] = f"Bearer {self._settings.mcp_bearer_token}"

        while not self._stop_event.is_set():
            url = self._settings.sip_bridge_control_url
            logger.info(f"[SipBridgeClient] Connecting to control hub: {url}")
            try:
                async with websockets.connect(
                    url,
                    additional_headers=headers,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    backoff = 1.0
                    logger.info("[SipBridgeClient] Connected to SIP bridge control hub")

                    async def _send_json(payload: dict[str, Any]) -> None:
                        await ws.send(json.dumps(payload))

                    self._active_send_json = _send_json

                    async def _heartbeat() -> None:
                        while True:
                            await asyncio.sleep(25)
                            await _send_json({"type": "ping"})

                    hb_task = asyncio.create_task(_heartbeat())
                    try:
                        async for raw_msg in ws:
                            if not isinstance(raw_msg, str):
                                continue
                            try:
                                data = json.loads(raw_msg)
                            except json.JSONDecodeError:
                                continue
                            await self._handle_command(data, _send_json)
                    finally:
                        if self._active_send_json is _send_json:
                            self._active_send_json = None
                        hb_task.cancel()
                        try:
                            await hb_task
                        except asyncio.CancelledError:
                            pass
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    f"[SipBridgeClient] Control connection lost ({exc}); retrying in {backoff:.1f}s"
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 30.0)

    async def _handle_command(
        self,
        data: dict[str, Any],
        send_json: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        _ = send_json
        cmd_type = data.get("type")
        if cmd_type == "pong":
            return

        session_id = str(data.get("session_id") or "")
        if cmd_type == "dial":
            prior_call = self._calls.get(session_id)
            if prior_call is not None:
                await prior_call.hangup()

            target = str(data.get("target") or "")
            ws_url = str(data.get("ws_url") or "")
            ws_token = str(data.get("ws_token") or "")
            call_sid = str(data.get("call_sid") or f"SIP_{secrets.token_hex(8)}")
            call = SipCallSession(
                session_id=session_id,
                target=target,
                ws_url=ws_url,
                ws_token=ws_token,
                call_sid=call_sid,
                settings=self._settings,
                status_callback=self._forward_status,
            )
            self._calls[session_id] = call

            async def _run_and_cleanup() -> None:
                try:
                    await call.run()
                finally:
                    if self._calls.get(session_id) is call:
                        self._calls.pop(session_id, None)

            task = asyncio.create_task(_run_and_cleanup())
            self._call_tasks.add(task)
            task.add_done_callback(self._call_tasks.discard)
            return

        if cmd_type == "dtmf":
            digits = str(data.get("digits") or "")
            call = self._calls.get(session_id)
            if call is not None and digits:
                await call.send_dtmf(digits)
            else:
                logger.warning(f"[SipBridgeClient] DTMF ignored; no active call for {session_id}")
            return

        if cmd_type == "hangup":
            call = self._calls.get(session_id)
            if call is not None:
                await call.hangup()
            return


class SipBridgeHub:
    """Server-side hub on remote VPS managing the connected home SIP bridge control WebSocket."""

    def __init__(self) -> None:
        self._websocket: WebSocket | None = None
        self._lock = asyncio.Lock()

    @property
    def is_connected(self) -> bool:
        """Return True if a home SIP bridge client is currently connected."""
        return self._websocket is not None

    async def attach(self, websocket: WebSocket) -> None:
        """Register an authenticated bridge WebSocket (replacing any stale connection)."""
        async with self._lock:
            old = self._websocket
            self._websocket = websocket
        if old is not None and old is not websocket:
            try:
                await old.close(code=1000)
            except Exception:
                pass
        logger.info("[SipBridgeHub] Home SIP bridge connected")

    async def detach(self, websocket: WebSocket) -> None:
        """Unregister the bridge WebSocket on disconnect."""
        async with self._lock:
            if self._websocket is websocket:
                self._websocket = None
                logger.info("[SipBridgeHub] Home SIP bridge disconnected")

    async def _send(self, payload: dict[str, Any]) -> bool:
        ws = self._websocket
        if ws is None:
            return False
        try:
            await ws.send_text(json.dumps(payload))
            return True
        except Exception as exc:
            logger.warning(f"[SipBridgeHub] Failed sending to bridge: {exc}")
            await self.detach(ws)
            return False

    async def send_dial(
        self,
        *,
        session_id: str,
        target: str,
        ws_url: str,
        ws_token: str,
        call_sid: str,
    ) -> None:
        """Dispatch an outbound SIP dial command to the connected home bridge."""
        ok = await self._send(
            {
                "type": "dial",
                "session_id": session_id,
                "target": target,
                "ws_url": ws_url,
                "ws_token": ws_token,
                "call_sid": call_sid,
            }
        )
        if not ok:
            raise RuntimeError("SIP bridge is not connected; failed to dispatch dial command.")

    async def send_dtmf(self, session_id: str, digits: str) -> bool:
        """Dispatch an RFC 2833 DTMF command for an active SIP call."""
        return await self._send(
            {
                "type": "dtmf",
                "session_id": session_id,
                "digits": digits,
            }
        )

    async def send_hangup(self, session_id: str) -> bool:
        """Dispatch a SIP BYE/CANCEL hangup command for an active SIP call."""
        return await self._send(
            {
                "type": "hangup",
                "session_id": session_id,
            }
        )

    async def handle_bridge_message(
        self,
        data: dict[str, Any],
        session_manager: SessionManager,
    ) -> None:
        """Process a status or heartbeat message received from the home SIP bridge."""
        msg_type = data.get("type")
        if msg_type == "ping":
            await self._send({"type": "pong"})
            return

        if msg_type == "call_status":
            session_id = str(data.get("session_id") or "")
            call_status = str(data.get("status") or "").lower()
            detail = str(data.get("detail") or "")
            try:
                session = session_manager.get_session(session_id)
            except SessionNotFoundError:
                return

            apply_sip_call_status(session, call_status, detail)
