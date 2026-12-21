"""Unit tests for Australian INN safety helpers, SIP/RTP/RFC2833 bridge, and hub routing."""

import hashlib
import struct
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from service_seeker.app import create_app
from service_seeker.channels.voice.driver import VoiceChannelDriver
from service_seeker.channels.voice.sip_bridge import (
    InProcessWebSocketPair,
    SipBridgeClient,
    SipBridgeHub,
    SipCallSession,
    apply_sip_call_status,
    build_digest_auth_header,
    build_rfc2833_dtmf_packets,
    build_rtp_packet,
    build_sdp_offer,
    parse_auth_challenge,
    parse_sdp_remote_rtp,
    parse_sip_message,
    sdp_supports_pcmu,
    strip_rtp_header,
)
from service_seeker.config import Settings
from service_seeker.core.models import CaseBrief, ChannelType, SessionState
from service_seeker.core.safety import (
    SafetyError,
    e164_to_aussie_dial_string,
    is_australian_inn_number,
    normalize_e164,
    validate_voice_target,
)
from service_seeker.core.session_manager import ManagedSession


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("132200", "+61132200"),
        ("13 22 00", "+61132200"),
        ("1300 123 456", "+611300123456"),
        ("1800-555-123", "+611800555123"),
        ("+61132200", "+61132200"),
        ("+611300123456", "+611300123456"),
        ("+611800555123", "+611800555123"),
    ],
)
def test_normalize_e164_australian_inn(raw: str, expected: str) -> None:
    assert normalize_e164(raw) == expected
    assert validate_voice_target(raw) == expected


@pytest.mark.parametrize("bad", ["130012", "130012345", "180012345", "1900123456", "+611900123456"])
def test_invalid_or_premium_inn_rejected(bad: str) -> None:
    with pytest.raises(SafetyError):
        validate_voice_target(bad)


@pytest.mark.parametrize(
    ("num", "expected"),
    [
        ("+61132200", True),
        ("13 11 14", True),
        ("+611300123456", True),
        ("1300 880 905", True),
        ("+611800555123", True),
        ("1800 000 000", True),
        ("+61285038000", False),
        ("+61400000100", False),
        ("+18005550199", False),
    ],
)
def test_is_australian_inn_number(num: str, expected: bool) -> None:
    assert is_australian_inn_number(num) is expected


@pytest.mark.parametrize(
    ("e164", "dial"),
    [
        ("+61132200", "132200"),
        ("+611300123456", "1300123456"),
        ("+611800555123", "1800555123"),
        ("+61285038000", "0285038000"),
        ("+61400000100", "0400000100"),
        ("+61390001234", "0390001234"),
        ("+61730001234", "0730001234"),
        ("+61890001234", "0890001234"),
        ("+14155550199", "001114155550199"),
        ("+442079460000", "0011442079460000"),
    ],
)
def test_e164_to_aussie_dial_string(e164: str, dial: str) -> None:
    assert e164_to_aussie_dial_string(e164) == dial


def test_sip_digest_auth_with_and_without_qop() -> None:
    # With qop="auth" and opaque
    hdr_qop = (
        'Digest realm="sip.example.com", '
        'nonce="abc123nonce", qop="auth", opaque="op99", algorithm=MD5'
    )
    challenge = parse_auth_challenge(hdr_qop)
    assert challenge["realm"] == "sip.example.com"
    assert challenge["nonce"] == "abc123nonce"
    assert challenge["qop"] == "auth"
    assert challenge["opaque"] == "op99"

    uri = "sip:0285038000@sip.example.com"
    auth = build_digest_auth_header(
        username="sip-user-01",
        password="secret",
        method="INVITE",
        uri=uri,
        challenge=challenge,
        nc="00000001",
        cnonce="deadbeef",
    )
    ha1 = hashlib.md5(b"sip-user-01:sip.example.com:secret").hexdigest()
    ha2 = hashlib.md5(f"INVITE:{uri}".encode()).hexdigest()
    expected_resp = hashlib.md5(
        f"{ha1}:abc123nonce:00000001:deadbeef:auth:{ha2}".encode()
    ).hexdigest()
    assert f'response="{expected_resp}"' in auth
    assert "qop=auth" in auth
    assert 'opaque="op99"' in auth

    # Without qop (RFC 2617 legacy mode)
    hdr_no_qop = 'Digest realm="BroadWorks", nonce="xyz789", algorithm=MD5'
    challenge2 = parse_auth_challenge(hdr_no_qop)
    auth2 = build_digest_auth_header(
        username="sip-user-01",
        password="secret",
        method="INVITE",
        uri=uri,
        challenge=challenge2,
    )
    ha1_2 = hashlib.md5(b"sip-user-01:BroadWorks:secret").hexdigest()
    expected_resp2 = hashlib.md5(f"{ha1_2}:xyz789:{ha2}".encode()).hexdigest()
    assert f'response="{expected_resp2}"' in auth2
    assert "qop=" not in auth2


def test_parse_sdp_remote_rtp_and_offer() -> None:
    sdp = (
        "v=0\r\n"
        "o=BroadWorks 123 1 IN IP4 203.0.113.10\r\n"
        "s=-\r\n"
        "c=IN IP4 203.0.113.10\r\n"
        "t=0 0\r\n"
        "m=audio 24500 RTP/AVP 0 101\r\n"
        "c=IN IP4 203.0.113.25\r\n"
        "a=rtpmap:0 PCMU/8000\r\n"
        "a=rtpmap:101 telephone-event/8000\r\n"
        "a=fmtp:101 0-16\r\n"
    )
    ip, port, dtmf_pt = parse_sdp_remote_rtp(sdp)
    assert ip == "203.0.113.25"
    assert port == 24500
    assert dtmf_pt == 101

    offer = build_sdp_offer("192.168.1.42", 40002, session_id_int=123456)
    o_ip, o_port, o_pt = parse_sdp_remote_rtp(offer)
    assert (o_ip, o_port, o_pt) == ("192.168.1.42", 40002, 101)


def test_parse_sip_message_response_and_bye() -> None:
    raw = (
        b"SIP/2.0 407 Proxy Authentication Required\r\n"
        b"Via: SIP/2.0/UDP 192.168.1.42:5060;branch=z9hG4bK123\r\n"
        b'Proxy-Authenticate: Digest realm="example.com", nonce="n1"\r\n'
        b"Content-Length: 0\r\n\r\n"
    )
    msg = parse_sip_message(raw)
    assert msg.is_response is True
    assert msg.status_code == 407
    assert "Proxy Authentication" in msg.reason
    assert "nonce" in msg.header("proxy-authenticate")

    bye_raw = (
        b"BYE sip:sip-user-01@192.168.1.42:5060 SIP/2.0\r\n"
        b"Via: SIP/2.0/UDP 203.0.113.1:5060;branch=z9hG4bK999\r\n"
        b"CSeq: 2 BYE\r\n\r\n"
    )
    bye_msg = parse_sip_message(bye_raw)
    assert bye_msg.is_response is False
    assert bye_msg.method == "BYE"


def test_rtp_pack_strip_and_rfc2833_dtmf_packets() -> None:
    payload = b"\xff" * 160
    pkt = build_rtp_packet(payload_type=0, seq=42, timestamp=1600, ssrc=0x11223344, payload=payload)
    parsed = strip_rtp_header(pkt)
    assert parsed == (0, payload)

    # RFC 2833 DTMF digit '#' (code 11)
    dtmf_pkts = build_rfc2833_dtmf_packets(
        "#",
        start_seq=100,
        timestamp=8000,
        ssrc=0xAABBCCDD,
        payload_type=101,
        duration_steps=8,
        end_repeats=3,
    )
    assert len(dtmf_pkts) == 11  # 8 active + 3 end

    for idx, p in enumerate(dtmf_pkts):
        b0, b1, seq, ts, ssrc = struct.unpack("!BBHII", p[:12])
        assert b0 == 0x80
        assert (b1 & 0x7F) == 101
        assert bool(b1 & 0x80) is (idx == 0)  # Marker bit only on first packet
        assert seq == 100 + idx
        assert ts == 8000  # Constant timestamp for entire digit
        assert ssrc == 0xAABBCCDD

        ev_code, e_vol, dur = struct.unpack("!BBH", p[12:16])
        assert ev_code == 11
        if idx < 8:
            assert (e_vol & 0x80) == 0  # E-bit clear
            assert (e_vol & 0x3F) == 10
            assert dur == 160 * (idx + 1)
        else:
            assert (e_vol & 0x80) == 0x80  # E-bit set on final 3 end packets
            assert dur == 1280


@pytest.mark.asyncio
async def test_voice_driver_auto_routes_inn_to_sip_bridge() -> None:
    hub = SipBridgeHub()
    fake_ws = MagicMock()
    fake_ws.send_text = AsyncMock()
    await hub.attach(fake_ws)

    twilio_mock = MagicMock()
    settings = Settings(public_base_url="https://your-vps.example.com/service-seeker")
    driver = VoiceChannelDriver(
        settings=settings,
        twilio_client=twilio_mock,
        sip_bridge_hub=hub,
    )

    brief = CaseBrief(
        channel=ChannelType.VOICE,
        target="+611300123456",
        company_name="Centrelink",
        routing_goal="Billing",
        resolution_goal="Check status",
        carrier="auto",
    )
    session = ManagedSession(brief=brief)
    await driver.start_session(session)

    assert session.status.state == SessionState.CONNECTING
    assert session.status.provider_sid is not None
    assert session.status.provider_sid.startswith("SIP_")
    twilio_mock.calls.create.assert_not_called()
    fake_ws.send_text.assert_awaited_once()

    # Send DTMF routes via SIP bridge hub
    res = await driver.send_instruction(session, "", action_payload={"press_dtmf": "1"})
    assert "dtmf:1" in res
    assert fake_ws.send_text.await_count == 2

    # End session sends SIP hangup
    await driver.end_session(session)
    assert fake_ws.send_text.await_count == 3


def test_health_and_sip_bridge_control_ws() -> None:
    settings = Settings(mcp_bearer_token="test-secret-token")
    app = create_app(settings=settings)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["sip_bridge_connected"] is False

    # Unauthorized WS should fail
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/sip-bridge/control"):
            pass

    # Authorized WS connects and updates /health
    with client.websocket_connect(
        "/sip-bridge/control",
        headers={"Authorization": "Bearer test-secret-token"},
    ) as ws:
        resp2 = client.get("/health")
        assert resp2.json()["sip_bridge_connected"] is True
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

    resp3 = client.get("/health")
    assert resp3.json()["sip_bridge_connected"] is False


def test_apply_sip_call_status_transitions() -> None:
    def _make_sess(state: SessionState, outcome_summary: str | None = None) -> ManagedSession:
        sess = ManagedSession(
            CaseBrief(
                channel=ChannelType.VOICE,
                target="+61280001234",
                company_name="Example",
                routing_goal="Support",
                resolution_goal="Check ticket",
            )
        )
        sess.set_state(state)
        sess.status.outcome_summary = outcome_summary
        return sess

    # Dropped mid-call without outcome_summary -> FAILED (never RESOLVED)
    s_dropped = _make_sess(SessionState.IN_CONVERSATION, outcome_summary=None)
    apply_sip_call_status(s_dropped, "completed", "Remote BYE")
    assert s_dropped.status.state == SessionState.FAILED
    assert s_dropped.status.error_message is not None

    # Active pipeline + captured transcript -> defer terminal state to pipeline post-call summarizer
    s_deferred = _make_sess(SessionState.IN_CONVERSATION, outcome_summary=None)
    s_deferred.driver_context["pipeline_task"] = object()
    s_deferred.add_transcript("remote_human", "Your account is eligible. Have a good day.")
    apply_sip_call_status(s_deferred, "completed", "Remote party hung up (OPTIONS SIP 481)")
    assert s_deferred.status.state == SessionState.IN_CONVERSATION
    assert (
        s_deferred.driver_context["remote_hangup_detail"]
        == "Remote party hung up (OPTIONS SIP 481)"
    )

    # Completed with outcome_summary -> RESOLVED
    s_resolved = _make_sess(SessionState.IN_CONVERSATION, outcome_summary="Ticket confirmed")
    apply_sip_call_status(s_resolved, "completed", "Remote BYE")
    assert s_resolved.status.state == SessionState.RESOLVED

    # Busy / no-answer / failed -> FAILED
    for status_str in ("busy", "no-answer", "failed"):
        s_err = _make_sess(SessionState.CONNECTING)
        apply_sip_call_status(s_err, status_str, f"SIP {status_str}")
        assert s_err.status.state == SessionState.FAILED


def test_sip_digest_auth_sha256_md5_sess_and_unsupported() -> None:
    uri = "sip:0285038000@sip.example.com"
    sha_chal = parse_auth_challenge(
        'Digest realm="sip.example.com", nonce="n256", qop="auth", algorithm=SHA-256'
    )
    sha_hdr = build_digest_auth_header(
        username="sip-user-01",
        password="secret",
        method="INVITE",
        uri=uri,
        challenge=sha_chal,
        cnonce="cafe1234",
    )
    ha1_sha = hashlib.sha256(b"sip-user-01:sip.example.com:secret").hexdigest()
    ha2_sha = hashlib.sha256(f"INVITE:{uri}".encode()).hexdigest()
    expected_sha = hashlib.sha256(
        f"{ha1_sha}:n256:00000001:cafe1234:auth:{ha2_sha}".encode()
    ).hexdigest()
    assert f'response="{expected_sha}"' in sha_hdr
    assert "algorithm=SHA-256" in sha_hdr

    sess_chal = parse_auth_challenge(
        'Digest realm="sip.example.com", nonce="nsess", algorithm=MD5-sess'
    )
    sess_hdr = build_digest_auth_header(
        username="sip-user-01",
        password="secret",
        method="INVITE",
        uri=uri,
        challenge=sess_chal,
        cnonce="beef99",
    )
    ha1_base = hashlib.md5(b"sip-user-01:sip.example.com:secret").hexdigest()
    ha1_sess = hashlib.md5(f"{ha1_base}:nsess:beef99".encode()).hexdigest()
    ha2_md5 = hashlib.md5(f"INVITE:{uri}".encode()).hexdigest()
    expected_sess = hashlib.md5(f"{ha1_sess}:nsess:{ha2_md5}".encode()).hexdigest()
    assert f'response="{expected_sess}"' in sess_hdr
    assert 'cnonce="beef99"' in sess_hdr

    with pytest.raises(ValueError, match="Unsupported SIP Digest algorithm"):
        build_digest_auth_header(
            username="sip-user-01",
            password="secret",
            method="INVITE",
            uri=uri,
            challenge={"realm": "r", "nonce": "n", "algorithm": "SHA-512-BAD"},
        )


def test_sdp_supports_pcmu() -> None:
    assert sdp_supports_pcmu("v=0\r\nm=audio 24500 RTP/AVP 0 101\r\n") is True
    assert sdp_supports_pcmu("v=0\r\nm=audio 24500 RTP/AVP 8 101\r\n") is False


def test_extract_via_nat_address_parses_received_and_rport() -> None:
    from service_seeker.channels.voice.sip_bridge import extract_via_nat_address

    via = "SIP/2.0/UDP 192.168.1.42:34796;branch=z9hG4bKabc;received=203.0.113.55;rport=41234"
    assert extract_via_nat_address(via) == ("203.0.113.55", 41234)

    # Reject invalid IP / out-of-range port
    bad = "SIP/2.0/UDP 192.168.1.42:34796;received=999.999.1.1;rport=99999"
    assert extract_via_nat_address(bad) == ("", 0)


@pytest.mark.asyncio
async def test_sip_call_session_udp_lifecycle_ignores_spoof_and_sends_bye() -> None:
    import asyncio
    import socket

    sbc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sbc_sock.bind(("127.0.0.1", 0))
    sbc_sock.setblocking(False)
    sbc_port = sbc_sock.getsockname()[1]

    spoof_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    spoof_sock.bind(("127.0.0.1", 0))
    spoof_sock.setblocking(False)

    statuses: list[dict[str, object]] = []

    async def _on_status(payload: dict[str, object]) -> None:
        statuses.append(payload)

    settings = Settings(
        sip_registrar="127.0.0.1",
        sip_port=sbc_port,
        sip_username="sip-user-01",
        sip_password="secret",
    )
    pair = InProcessWebSocketPair()
    call = SipCallSession(
        session_id="sip_udp_ok",
        target="+61285038000",
        call_sid="SIP_TEST_01",
        settings=settings,
        status_callback=_on_status,
        media_ws=pair.client,
    )

    received_methods: list[str] = []
    loop = asyncio.get_running_loop()

    async def _mock_sbc() -> None:
        # 1. Receive initial INVITE
        raw1, client_addr = await loop.sock_recvfrom(sbc_sock, 4096)
        inv1 = parse_sip_message(raw1)
        received_methods.append(inv1.method)
        call_id = inv1.header("call-id")
        via = inv1.header("via")
        from_h = inv1.header("from")
        cseq1 = inv1.header("cseq")

        # Send a spoofed BYE with wrong Call-ID (must be ignored!)
        spoof_bye = (
            "BYE sip:sip-user-01@127.0.0.1 SIP/2.0\r\n"
            f"Via: {via}\r\n"
            "Call-ID: wrong-call-id\r\n"
            "CSeq: 99 BYE\r\nContent-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(spoof_sock, spoof_bye, client_addr)
        await loop.sock_sendto(sbc_sock, spoof_bye, client_addr)

        # 2. Challenge with 407 Proxy Authentication Required
        resp_407 = (
            "SIP/2.0 407 Proxy Authentication Required\r\n"
            f"Via: {via}\r\n"
            f"From: {from_h}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=sbc1\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {cseq1}\r\n"
            'Proxy-Authenticate: Digest realm="127.0.0.1", nonce="abc", qop="auth", algorithm=MD5\r\n'
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, resp_407, client_addr)

        # 3. Expect ACK then authenticated INVITE
        raw_ack, _ = await loop.sock_recvfrom(sbc_sock, 4096)
        received_methods.append(parse_sip_message(raw_ack).method)
        raw2, client_addr2 = await loop.sock_recvfrom(sbc_sock, 4096)
        inv2 = parse_sip_message(raw2)
        received_methods.append(inv2.method)
        assert "Digest " in inv2.header("proxy-authorization")

        # 4. Reply 200 OK with SDP
        sdp = "v=0\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\nm=audio 40000 RTP/AVP 0 101\r\n"
        resp_200 = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {inv2.header('via')}\r\n"
            f"From: {inv2.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=sbc2\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv2.header('cseq')}\r\n"
            "Contact: <sip:0285038000@127.0.0.1:5060>\r\n"
            "Content-Type: application/sdp\r\n"
            f"Content-Length: {len(sdp)}\r\n\r\n{sdp}"
        ).encode()
        await loop.sock_sendto(sbc_sock, resp_200, client_addr2)

        raw_ack2, _ = await loop.sock_recvfrom(sbc_sock, 4096)
        received_methods.append(parse_sip_message(raw_ack2).method)

        # 5. Receive BYE after hangup() and reply 200 OK
        raw_bye, client_addr3 = await loop.sock_recvfrom(sbc_sock, 4096)
        bye_msg = parse_sip_message(raw_bye)
        received_methods.append(bye_msg.method)
        bye_ok = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {bye_msg.header('via')}\r\n"
            f"From: {bye_msg.header('from')}\r\n"
            f"To: {bye_msg.header('to')}\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {bye_msg.header('cseq')}\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, bye_ok, client_addr3)

    try:
        sbc_task = asyncio.create_task(_mock_sbc())
        call_task = asyncio.create_task(call.run())

        for _ in range(50):
            if any(s.get("status") == "answered" for s in statuses):
                break
            await asyncio.sleep(0.02)
        assert any(s.get("status") == "answered" for s in statuses)

        await call.hangup()
        await asyncio.wait_for(asyncio.gather(sbc_task, call_task), timeout=3.0)
        assert received_methods == ["INVITE", "ACK", "INVITE", "ACK", "BYE"]
    finally:
        sbc_sock.close()
        spoof_sock.close()


@pytest.mark.asyncio
async def test_sip_call_session_ring_timeout_sends_cancel_and_emits_no_answer() -> None:
    import asyncio
    import socket

    sbc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sbc_sock.bind(("127.0.0.1", 0))
    sbc_sock.setblocking(False)
    sbc_port = sbc_sock.getsockname()[1]

    statuses: list[dict[str, object]] = []

    async def _on_status(payload: dict[str, object]) -> None:
        statuses.append(payload)

    settings = Settings(
        sip_registrar="127.0.0.1",
        sip_port=sbc_port,
        sip_username="sip-user-01",
        sip_password="secret",
    )
    call = SipCallSession(
        session_id="sip_ring_to",
        target="+61285038000",
        call_sid="SIP_TEST_02",
        settings=settings,
        status_callback=_on_status,
        ring_timeout_secs=0.2,
    )
    loop = asyncio.get_running_loop()
    received_methods: list[str] = []

    async def _mock_sbc() -> None:
        raw1, client_addr = await loop.sock_recvfrom(sbc_sock, 4096)
        inv = parse_sip_message(raw1)
        received_methods.append(inv.method)
        call_id = inv.header("call-id")
        ring = (
            "SIP/2.0 180 Ringing\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=r1\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, ring, client_addr)

        raw_cancel, client_addr2 = await loop.sock_recvfrom(sbc_sock, 4096)
        cancel_msg = parse_sip_message(raw_cancel)
        received_methods.append(cancel_msg.method)
        ok_cancel = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {cancel_msg.header('via')}\r\n"
            f"From: {cancel_msg.header('from')}\r\n"
            f"To: {cancel_msg.header('to')}\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {cancel_msg.header('cseq')}\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, ok_cancel, client_addr2)
        resp_487 = (
            "SIP/2.0 487 Request Terminated\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=r1\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            "Content-Length: 0\r\n\r\n"
        ).encode()
        await loop.sock_sendto(sbc_sock, resp_487, client_addr2)
        raw_ack, _ = await loop.sock_recvfrom(sbc_sock, 4096)
        received_methods.append(parse_sip_message(raw_ack).method)

    try:
        sbc_task = asyncio.create_task(_mock_sbc())
        call_task = asyncio.create_task(call.run())
        await asyncio.wait_for(asyncio.gather(sbc_task, call_task), timeout=3.0)
        assert received_methods == ["INVITE", "CANCEL", "ACK"]
        assert any(s.get("status") == "no-answer" for s in statuses)
    finally:
        sbc_sock.close()


@pytest.mark.asyncio
async def test_sip_bridge_client_forwards_status_across_reconnect() -> None:
    sent1: list[dict[str, object]] = []
    sent2: list[dict[str, object]] = []

    async def _send1(payload: dict[str, object]) -> None:
        sent1.append(payload)

    async def _send2(payload: dict[str, object]) -> None:
        sent2.append(payload)

    client = SipBridgeClient(settings=Settings())
    client._active_send_json = _send1
    await client._forward_status({"type": "call_status", "status": "ringing"})
    client._active_send_json = _send2
    await client._forward_status({"type": "call_status", "status": "completed"})

    assert len(sent1) == 1 and sent1[0]["status"] == "ringing"
    assert len(sent2) == 1 and sent2[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_rtp_to_ws_loop_emits_comfort_silence_during_gap_after_initial_audio() -> None:
    import asyncio
    import base64
    import json

    class _FakeWs:
        def __init__(self) -> None:
            self.messages: list[dict[str, object]] = []

        async def send(self, raw: str) -> None:
            self.messages.append(json.loads(raw))

    settings = Settings()
    call = SipCallSession(
        session_id="sip_gap_ok",
        target="+61285038000",
        call_sid="SIP_GAP_01",
        settings=settings,
    )
    pkt = build_rtp_packet(
        payload_type=0,
        seq=1,
        timestamp=160,
        ssrc=1234,
        payload=b"\x55" * 160,
    )
    call._rtp_queue.put_nowait((pkt, ("127.0.0.1", 5000)))
    ws = _FakeWs()
    loop_task = asyncio.create_task(call._rtp_to_ws_loop(ws))
    await asyncio.sleep(0.24)
    call._stop_event.set()
    await asyncio.wait_for(loop_task, timeout=1.5)

    assert len(ws.messages) >= 2
    first_payload = ws.messages[0]["media"]["payload"]  # type: ignore[index]
    assert first_payload == base64.b64encode(b"\x55" * 160).decode("ascii")
    silence_b64 = base64.b64encode(b"\xff" * 160).decode("ascii")
    assert any(
        msg["media"]["payload"] == silence_b64  # type: ignore[index]
        for msg in ws.messages[1:]
    )

    # Without any initial inbound RTP packet, zero frames are emitted
    call_empty = SipCallSession(
        session_id="sip_gap_empty",
        target="+61285038000",
        call_sid="SIP_GAP_02",
        settings=settings,
    )
    ws_empty = _FakeWs()
    empty_task = asyncio.create_task(call_empty._rtp_to_ws_loop(ws_empty))
    await asyncio.sleep(0.18)
    call_empty._stop_event.set()
    await asyncio.wait_for(empty_task, timeout=1.5)
    assert ws_empty.messages == []


@pytest.mark.asyncio
async def test_sip_keepalive_and_options_481_terminates_call() -> None:
    """Answered SIP call sends CRLF NAT keepalives and hangs up if OPTIONS probe gets 481."""
    import asyncio
    import socket

    sbc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sbc_sock.bind(("127.0.0.1", 0))
    sbc_sock.setblocking(False)
    sbc_port = sbc_sock.getsockname()[1]

    settings = Settings(
        sip_registrar="127.0.0.1",
        sip_port=sbc_port,
        sip_username="testuser",
        sip_password="secret",
    )
    statuses: list[dict[str, object]] = []

    async def _on_status(payload: dict[str, object]) -> None:
        statuses.append(payload)

    call = SipCallSession(
        session_id="sip_opt_481",
        target="+61285038000",
        call_sid="SIP_OPT_481",
        settings=settings,
        status_callback=_on_status,
        ring_timeout_secs=2.0,
    )
    # Speed up timers for unit test and skip real WS connection
    call.SIP_KEEPALIVE_INTERVAL_SECS = 0.04
    call.RTP_INACTIVITY_PROBE_SECS = 0.12
    call.RTP_LIVENESS_TIMEOUT_SECS = 0.2
    call._start_media_bridge = lambda: None  # type: ignore[method-assign]

    loop = asyncio.get_running_loop()
    saw_keepalive = False
    saw_options = False

    async def _mock_sbc() -> None:
        nonlocal saw_keepalive, saw_options
        raw1, client_addr = await loop.sock_recvfrom(sbc_sock, 4096)
        inv = parse_sip_message(raw1)
        call_id = inv.header("call-id")
        sdp = (
            "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\n"
            "t=0 0\r\nm=audio 40000 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"
        )
        ok_200 = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=srv1\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            f"Contact: <sip:0285038000@127.0.0.1:{sbc_port}>\r\n"
            "Content-Type: application/sdp\r\n"
            f"Content-Length: {len(sdp)}\r\n\r\n{sdp}"
        ).encode()
        await loop.sock_sendto(sbc_sock, ok_200, client_addr)

        # Expect ACK, then CRLF keepalive(s), then OPTIONS
        for _ in range(10):
            raw, addr = await loop.sock_recvfrom(sbc_sock, 4096)
            if raw == b"\r\n\r\n":
                saw_keepalive = True
                # Echo CRLF pong back to verify client ignores it cleanly
                await loop.sock_sendto(sbc_sock, b"\r\n", addr)
                continue
            msg = parse_sip_message(raw)
            if msg.method == "ACK":
                continue
            if msg.method == "OPTIONS":
                saw_options = True
                resp_481 = (
                    "SIP/2.0 481 Call/Transaction Does Not Exist\r\n"
                    f"Via: {msg.header('via')}\r\n"
                    f"From: {msg.header('from')}\r\n"
                    f"To: {msg.header('to')}\r\n"
                    f"Call-ID: {call_id}\r\n"
                    f"CSeq: {msg.header('cseq')}\r\n"
                    "Content-Length: 0\r\n\r\n"
                ).encode()
                await loop.sock_sendto(sbc_sock, resp_481, addr)
                return

    try:
        sbc_task = asyncio.create_task(_mock_sbc())
        call_task = asyncio.create_task(call.run())
        await asyncio.wait_for(asyncio.gather(sbc_task, call_task), timeout=3.0)
        assert saw_keepalive is True
        assert saw_options is True
        assert any(
            s.get("status") == "completed" and "481" in str(s.get("detail", "")) for s in statuses
        )
    finally:
        sbc_sock.close()


@pytest.mark.asyncio
async def test_sip_options_200_ok_keeps_alive_then_timeout_terminates() -> None:
    """200 OK to in-dialog OPTIONS keeps the call alive; subsequent unanswered probe hangs up."""
    import asyncio
    import socket

    sbc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sbc_sock.bind(("127.0.0.1", 0))
    sbc_sock.setblocking(False)
    sbc_port = sbc_sock.getsockname()[1]

    settings = Settings(
        sip_registrar="127.0.0.1",
        sip_port=sbc_port,
        sip_username="testuser",
        sip_password="secret",
    )
    statuses: list[dict[str, object]] = []

    async def _on_status(payload: dict[str, object]) -> None:
        statuses.append(payload)

    call = SipCallSession(
        session_id="sip_opt_to",
        target="+61285038000",
        call_sid="SIP_OPT_TO",
        settings=settings,
        status_callback=_on_status,
        ring_timeout_secs=2.0,
    )
    call.SIP_KEEPALIVE_INTERVAL_SECS = 10.0
    call.RTP_INACTIVITY_PROBE_SECS = 0.06
    call.RTP_LIVENESS_COOLDOWN_SECS = 0.06
    call.RTP_LIVENESS_TIMEOUT_SECS = 0.1
    call._start_media_bridge = lambda: None  # type: ignore[method-assign]

    loop = asyncio.get_running_loop()
    options_seen = 0

    async def _mock_sbc() -> None:
        nonlocal options_seen
        raw1, client_addr = await loop.sock_recvfrom(sbc_sock, 4096)
        inv = parse_sip_message(raw1)
        call_id = inv.header("call-id")
        sdp = (
            "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\n"
            "t=0 0\r\nm=audio 40000 RTP/AVP 0\r\na=rtpmap:0 PCMU/8000\r\n"
        )
        ok_200 = (
            "SIP/2.0 200 OK\r\n"
            f"Via: {inv.header('via')}\r\n"
            f"From: {inv.header('from')}\r\n"
            "To: <sip:0285038000@127.0.0.1>;tag=srv2\r\n"
            f"Call-ID: {call_id}\r\n"
            f"CSeq: {inv.header('cseq')}\r\n"
            f"Contact: <sip:0285038000@127.0.0.1:{sbc_port}>\r\n"
            "Content-Type: application/sdp\r\n"
            f"Content-Length: {len(sdp)}\r\n\r\n{sdp}"
        ).encode()
        await loop.sock_sendto(sbc_sock, ok_200, client_addr)

        for _ in range(10):
            raw, addr = await loop.sock_recvfrom(sbc_sock, 4096)
            if not raw.strip():
                continue
            msg = parse_sip_message(raw)
            if msg.method == "ACK":
                continue
            if msg.method == "OPTIONS":
                options_seen += 1
                if options_seen == 1:
                    # First probe: dialog still alive
                    resp_200 = (
                        "SIP/2.0 200 OK\r\n"
                        f"Via: {msg.header('via')}\r\n"
                        f"From: {msg.header('from')}\r\n"
                        f"To: {msg.header('to')}\r\n"
                        f"Call-ID: {call_id}\r\n"
                        f"CSeq: {msg.header('cseq')}\r\n"
                        "Content-Length: 0\r\n\r\n"
                    ).encode()
                    await loop.sock_sendto(sbc_sock, resp_200, addr)
                else:
                    # Second probe: drop silently to test timeout teardown
                    return

    try:
        sbc_task = asyncio.create_task(_mock_sbc())
        call_task = asyncio.create_task(call.run())
        await asyncio.wait_for(asyncio.gather(sbc_task, call_task), timeout=3.0)
        assert options_seen == 2
        assert any(
            s.get("status") == "completed" and "RTP inactivity" in str(s.get("detail", ""))
            for s in statuses
        )
    finally:
        sbc_sock.close()


def test_sip_in_dialog_inactive_hold_pauses_rtp_liveness_flag() -> None:
    call = SipCallSession(
        session_id="sip_hold_flag",
        target="+61285038000",
        call_sid="SIP_HOLD_01",
        settings=Settings(),
    )
    call._local_ip = "127.0.0.1"
    call._local_sip_port = 5060
    call._local_rtp_port = 40000
    call._send_sip = lambda *_a, **_kw: None  # type: ignore[method-assign]

    hold_invite = parse_sip_message(
        b"INVITE sip:test@127.0.0.1:5060 SIP/2.0\r\n"
        b"Via: SIP/2.0/UDP 127.0.0.1:5060;branch=z9hG4bK1\r\n"
        b"From: <sip:remote@127.0.0.1>;tag=r1\r\n"
        b"To: <sip:test@127.0.0.1>;tag=l1\r\n"
        b"Call-ID: c1\r\n"
        b"CSeq: 2 INVITE\r\n"
        b"Content-Type: application/sdp\r\n\r\n"
        b"v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\n"
        b"t=0 0\r\nm=audio 40000 RTP/AVP 0\r\na=inactive\r\n"
    )
    call._handle_in_dialog_refresh(hold_invite, ("127.0.0.1", 5060))
    assert call._rtp_hold_inactive is True

    resume_invite = parse_sip_message(
        b"INVITE sip:test@127.0.0.1:5060 SIP/2.0\r\n"
        b"Via: SIP/2.0/UDP 127.0.0.1:5060;branch=z9hG4bK2\r\n"
        b"From: <sip:remote@127.0.0.1>;tag=r1\r\n"
        b"To: <sip:test@127.0.0.1>;tag=l1\r\n"
        b"Call-ID: c1\r\n"
        b"CSeq: 3 INVITE\r\n"
        b"Content-Type: application/sdp\r\n\r\n"
        b"v=0\r\no=- 1 3 IN IP4 127.0.0.1\r\ns=-\r\nc=IN IP4 127.0.0.1\r\n"
        b"t=0 0\r\nm=audio 40000 RTP/AVP 0\r\na=sendrecv\r\n"
    )
    call._handle_in_dialog_refresh(resume_invite, ("127.0.0.1", 5060))
    assert call._rtp_hold_inactive is False
