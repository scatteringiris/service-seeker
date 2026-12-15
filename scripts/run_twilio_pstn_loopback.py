#!/usr/bin/env python3
"""Live Twilio PSTN Loopback E2E Verification (Stage 2) via MCP + `/test-cc` TwiML webhooks."""

import argparse
import asyncio
import json
import sys
import time
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from service_seeker.channels.voice.driver import create_twilio_client
from service_seeker.config import get_settings
from service_seeker.core.models import TERMINAL_STATES


async def run_stage2_pstn_loopback(
    *,
    local_base_url: str = "http://127.0.0.1:8765",
    preferred_target: str = "",
    timeout_secs: float = 110.0,
) -> dict[str, Any]:
    """Run a 100% real Twilio PSTN call through `/test-cc` and verify carrier DTMF + speech."""
    settings = get_settings()
    if not settings.twilio_account_sid or not settings.openai_api_key:
        raise RuntimeError("Twilio and OpenAI credentials are required for Stage 2 PSTN loopback.")

    twilio_client = create_twilio_client(settings)
    numbers = await asyncio.to_thread(twilio_client.incoming_phone_numbers.list)
    if not numbers:
        raise RuntimeError("No incoming phone numbers found in Twilio account.")

    target_num_obj = None
    for num in numbers:
        if num.phone_number == preferred_target:
            target_num_obj = num
            break
    if target_num_obj is None:
        for num in numbers:
            if num.phone_number == settings.twilio_phone_number:
                target_num_obj = num
                break
    if target_num_obj is None:
        target_num_obj = numbers[0]

    target_phone = str(target_num_obj.phone_number)
    target_sid = str(target_num_obj.sid)
    orig_voice_url = str(target_num_obj.voice_url or "")
    orig_voice_method = str(target_num_obj.voice_method or "POST")
    orig_voice_app_sid = str(target_num_obj.voice_application_sid or "")

    loopback_voice_url = f"{settings.public_base_url.rstrip('/')}/test-cc/incoming"
    print(
        f"==> [Stage 2] Target PSTN number: {target_phone} ({target_sid})\n"
        f"    Saving original voice_url={orig_voice_url!r} (app_sid={orig_voice_app_sid!r})\n"
        f"    Temporarily pointing to loopback TwiML: {loopback_voice_url}"
    )

    def _set_number_webhook(url: str, method: str, app_sid: str) -> None:
        twilio_client.incoming_phone_numbers(target_sid).update(
            voice_url=url,
            voice_method=method,
            voice_application_sid=app_sid,
        )

    await asyncio.to_thread(_set_number_webhook, loopback_voice_url, "POST", "")

    try:
        async with httpx.AsyncClient(timeout=15.0) as http_client:
            reset_resp = await http_client.post(f"{local_base_url.rstrip('/')}/test-cc/reset")
            reset_resp.raise_for_status()

        headers: dict[str, str] = {}
        if settings.mcp_bearer_token:
            headers["Authorization"] = f"Bearer {settings.mcp_bearer_token}"

        mcp_url = f"{local_base_url.rstrip('/')}/mcp"
        print(f"==> [Stage 2] Connecting to MCP server at {mcp_url}...")

        async with (
            httpx.AsyncClient(headers=headers, timeout=120.0) as mcp_http_client,
            streamable_http_client(mcp_url, http_client=mcp_http_client) as (
                read_stream,
                write_stream,
            ),
            ClientSession(read_stream, write_stream) as mcp_session,
        ):
            await mcp_session.initialize()

            print(
                f"==> [Stage 2] Calling start_service_session -> dialing {target_phone} from {settings.twilio_phone_number}..."
            )
            start_res = await mcp_session.call_tool(
                "start_service_session",
                arguments={
                    "channel": "voice",
                    "target": target_phone,
                    "company_name": "Acme Broadband",
                    "caller_name": "Alex",
                    "routing_goal": "Navigate the IVR to NBN technical support by pressing 2",
                    "resolution_goal": (
                        "Confirm the status of NBN fault ticket #INC98765 under Alex and "
                        "note the technician appointment window and reference code"
                    ),
                    "context_facts": {
                        "fault_ticket": "INC98765",
                        "account_holder": "Alex",
                    },
                    "allowed_decisions": [
                        "Accept and confirm the technician booking tomorrow between 9 AM and 12 PM",
                    ],
                    "disclose_ai": True,
                },
            )
            start_data = json.loads(start_res.content[0].text)  # type: ignore[union-attr]
            session_id = start_data["session_id"]
            print(
                f"    Session started: session_id={session_id} | "
                f"provider_sid={start_data.get('provider_sid')} | state={start_data.get('state')}"
            )

            deadline = time.monotonic() + timeout_secs
            latest_status: dict[str, Any] = start_data
            seen_states: list[str] = [str(start_data.get("state"))]

            while time.monotonic() < deadline:
                status_res = await mcp_session.call_tool(
                    "get_session_status",
                    arguments={
                        "session_id": session_id,
                        "wait_for_change_secs": 6.0,
                    },
                )
                latest_status = json.loads(status_res.content[0].text)  # type: ignore[union-attr]
                cur_state = str(latest_status.get("state") or "")
                if not seen_states or seen_states[-1] != cur_state:
                    seen_states.append(cur_state)
                print(
                    f"    [Poll] state={cur_state} | dtmf={latest_status.get('dtmf_history')} | "
                    f"hold_filtered={latest_status.get('hold_announcements_filtered')} | "
                    f"turns={len(latest_status.get('transcript') or [])}"
                )
                if cur_state in {s.value for s in TERMINAL_STATES}:
                    # Wait up to 14s for any trailing closing speech to be captured by /test-cc/human-goodbye
                    for _ in range(7):
                        async with httpx.AsyncClient(timeout=10.0) as http_client:
                            cc_resp = await http_client.get(
                                f"{local_base_url.rstrip('/')}/test-cc/telemetry"
                            )
                            cc_snap = cc_resp.json()
                        steps_done = {e.get("step") for e in cc_snap.get("events", [])}
                        if "human_goodbye" in steps_done:
                            break
                        await asyncio.sleep(2.0)
                    status_res = await mcp_session.call_tool(
                        "get_session_status",
                        arguments={"session_id": session_id, "wait_for_change_secs": 1.0},
                    )
                    latest_status = json.loads(status_res.content[0].text)  # type: ignore[union-attr]
                    break

                # Also check if carrier /test-cc has already reached human_goodbye and completed
                async with httpx.AsyncClient(timeout=10.0) as http_client:
                    cc_resp = await http_client.get(
                        f"{local_base_url.rstrip('/')}/test-cc/telemetry"
                    )
                    cc_snap = cc_resp.json()
                steps_done = {e.get("step") for e in cc_snap.get("events", [])}
                if "human_goodbye" in steps_done and cur_state == "in_conversation":
                    # Give complete_call / status-callback up to 8s to finalize naturally
                    await asyncio.sleep(6.0)
                    status_res = await mcp_session.call_tool(
                        "get_session_status",
                        arguments={"session_id": session_id, "wait_for_change_secs": 2.0},
                    )
                    latest_status = json.loads(status_res.content[0].text)  # type: ignore[union-attr]
                    break

            # Ensure call is ended if still active
            if str(latest_status.get("state")) not in {s.value for s in TERMINAL_STATES}:
                await mcp_session.call_tool(
                    "end_service_session",
                    arguments={
                        "session_id": session_id,
                        "reason": "Stage 2 PSTN loopback evaluation completed",
                    },
                )

        async with httpx.AsyncClient(timeout=10.0) as http_client:
            cc_resp = await http_client.get(f"{local_base_url.rstrip('/')}/test-cc/telemetry")
            cc_telemetry = cc_resp.json()

        carrier_dtmf_ok = "2" in cc_telemetry.get("digits_received", [])
        session_dtmf_ok = "2" in (latest_status.get("dtmf_history") or [])
        hold_filtered_ok = int(latest_status.get("hold_announcements_filtered") or 0) >= 1
        carrier_stt_ok = len(cc_telemetry.get("speech_results") or []) >= 1

        result = {
            "target_phone": target_phone,
            "from_phone": settings.twilio_phone_number,
            "session_id": latest_status.get("session_id"),
            "outbound_call_sid": latest_status.get("provider_sid"),
            "inbound_call_sids": cc_telemetry.get("call_sids"),
            "seen_states": seen_states,
            "final_session_status": latest_status,
            "carrier_test_cc_telemetry": cc_telemetry,
            "assertions": {
                "carrier_gather_detected_inband_dtmf_2": carrier_dtmf_ok,
                "session_recorded_dtmf_2": session_dtmf_ok,
                "hold_announcement_filtered_on_pstn": hold_filtered_ok,
                "carrier_gather_transcribed_bot_speech": carrier_stt_ok,
            },
        }
        result["all_passed"] = all(result["assertions"].values())
        return result

    finally:
        print(
            f"==> [Stage 2] Restoring {target_phone} ({target_sid}) original webhook: "
            f"voice_url={orig_voice_url!r}, app_sid={orig_voice_app_sid!r}..."
        )
        await asyncio.to_thread(
            _set_number_webhook,
            orig_voice_url,
            orig_voice_method,
            orig_voice_app_sid,
        )
        print("==> [Stage 2] Target phone number webhook restored cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 Live Twilio PSTN Loopback Test.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8765",
        help="Local base URL of the running service-seeker server.",
    )
    parser.add_argument(
        "--target",
        default="",
        help="Preferred Twilio phone number in account to dial for PSTN loopback.",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write JSON telemetry.")
    args = parser.parse_args()

    result = asyncio.run(
        run_stage2_pstn_loopback(
            local_base_url=args.base_url,
            preferred_target=args.target,
        )
    )
    print("\n================ STAGE 2 TWILIO PSTN LOOPBACK SCORECARD ================")
    print(json.dumps(result, indent=2))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

    if not result.get("all_passed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
