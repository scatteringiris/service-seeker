"""Simulated Contact Centre TwiML webhook router (`/test-cc`) for live Twilio PSTN loopback verification."""

from typing import Any
from xml.sax.saxutils import escape as xml_escape

from fastapi import APIRouter, Request, Response

from service_seeker.config import Settings, get_settings
from service_seeker.core.models import utc_now


class LoopbackContactCentreState:
    """In-memory telemetry store for the `/test-cc` Twilio PSTN loopback contact centre."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all recorded carrier DTMF and speech events."""
        self.call_sids: list[str] = []
        self.digits_received: list[str] = []
        self.speech_results: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def record_event(self, step: str, **payload: Any) -> None:
        """Record a timestamped carrier webhook step."""
        entry = {
            "timestamp": utc_now().isoformat(),
            "step": step,
            **payload,
        }
        self.events.append(entry)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all loopback telemetry."""
        return {
            "call_sids": list(self.call_sids),
            "digits_received": list(self.digits_received),
            "speech_results": list(self.speech_results),
            "events": list(self.events),
        }


def create_twilio_loopback_router(
    settings: Settings | None = None,
    state: LoopbackContactCentreState | None = None,
) -> APIRouter:
    """Create the `/test-cc` APIRouter implementing the 4-step PSTN contact centre."""
    resolved_settings = settings or get_settings()
    cc_state = state or LoopbackContactCentreState()
    router = APIRouter(prefix="/test-cc", tags=["test-cc"])

    def _action_url(path: str) -> str:
        base = resolved_settings.public_base_url.rstrip("/")
        return xml_escape(f"{base}/test-cc/{path.lstrip('/')}", {'"': "&quot;"})

    @router.get("/telemetry")
    async def get_loopback_telemetry() -> dict[str, Any]:
        """Return recorded carrier DTMF and speech telemetry for `/test-cc`."""
        return cc_state.snapshot()

    @router.post("/reset")
    async def reset_loopback_telemetry() -> dict[str, str]:
        """Reset recorded telemetry before starting a new PSTN loopback call."""
        cc_state.reset()
        return {"status": "reset"}

    @router.post("")
    @router.post("/incoming")
    async def test_cc_incoming(request: Request) -> Response:
        """Step 1: Answer inbound PSTN call and play IVR menu with `<Gather input="dtmf">`."""
        form = await request.form()
        call_sid = str(form.get("CallSid") or "")
        from_num = str(form.get("From") or "")
        to_num = str(form.get("To") or "")
        if call_sid and call_sid not in cc_state.call_sids:
            cc_state.call_sids.append(call_sid)
        cc_state.record_event(
            "incoming_ivr", call_sid=call_sid, from_number=from_num, to_number=to_num
        )

        action = _action_url("ivr-choice")
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            '  <Pause length="2"/>\n'
            f'  <Gather input="dtmf" numDigits="1" timeout="14" action="{action}" method="POST">\n'
            '    <Say voice="Polly.Joanna">Welcome to Acme Broadband. For sales, press 1. For NBN technical support, press 2.</Say>\n'
            "  </Gather>\n"
            f'  <Redirect method="POST">{action}</Redirect>\n'
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    @router.post("/ivr-choice")
    async def test_cc_ivr_choice(request: Request) -> Response:
        """Step 2: Verify carrier DTMF `<Gather>` digits and play hold announcement + pause."""
        form = await request.form()
        call_sid = str(form.get("CallSid") or "")
        digits = str(form.get("Digits") or "")
        if digits:
            cc_state.digits_received.append(digits)
        cc_state.record_event("ivr_choice", call_sid=call_sid, digits=digits)

        pickup_url = _action_url("human-pickup")
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            '  <Pause length="3"/>\n'
            '  <Say voice="Polly.Joanna">Please hold while we connect you to an agent. Your call is important to us, please continue to hold.</Say>\n'
            '  <Pause length="7"/>\n'
            f'  <Redirect method="POST">{pickup_url}</Redirect>\n'
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    @router.post("/human-pickup")
    async def test_cc_human_pickup(request: Request) -> Response:
        """Step 3: Live human representative Sarah answers and listens via `<Gather input="speech">`."""
        form = await request.form()
        call_sid = str(form.get("CallSid") or "")
        cc_state.record_event("human_pickup", call_sid=call_sid)

        reply_url = _action_url("human-reply")
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            '  <Say voice="Polly.Joanna">Hello, thanks for waiting, this is Sarah from NBN technical support, how can I help you today?</Say>\n'
            f'  <Gather input="speech" speechTimeout="3" timeout="15" action="{reply_url}" method="POST"/>\n'
            f'  <Redirect method="POST">{reply_url}</Redirect>\n'
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    @router.post("/human-reply")
    async def test_cc_human_reply(request: Request) -> Response:
        """Step 4: Record what Twilio's carrier STT heard our S2S bot say and provide technician booking."""
        form = await request.form()
        call_sid = str(form.get("CallSid") or "")
        speech_result = str(form.get("SpeechResult") or "")
        confidence = str(form.get("Confidence") or "")
        if speech_result:
            cc_state.speech_results.append(
                {
                    "stage": "initial_request",
                    "speech_result": speech_result,
                    "confidence": confidence,
                }
            )
        cc_state.record_event(
            "human_reply",
            call_sid=call_sid,
            speech_result=speech_result,
            confidence=confidence,
        )

        goodbye_url = _action_url("human-goodbye")
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            '  <Say voice="Polly.Joanna">Thanks for confirming ticket I N C 9 8 7 6 5. Your technician is booked for tomorrow between 9 AM and 12 PM with reference NBN 4 4 5 5. Is there anything else I can help with today?</Say>\n'
            f'  <Gather input="speech" speechTimeout="3" timeout="15" action="{goodbye_url}" method="POST"/>\n'
            f'  <Redirect method="POST">{goodbye_url}</Redirect>\n'
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    @router.post("/human-goodbye")
    async def test_cc_human_goodbye(request: Request) -> Response:
        """Step 5: Record the bot's closing confirmation speech and hang up cleanly."""
        form = await request.form()
        call_sid = str(form.get("CallSid") or "")
        speech_result = str(form.get("SpeechResult") or "")
        confidence = str(form.get("Confidence") or "")
        if speech_result:
            cc_state.speech_results.append(
                {
                    "stage": "closing_confirmation",
                    "speech_result": speech_result,
                    "confidence": confidence,
                }
            )
        cc_state.record_event(
            "human_goodbye",
            call_sid=call_sid,
            speech_result=speech_result,
            confidence=confidence,
        )

        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            '  <Say voice="Polly.Joanna">Have a great day, goodbye!</Say>\n'
            '  <Pause length="3"/>\n'
            "  <Hangup/>\n"
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    return router
