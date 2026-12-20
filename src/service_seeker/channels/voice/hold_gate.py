"""Hold & IVR Turn Stop Strategy with optimistic OpenAI Realtime audio buffer commit/clear."""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Literal

from loguru import logger
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    VADParamsUpdateFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import VADUserTurnStartStrategy
from pipecat.turns.user_stop.base_user_turn_stop_strategy import BaseUserTurnStopStrategy

from service_seeker.core.loop_detector import (
    HOLD_ANNOUNCEMENT_PATTERNS,
    HUMAN_PICKUP_PATTERNS,
    IVR_MENU_PATTERNS,
    classify_hold_utterance_heuristic,
    is_mid_call_hold_request,
)
from service_seeker.core.models import SessionState
from service_seeker.core.session_manager import ManagedSession

HoldVerdict = Literal["hold_announcement", "human_agent", "ivr_menu"]

_LIVE_CONVERSATION_STATES: frozenset[SessionState] = frozenset(
    {SessionState.IN_CONVERSATION, SessionState.NEEDS_USER_INPUT}
)


class PhaseGatedVADUserTurnStartStrategy(VADUserTurnStartStrategy):
    """Run local VAD turn-start/interruption only during Phase A (IVR/Hold), not live conversation.

    During `IN_CONVERSATION` / `NEEDS_USER_INPUT`, OpenAI Realtime's native `semantic_vad` owns
    turn-taking and barge-in so acoustic noise bursts (barks, clicks, call-centre chatter) never
    falsely interrupt the agent mid-sentence.
    """

    def __init__(self, session: ManagedSession) -> None:
        super().__init__()
        self._session = session

    async def process_frame(self, frame: Frame) -> None:
        if self._session.status.state in _LIVE_CONVERSATION_STATES:
            return
        await super().process_frame(frame)


class HoldAndIVRTurnStopStrategy(BaseUserTurnStopStrategy):
    """Custom Pipecat user turn stop strategy that filters hold loops at $0.00 S2S cost.

    While in `WAITING_IN_QUEUE` or `NAVIGATING_AUTOMATION`, incoming audio is buffered in
    OpenAI Realtime's uncommitted input buffer while `OpenAISTTService` transcribes it.
    When VAD detects speech stop, this strategy inspects the transcript via 0ms regex +
    `TfidfLoopDetector` (and optional `gemini-decision-1` / `gpt-5-nano` fallback):
      - If it is a repeating hold announcement or empty noise/music burst, it clears
        OpenAI Realtime's input buffer (`input_audio_buffer.clear`) and closes the
        Pipecat turn with `enable_user_speaking_frames=False` so `UserStoppedSpeakingFrame`
        is never broadcast and OpenAI Realtime never generates a response.
      - If it is a live human pickup, it transitions to `IN_CONVERSATION`, tightens VAD
        to `stop_secs=0.6`, and closes the turn with `enable_user_speaking_frames=True`
        so OpenAI Realtime immediately commits the human greeting already in its buffer.
    """

    def __init__(
        self,
        *,
        session: ManagedSession,
        clear_realtime_buffer_callback: Callable[[], Awaitable[None]],
        set_realtime_paused_callback: Callable[[bool], None] | None = None,
        ambiguous_classifier_callback: Callable[[str], Awaitable[HoldVerdict]] | None = None,
        on_human_pickup_callback: Callable[[str], Awaitable[None]] | None = None,
        on_ivr_prompt_callback: Callable[[str, bool], Awaitable[None]] | None = None,
        on_remote_human_turn_callback: Callable[[str], Awaitable[None]] | None = None,
        on_enter_hold_callback: Callable[[], Awaitable[None]] | None = None,
        stt_wait_timeout: float = 4.0,
        classifier_timeout: float = 3.5,
    ) -> None:
        super().__init__()
        self._session = session
        self._clear_realtime_buffer_callback = clear_realtime_buffer_callback
        self._set_realtime_paused_callback = set_realtime_paused_callback
        self._ambiguous_classifier_callback = ambiguous_classifier_callback
        self._on_human_pickup_callback = on_human_pickup_callback
        self._on_ivr_prompt_callback = on_ivr_prompt_callback
        self._on_remote_human_turn_callback = on_remote_human_turn_callback
        self._on_enter_hold_callback = on_enter_hold_callback
        self._stt_wait_timeout = stt_wait_timeout
        self._classifier_timeout = classifier_timeout

        self._user_speaking: bool = False
        self._turn_parts: list[str] = []
        self._carried_turn_parts: list[str] = []
        self._transcript_event: asyncio.Event = asyncio.Event()
        self._eval_task: asyncio.Task[None] | None = None
        self._awaiting_stt_for_stopped_turn: bool = False
        self._late_transcript_kinds: deque[Literal["interrupted", "timed_out"]] = deque()
        self._last_vad_stop_at: float = 0.0

    @property
    def _turn_text(self) -> str:
        return " ".join(self._turn_parts).strip()

    @property
    def decision_scheduled(self) -> bool:
        """Return True while an asynchronous STT/classification evaluation task is active."""
        return self._eval_task is not None and not self._eval_task.done()

    def _cancel_eval_task(self) -> None:
        if self._eval_task is not None and not self._eval_task.done():
            self._eval_task.cancel()
        self._eval_task = None

    async def handle_user_turn_started(self) -> None:
        """Reset turn-scoped transcript state at the start of a user turn."""
        self._cancel_eval_task()
        self._turn_parts.clear()
        self._carried_turn_parts.clear()
        self._transcript_event.clear()

    async def handle_user_turn_stopped(self) -> None:
        """Clean up turn-scoped state when the user turn ends."""
        if self._awaiting_stt_for_stopped_turn:
            self._late_transcript_kinds.append("timed_out")
            self._awaiting_stt_for_stopped_turn = False
        self._cancel_eval_task()
        self._turn_parts.clear()
        self._carried_turn_parts.clear()
        self._transcript_event.clear()

    async def cleanup(self) -> None:
        """Cancel any pending evaluation task on pipeline cleanup."""
        self._cancel_eval_task()
        await super().cleanup()

    async def _clear_buffer(self, reason: str) -> None:
        """Clear the uncommitted OpenAI Realtime input audio buffer and pause until next speech."""
        logger.debug(f"[HoldGate] Clearing Realtime buffer: {reason}")
        await self._clear_realtime_buffer_callback()
        if self._set_realtime_paused_callback is not None:
            self._set_realtime_paused_callback(True)

    async def process_frame(self, frame: Frame) -> None:
        """Process VAD and STT frames to decide whether to commit or clear the Realtime buffer."""
        await super().process_frame(frame)

        if isinstance(frame, (VADUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
            if self._awaiting_stt_for_stopped_turn:
                self._late_transcript_kinds.append("interrupted")
                self._awaiting_stt_for_stopped_turn = False
            self._user_speaking = True
            self._cancel_eval_task()
            self._turn_parts.clear()
            self._transcript_event.clear()
            if self._set_realtime_paused_callback is not None:
                self._set_realtime_paused_callback(False)
            return

        if isinstance(frame, TranscriptionFrame):
            cleaned = frame.text.strip()
            if cleaned:
                self._session.driver_context["bot_spoke_since_last_remote_turn"] = False
                if (
                    self._session.status.state in _LIVE_CONVERSATION_STATES
                    and self._on_remote_human_turn_callback is not None
                ):
                    await self._on_remote_human_turn_callback(cleaned)
            if self._late_transcript_kinds:
                kind = self._late_transcript_kinds.popleft()
                self._handle_late_transcript(cleaned, kind)
                return
            self._awaiting_stt_for_stopped_turn = False
            if cleaned:
                if (
                    self._session.status.state in _LIVE_CONVERSATION_STATES
                    and not self.decision_scheduled
                ):
                    self._session.add_transcript("remote_human", cleaned)
                    if is_mid_call_hold_request(cleaned) and not any(
                        p.search(cleaned) for p in HUMAN_PICKUP_PATTERNS
                    ):
                        last_ack_at = float(
                            self._session.driver_context.get("last_agent_turn_stopped_at") or 0.0
                        )
                        if self._last_vad_stop_at > 0.0 and last_ack_at >= self._last_vad_stop_at:
                            self._session.driver_context.pop(
                                "pending_hold_after_agent_ack_at", None
                            )
                            self._session.driver_context.pop("pending_hold_after_agent_ack", None)
                            self._session.driver_context["introduced_for_current_human"] = False
                            self._session.driver_context["had_prior_human"] = True
                            self._session.set_state(
                                SessionState.WAITING_IN_QUEUE,
                                detail="Mid-call hold active after agent ack",
                            )
                            if self._on_enter_hold_callback is not None:
                                await self._on_enter_hold_callback()
                            await self._clear_buffer("Mid-call hold active after agent ack")
                            await self.push_frame(VADParamsUpdateFrame(VADParams(stop_secs=0.9)))
                        else:
                            self._session.driver_context["pending_hold_after_agent_ack_at"] = (
                                time.monotonic()
                            )
                    return
                self._turn_parts.append(cleaned)
            self._transcript_event.set()
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
            now = time.monotonic()
            self._last_vad_stop_at = now
            self._cancel_eval_task()

            state = self._session.status.state
            armed_at = self._session.driver_context.pop("pending_hold_after_agent_ack_at", None)
            legacy_armed = self._session.driver_context.pop("pending_hold_after_agent_ack", False)
            if state == SessionState.IN_CONVERSATION and (
                (isinstance(armed_at, (int, float)) and (now - armed_at) <= 10.0) or legacy_armed
            ):
                self._session.set_state(
                    SessionState.WAITING_IN_QUEUE,
                    detail="Mid-call hold active after agent hold request",
                )
                state = SessionState.WAITING_IN_QUEUE

            if state in _LIVE_CONVERSATION_STATES:
                if self._turn_text:
                    text_now = self._turn_text
                    self._session.add_transcript("remote_human", text_now)
                    if is_mid_call_hold_request(text_now) and not any(
                        p.search(text_now) for p in HUMAN_PICKUP_PATTERNS
                    ):
                        self._session.driver_context["pending_hold_after_agent_ack_at"] = (
                            time.monotonic()
                        )
                    self._turn_parts.clear()
                    self._transcript_event.clear()
                refreshing = bool(
                    self._session.driver_context.get("realtime_refresh_in_progress", False)
                )
                await self.report_user_turn_stopped(enable_user_speaking_frames=not refreshing)
                return

            if not self._turn_text:
                self._awaiting_stt_for_stopped_turn = True
            self._eval_task = asyncio.create_task(self._evaluate_stopped_turn(state))

    async def _wait_for_transcript(self) -> str:
        """Wait up to `_stt_wait_timeout` for a non-empty transcript to arrive."""
        if self._turn_text:
            return self._turn_text

        try:
            await asyncio.wait_for(self._transcript_event.wait(), timeout=self._stt_wait_timeout)
        except TimeoutError:
            pass
        return self._turn_text

    def _handle_late_transcript(
        self, cleaned: str, kind: Literal["interrupted", "timed_out"]
    ) -> None:
        """Process a late STT segment whose turn either restarted or timed out in flight."""
        if not cleaned:
            return
        state = self._session.status.state
        if kind == "timed_out":
            if any(p.search(cleaned) for p in HOLD_ANNOUNCEMENT_PATTERNS):
                self._session.loop_detector.add_and_check(cleaned)
                self._session.record_hold_filtered(cleaned)
                self._session.add_transcript("remote_automation", cleaned, filtered=True)
            elif state in _LIVE_CONVERSATION_STATES:
                self._session.add_transcript("remote_human", cleaned)
            else:
                self._session.add_transcript("remote_automation", cleaned)
            return

        if state in _LIVE_CONVERSATION_STATES:
            self._session.add_transcript("remote_human", cleaned)
            if is_mid_call_hold_request(cleaned) and not any(
                p.search(cleaned) for p in HUMAN_PICKUP_PATTERNS
            ):
                self._session.driver_context["pending_hold_after_agent_ack_at"] = time.monotonic()
            return

        if any(p.search(cleaned) for p in HOLD_ANNOUNCEMENT_PATTERNS):
            self._session.loop_detector.add_and_check(cleaned)
            self._session.record_hold_filtered(cleaned)
            self._session.add_transcript("remote_automation", cleaned, filtered=True)
            return

        if state == SessionState.WAITING_IN_QUEUE:
            mid_call_hold = any(
                t.speaker == "remote_human" for t in self._session.status.transcript
            )
            if (
                classify_hold_utterance_heuristic(
                    cleaned, self._session.loop_detector, mid_call_hold=mid_call_hold
                )
                == "hold_announcement"
            ):
                self._session.record_hold_filtered(cleaned)
                self._session.add_transcript("remote_automation", cleaned, filtered=True)
            else:
                self._carried_turn_parts.append(cleaned)
            return

        if any(p.search(cleaned) for p in HUMAN_PICKUP_PATTERNS):
            self._carried_turn_parts.append(cleaned)
        else:
            if state == SessionState.CONNECTING:
                self._session.set_state(
                    SessionState.NAVIGATING_AUTOMATION,
                    detail="Initial automated prompt detected",
                )
            self._session.add_transcript("remote_automation", cleaned)

    async def _evaluate_stopped_turn(self, state_at_stop: SessionState) -> None:
        """Evaluate the completed utterance during hold or IVR navigation."""
        text = await self._wait_for_transcript()
        if self._awaiting_stt_for_stopped_turn:
            # STT timed out and is still in flight; track its late TranscriptionFrame when it arrives
            self._late_transcript_kinds.append("timed_out")
            self._awaiting_stt_for_stopped_turn = False
        if self._user_speaking:
            return

        if self._carried_turn_parts:
            combined_parts = [*self._carried_turn_parts]
            if text:
                combined_parts.append(text)
            text = " ".join(combined_parts).strip()
            self._carried_turn_parts.clear()

        self._turn_parts.clear()
        self._transcript_event.clear()

        if state_at_stop == SessionState.WAITING_IN_QUEUE:
            await self._evaluate_hold_utterance(text)
        else:
            await self._evaluate_automation_utterance(text)

    async def _evaluate_hold_utterance(self, text: str) -> None:
        """Triage an utterance while in WAITING_IN_QUEUE."""
        if not text:
            await self._clear_buffer("Empty STT transcript during hold (likely vocal music/noise)")
            await self.report_user_turn_stopped(enable_user_speaking_frames=False)
            return

        mid_call_hold = any(t.speaker == "remote_human" for t in self._session.status.transcript)
        verdict = classify_hold_utterance_heuristic(
            text, self._session.loop_detector, mid_call_hold=mid_call_hold
        )
        if verdict == "ambiguous":
            if self._ambiguous_classifier_callback is not None:
                try:
                    verdict = await asyncio.wait_for(
                        self._ambiguous_classifier_callback(text),
                        timeout=self._classifier_timeout,
                    )
                except Exception:
                    verdict = "human_agent"
            else:
                verdict = "human_agent"

        if verdict == "hold_announcement":
            self._session.record_hold_filtered(text)
            self._session.add_transcript("remote_automation", text, filtered=True)
            await self._clear_buffer(f"Filtered hold announcement: {text}")
            await self.report_user_turn_stopped(enable_user_speaking_frames=False)
            return

        if verdict == "ivr_menu":
            is_keypad = any(p.search(text) for p in IVR_MENU_PATTERNS)
            self._session.driver_context["suppress_tts_for_keypad_ivr"] = is_keypad
            self._session.add_transcript("remote_automation", text)
            self._session.set_state(
                SessionState.NAVIGATING_AUTOMATION,
                detail="Queue IVR prompt detected",
            )
            if self._on_ivr_prompt_callback is not None:
                await self._on_ivr_prompt_callback(text, is_keypad)
                await self.report_user_turn_stopped(enable_user_speaking_frames=False)
                return
            await self.report_user_turn_stopped(enable_user_speaking_frames=True)
            return

        # Live human representative pickup
        self._session.driver_context["suppress_tts_for_keypad_ivr"] = False
        self._session.driver_context.pop("pending_hold_after_agent_ack_at", None)
        self._session.driver_context["pending_hold_after_agent_ack"] = False
        self._session.add_transcript("remote_human", text)
        if is_mid_call_hold_request(text) and not any(
            p.search(text) for p in HUMAN_PICKUP_PATTERNS
        ):
            self._session.driver_context["pending_hold_after_agent_ack_at"] = time.monotonic()
        self._session.set_state(
            SessionState.IN_CONVERSATION,
            detail="Live human pickup detected",
        )
        await self.push_frame(VADParamsUpdateFrame(VADParams(stop_secs=0.6)))
        if self._on_human_pickup_callback is not None:
            await self._on_human_pickup_callback(text)
            await self.report_user_turn_stopped(enable_user_speaking_frames=False)
            return
        await self.report_user_turn_stopped(enable_user_speaking_frames=True)

    async def _evaluate_automation_utterance(self, text: str) -> None:
        """Triage an utterance while in NAVIGATING_AUTOMATION or CONNECTING."""
        if not text:
            await self._clear_buffer("Empty STT transcript during automation navigation")
            await self.report_user_turn_stopped(enable_user_speaking_frames=False)
            return

        matches_hold = any(p.search(text) for p in HOLD_ANNOUNCEMENT_PATTERNS)
        matches_human = any(p.search(text) for p in HUMAN_PICKUP_PATTERNS)
        matches_ivr = any(p.search(text) for p in IVR_MENU_PATTERNS)
        agent_already_spoke = any(t.speaker == "agent" for t in self._session.status.transcript)

        verdict: HoldVerdict | None = None
        if matches_hold and not matches_human:
            verdict = "hold_announcement"
        elif matches_human and not matches_hold:
            verdict = "human_agent"
        elif (
            agent_already_spoke
            and not matches_ivr
            and not matches_hold
            and self._ambiguous_classifier_callback is not None
        ):
            try:
                verdict = await asyncio.wait_for(
                    self._ambiguous_classifier_callback(text),
                    timeout=self._classifier_timeout,
                )
            except Exception:
                verdict = "ivr_menu"

        if verdict == "hold_announcement":
            self._session.loop_detector.add_and_check(text)
            if self._session.status.state != SessionState.WAITING_IN_QUEUE:
                self._session.set_state(
                    SessionState.WAITING_IN_QUEUE,
                    detail="Hold announcement detected",
                )
                if self._on_enter_hold_callback is not None:
                    try:
                        await self._on_enter_hold_callback()
                    except Exception as exc:
                        logger.warning(f"[HoldGate] on_enter_hold_callback failed: {exc}")
            self._session.record_hold_filtered(text)
            self._session.add_transcript("remote_automation", text, filtered=True)
            await self._clear_buffer(f"Filtered hold announcement: {text}")
            await self.report_user_turn_stopped(enable_user_speaking_frames=False)
            return

        if verdict == "human_agent":
            self._session.driver_context["suppress_tts_for_keypad_ivr"] = False
            self._session.driver_context.pop("pending_hold_after_agent_ack_at", None)
            self._session.driver_context["pending_hold_after_agent_ack"] = False
            self._session.add_transcript("remote_human", text)
            self._session.set_state(
                SessionState.IN_CONVERSATION,
                detail="Direct human pickup detected",
            )
            await self.push_frame(VADParamsUpdateFrame(VADParams(stop_secs=0.6)))
            if self._on_human_pickup_callback is not None:
                await self._on_human_pickup_callback(text)
                await self.report_user_turn_stopped(enable_user_speaking_frames=False)
                return
            await self.report_user_turn_stopped(enable_user_speaking_frames=True)
            return

        if self._session.status.state == SessionState.CONNECTING:
            self._session.set_state(
                SessionState.NAVIGATING_AUTOMATION,
                detail="Initial automated prompt detected",
            )
        is_keypad = any(p.search(text) for p in IVR_MENU_PATTERNS)
        self._session.driver_context["suppress_tts_for_keypad_ivr"] = is_keypad
        self._session.add_transcript("remote_automation", text)
        if self._on_ivr_prompt_callback is not None:
            await self._on_ivr_prompt_callback(text, is_keypad)
            await self.report_user_turn_stopped(enable_user_speaking_frames=False)
            return
        await self.report_user_turn_stopped(enable_user_speaking_frames=True)
