# Architecture & Design Decisions

This document captures the core architectural patterns, non-obvious telephony/Pipecat gotchas, and operational invariants behind `unhold`. Read this alongside [docs/DESIGN_DECISIONS.md](DESIGN_DECISIONS.md) (design principles & numbered ADR log) before modifying voice pipelines, conferencing, or persistent state.

---

## 1. Unified Media-Stream Adapter Pattern (Voice)

All outbound voice transports — **Local SIP** (`InProcessServerWebSocket` in `channels/voice/sip_bridge.py`), **Outbound Twilio** (FastAPI `WebSocket`), and **Synthetic E2E harnesses** (`InProcessWebSocketPair`) — speak the **Twilio Media Streams JSON protocol** (`{"event": "media", "streamSid": "...", "media": {"payload": "<base64 8kHz G.711 mu-law>"}}`).

**Why:**
- One single Pipecat pipeline (`run_voice_pipeline` in `channels/voice/pipeline.py`) handles every voice transport without transport-specific branches.
- One transparent WebSocket proxy (`ConferenceBridgeWebSocket` in `channels/voice/conference.py`) enables 3-way live owner conferencing on **every** transport (local SIP, Twilio, and synthetic E2E) without requiring carrier conference rooms or a second residential VoIP SIP channel.

---

## 2. Pipecat 1.16, `gpt-live-1.2`, & OpenAI Realtime Gotchas

These behaviours were discovered through live PSTN and synthetic E2E testing and must be preserved:

1. **Continuous clock on `OpenAILiveLLMService` (`gpt-live-*`):**
   - `gpt-live-1.2` is continuously clocked; dropping `InputAudioRawFrame` freezes its clock and causes OpenAI to expire the session after 30s (`context_injection_incomplete`). Whenever input must be muted (only `owner_on_conference` or `realtime_refresh_in_progress`), substitute digital silence (`\x00` bytes) in `_LiveInputAudioGateProcessor` rather than dropping frames.
   - Always configure a silent backend `system_instruction` on `ResponsesDelegation` (`gpt-6-luna`) and omit half-duplex `enter_hold_mode`/`stay_silent` tools in Live mode so delegated tool calls (`press_dtmf`, `hang_up`) do not narrate status updates back onto the phone line.
   - On a mid-call `gpt-live` → `gpt-realtime` cutover, clear `gpt-live`'s 37-character tool `call_id`s from the shared `LLMContext` (`context.set_messages([])`) before `OpenAIRealtimeLLMService` syncs it, because the Realtime API enforces a 32-character `item.call_id` cap.
2. **`LLMMessagesAppendFrame` is silently ignored by `OpenAIRealtimeLLMService`:**
   - Never rely on `LLMMessagesAppendFrame(..., run_llm=True)` for live nudges, `send_session_instruction`, inbound opening greetings, or post-conference resume.
   - Always use `inject_realtime_prompt()` (`channels/voice/pipeline.py`), which routes `SessionCommentaryAppendEvent` / `SessionThinkingAppendEvent` for `gpt-live-*` and `ConversationItemCreateEvent` + `ResponseCreateEvent(output_modalities=["audio"])` for `gpt-realtime*`.
3. **Upstream `TranscriptionFrame` direction:**
   - `OpenAIRealtimeLLMService` emits caller `TranscriptionFrame`s **upstream** toward `LLMUserAggregator`, not downstream.
   - In `channels/voice/inbound.py`, `_InboundUserTranscriptObserver` sits *before* `realtime_llm` to capture caller turns, while `_InboundTranscriptObserver` sits *after* `realtime_llm` to capture agent `TTSTextFrame` turns. Do not handle `TranscriptionFrame` in both or caller lines will duplicate.
4. **Opening greeting & pickup startup latency (outbound & inbound):**
   - **Outbound Local SIP (`sip_bridge.py`):** Pre-warms `InProcessMediaWebSocket` with 20ms silence frames during `SIP 180 Ringing` so `gpt-live-1.2` finishes its WebSocket handshake and `session.started` *before* `200 OK` answer, eliminating pickup lag.
   - **Inbound (`inbound.py`):** Runs on `gpt-live-1.2` + `gpt-6-luna` delegation (falling back to `OpenAIRealtimeLLMService` for non-live models) and awaits both `StartFrame` and `_wait_for_realtime_ready` before triggering the opening greeting cue.
5. **120ms onset jitter buffer (`_OutputJitterBufferProcessor`) & immediate disconnect cleanup:**
   - Both outbound (`pipeline.py`) and inbound (`inbound.py`) pipelines run a shared 120ms non-blocking onset jitter buffer ahead of `_AudioTapProcessor` and `transport.output()`, eliminating audible mid-sentence micro-gaps from trans-Pacific WebSocket jitter while flushing cleanly on `TTSStoppedFrame` and clearing immediately on `InterruptionFrame`.
   - `FastAPIWebsocketTransport` does not automatically emit `EndFrame` when a caller hangs up; always register `@transport.event_handler("on_client_disconnected")` to queue `EndFrame()`.
   - Local SIP (`sip_bridge.py`) sends RFC 5626 `\r\n\r\n` UDP NAT keepalives every 20s during answered calls so carrier `SIP BYE` packets are never dropped by home router NAT conntrack, backed by a 12s RTP-inactivity in-dialog `OPTIONS` liveness probe (`481`/timeout teardown, paused on explicit remote `a=inactive`/`a=recvonly` holds).
6. **Pipecat 1.16 aggregator API:**
   - Pass `user_params=LLMUserAggregatorParams(...)` imported from `pipecat.processors.aggregators.llm_response_universal` (not `LLMContextAggregatorPair.UserParams`).
7. **Voice accent neutrality:**
   - Do **not** include nationality/accent adjectives (e.g. *"Australian tone"*) in OpenAI voice prompts (`marin`/`cedar` voices); it causes the model to adopt a forced/caricatured accent. Use natural, low-key conversational phrasing rules instead.

---

## 3. Recording-First-In-`finally` Invariant

In both `pipeline.py` (outbound) and `inbound.py` (inbound):
1. Save the stereo WAV (`Left` = remote/owner, `Right` = agent/ringback) and initial `.json` sidecar **first** inside `finally:`, **before** any external network call (OpenAI post-call summary, triage, or email/SMS notification).
2. Refresh the `.json` sidecar after post-call summarization completes.

**Why:** If a call is cancelled, times out, or hits an OpenAI/SMTP error during wrap-up, the audio recording and raw transcript are already safely persisted on disk.

---

## 4. Hold Defense, Full-Duplex Crossover, & Voice Pacing

- **Ears-Open `gpt-live-1.2` + Automatic 5-Minute Crossover (`channels/voice/pipeline.py`):**
  - Every outbound call starts on `gpt-live-1.2` (`OpenAILiveLLMService` + `gpt-6-luna` delegation) **100% ears-open**, pre-informed via system prompt and silent `SessionThinkingAppendEvent` to stay quiet during disclaimers/hold announcements, press keypad DTMF silently, answer voice IVRs concisely, and greet live humans immediately.
  - Meanwhile, Silero VAD + `OpenAISTTService` + `HoldAndIVRTurnStopStrategy` run passively upstream (3-tier triage: 0 ms regex + NumPy `TfidfLoopDetector` → `gemini-decision-1` → `gpt-6-luna`).
  - If an **initial hold** or a **human-initiated transfer to another queue** exceeds `LIVE_HOLD_SWITCH_TO_REALTIME_SECS` (default `300s`, configurable; never triggered on a brief human lookup hold), `_SwitchableVoiceLLMProcessor` performs a one-way make-before-break crossover to `gpt-realtime-2.1` (`turn_detection=False`, `InputAudioBufferClearEvent`, **\$0/min** remaining hold cost, identical `marin` voice), aborting cleanly if a human speaks during the handshake.
- **Warm-Standby Optimistic Buffering on `gpt-realtime` (`channels/voice/hold_gate.py`):**
  - Once on `gpt-realtime-2.1` (after a 5-minute crossover or when configured as the primary model), hold announcements/music trigger `InputAudioBufferClearEvent` (**\$0 S2S cost**); live human pickup transitions to `IN_CONVERSATION` (`semantic_vad`, `eagerness="auto"`, `VADParams(stop_secs=0.5)`) with fenced `<untrusted_remote_speech>` pickup cues.
- **Anti-Firehose Opening & Pacing (`channels/voice/prompts.py`):**
  - Outbound calls open with one brief high-level sentence (never dumping claim/account numbers, regos, or checklists in turn 1) and deliver details one at a time in grouped spoken digits (`format_spoken_digits`).
  - Assistant callback mobile (`twilio_phone_number`) and email (`email_username`) are passed at runtime from `.env` and offered **only** if an issue cannot be resolved on the spot.

---

## 5. Live 3-Way Owner Conferencing (`conference_owner`)

Implemented in `channels/voice/conference.py`, `pipeline.py`, and `inbound.py`:

- **Pushback-first, non-blocking dial:** `conference_owner(reason)` is only registered on outbound calls. It enforces a per-session cap (2 dials), 60s cooldown, and pending-dial double-dial guard, returning `{"status": "dialing"}` immediately so the AI stays responsive while the owner's phone rings.
- **Whisper + Press-1 screen:** Twilio dials the owner's mobile from the assistant's Twilio number and plays a private `<Gather numDigits="1">` whisper (*"`<company>` is on the line needing you for `<reason>`. Press 1 to join"*). This prevents mobile voicemail from ever bridging onto the representative's line.
- **40ms Byte-Level FIFO Mixer:** `ConferenceBridgeWebSocket` forwards Rep ↔ Owner μ-law frames directly and mixes Owner audio into Pipecat's input (recorder + STT) via a `bytearray` FIFO primed to **320 bytes (40ms)** and capped at **1600 bytes (200ms)**. A frame-by-frame `deque.popleft()` without a jitter cushion causes 20ms micro-gaps under network jitter.
- **Soft AU Ringback (`400 + 425 Hz`):** Plays on the rep's line while dialing (`0.4s ON / 0.2s OFF / 0.4s ON / 2.0s OFF`), automatically holds off for 1.2s whenever the AI is actively sending TTS frames (preventing audio interleaving), taps into `recorder.add_agent()` so ringback is audible in recordings, and stops immediately on join or timeout.
- **Mute-until-resume & Active Teardown:** `bridge.owner_active = True` is set *before* `on_owner_joined`, and `owner_on_conference` remains `True` during `_on_owner_left` until *after* owner audio transcription and `inject_realtime_prompt` finish (with `finally:` cleanup). Watcher timeout is 50s (> 25s ring + whisper + 12s Gather), and `hangup_twilio_call` actively terminates the owner's Twilio leg on timeout or if the rep hangs up mid-ring.

---

## 6. Persistent Cases vs. Ephemeral Sessions

- **`ManagedSession` (`core/session_manager.py`):** Represents one single contact on one channel. Outbound voice/webchat/portal sessions live in memory; email threads persist in `email_sessions.json`.
- **`ServiceCase` (`core/case_store.py`):** Represents an overarching multi-channel issue persisted to `~/.local/share/unhold/cases.json` (`0600` atomic temp write + `fsync`, cross-process `fcntl.flock`, and `.corrupt.<ts>` backup on parse errors).
  - Supports `aliases` (e.g. an insurer case linked to a repairer or assessment centre).
  - Passing `case_id` to `start_service_session` verifies org/alias match, injects non-sensitive `references` + fenced verified `prior_case_history`, and auto-records `session_started` / `session_completed`.
- **Owner FYI / Forward-to-Case (`channels/email/mailbox_monitor.py`):**
  - Verified owner forwards (`SPF=pass`, `DKIM=pass`, `DMARC=pass`) are always captured and held in `CaseStore` (matching an existing open Case by `case_id`/reference/org or creating a new Case) with full email context and safe attachments saved under `case_attachments_dir` (`0700`/`0600`), archived under `Unhold/Handled`, and confirmed by reply — never initiating outbound contact until you pick up the case in your MCP client. (Closing a case via `"resolved"` still requires an explicit owner top note.)
- **Conditional Scheduled Follow-Ups (`core/scheduler.py`):**
  - Combining `scheduled_for`, `case_id`, and `only_if_no_case_reply=True` records `only_if_no_reply_since`.
  - Right before firing, the scheduler polls any active email sessions linked to `case_id` via IMAP and automatically marks the job `"skipped"` (emailing the owner) if the case is resolved/closed or received a genuine verified inbound provider reply (`direction == "inbound"` for `inbound_email`, `inbound_call`, or `inbound_sms`). Internal `owner_note` updates, automated email receipts (`auto_acknowledgement`), and unverified inbound spam never suppress a scheduled follow-up.

---

## 7. Multi-Provider Missions, Public Webforms, & Outbound SMS

- **`MissionStore` & `MissionRunner` (`core/mission.py`):**
  - Coordinates multi-day, multi-vendor goals (e.g. booking a trade or comparing quotes) across `webform`, `email`, `sms`, and `voice` in `sequential` or `parallel_quotes` mode.
  - Persisted to `~/.local/share/unhold/missions.json` (`flock` + `0600` atomic write + corrupt/partial backups).
  - **Strict vendor isolation:** Automatically creates one isolated `ServiceCase` per candidate so quotes and details never leak across competing businesses.
  - Uses `mission_model` (`gpt-6.2-sol`) to classify resolved outcomes (`booked` vs `awaiting_reply` vs `needs_owner_approval` vs `declined`), schedules `wait_before_escalate_hours` timers, tears down sibling sessions on completion, recovers stale in-memory session pointers on restart, and integrates with owner SMS commands (`status`, `go`, `next`, `cancel`, `help` — all case-insensitive).
- **`WebformChannelDriver` (`channels/webform/`):**
  - Playwright + multimodal DOM/Vision loop (`gpt-6.2-sol`) that indexes interactive elements across the main page and embedded booking `<iframe>`s (`f0_*`, `f1_*`, ...), supports batch field filling, `dry_run=True` pre-submit interception, CAPTCHA/WAF detection (never bypasses; aborts cleanly in Mission mode to trigger fallback), and single-use per-click payment/binding approval gates.
- **`SmsChannelDriver` (`channels/sms_driver.py`):**
  - Outbound Twilio SMS channel for tradies with AI disclosure, per-session (5) and per-number daily (8) caps, and automatic `STOP`/`UNSUBSCRIBE` opt-out enforcement wired into `/twilio/sms`.

---

## 8. OpenAI GPT-6.x Responses API Compatibility (`core/llm_compat.py`)

- OpenAI's GPT-6.x reasoning models (`gpt-6.2-sol`, `gpt-6.3-astra`) reject function tools on `/v1/chat/completions` and require `/v1/responses` for tool calling with reasoning enabled.
- `create_tool_completion()` in `core/llm_compat.py` transparently routes `gpt-6*` tool-calling turns (including multimodal screenshots and `role="developer"` live user instructions) through `client.responses.create(..., reasoning={"effort": "low"})` while returning a ChatCompletion-shaped object (`choices[0].message.content` / `.tool_calls`), keeping all drivers (`webform`, `portal`, `webchat`, `email`) and ChatCompletion-based test mocks working seamlessly.
- For non-tool JSON summaries (`summarize_voice_call`, inbound triage, rolling summaries), pass `reasoning_effort="low"` on `gpt-6*` models with a 15 s timeout so summaries complete in ~2 s; for the hold-gate fallback classifier (`gpt-6-luna`), pass `reasoning_effort="none"` and `max_completion_tokens=64`.

---

## 9. Two-Way Google Calendar & Read-Only iCloud CalDAV (`core/calendar.py`)

- Lightweight async Google Calendar API v3 client (`httpx`, zero heavy SDKs) supporting **Google Cloud Service Account RS256 JWT** (zero 7-day expiry, recommended) or standard OAuth 2.0 refresh tokens (`~/.config/unhold/gcal_token.json`). Service Account `token_uri` is host-validated (`https://*.googleapis.com`), and concurrent OAuth refreshes are serialized via an `asyncio.Lock` while holding `fcntl.flock` only during short disk reads/writes.
- **Optional Read-Only Apple iCloud CalDAV (`ICloudCalDAVClient`):** Merges personal/family Apple Calendar events (with RFC 5545 `DURATION` support and strict `https://*.icloud.com` host/redirect validation) strictly read-only into `list_events()` and `get_availability()` with an explicit work-diary caveat.
- **Availability reading:** Prioritizes explicit `Available` / `Available: <topic>` events on the assistant's shared calendar and falls back to weekday business-hours Free/Busy across Google + iCloud calendars. Ignores `"transparent"` (Free) and declined events, and strips private trailing labels from non-matching fallback `Available:` blocks so personal notes never leak into outbound prompts or SMS.
- **Booking creation:** `create_calendar_event` writes confirmed appointments to the assistant's Google Calendar and optionally invites the owner so bookings sync immediately to phone and Mac. `MissionRunner.start_mission` auto-populates `availability` from Calendar when omitted.

---

## 10. Outbound Voice FIFO Queue & Resource Concurrency

- **Voice (`channels/voice/driver.py`):** Enforces 1 concurrent outbound voice call via a synchronous claim + FIFO queue (`_outbound_queue`), waiting for both terminal session state and SIP/pipeline task teardown (with a 90 s `CONNECTING` timeout bound so a lost webhook can never wedge the queue) plus a 5 s post-call cooldown so residential Local SIP trunks never drop outbound RTP on a second channel. Cancelled queued calls are cleanly removed before dialing.
- **Scheduler (`core/scheduler.py`):** Enforces per-resource buckets (`voice`, `persistent_browser`) for scheduled jobs while allowing `email`, `webform`, and `sms` jobs to run in parallel. Excludes inbound receptionist calls (`driver_context["inbound"]`) from blocking outbound voice schedules.
- **Persistent Browser Profile (`channels/webchat/driver.py` & `channels/portal/driver.py`):** Both drivers share `_ACTIVE_USER_DATA_DIRS` so concurrent `portal` and `webchat` sessions never collide on Chromium's `SingletonLock`.

---

## 11. HTTP & WebSocket Endpoints (Server Mode)

- `GET /health` — Service health, active session count, and SIP bridge status.
- `POST / GET / DELETE /mcp` — Stateless Streamable HTTP MCP endpoint (bearer token and/or OAuth 2.1 access tokens with RFC 9728 discovery).
- `GET /.well-known/oauth-protected-resource`, `/.well-known/oauth-authorization-server` — OAuth 2.1 discovery for Claude, ChatGPT, and Gemini connectors.
- `POST /oauth/register`, `GET/POST /oauth/authorize`, `POST /oauth/token`, `POST /oauth/revoke` — Single-user OAuth 2.1 + PKCE (`S256`) + DCR server.
- `POST /twilio/sms` — Signed Twilio inbound SMS webhook (owner commands + external SMS receptionist).
- `POST /twilio/voice-inbound`, `WS /twilio/voice-ws/{session_id}` — Signed inbound voice receptionist webhook (with `_PrewarmedTwilioWebSocket` ringback pre-warm for ~150 ms post-answer speech) and Twilio Media Streams WebSocket.
- `GET /attachments/{token}/{filename}` — Stateless HMAC-SHA256 short-lived download endpoint for Case/Portal attachments (`Content-Security-Policy: default-src 'none'; sandbox`).
- `GET /handoff/{token}/`, `GET /unhold/handoff/{token}/`, `POST .../resume`, `WS .../websockify` — On-demand token-gated noVNC live browser takeover gateway (port `6080`, supporting Docker+Caddy, direct VPS, and SSH-tunnel deployments).
- `POST /twilio/owner-conference-twiml/{session_id}`, `POST /twilio/owner-conference-gather/{session_id}`, `POST /twilio/owner-conference-status/{session_id}`, `WS /twilio/owner-leg-ws/{session_id}` — Live 3-way owner conferencing whisper, Press-1 screen, status callback, and media bridge.
- `POST /twiml/{session_id}`, `WS /ws/{session_id}`, `POST /status-callback/{session_id}` — Outbound Twilio voice TwiML, media WebSocket, and call lifecycle webhook.
- `WS /sip-bridge/control` — Authenticated remote SIP bridge control channel.
