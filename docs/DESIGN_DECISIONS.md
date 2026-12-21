# Design Principles & Decision Log

This document records the core design principles and architectural decision records (ADRs) behind `service-seeker`. Its goal is to preserve **why** the system is built the way it is—including rejected alternatives and empirical lessons from live PSTN, email, SMS, and browser runs—so future changes do not accidentally re-introduce solved problems.

---

## Core Design Principles

1. **Human-First Responsiveness Over Brittle Gating**
   When a live human answers a phone call or returns from hold, the assistant must hear them natively and respond immediately and naturally. Never leave the voice model deaf on pickup just to simplify state management; prefer native full-duplex listening (`gpt-live-1.2`) over heavy external turn gates.
2. **Code-Enforced Guardrails, Not Prompt-Enforced Hopes**
   Security, privacy, and operational invariants belong in deterministic Python code, not system prompts. Owner email CCs, attachment allowlists/deny-lists, binding-action payment gates, webhook HMAC validation, OAuth 2.1 enforcement, and PII checks are all enforced in code.
3. **MCP-First Orchestration, Passive Inbox Staging**
   Complex workflows (portal logins, multi-vendor missions, scheduled follow-ups) belong in an MCP client with full user context. Inbound owner emails are staged passively into persistent `ServiceCase`s (with attachments) rather than autonomously triggering unconfirmed outbound contact.
4. **Bounded Cost Without Per-Provider Micromanagement**
   Avoid asking users to maintain fragile per-provider engine or tuning flags. Use sensible automatic mechanisms (such as the one-way 5-minute hold crossover from `gpt-live` to `gpt-realtime`) to cap worst-case hold spend while keeping configuration minimal.
5. **Untrusted Remote I/O by Default**
   Everything received from a remote party—web pages, vendor emails, forwarded bodies, SMS replies, and remote phone STT transcripts—is treated as untrusted data. Fence it explicitly, strip/escape closing tags, and never allow remote text to execute privileged actions or inherit owner authority.
6. **Zero-LLM Handling of Sensitive Credentials & Human-Only Gates**
   Never pass 2FA/OTP codes, bank/card credentials, or passwords through an LLM when a direct human handoff (noVNC / SMS / 3-way owner conference) can handle it cleanly. Never bypass CAPTCHAs or WAF blocks.
7. **Every Production Bug Becomes a Permanent Test**
   Hermetic full-stack E2E tests (`tests/e2e/`) must exercise realistic production paths (including `.../service-seeker/` data directories, real FastAPI lifespans, real Chromium, real signed webhooks, and real OAuth PKCE) at \$0 in CI, complemented by opt-in `--live`/`--full` real-API harnesses for telephony and external services.

---

## Architecture Decision Log

### ADR-001: Unified Twilio Media Streams Adapter for All Voice Transports
- **Decision:** Normalize all voice transports—Local SIP (`sip_bridge.py`), Outbound Twilio, and Synthetic E2E harnesses—onto the Twilio Media Streams JSON protocol (`8 kHz G.711 μ-law`).
- **Alternatives Rejected:** Separate Pipecat transport pipelines per carrier; carrier-native SIP conference rooms for 3-way calls.
- **Rationale:** One single `run_voice_pipeline()` handles every call without carrier-specific branches, and `ConferenceBridgeWebSocket` provides 3-way live owner conferencing on every transport—including single-channel residential VoIP SIP trunks.

### ADR-002: Ears-Open Full-Duplex `gpt-live-1.2` + Silent `gpt-6-luna` Delegation for Outbound Voice
- **Decision:** Default outbound voice calls to `OpenAILiveLLMService` (`gpt-live-1.2`, voice `marin`) with `ResponsesDelegation` (`gpt-6-luna`) running **100% ears-open** across disclaimers, keypad/voice IVRs, hold queues, and human pickup. Remove half-duplex `enter_hold_mode`/`stay_silent` tools from `gpt-live` and give the delegation backend an explicit silent tool-execution `system_instruction`.
- **Alternatives Rejected:**
  - *Deafening `gpt-live` with `\x00` silence during `CONNECTING`/IVR/hold and injecting Whisper transcripts via `SessionCommentaryAppendEvent`*: Caused ~1.5–2.0s pickup lag, prevented `gpt-live` from hearing the human's actual greeting voice, and billed continuous Live audio while blinded.
  - *Dropping `InputAudioRawFrame` while gated*: Starves `gpt-live`'s continuous audio clock and causes OpenAI to expire the WebSocket after 30s (`context_injection_incomplete`).
  - *Exposing `enter_hold_mode` / `stay_silent` tools to `gpt-live` with default delegation*: `gpt-6-luna` narrated tool results back into the call (*"Still waiting in the queue"*).
- **Rationale:** Empirical live telephony tests confirmed that pre-informed, ears-open `gpt-live-1.2` natively stays silent through disclaimers and hold announcements, delegates `press_dtmf` silently when `ResponsesDelegation` has a silent backend instruction, answers voice IVRs concisely, and responds immediately to human greetings. Input silence gating (`_LiveInputAudioGateProcessor`) is retained **only** for `owner_on_conference` and `realtime_refresh_in_progress`.

### ADR-003: Automatic 5-Minute Make-Before-Break Crossover (`gpt-live` → `gpt-realtime`)
- **Decision:** Automatically switch an outbound call one-way from `gpt-live-1.2` to `gpt-realtime-2.1` (`turn_detection=False`, \$0/min hold buffering, same `marin` voice) after `live_hold_switch_to_realtime_secs` (default `300s`) in an **eligible** hold queue—specifically an **initial hold** (before any human) or a **human-initiated transfer to another queue**. Never switch when a live human puts the assistant on hold to look something up, and never switch back for that call.
- **Alternatives Rejected:**
  - *Per-provider `voice_engine: realtime` config in `profile.yaml` and MCP*: Required manual maintenance per company and forced guessing hold durations upfront.
  - *Disconnecting `gpt-live` on hold and reconnecting on pickup*: Created a deaf/reconnect window on pickup and re-triggered minimum session billing on short holds.
- **Rationale:** Caps unexpected long-hold Live spend at ~\$0.25 (5 min × \$0.05/min) with zero manual config. Because Silero VAD + Whisper STT + `HoldAndIVRTurnStopStrategy` run continuously upstream, `_SwitchableVoiceLLMProcessor` warms `gpt-realtime-2.1` in parallel while `gpt-live-1.2` stays ears-open (aborting if a human speaks during handshake), clears `gpt-live`'s 37-char tool `call_id`s from the shared `LLMContext` (avoiding OpenAI Realtime's 32-char `item.call_id` cap), seeds pre-hold context, and cuts over atomically with a 0 ms deaf window.

### ADR-004: Full-Duplex `gpt-live-1.2` for Inbound Receptionist Too
- **Decision:** Run the inbound voice receptionist (`channels/voice/inbound.py`) on the same primary voice model (`gpt-live-1.2` + `gpt-6-luna` `ResponsesDelegation` when `OPENAI_REALTIME_MODEL` starts with `gpt-live`, falling back to `OpenAIRealtimeLLMService` otherwise). Wait for both `StartFrame` and `_wait_for_realtime_ready` before triggering the opening greeting.
- **Alternatives Rejected:** Keeping inbound on `gpt-realtime-2.1` after moving outbound to `gpt-live-1.2`.
- **Rationale:** Real-world PSTN replays showed `gpt-live-1.2` is dramatically more natural and responsive on human greetings and concurrent tool lookups (`lookup_task_context` runs in `gpt-6-luna` delegation while Imogen naturally acknowledges the caller with zero dead air). Inbound calls are short (capped at 5 minutes), so Live billing is negligible and there is no hold-queue cost concern.

### ADR-005: Recording-First-In-`finally` Invariant
- **Decision:** Persist stereo WAV recordings (`Left` = remote/owner, `Right` = agent/ringback) and the initial `.json` sidecar at the top of `finally:` before running post-call summarization, triage, or notifications.
- **Alternatives Rejected:** Saving recordings after post-call LLM summary completes.
- **Rationale:** Ensures cancellation, timeouts, or transient OpenAI/SMTP errors can never lose the call audio or raw transcript.

### ADR-006: Live 3-Way Owner Conferencing via Transparent WebSocket Mixer + Press-1 Whisper
- **Decision:** Implement `conference_owner(reason)` with a pushback-first prompt rule, per-session dial cap (2) and cooldown (60s), a private Twilio `<Gather numDigits="1">` whisper to the owner, soft AU ringback (`400 + 425 Hz`) with TTS hold-off, and a 40ms byte-level FIFO audio mixer in `ConferenceBridgeWebSocket`.
- **Alternatives Rejected:** Direct blind transfer (loses assistant context/recording), carrier conference rooms (requires multi-channel SIP), or unbuffered `deque.popleft()` frame mixing (caused 20ms jitter micro-gaps).
- **Rationale:** Prevents mobile voicemail from ever bridging onto a live rep's line, keeps audio smooth under network jitter, and lets the assistant seamlessly resume after the owner hangs up.

### ADR-007: Forward-and-Hold (Option A) for Inbound Owner Emails
- **Decision:** When the owner forwards an email to the assistant's inbox, `MailboxMonitor` verifies `SPF=pass`, `DKIM=pass`, `DMARC=pass`, stages the full email and safe attachments onto a matching or new `ServiceCase` (`case_attachments_dir`), archives the message under `ServiceSeeker/Handled`, and replies with the `case_id`—without autonomously launching outbound sessions. Forwarded vendor emails (FYI forwards) count as verified provider replies for `only_if_no_case_reply` scheduled follow-ups.
- **Alternatives Rejected:**
  - *Autonomous email-to-outbound-session execution*: Lacked rich user context, risked unintended calls/emails on bare forwards, and couldn't cleanly handle missing phone numbers or portal logins.
  - *Excluding FYI forwards from `only_if_no_case_reply`*: Vendors frequently drop the assistant's CC and reply directly to the owner; forwarding that reply onto the case *should* suppress redundant scheduled chase calls.
- **Rationale:** Separates passive context ingestion (email) from deliberate action orchestration (MCP client). Closing a case via `"resolved"` still requires an explicit owner top note.

### ADR-008: Code-Enforced Owner CC & Reply-All Loop Suppression
- **Decision:** Automatically CC `email_cc_address` in code on every outbound email (`EmailChannelDriver` / `GmailSmtpImapTransport`) rather than relying on the LLM. When the owner replies-all on an active thread (or sends a bare/`FYI` forward), log it quietly via `record_owner_cc_reply` with `<untrusted_forwarded_email>` fencing instead of triggering an outbound vendor reply.
- **Alternatives Rejected:** Prompting the LLM to remember to CC the owner; forwarding raw owner email bodies into `[LIVE USER INSTRUCTION]`.
- **Rationale:** Guarantees full owner visibility on every outbound email, prevents double-emailing vendors on Reply-All, and stops prompt-injected vendor text inside forwards from hijacking owner authority.

### ADR-009: `has_prior_outbound_contact` for Natural First vs. Repeat Introductions
- **Decision:** Base first-contact introduction and AI-disclosure rules (`email/prompts.py`, `sms_driver.py`) on `has_prior_outbound_contact` (whether the assistant has previously logged an outbound/session event on the `ServiceCase`), not `bool(brief.case_id)`.
- **Alternatives Rejected:** Checking `bool(brief.case_id)` or always re-introducing on every message.
- **Rationale:** Option A creates a `ServiceCase` *before* first outbound contact; checking `bool(brief.case_id)` mistakenly skipped introductions on the very first email, while always re-introducing sounded robotic on follow-ups.

### ADR-010: Persistent Cases, Isolated Mission Cases, & Post-`"GO"` SMS Confirmation Classifier
- **Decision:** Maintain long-lived `ServiceCase`s (`cases.json`) separate from ephemeral `ManagedSession`s. In multi-vendor `Mission`s, create one isolated `ServiceCase` per candidate so quotes never cross-contaminate. After an owner approves an SMS booking with `"GO"`, classify the business's subsequent SMS reply (`confirmed` vs counter-offer/unavailable/question) before marking the session `RESOLVED` / `BOOKED`.
- **Alternatives Rejected:** Sharing one Case across competing vendors; unconditionally marking any post-`"GO"` vendor SMS reply as `BOOKED`.
- **Rationale:** Preserves vendor privacy across parallel quotes and prevents missed reschedules (e.g. *"Sorry, that slot just booked out, can you do Thursday?"*) from being silently marked booked.

### ADR-011: Outbound Voice FIFO Queue & Shared Persistent Browser Lock
- **Decision:** Serialize all outbound voice calls through a synchronous claim + FIFO queue in `VoiceChannelDriver` (with 90s `CONNECTING` teardown + 5s post-call cooldown), enforce `voice` and `persistent_browser` buckets in `SessionScheduler` (allowing `email`/`webform`/`sms` in parallel and excluding inbound voice from blocking outbound schedules), and share `_ACTIVE_USER_DATA_DIRS` across `WebchatChannelDriver` and `PortalChannelDriver`.
- **Alternatives Rejected:** Rejecting overlapping scheduled voice calls immediately; per-driver browser locks.
- **Rationale:** Residential VoIP SIP trunks support 1 active outbound RTP stream and Chromium enforces a single `SingletonLock` per user data dir; queueing prevents dropped calls and browser crashes without blocking non-conflicting channels.

### ADR-012: Scoped Attachment Allowlist with `case_attachments_dir` Exemption
- **Decision:** Validate every outbound attachment against `attachment_allowed_dirs`, a sensitive filename/extension/path deny-list (including `profile.yaml`, `recordings_dir`, `client_secret*.json`, `gcal_token_file`, `.env`, `.ssh`, `.git`), and symlink resolution—while narrowly exempting the `"service-seeker"` directory-part check **only** when the resolved path is strictly inside `case_attachments_dir`.
- **Alternatives Rejected:** Removing `"service-seeker"` from `_SENSITIVE_DIR_PARTS` (would expose `cases.json`, `oauth_state.json`, `missions.json`).
- **Rationale:** Unblocks forwarding attachments saved under `~/.local/share/service-seeker/case_attachments/` without weakening protection on state/secret files in the parent directory.

### ADR-013: Lightweight Async Google Calendar REST Client & Label-Stripping Privacy
- **Decision:** Integrate Google Calendar via direct `httpx` REST v3 calls with a `0600` OAuth refresh token (`asyncio.Lock` around refresh; `fcntl.flock` only during short disk I/O, never across `await`). Ignore `transparent` (Free) and `declined` events, and strip trailing private labels from non-matching fallback `Available:` blocks before sharing availability externally.
- **Alternatives Rejected:** Heavy `google-api-python-client` SDK; holding `fcntl.flock` across async HTTP refreshes (causes event-loop deadlock); forwarding raw personal calendar titles to vendors.
- **Rationale:** Keeps dependencies minimal, prevents event-loop deadlocks, avoids false all-day busy blocks, and prevents private event titles from leaking into outbound prompts or SMS.

### ADR-014: OpenAI GPT-6.x Responses API Compatibility Adapter (`core/llm_compat.py`)
- **Decision:** Route `gpt-6*` tool-calling turns (including multimodal screenshots and `role="developer"` live user instructions) through `/v1/responses` (`reasoning={"effort": "low"}`) via `create_tool_completion()`, returning a ChatCompletion-shaped adapter object.
- **Alternatives Rejected:** Rewriting every channel driver and test mock to native Responses API schemas; downgrading planners to non-reasoning mini models.
- **Rationale:** Lets all drivers (`webform`, `portal`, `webchat`, `email`) and unit-test mocks stay clean and uniform while running top-tier reasoning models (`gpt-6.2-sol`).

### ADR-015: 2-Tier Testing Pyramid & Zero-PII Public Repo Guardrails
- **Decision:** Pair fast \$0 hermetic unit + full-stack E2E tests (`tests/e2e/`, 7 suites running real FastAPI lifespans, UDP SIP/RTP → Pipecat voice pipeline, Chromium, OAuth PKCE, and signed webhooks in CI with a 15-minute job timeout and `autouse` env isolation) with opt-in `--live`/`--full` real-API harnesses (`scripts/run_live_e2e_suite.py`, `scripts/test_live_ivr_and_hold.py`) and local real-PSTN replay fixtures (`scripts/replay_pstn_fixtures.py`). Enforce zero personal data and noreply git commit authors via `scripts/check_secrets_and_pii.py --ci` in both `.git/hooks/pre-commit` and GitHub Actions CI.
- **Alternatives Rejected:** Running paid live-API calls automatically on script invocation or in CI; relying on manual review to keep personal info out of a public repo.
- **Rationale:** Catches real integration regressions (such as path-blocking bugs, scheduler bugs, SIP teardown bugs, and OAuth edge cases) on every commit at \$0 while preventing accidental API spend or PII leaks.

### ADR-016: SIP 180 Ringing Pre-Warm, 120ms Onset Jitter Buffer, & NAT-Safe Remote Hangup Detection
- **Decision:**
  1. **Pre-warm on `SIP 180 Ringing`:** Start `InProcessMediaWebSocket` and feed 20ms silence frames during `SIP 180 Ringing` so `gpt-live-1.2` completes its WebSocket handshake and `session.started` *before* the callee answers.
  2. **120ms non-blocking onset jitter buffer (`_OutputJitterBufferProcessor`):** Delay the start of each speech burst by 120ms on both outbound (`pipeline.py`) and inbound (`inbound.py`) voice pipelines to absorb trans-Pacific WebSocket jitter without audible mid-sentence dropouts.
  3. **NAT-safe SIP hangup & closing recognition:** Send RFC 5626 `\r\n\r\n` UDP NAT keepalives every 20s on active SIP calls so carrier `SIP BYE` packets traverse home routers immediately; pair with a 12s RTP-inactivity in-dialog `OPTIONS` liveness probe (terminating on `481`/`404`/`408`/`410` or 4s timeout, paused during explicit remote `a=inactive`/`a=recvonly` holds) and include brief closing acknowledgments (`okay`, `ok`, `sure`, etc.) in `_SHORT_CLOSING_RE`.
- **Alternatives Rejected:** Waiting for `SIP 200 OK` to open OpenAI Live (caused ~1.5–2s silent pickup delay); relying solely on `SIP BYE` without UDP keepalives (home router NAT conntrack dropped `BYE` after ~30–60s, leaving RTP-less calls open in synthetic silence); unconditional RTP silence hangup without `OPTIONS` verification (risked dropping legitimate silent holds).
- **Rationale:** Live PSTN testing confirmed 0 ms dropped pickup audio (`session.started` completes ~400 ms before answer), 0 mid-sentence micro-gaps, and reliable immediate remote hangup detection.

### ADR-017: PCI-Safe Owner Payment Handoff Across All Channels
- **Decision:** Enable end-to-end payment completion across Voice, Browser (Portal / Webchat / Webform), and Email/SMS while enforcing in code that **zero cardholder data** ever reaches an LLM, Whisper STT, call recording, screenshot, DOM dump, or log:
  1. **Voice (`conference_owner(..., private_payment=True)`):** Direct Rep ↔ Owner audio and silent DTMF keypad passthrough (`dtmf` → `dtmf_out` without logging digits) stay live while `ConferenceBridgeWebSocket` feeds pure μ-law silence into Pipecat (`receive()`), skips `_owner_pcm_log`, and skips `transcribe_owner_audio()` — muting both owner and representative audio from recording, STT, and LLMs.
  2. **Browser (`channels/payment_guard.py`):** `detect_payment_screen(page)` inspects URLs, child iframes, and input metadata (never `.value`) *before* any screenshot or DOM snapshot; when triggered, Portal/Webchat/Webform pause immediately for noVNC human takeover and resume only once the confirmation/receipt page loads.
  3. **Email & SMS (`extract_payment_urls`):** Inbound vendor payment links pause in `NEEDS_USER_INPUT` and are forwarded directly to the owner with a sender verification badge (`DMARC`/`DKIM` or matched session number); replying `"PAID"` confirms payment with the vendor.
- **Alternatives Rejected:** Storing card details in `profile.yaml`; taking a "before" screenshot of card forms; muting only the owner's track during voice payment (reps routinely read card numbers back aloud).
- **Rationale:** Gives full payment capability on every channel with zero PCI cardholder data exposure to third-party AI APIs or local logs/recordings.
