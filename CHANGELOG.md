# Changelog

All notable changes to **Unhold** are documented in this file.

## [1.2.0] - 2026-12-26

Global portability, split regional Twilio Voice/SMS (`au1`/`ie1` + `us1`), personal/family inbound receptionist upgrades, remote call-recording downloads, and full inbound pipeline E2E coverage.

### Global Portability & Split-Region Twilio Voice
- **International Phone & Carrier Portability:** Added `phonenumbers` parsing with auto-inferred `DEFAULT_REGION` (from `GCAL_TIMEZONE` / `profile.yaml`), unified SIP/carrier routing (`_resolve_carrier`) for non-AU numbers, tightened `format_sip_dial_string("auto")` (avoiding AU `0011` misrouting on UK/EU/NZ/JP trunks), added 2-level ccTLD isolation in `_registrable_domain`, international PII phone scrubbing, SMTP port-587 `STARTTLS`, RFC-compliant `dmarc=pass and (dkim or spf)` email verification, and Playwright `timezone_id` propagation across Portal/Webchat/Webform.
- **Split Twilio Voice & SMS Regions (`TWILIO_VOICE_*`):** Added optional Voice-only overrides (`TWILIO_VOICE_REGION`, `TWILIO_VOICE_EDGE`, `TWILIO_VOICE_AUTH_TOKEN`, `TWILIO_VOICE_API_KEY_SID`/`SECRET`) so users in Australia (`au1`/`sydney`) or Europe (`ie1`/`dublin`) can run low-latency local Voice & Media Streams while keeping SMS in `us1` (cutting ~440 ms of trans-Pacific latency per turn in Australia). Auto-defaults regional edges (`au1 → sydney`, `ie1 → dublin`), prevents cross-region `us1` token leakage, updates `unhold --doctor` for split-region webhook verification, and routes `SmsChannelDriver` through `create_twilio_client()`.

### Inbound Receptionist, Personal Contacts & Call Recordings
- **Personal & Family Contact Greetings (`contacts:` + MCP):** Recognizes the owner's own CLI and seeded `profile.yaml` `contacts:` (plus safe auto-learning of non-business caller names in `personal_contacts.json`, rejecting prompt injection, robocall hangups, and international toll-free/switchboard trunks). Uses the standard intro on a contact's first call and switches to a concise familiar greeting (*"Hi Jane, it's Imogen..."*) on repeat calls, handles shared household landlines gracefully, preserves owner-only confirmed relationships, and adds strictly **reactive**, fenced `<untrusted_caller_history>` call memory (last 3 local-date summaries, never volunteered proactively, with cross-person shared-line privacy).
- **Personal Contacts MCP Tools:** Added `list_personal_contacts` and `manage_personal_contact` (`upsert` / `delete` / `clear_history`, with hybrid `remote_forwarder` support).
- **Post-Hoc Inbound Call Promotion & Remote Recording Downloads:** Added `list_service_sessions(include_recent_recordings=True)` + `linked_case_ids` and `attach_session_id` on `create_case` / `update_case` (saving `provider_phone_*` for 0 ms Tier-1 callback verification). Extended `get_case_attachment` and signed 15-minute `/attachments/{token}/{filename}` URLs to serve `.wav`/`.mp3`/`.ogg`/`.m4a`/`.json` call recordings from `recordings_dir` (with sensitive-file protection and hybrid laptop→VPS fallback).
- **Callback Verification, Calendar & Natural Voice Polish:** Added 0 ms Tier-1 `case.references` verification, alias-first Tier-2 web search, multi-Case disambiguation (`reference_number` and direct CLI beat `updated_at`), verified-only `check_calendar_availability` tool, local date/time grounding + natural seasonal warmth, "only if asked" Unhold platform identity, rate-limited inbound failure alerting, and dual Case-availability + `Available:` calendar block workflow hints in MCP tool descriptions & `skills/unhold/SKILL.md`.

### Testing & CI
- **Full Inbound Pipeline E2E Coverage:** Added injectable `realtime_llm_override` / `triage_openai_override` to `run_inbound_voice_pipeline()` and hermetic `$0` E2E tests covering greetings, live tool handlers (`lookup_task_context`, `check_calendar_availability`, `hang_up`), `mark_met` / auto-learning, inbound SMS personal-contact labelling, signed WAV downloads, and split-region Twilio credentials (**453 passed, 2 skipped**; `inbound.py` coverage jumped from **51% → 79%**).

## [1.1.0] - 2026-12-24

Major reliability, voice/IVR, browser automation, and E2E testing release.

### Autonomous Multi-Channel Case Autopilot
- **Dynamic `mode="case_followup"` Missions:** Attach an autonomous follow-up mission to any persistent `ServiceCase` via `start_mission(mode="case_followup", case_id=...)`. After each session or verified inbound provider reply (`CaseStore` event observer), Unhold dynamically decides the next channel, counterparty, and schedule (cancelling stale conditional jobs when a reply arrives early, arming persistent `check_again_at_iso` wait timers, recovering missed jobs/sessions across restarts, and respecting `max_attempts`).
- **Owner Guardrails & Live Session Control:** Enforces a strict known-target allowlist (ignoring untrusted inbound summaries and `unverified` external SMS) so any brand-new third party pauses in `AWAITING_OWNER` for owner `GO` approval; routes `GO` / `NEXT` / `CANCEL` cleanly to paused or active sessions without spawning duplicates.
- **Verified Published Contact Hours:** Defaults outbound voice calls to Mon–Fri 08:30–17:00 local time while honouring verified extended or 24/7 published hours. Automatically extracts and caches company-scoped hours (`contact_hours:<slug>`) from IVR/session summaries, supports one-time on-demand web search verification via OpenAI Responses API `web_search_preview`, and validates day/time coverage deterministically before bypassing business-hours clamping (failing safe on `UNKNOWN` or closed slots).

### Voice & IVR
- **Keypad IVR Overhaul:** Added DTMF menu-boundary tracking (preventing Option 1 truncation on 8+ option menus), injected sanitized `context_facts` (policy/claim/account numbers, policyholder notes, `ivr_path`), expanded `IVR_MENU_PATTERNS` for numeric entry (*"enter your policy number followed by hash"*) and *"press or say"* menus, upgraded resolver reasoning effort (`low`), added coalesced per-option barge-in debounce, menu-epoch same-digit dedupe (supporting consecutive `3 -> 3` submenus), invalid-entry boundary rollback, full `gpt-realtime` parity & hybrid keypad+voice unmuting, and Phase A `VADParams(stop_secs=0.8)`.
- **Twilio `<Play digits>` Reconnect Fix:** Eliminated mid-IVR `FAILED` transitions and recording loss when Twilio disconnects WebSocket #1 to play DTMF and reconnects WebSocket #2; added per-invocation reconnect tracking (immune to WS #1/WS #2 race), mid-call human-turn rehydration, and stashed recorder flush on mid-DTMF hangup.
- **Demo Video:** Re-narrated with OpenAI `gpt-live-1.2` `pearl` voice.

### Webchat, Portals & Cross-Platform Onboarding
- **8-Stack Live Enterprise Webchat & Portal Hardening:** Verified across Genesys Cloud, Zendesk Messaging, Amazon Connect, Salesforce Embedded Messaging (LWC Shadow DOM), LivePerson, Sprinklr, Powerfront/INSIDE, and LiveChatInc; added recursive Shadow-DOM `deepInnerText` + post-mount `MutationObserver`, `<main>`-first Shadow-DOM Portal snapshots (120-control cap), `target="_blank"` tab adoption, cookie-banner dismissal, and unified context-level SSRF guards across all browser drivers.
- **Cross-Platform & Newcomer Readiness:** Auto-`Xvfb` across Portal/Webchat/Webform, macOS native desktop handoff (`runtime.local_headed`) + `~/Library/Caches/ms-playwright` detection in `--doctor`, auto-derived `WEBCHAT_HANDOFF_BASE_URL`, `profile.yaml` `identity.timezone` priority inside Docker, pinned Docker `hostname: unhold` + live cross-process `SingletonLock` guard, `next_action_hint` & multi-case ambiguity guard in MCP, and bundled `skills/unhold/SKILL.md`.

### Email & Scheduling
- **Three-Way Owner Email Classification:** Distinguishes external-recipient owner-CC emails and direct assistant notes (`owner_note`, `direction="internal"`) from forwarded provider replies (`inbound_email`, `direction="inbound"`), keeping conditional follow-ups armed, preserving first-contact AI disclosure, and preventing internal `[Unhold]` receipts from threading into live vendor email chains.

### Testing & CI
- **Hermetic Isolation & Coverage:** Globally isolated all 11 stateful paths in `tests/conftest.py`, added `pytest-cov` reporting in CI (**443 passed, 2 skipped, 70%+ line coverage**), and added `$0` hermetic E2E suites covering real `run_voice_pipeline()` IVR + Twilio `<Play digits>` reconnect, Owner Conference-In & Private PCI Payment (`no-answer`/`busy`/`failed` included), all 21/21 MCP tools + signed `/attachments/{token}/{filename}` download + `unhold-mcp-proxy`, `/twilio/voice-inbound` → `/twilio/voice-ws/{sid}`, real Playwright Portal OTP → PDF download + `/handoff/{token}/resume`, and autonomous `case_followup` Case Autopilot lifecycles.

## [1.0.0] - 2026-12-23

Initial stable `v1.0.0` release of **Unhold** — a self-hosted multi-channel autonomous customer service AI assistant & MCP server.

### Highlights
- **Full-Duplex Outbound & Inbound Voice:**
  - `gpt-live-1.2` ears-open voice engine (`pearl` voice) with automatic 5-minute hold crossover to `gpt-realtime-2.1` (`marin` fallback) and zero-token hold-music defense.
  - Direct Local SIP trunk (zero carrier cost, NAT-friendly RFC 3581 `received=`/`rport=` Contact learning, global `SIP_DIAL_FORMAT` supporting `auto`/`e164`/`strip_plus`/`au_domestic`, `180 Ringing` pre-warm, 120 ms jitter buffer) and Twilio Voice.
  - Inbound Voice Receptionist with ringback pre-warm (~150 ms post-answer greeting), 3-tier caller verification (including US/UK/EU E.164 support), stereo WAV + JSON recording, and post-call urgency triage.
  - Live Press-1 3-way owner conferencing, including PCI-safe `private_payment` mode (owner audio never touches any LLM, STT, or recording).
- **Multi-Channel Automation:**
  - Threaded Email (SMTP/IMAP) + proactive Mailbox Monitor with strict RFC 8601 `authserv-id` verification (Gmail, Fastmail, multi-part ccTLD & self-hosted IMAP), non-Gmail folder delimiter fallback, and FYI forwarding into Cases.
  - Two-way Twilio SMS (owner commands `STATUS`/`GO`/`NEXT`/`CANCEL`, zero-LLM OTP replies, external SMS triage).
  - Playwright Chromium Webforms, Webchat, and Authenticated Portals with passwordless email-OTP login, `save_page_pdf` receipt capture, FIFO browser profile locking, and on-demand noVNC live browser handoff (supporting Docker+Caddy, direct VPS, and SSH-tunnel topologies).
- **Persistent Cases, Multi-Provider Missions & Calendar:**
  - Cross-channel persistent Cases with stateless HMAC-signed attachment downloads and `pdftotext` PDF extraction.
  - Multi-provider Missions with per-vendor data isolation, conditional scheduled follow-ups, and owner `GO` confirmation gates.
  - Two-way Google Calendar sync (zero-expiry Google Cloud Service Account JSON or OAuth) plus strictly read-only Apple iCloud CalDAV visibility (`Personal`, `Family`) with RFC 5545 `DURATION` support.
- **MCP Server, Diagnostics & Deployment:**
  - Local `stdio`, `unhold-mcp-proxy`, and remote Streamable HTTP MCP with built-in OAuth 2.1 + PKCE + DCR (for Antigravity, Claude, ChatGPT, Gemini, and Cursor).
  - `unhold --doctor` read-only self-diagnostic CLI, clean `SIGTERM` teardown, turnkey Docker + Caddy packaging, Apache 2.4 subpath template, `docs/SETUP.md` (for humans & AI harnesses), `AGENTS.md`, and 393+ automated tests with CI Docker smoke verification.
