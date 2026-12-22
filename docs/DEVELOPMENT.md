# Development, Extension & Testing Guide

## 1. Repository Layout

```text
src/unhold/
├── app.py                     # FastAPI + Streamable HTTP MCP + CLI entrypoint (http / stdio / sip-bridge / --doctor)
├── config.py                  # Pydantic Settings (loaded from .env or UNHOLD_ENV_FILE)
├── doctor.py                  # Read-only `unhold --doctor` self-diagnostic CLI
├── mcp/
│   ├── server.py              # FastMCP tool definitions (sessions, scheduler, mailbox, cases, missions, calendar)
│   └── proxy.py               # `unhold-mcp-proxy` stdio-to-HTTP forwarder for shared daemon setups
├── core/
│   ├── models.py              # ChannelType, SessionState, CaseBrief, SessionStatus, TranscriptTurn
│   ├── attachments.py         # Stateless HMAC attachment tokens + pdftotext/pypdf extraction
│   ├── session_manager.py     # ManagedSession lifecycle, CaseStore/Mission hooks, clean SIGTERM shutdown
│   ├── case_store.py          # Persistent multi-channel ServiceCase store (cases.json + flock)
│   ├── mission.py             # Persistent multi-candidate MissionStore & MissionRunner orchestrator
│   ├── calendar.py            # Two-way async Google Calendar API v3 client (OAuth 2.0 + Free/Busy)
│   ├── oauth.py               # Built-in single-user MCP OAuth 2.1 + PKCE + DCR server
│   ├── llm_compat.py          # OpenAI GPT-6.x Responses API / Chat Completions tool-calling adapter
│   ├── scheduler.py           # Event-driven persistent SessionScheduler + conditional case follow-ups
│   ├── safety.py              # Target validation, emergency/premium blocks, attachment deny-list
│   ├── profile.py             # Out-of-repo scoped profile.yaml loader & vendor enrichment
│   └── notifier.py            # Owner email/SMS notifications
├── channels/
│   ├── base.py                # ChannelDriver ABC
│   ├── sms_driver.py          # Outbound Twilio SMS driver (caps + STOP opt-out)
│   ├── sms_webhook.py         # Dual-mode /twilio/sms (owner commands/intake + external SMS receptionist)
│   ├── voice/
│   │   ├── driver.py          # Outbound voice driver (Local SIP / Twilio / SIP bridge)
│   │   ├── sip_bridge.py      # Direct UDP SIP (180 pre-warm, NAT keepalive, OPTIONS probe) + RTP + RFC 2833 DTMF
│   │   ├── pipeline.py        # Outbound Pipecat + gpt-live-1.2 / 5-min crossover + jitter buffer + conference_owner
│   │   ├── conference.py      # ConferenceBridgeWebSocket (3-way PCM16 mixer + AU ringback)
│   │   ├── inbound.py         # Inbound gpt-live-1.2 receptionist + jitter buffer + owner-conference routes
│   │   ├── caller_verify.py   # 3-tier inbound caller verification + KnownCallersStore
│   │   ├── hold_gate.py       # 3-tier zero-token-burn Hold/IVR gate
│   │   └── prompts.py         # Outbound voice prompt builder + grouped spoken-digit formatter
│   ├── email/                 # Gmail SMTP/IMAP driver, transport, and proactive MailboxMonitor
│   ├── portal/                # Authenticated Playwright portal driver (autofill + zero-LLM 2FA)
│   ├── webform/               # Public quote & booking Playwright webform driver (DOM + Vision + iframes)
│   └── webchat/               # Playwright live-chat driver + vendor widget adapters
└── testing/                   # Built-in local contact-centre, webchat, and 5-archetype webform simulators
```

---

## 2. How to Extend `unhold`

### Adding a New Channel
1. Add a value to `ChannelType` in `core/models.py` and target validation in `core/safety.py`.
2. Subclass `ChannelDriver` (`channels/base.py`) implementing `start_session`, `send_instruction`, and `end_session`.
3. Register the driver in `app.py` (`create_app`) and `mcp/server.py` (for stdio mode).
4. `SessionManager` automatically handles `profile.yaml` enrichment, `CaseStore` context carry-forward / completion logging, and `UserNotifier` alerts.

### Adding a Voice Tool
- **Outbound tools:** Register on `realtime_llm` in `channels/voice/pipeline.py` (keep tool surface minimal; invoke with zero spoken preamble when silent).
- **Inbound tools:** Only add strictly read-only, rate-limited tools in `channels/voice/inbound.py` — inbound callers are untrusted.

### Adding a Webchat Adapter
- Add a new adapter class in `channels/webchat/adapters.py` (auto-detected by DOM signature) and add a simulated fixture in `testing/webchat_sim.py`.

---

## 3. Testing Pyramid

Always run linting and fast tests before committing:

```bash
uv run ruff format --check src/ tests/
uv run ruff check src/ tests/
uv run pytest -q
```

### Tier 1 — Fast \$0 Unit & Integration Tests (Default, CI-Friendly)
- **Unit tests (`tests/unit/`):** Cover safety/attachments (`test_attachments.py`), hold gate (`test_voice_hardening.py`), outbound voice FIFO queuing (`test_voice_queue.py`), portal 2FA & SMS webhooks (`test_sms_otp_handoff.py`), inbound receptionist (`test_inbound_receptionist.py`), 3-tier caller verification (`test_caller_verify.py`), 3-way conference mixer & routes (`test_owner_conference.py`), `CaseStore` (`test_case_store.py`), MCP OAuth 2.1 (`test_mcp_oauth.py`), Missions & SMS (`test_mission_and_webform.py`), Google Calendar (`test_calendar.py`), MailboxMonitor FYI forwards (`test_mailbox_monitor.py`), and hardening regressions (`test_review_fixes_batch.py`).
- **Full-Stack Hermetic E2E (`tests/e2e/`):** Boots the real FastAPI `create_app()` + `lifespan` under a realistic `<tmp>/unhold/` data directory (catching real startup/shutdown, restart-recovery, and path-safety bugs in ~8 seconds at **\$0 API cost** in CI):
  - `test_daemon_lifecycle_e2e.py`: `MailboxMonitor`, `SessionScheduler`, and `MissionRunner` lifespan startup/shutdown and post-restart observer/escalation recovery.
  - `test_email_case_attachment_mcp_e2e.py`: Owner forward-and-hold → `CaseStore` + `unhold/case_attachments` PDF → authenticated HTTP `/mcp` → outbound email with attachment.
  - `test_scheduler_and_voice_queue_e2e.py`: Voice FIFO serialization, parallel email execution, inbound-voice non-blocking, and `only_if_no_case_reply` (`owner_note` vs forwarded provider FYI).
  - `test_mission_and_sms_webhook_e2e.py`: Signed `/twilio/sms` webhook → `parallel_quotes` Mission → vendor quote → owner `GO` → provider confirmation → `COMPLETED` + sibling cancellation.
  - `test_oauth_and_mcp_http_e2e.py`: Full OAuth 2.1 discovery, DCR, PKCE S256 authorize/token exchange, authenticated `/mcp` JSON-RPC tool calls, and refresh rotation.
  - `test_webform_portal_playwright_e2e.py`: Real headless Playwright Chromium filling a local form, uploading a held Case PDF from `unhold/case_attachments/`, and verifying submission.
  - `test_voice_sip_pipeline_e2e.py`: Real UDP loopback SIP/RTP → `VoiceChannelDriver` → `SipCallSession` → `InProcessMediaWebSocket` → Pipecat (`FastAPIWebsocketTransport`, `_OutputJitterBufferProcessor`, `_StereoCallRecorder`), verifying `180 Ringing` pre-warm, CRLF NAT keepalive, remote `SIP BYE` + stereo WAV, and RTP-loss `OPTIONS` → `481` teardown.
- **Multi-channel Case E2E (`tests/integration/test_case_e2e.py`):** Exercises `CaseStore` persistence across 3 simulated server restarts, cross-company guards, self-verification/injection blocking, alias callbacks, signed `/twilio/sms`, and conditional follow-ups in ~2 seconds at **\$0 API cost**.
- **Webchat Chromium E2E (`tests/integration/test_webchat_e2e.py`):** Runs real headless Chromium against `testing/webchat_sim.py` (no external sites or API keys needed).
- **Live Webform & Mission E2E (`tests/integration/test_webform_e2e.py`, `tests/integration/test_mission_e2e.py`):** Runs real headless Chromium + `gpt-6.2-sol` (`/v1/responses`) against the 5-archetype `testing/webform_sim.py` server (quote form + validation recovery + upload, `dry_run`, multi-step iframe calendar, paid-deposit SMS `GO` approval, quote `awaiting_reply` escalation timer, CAPTCHA/500 fallback, `parallel_quotes` sibling teardown, and restart recovery). Skipped cleanly in CI when `OPENAI_API_KEY` is unset.

### Tier 2 — Live-API Smoke & Synthetic Voice E2E (`gpt-live-1.2`)
For verifying real configured integrations (local daemon `/health` + OAuth discovery, Gmail SMTP/IMAP auth, Google Calendar 7-day availability, OpenAI model access, and a live full-duplex `gpt-live-1.2` + `gpt-6-luna` simulated voice call) without contacting real businesses:

```bash
uv run python scripts/run_live_e2e_suite.py --quick        # ~5s fast infra/API check
uv run python scripts/run_live_e2e_suite.py --full         # includes live gpt-live-1.2 voice sim
uv run python scripts/test_live_ivr_and_hold.py --live     # 5 live IVR, hold, & 5-min crossover tests
uv run python scripts/replay_pstn_fixtures.py              # local real-PSTN recording replays (private fixtures)
uv run python scripts/e2e_voice_queue.py
```

When writing custom synthetic voice harnesses against OpenAI Realtime (`audio/pcmu`):
- Buffer `response.output_audio.delta` bytes in an **unbounded `bytearray`** and slice exact 160-byte (20ms) frames on a steady monotonic 20ms ticker (never pad individual delta remainders with `\xff`, and clear the buffer on `input_audio_buffer.speech_started`).
- To visually verify overlap, muting windows, and ringback/DTMF tones on any stereo WAV recording, render a dual-channel spectrogram (`Left` = remote, `Right` = agent) + 20ms RMS overlap plot with `matplotlib`.

---

## 4. Production Deployment Notes

- **Docker Compose on a VPS (Recommended for most users):** `Dockerfile`, `docker-compose.yml`, and `deploy/Caddyfile` run everything in a non-root container (`shm_size: 512m`, `cap_drop: [ALL]`) with persistent `/data` volume, path-allowlisted Caddy HTTPS (`--profile caddy`), and an optional host-networked `--profile sip` bridge for commercial SIP trunks (or standalone on a home Pi/NAS for residential ISP SIP).
- **Local HTTP daemon + VPS reverse proxy:** Running `python -m unhold.app --transport http` locally behind a persistent SSH reverse tunnel (`-R 127.0.0.1:8766:127.0.0.1:8765`) lets a public VPS Apache/Nginx proxy route `/mcp`, `/.well-known/oauth-*`, `/oauth/*`, `/twilio/*`, and `/sip-bridge/*` straight to your home machine without opening router ports. Ensure WebSocket proxy rules for `/twilio/voice-ws/(.*)` and `/twilio/owner-leg-ws/(.*)` preserve the captured `$1` session ID in both `RewriteRule` and `ProxyPassMatch`.
- **Graceful restart note:** When an MCP client holds an idle HTTP keep-alive connection, Uvicorn waits for connections to close on `SIGTERM` before exiting.
- **Code & Privacy Hygiene:** Never commit personal details, credentials, or hardcoded assistant persona names. Keep all tests using synthetic placeholders (`Alex Taylor`, `Sam Taylor`, `Harbour Motor Insurance`, `example.com`, `+61290001111`).
