# Development, Extension & Testing Guide

## 1. Repository Layout

```text
src/service_seeker/
├── app.py                     # FastAPI + Streamable HTTP MCP + CLI entrypoint (http / stdio / sip-bridge)
├── config.py                  # Pydantic Settings (loaded from .env or SERVICE_SEEKER_ENV_FILE)
├── mcp/server.py              # FastMCP tool definitions (sessions, scheduler, mailbox, cases, missions, calendar)
├── core/
│   ├── models.py              # ChannelType, SessionState, CaseBrief, SessionStatus, TranscriptTurn
│   ├── session_manager.py     # ManagedSession lifecycle, CaseStore/Mission hooks, UserNotifier dispatch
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
│   │   ├── sip_bridge.py      # Direct UDP SIP + RTP + RFC 2833 DTMF + InProcessWebSocketPair
│   │   ├── pipeline.py        # Outbound Pipecat + OpenAI Realtime pipeline + conference_owner
│   │   ├── conference.py      # ConferenceBridgeWebSocket (3-way PCM16 mixer + AU ringback)
│   │   ├── inbound.py         # Inbound voice receptionist + owner-conference whisper/Press-1 routes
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

## 2. How to Extend `service-seeker`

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
- **Multi-channel Case E2E (`tests/integration/test_case_e2e.py`):** Exercises `CaseStore` persistence across 3 simulated server restarts, cross-company guards, self-verification/injection blocking, alias callbacks, signed `/twilio/sms`, and conditional follow-ups in ~2 seconds at **\$0 API cost**.
- **Webchat Chromium E2E (`tests/integration/test_webchat_e2e.py`):** Runs real headless Chromium against `testing/webchat_sim.py` (no external sites or API keys needed).
- **Live Webform & Mission E2E (`tests/integration/test_webform_e2e.py`, `tests/integration/test_mission_e2e.py`):** Runs real headless Chromium + `gpt-6.2-sol` (`/v1/responses`) against the 5-archetype `testing/webform_sim.py` server (quote form + validation recovery + upload, `dry_run`, multi-step iframe calendar, paid-deposit SMS `GO` approval, quote `awaiting_reply` escalation timer, CAPTCHA/500 fallback, `parallel_quotes` sibling teardown, and restart recovery). Skipped cleanly in CI when `OPENAI_API_KEY` is unset.

### Tier 2 — Synthetic Voice E2E (OpenAI Realtime)
For testing real S2S voice pacing, hold defense, anti-firehose openings, and stereo recordings without dialing a real company:

```bash
uv run python scripts/run_realtime_sim_scenarios.py --scenario claim_followup
uv run python scripts/e2e_voice_queue.py
```

When writing custom synthetic voice harnesses against OpenAI Realtime (`audio/pcmu`):
- Buffer `response.output_audio.delta` bytes in an **unbounded `bytearray`** and slice exact 160-byte (20ms) frames on a steady monotonic 20ms ticker (never pad individual delta remainders with `\xff`, and clear the buffer on `input_audio_buffer.speech_started`).
- To visually verify overlap, muting windows, and ringback/DTMF tones on any stereo WAV recording, render a dual-channel spectrogram (`Left` = remote, `Right` = agent) + 20ms RMS overlap plot with `matplotlib`.

---

## 4. Production Deployment Notes

- **Docker Compose on a VPS (Recommended for most users):** `Dockerfile`, `docker-compose.yml`, and `deploy/Caddyfile` run everything in a non-root container (`shm_size: 512m`, `cap_drop: [ALL]`) with persistent `/data` volume, path-allowlisted Caddy HTTPS (`--profile caddy`), and an optional host-networked `--profile sip` bridge for commercial SIP trunks (or standalone on a home Pi/NAS for residential ISP SIP).
- **Local HTTP daemon + VPS reverse proxy:** Running `python -m service_seeker.app --transport http` locally behind a persistent SSH reverse tunnel (`-R 127.0.0.1:8766:127.0.0.1:8765`) lets a public VPS Apache/Nginx proxy route `/mcp`, `/.well-known/oauth-*`, `/oauth/*`, `/twilio/*`, and `/sip-bridge/*` straight to your home machine without opening router ports. Ensure WebSocket proxy rules for `/twilio/voice-ws/(.*)` and `/twilio/owner-leg-ws/(.*)` preserve the captured `$1` session ID in both `RewriteRule` and `ProxyPassMatch`.
- **Graceful restart note:** When an MCP client holds an idle HTTP keep-alive connection, Uvicorn waits for connections to close on `SIGTERM` before exiting.
- **Code & Privacy Hygiene:** Never commit personal details, credentials, or hardcoded assistant persona names. Keep all tests using synthetic placeholders (`Alex Taylor`, `Sam Taylor`, `Harbour Motor Insurance`, `example.com`, `+61290001111`).
