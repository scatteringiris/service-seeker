# Service Seeker

**A self-hosted AI personal assistant that handles customer service on your behalf — across phone calls, email, SMS, web forms, webchat, and customer portals.**

Exposed as a local or remote **Model Context Protocol (MCP)** server (with built-in OAuth 2.1 for Claude, ChatGPT, and Gemini) and controllable via SMS or forwarded email, Service Seeker sits on hold, navigates IVR menus, chases ongoing multi-week disputes, gathers quotes from multiple providers, and checks your Google Calendar — while keeping your personal data local and under your control.

## Demo Video (1m 40s)

https://github.com/user-attachments/assets/97497d1f-b047-454b-9ac0-40f4e68d21f5

> Click above to watch **[service-seeker-demo.mp4](https://github.com/scatteringiris/service-seeker/releases/download/v0.1.0/service-seeker-demo.mp4)** — covering Multi-Provider Missions, live Playwright webforms with payment gates, Zero-Token Hold Defense, Press-1 3-way owner conferencing, persistent Cases, and MCP/OAuth 2.1.

---

## Real-World Examples

- **Ongoing insurance or refund saga:** Email a provider, schedule a follow-up phone call for Monday at 9am *only if they haven't replied*, answer if they call your assistant back days later, and conference you in for 10 seconds if a rep insists on Privacy Act verbal verification — then let the assistant finish the call after you hang up.
- **Booking a local trade:** Fan out across 3–5 plumbers or pest controllers via webform, email, SMS, and phone using your Google Calendar availability, compare quotes, ask you for a single `GO` confirmation, and add the confirmed appointment to your calendar.

---

## What It Does

- **Outbound & Inbound Voice:** Places calls over your own local SIP trunk (zero carrier cost, no port forwarding) or Twilio, navigates IVR menus, waits through long holds without burning voice tokens on hold music, queues concurrent calls automatically, records stereo audio locally, and answers callbacks on your assistant's number with caller verification.
- **Live 3-Way Owner Conferencing:** If a representative insists on speaking directly to you, the assistant dials your mobile with a private whisper, lets you press `1` to join while the AI stays muted, and seamlessly resumes with full context once you hang up.
- **Email, SMS, Webforms, Webchat, & Portals:** Handles threaded email conversations (plus forwarding company emails *"FYI / log to case"*), two-way business SMS, public booking/quote webforms, live webchat widgets, and authenticated customer portals (with code-first 2FA/OTP and optional live browser handoff — never bypassing CAPTCHAs).
- **Persistent Cases & Multi-Provider Missions:** Tracks multi-week issues across channels in a single Case timeline, supports conditional scheduled follow-ups (`only_if_no_case_reply`), and runs multi-vendor Missions with strict per-vendor data isolation.
- **Two-Way Google Calendar Sync:** Reads your shared availability windows and writes confirmed bookings straight to your calendar.
- **Privacy-First & Guardrailed:** Keeps personal details in an out-of-repo profile, injects only the matching company's account info, enforces attachment allowlists/deny-lists, and blocks emergency and premium-rate numbers.

---

## High-Level Architecture

```text
  MCP Client (Claude / ChatGPT / Gemini / Cursor / CLI)  or  Owner SMS / Forwarded Email
                                      │
                                      ▼
                     ┌────────────────────────────────┐
                     │        Service Seeker          │
                     │   MCP + OAuth 2.1 + Webhooks   │
                     ├────────────────────────────────┤
                     │  Cases · Missions · Scheduler  │
                     │  Calendar · Profile · Notifier │
                     └───────────────┬────────────────┘
                                     │
         ┌───────────────┬───────────┼───────────┬──────────────┐
         ▼               ▼           ▼           ▼              ▼
       Voice           Email        SMS      Webforms &     Portals &
   (Local SIP /     (SMTP/IMAP +  (Twilio)    Webchat      2FA Handoff
   Twilio + S2S)    FYI Forwards)           (Playwright)   (Playwright)
```

---

## Quick Start

### Option A: Docker on a VPS (Recommended)

Deploy on any Linux VPS with Docker Compose — includes a persistent `/data` volume, built-in OAuth 2.1 for remote MCP clients, and optional automatic HTTPS via Caddy:

```bash
git clone https://github.com/scatteringiris/service-seeker.git
cd service-seeker

cp .env.example .env && chmod 600 .env
cp profile.example.yaml profile.yaml && chmod 600 profile.yaml
mkdir -p inbox
```

Configure `.env` (`OPENAI_API_KEY`, `PUBLIC_BASE_URL`, `MCP_OAUTH_PASSPHRASE` ≥ 16 chars, plus Twilio/Gmail/SIP credentials as needed), then start:

```bash
# With automatic Let's Encrypt HTTPS (Caddy):
SERVICE_SEEKER_DOMAIN=assistant.example.com docker compose --profile caddy up -d --build

# Or behind your own Nginx / Apache / Traefik proxy (binds 127.0.0.1:8765):
docker compose up -d --build

# Voice + Email only (skips ~500 MB Playwright Chromium):
INSTALL_BROWSER=false docker compose build
```

**Voice options in Docker:**
- **Twilio Voice:** Works out of the box over HTTPS/WSS — easiest setup for outbound calls, inbound receptionist, SMS, and 3-way conferencing.
- **Commercial SIP trunk:** Run `docker compose --profile sip up -d` for host-networked SIP/RTP.
- **Residential ISP SIP:** Run the main stack on your VPS and `--profile sip` on a Raspberry Pi or home mini-PC (connects outbound over WSS — zero inbound home ports).

### Option B: Local Python Install

Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), and an **OpenAI API key** (plus optional Gemini key for fast hold classification, SIP/Twilio for voice/SMS, Gmail App Password for email, and Playwright Chromium for browser channels).

```bash
git clone https://github.com/scatteringiris/service-seeker.git
cd service-seeker

uv sync --extra dev
uv run playwright install --with-deps chromium   # skip if Voice/Email only

cp .env.example .env && chmod 600 .env
mkdir -p ~/.config/service-seeker && chmod 700 ~/.config/service-seeker
cp profile.example.yaml ~/.config/service-seeker/profile.yaml && chmod 600 ~/.config/service-seeker/profile.yaml
```

*(Optional)* Authorize two-way Google Calendar sync once:
```bash
uv run python scripts/setup_gcal_oauth.py --client-secret-file /path/to/client_secret.json
```

### Connect Your MCP Client

**Local stdio** (Claude Desktop, Cursor, Antigravity):
```json
{
  "mcpServers": {
    "service-seeker": {
      "command": "/absolute/path/to/service-seeker/.venv/bin/python",
      "args": ["-m", "service_seeker.app", "--transport", "stdio"],
      "env": {
        "SERVICE_SEEKER_ENV_FILE": "/absolute/path/to/service-seeker/.env"
      }
    }
  }
}
```

**Remote HTTP / OAuth 2.1:** Run `python -m service_seeker.app --transport http` behind HTTPS and point your MCP client at `https://<your-domain>/mcp`.

### Run the Test Suite

```bash
uv run ruff check
uv run pytest
```

---

## MCP Tools Overview

| Category | Tools |
| :--- | :--- |
| **Sessions** | `start_service_session`, `get_session_status`, `send_session_instruction`, `end_service_session`, `list_service_sessions` |
| **Scheduling & Mail** | `list_scheduled_sessions`, `cancel_scheduled_session`, `check_mailbox_now` |
| **Persistent Cases** | `create_case`, `get_case`, `list_cases`, `update_case` |
| **Multi-Vendor Missions** | `start_mission`, `get_mission`, `list_missions`, `update_mission` |
| **Google Calendar** | `get_calendar_availability`, `list_calendar_events`, `create_calendar_event` |

---

## Safety & Legal Notes

- **Call recording & AI disclosure:** Calls disclose AI identity and record stereo audio by default (`RECORD_CALLS=true`). Check local recording-consent laws before enabling in your jurisdiction.
- **No CAPTCHA/WAF bypassing:** Browser channels pause for human handoff on CAPTCHAs and fail fast on WAF blocks.
- **Fail-closed defaults:** Keep `ALLOW_UNAUTHENTICATED_HTTP=false`, `ALLOW_UNAUTHENTICATED_WEBHOOKS=false`, and test initially with `SAFE_MODE=true`.

---

## Deep-Dive Documentation

- **[docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md)** — Core design principles and numbered architecture decision log (ADR-001 through ADR-017) capturing what we built, what we rejected, and why.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Voice pipeline, ears-open `gpt-live` + 5-min hold crossover, 3-way conferencing, Cases/Missions, queuing, Calendar, GPT-6.x Responses adapter, and HTTP/WebSocket routes.
- **[docs/SECURITY.md](docs/SECURITY.md)** — Threat model, inbound 3-tier caller verification, zero-LLM 2FA/OTP isolation, attachment allowlist/deny-list, OAuth 2.1, and channel guardrails.
- **[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)** — Repo layout, adding channels/tools, the 2-tier test suite (unit/Chromium E2E + synthetic voice E2E), and deployment notes.
