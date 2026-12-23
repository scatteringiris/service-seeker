# Unhold

**A self-hosted AI personal assistant that handles customer service on your behalf — across phone calls, email, SMS, web forms, webchat, and customer portals.**

Exposed as a local or remote **Model Context Protocol (MCP)** server (with built-in OAuth 2.1 for Claude, ChatGPT, and Gemini) and controllable via SMS or forwarded email, Unhold sits on hold, navigates IVR menus, chases ongoing multi-week disputes, gathers quotes from multiple providers, and checks your Google Calendar — while keeping your personal data local and under your control.

## Demo Video (1m 40s)

https://github.com/user-attachments/assets/b91ae07e-87dc-46da-adac-c6541a9b3a8f

> Click above to watch — covering Multi-Provider Missions, live Playwright webforms with payment gates, Zero-Token Hold Defense, Press-1 3-way owner conferencing, persistent Cases, and MCP/OAuth 2.1.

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
                     │        Unhold          │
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

> **Full Setup & Deployment Guide (Humans & AI Harnesses):** For step-by-step setup across all 5 deployment architectures (local-only, Docker+Caddy VPS, existing Apache/Nginx proxy, Home Server + SSH tunnel, Split VPS + SIP Bridge), every channel (Local SIP, Twilio Voice/SMS, Gmail, Playwright/noVNC, Google Service Account Calendar, read-only iCloud CalDAV), and end-to-end verification checks, see **[docs/SETUP.md](docs/SETUP.md)**.

### Option A: Docker on a VPS (Recommended)

Deploy on any Linux VPS with Docker Compose — includes a persistent `/data` volume, built-in OAuth 2.1 for remote MCP clients, and optional automatic HTTPS via Caddy:

```bash
git clone https://github.com/scatteringiris/unhold.git
cd unhold

cp .env.example .env && chmod 600 .env
cp profile.example.yaml profile.yaml && chmod 600 profile.yaml
mkdir -p inbox
```

Configure `.env` (`OPENAI_API_KEY`, `PUBLIC_BASE_URL`, `MCP_OAUTH_PASSPHRASE` ≥ 16 chars, plus Twilio/Gmail/SIP credentials as needed), then start:

```bash
# With automatic Let's Encrypt HTTPS (Caddy):
UNHOLD_DOMAIN=assistant.example.com docker compose --profile caddy up -d --build

# Or behind your own Nginx / Apache / Traefik proxy (binds 127.0.0.1:8765):
docker compose up -d --build

# Voice + Email only (skips ~500 MB Playwright Chromium):
INSTALL_BROWSER=false docker compose build

# Verify your configuration, credentials, models, and webhooks:
docker compose exec unhold unhold --doctor
```

**Voice options in Docker:**
- **Twilio Voice:** Works out of the box over HTTPS/WSS — easiest setup for outbound calls, inbound receptionist, SMS, and 3-way conferencing.
- **Commercial SIP trunk:** Run `docker compose --profile sip up -d` for host-networked SIP/RTP.
- **Residential ISP SIP:** Run the main stack on your VPS and `--profile sip` on a Raspberry Pi or home mini-PC (connects outbound over WSS — zero inbound home ports).

### Option B: Local Python Install

Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), and an **OpenAI API key** (plus optional Gemini key for fast hold classification, SIP/Twilio for voice/SMS, Gmail App Password for email, and Playwright Chromium for browser channels).

```bash
git clone https://github.com/scatteringiris/unhold.git
cd unhold

uv sync --extra dev
uv run playwright install --with-deps chromium   # skip if Voice/Email only

cp .env.example .env && chmod 600 .env
mkdir -p ~/.config/unhold && chmod 700 ~/.config/unhold
cp profile.example.yaml ~/.config/unhold/profile.yaml && chmod 600 ~/.config/unhold/profile.yaml
# Verify your configuration, credentials, models, and channels:
uv run unhold --doctor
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
    "unhold": {
      "command": "/absolute/path/to/unhold/.venv/bin/python",
      "args": ["-m", "unhold.app", "--transport", "stdio"],
      "env": {
        "UNHOLD_ENV_FILE": "/absolute/path/to/unhold/.env"
      }
    }
  }
}
```

**Remote HTTP / OAuth 2.1:** Run `python -m unhold.app --transport http` behind HTTPS and point your MCP client at `https://<your-domain>/mcp`.

**Agent Skill (Recommended for Claude / Cursor / Antigravity):** Copy [skills/unhold/SKILL.md](skills/unhold/SKILL.md) into your AI client's skills directory so your outer assistant knows how to pick channels, long-poll sessions, and relay OTP/noVNC handoffs cleanly.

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
| **Persistent Cases** | `create_case`, `get_case`, `list_cases`, `update_case`, `list_case_attachments`, `get_case_attachment` |
| **Multi-Vendor Missions** | `start_mission`, `get_mission`, `list_missions`, `update_mission` |
| **Calendar** | `get_calendar_availability`, `list_calendar_events`, `create_calendar_event` |

---

## Legal & Regulatory Responsibility

> [!IMPORTANT]
> **Compliance with all applicable laws, regulations, and third-party terms of service is solely your responsibility.**
> Unhold is open-source software provided "AS IS" under the MIT License without warranty of any kind. Nothing in this repository constitutes legal advice. Before running Unhold against real phone numbers, email addresses, SMS recipients, or websites, you must verify that your configuration and use comply with the laws in **both your jurisdiction and the jurisdiction of the parties you contact**.

Depending on where you live and who you contact, using an automated AI assistant across voice, SMS, email, and web channels may engage several categories of laws and policies:

1. **Call Recording, Wiretapping & Interception Laws (One-Party vs. All-Party Consent):**
   - Recording *or* streaming/transcribing live phone audio is strictly regulated in many jurisdictions (e.g., US federal and all-party consent state laws such as California, Florida, and Illinois; Australia's *Telecommunications (Interception and Access) Act* and state *Surveillance Devices Acts* such as NSW, WA, and SA; EU/UK telecom and privacy laws; Canadian privacy/criminal laws).
   - Unhold records stereo audio by default (`RECORD_CALLS=true`) and streams live audio to speech/LLM APIs. Verify whether upfront recording consent is required in your jurisdiction or set `RECORD_CALLS=false`.
2. **AI Transparency, Bot Disclosure & Anti-Impersonation Laws:**
   - Laws such as the **EU AI Act (Article 50)**, US state bot-disclosure statutes, and general consumer-protection/fraud laws may require clearly disclosing that an AI/automated system is speaking or writing on your behalf.
   - Keep `disclose_ai=true` unless you have confirmed omitting it is lawful in your jurisdiction, and never configure Unhold to impersonate you or another person.
3. **Automated Calling, SMS & Anti-Spam Laws:**
   - Outbound AI voice calls and SMS can fall under laws including the **US TCPA** (the FCC classifies AI-generated voices as artificial/prerecorded voices), **Australia's Spam Act 2003 & Do Not Call Register Act**, **UK PECR**, **Canada's CASL**, and carrier/Twilio Acceptable Use Policies (including A2P registration and honouring `STOP` opt-outs).
   - Unhold is designed strictly for genuine, low-volume, 1-to-1 personal customer-service enquiries — **never** bulk outreach, cold calling, telemarketing, or spam.
4. **Privacy, Data Protection & Third-Party AI Processing:**
   - Sending voice audio, transcripts, emails, or attachments to external AI providers (e.g., OpenAI, Google) and storing call recordings locally may carry obligations under **GDPR / UK GDPR**, **CCPA/CPRA**, the **Australian Privacy Act**, or equivalent laws — particularly when a representative's voice or personal details are captured.
5. **Website Terms of Service & Authorised Access:**
   - Automated browser interaction (portals, webforms, webchat) may be restricted by a website's Terms of Service or computer-access statutes (e.g., US CFAA, UK Computer Misuse Act, Australian Criminal Code cyber offences). Only access accounts you are authorised to use, and never bypass CAPTCHAs, authentication gates, or WAF blocks.
6. **Third-Party Authority, Financial & Payment Rules:**
   - Banks, insurers, telcos, and government agencies often prohibit third-party assistants from acting without formal account-holder authorisation. Never expose passwords, 2FA codes, or payment card numbers to an LLM — use Unhold's built-in human handoffs (3-way `private_payment` conference and zero-screenshot noVNC).
7. **Telecom & Emergency Calling:**
   - VoIP/SIP/Twilio trunks are not a substitute for emergency services (`000`, `911`, `999`, `112`). Unhold blocks emergency and premium-rate numbers by default; do not disable these guardrails, and always keep `ALLOW_UNAUTHENTICATED_HTTP=false`, `ALLOW_UNAUTHENTICATED_WEBHOOKS=false`, and test initially with `SAFE_MODE=true`.

---

## Deep-Dive Documentation

- **[docs/SETUP.md](docs/SETUP.md)** — Complete setup & deployment guide for both humans and AI harnesses (all 5 topologies, all channels, reverse proxies, systemd/SSH tunnels, MCP OAuth 2.1, E2E verification, and troubleshooting).
- **[docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md)** — Core design principles and numbered architecture decision log (ADR-001 through ADR-017) capturing what we built, what we rejected, and why.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Voice pipeline, ears-open `gpt-live` + 5-min hold crossover, 3-way conferencing, Cases/Missions, queuing, Calendar, GPT-6.x Responses adapter, and HTTP/WebSocket routes.
- **[docs/SECURITY.md](docs/SECURITY.md)** — Threat model, inbound 3-tier caller verification, zero-LLM 2FA/OTP isolation, attachment allowlist/deny-list, OAuth 2.1, and channel guardrails.
- **[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)** — Repo layout, adding channels/tools, the 2-tier test suite (unit/Chromium E2E + synthetic voice E2E), and deployment notes.
