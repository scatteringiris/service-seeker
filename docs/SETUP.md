# Unhold Setup & Deployment Guide

This guide walks through installing, configuring, securing, and verifying **Unhold** across every supported deployment architecture and communication channel.

It is written for **both human operators and AI coding/ops harnesses** (Antigravity, Claude Code, Codex, Cursor). Every phase includes explicit prerequisites, exact environment variables, and deterministic verification commands.

> [!IMPORTANT]
> **Legal & Safety First:** Before contacting any real phone number, email address, SMS recipient, or website, read the [Legal & Regulatory Responsibility](../README.md#legal--regulatory-responsibility) section in `README.md`. Always start with `SAFE_MODE=true` and an explicit allowlist until your setup is verified end-to-end.

---

## 0. For AI Harnesses & Automation Agents

If you are an LLM agent setting up Unhold for a user, follow this contract strictly:

1. **Interview first (4 questions) before editing files:**
   - **Topology:** Which deployment architecture from [Section 1](#1-choose-your-deployment-architecture) fits their infrastructure? (Local-only stdio, Turnkey Docker+Caddy VPS, VPS behind existing Apache/Nginx, Local Home Server + SSH tunnel to VPS, or Split VPS + Home SIP Bridge?)
   - **Channels:** Which channels do they want enabled? (Voice via Local SIP and/or Twilio, Inbound Receptionist, SMS, Email, Webforms/Webchat/Portals, noVNC Handoff, Google Calendar, iCloud CalDAV?)
   - **MCP Clients:** Which clients will connect? (Local stdio like Antigravity/Claude Desktop/Cursor, and/or remote OAuth 2.1 web/mobile clients like Gemini/Claude/ChatGPT?)
   - **Domain & Hosting:** If exposing HTTPS/WSS, what is their domain and path prefix (e.g., `https://assistant.example.com` vs `https://example.com/unhold`)?
2. **Hard security invariants (never violate):**
   - Never commit `.env`, `profile.yaml`, `gcal_token.json`, `oauth_state.json`, or recordings into git.
   - Always `chmod 600` secret files (`.env`, `profile.yaml`, `gcal_token.json`) and `chmod 700` `~/.config/unhold`.
   - Never set `ALLOW_UNAUTHENTICATED_HTTP=true`, `ALLOW_UNAUTHENTICATED_WEBHOOKS=true`, or `ENABLE_TEST_LOOPBACK_ROUTES=true` in production.
   - Never dial or message real third-party businesses during verification — use only synthetic loopback tests, `SAFE_MODE=true`, or the owner's own explicitly confirmed test number/email.
3. **Execute in order and verify each gate before advancing:**
   - Phase A: Install runtime & system dependencies → verify `pytest` passes.
   - Phase B: Core `.env` + `profile.yaml` → verify OpenAI API access.
   - Phase C: Enable requested channels one by one → run each channel's verification command.
   - Phase D: Reverse proxy + TLS/WSS + systemd/Docker → verify `/health`, OAuth discovery, and signed webhooks.
   - Phase E: Run [Section 8 End-to-End Verification](#8-end-to-end-verification-checklist).

---

## 1. Choose Your Deployment Architecture

Unhold supports five deployment topologies. Pick the simplest one that covers your desired channels:

| Architecture | Best For | Public VPS Needed? | Inbound Voice/SMS & Remote MCP? | Residential ISP SIP? | Privacy / Data Locality |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Local-Only (`stdio`)** | Trying Unhold locally via Antigravity / Claude Desktop / Cursor | No | No | Yes (outbound) | 100% local |
| **B. Turnkey VPS (Docker + Caddy)** | Fastest full-featured production deploy | Yes (dedicated domain) | Yes (automatic TLS) | Commercial SIP only (or add D) | On your VPS |
| **C. VPS Behind Existing Proxy** | Sharing an existing Apache 2.4 / Nginx / Traefik server | Yes (subpath or subdomain) | Yes | Commercial SIP only (or add D) | On your VPS |
| **D. Home Server + SSH Tunnel to VPS** | Maximum privacy + full features + residential SIP | Yes (lightweight proxy only) | Yes (via reverse SSH tunnel) | Yes (native) | 100% on home machine |
| **E. Split VPS + Home SIP Bridge** | Main daemon on VPS, free home SIP calls | Yes + Home Pi/mini-PC | Yes | Yes (outbound WSS bridge) | State on VPS, SIP at home |

### Topology Diagrams

#### Architecture B / C: All-in-One VPS
```text
Internet (Twilio, Gemini/Claude/ChatGPT MCP, Browser noVNC)
   │ HTTPS / WSS (443)
   ▼
[Caddy / Apache / Nginx]  ──▶  127.0.0.1:8765  [unhold --transport http]
                                                 ├── Voice (Twilio / Commercial SIP)
                                                 ├── Email (SMTP/IMAP) & SMS (Twilio)
                                                 ├── Playwright Chromium + Xvfb/noVNC
                                                 └── Calendar (Google / iCloud CalDAV)
```

#### Architecture D: Home Server + Reverse SSH Tunnel (Privacy-First Hybrid)
```text
Internet (Twilio, Gemini/Claude/ChatGPT MCP, Browser noVNC)
   │ HTTPS / WSS (443)
   ▼
[Public VPS: Apache / Nginx / Caddy]
   │ 127.0.0.1:8766 (HTTP/WSS) & 127.0.0.1:6080 (noVNC)
   ▼  (Reverse SSH tunnel initiated OUTBOUND from home — zero inbound home ports)
[Home Linux Box: unhold.service on 127.0.0.1:8765]
   ├── ~/.config/unhold/profile.yaml & gcal_token.json (never leave home)
   ├── Local stereo WAV call recordings & Case attachments
   ├── Direct residential ISP SIP trunk (UDP 5060 + RTP over home NAT)
   └── Playwright Chromium + Xvfb/noVNC + Gmail SMTP/IMAP
```

#### Architecture E: Split VPS + Home SIP Bridge
```text
[Public VPS: unhold --transport http]  ◀══ WSS /sip-bridge/control ══  [Home Pi: unhold --transport sip-bridge]
  (MCP, Twilio, Email, Web, Cases)                                       (Registers/dials residential ISP SIP)
```

---

## 2. Prerequisites & Base Installation

### Required Accounts & System Packages
- **Minimum required:** Python **3.12+** (or Docker + Docker Compose) and an **OpenAI API key** with access to `gpt-live-1.2` (or `gpt-realtime`), `gpt-6-luna`, `gpt-6.2-sol`, and `gpt-transcribe`.
- **Recommended OS packages (Linux):**
  - `poppler-utils` — provides `pdftotext` for fast, reliable PDF text extraction in `get_case_attachment` (falls back to `pypdf` if omitted).
  - `xvfb`, `x11vnc`, `novnc`, `websockify` — required only if you enable live browser handoffs (`WEBCHAT_HANDOFF_ENABLED=true`) for CAPTCHAs and PCI payment screens.
  - `autossh` — recommended for Architecture D persistent reverse SSH tunnels.

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y poppler-utils xvfb x11vnc novnc websockify autossh
```

### Option 1: Docker Install (Architectures B & C)
```bash
git clone https://github.com/scatteringiris/unhold.git
cd unhold

cp .env.example .env && chmod 600 .env
cp profile.example.yaml profile.yaml && chmod 600 profile.yaml
mkdir -p inbox

# Full image (includes Playwright Chromium + Xvfb):
docker compose build

# Or slim Voice + Email-only image (skips ~500 MB Chromium):
INSTALL_BROWSER=false docker compose build
```

### Option 2: Native Python Install with `uv` (Architectures A, C, D, E)
```bash
git clone https://github.com/scatteringiris/unhold.git
cd unhold

uv sync --extra dev
uv run playwright install --with-deps chromium   # skip if Voice/Email only

cp .env.example .env && chmod 600 .env
mkdir -p ~/.config/unhold ~/.local/share/unhold/recordings
chmod 700 ~/.config/unhold
cp profile.example.yaml ~/.config/unhold/profile.yaml && chmod 600 ~/.config/unhold/profile.yaml
```

**Verify Phase A (hermetic test suite):**
```bash
uv run ruff check src tests scripts
uv run pytest -q
```
Expected: all unit and hermetic E2E tests pass with zero network/API keys required.

---

## 3. Core Configuration (`.env` & `profile.yaml`)

### 3.1 Core AI & Voice Engine Settings (`.env`)
```dotenv
# Required
OPENAI_API_KEY=sk-...

# Voice engine:
#   - gpt-live-1.2 (recommended): full-duplex ears-open voice; supports `pearl` (en-AU female)
#     and delegates tool calls to OPENAI_LIVE_DELEGATION_MODEL.
#   - gpt-realtime / gpt-realtime-2.1: classic Realtime engine; automatically falls back from
#     `pearl` to `marin` via resolve_realtime_voice() on 5-minute hold crossover.
OPENAI_REALTIME_MODEL=gpt-live-1.2
OPENAI_REALTIME_VOICE=pearl
OPENAI_LIVE_DELEGATION_MODEL=gpt-6-luna
OPENAI_STT_MODEL=gpt-transcribe
OPENAI_CLASSIFIER_MODEL=gpt-6-luna
MISSION_MODEL=gpt-6.2-sol

# Optional: Google Decisions API for ultra-fast 0-output-token hold/email classification
# Leave blank to use OPENAI_CLASSIFIER_MODEL instead:
GEMINI_API_KEY=
GEMINI_DECISION_MODEL=gemini-decision-1

# Persona & personal data
ASSISTANT_NAME=Imogen
PROFILE_PATH=~/.config/unhold/profile.yaml
RECORD_CALLS=true
RECORDINGS_DIR=~/.local/share/unhold/recordings
ATTACHMENT_ALLOWED_DIRS=["~/inbox"]

# Safety: enable SAFE_MODE while testing, then set false once verified
SAFE_MODE=true
SAFE_MODE_ALLOWED_NUMBERS=["+61400000000"]
SAFE_MODE_ALLOWED_EMAILS=["you@example.com"]
```

> [!TIP]
> **Voice Selection:** `gpt-live-1.2` supports newer voices such as `pearl` (natural Australian English female), while `gpt-realtime` / `gpt-realtime-2.1` supports the 10 classic voices (`marin`, `cedar`, `alloy`, `ash`, `ballad`, `coral`, `echo`, `sage`, `shimmer`, `verse`). Unhold automatically maps `pearl` → `marin` whenever it crosses over to `gpt-realtime` on long holds (>5 min).

### 3.2 Scoped Personal Profile (`~/.config/unhold/profile.yaml`)
Unhold never loads all your personal details into a call. Instead, `enrich_brief_from_profile()` matches the target organisation name against `accounts:` in `profile.yaml` and injects **only** the relevant account facts.

Edit `~/.config/unhold/profile.yaml` (`chmod 600`) following [`profile.example.yaml`](../profile.example.yaml):
```yaml
identity:
  full_name: "Your Full Name"
  preferred_name: "FirstName"
  email: "you@example.com"
  mobile_phone: "+61400000000"
  date_of_birth: "15/03/1988"
  street_address: "123 Example St"
  suburb: "Suburb"
  state: "NSW"
  postcode: "2000"
  timezone: "Australia/Sydney"

accounts:
  example_telco:
    aliases: ["Example Telco", "Telco", "Example Mobile"]
    account_number: "12345678"
    service_id: "0400 000 000"
```

---

## 4. Channel Setup Guides

Enable only the channels you need. Every channel is independent.

### 4.1 Voice — Local SIP Trunk (Zero-Cost Outbound)
Works directly from a home network over residential NAT with **no inbound port forwarding** (uses RFC 3581 `received=`/`rport=` NAT Contact learning, 20s CRLF NAT keepalives, and 12s RTP-inactivity `OPTIONS` probes).

```dotenv
SIP_REGISTRAR=sip.your-isp.example.com
SIP_PORT=5060
SIP_USERNAME=your_sip_user
SIP_PASSWORD=your_sip_password
SIP_CALLER_ID=0212345678
# Dial format: auto (e164 globally, au_domestic for .au/AussieBB), e164, strip_plus, au_domestic
SIP_DIAL_FORMAT=auto
```

- **Architecture D (Home Server):** Unhold dials directly from the main process — no separate bridge needed.
- **Architecture E (Split VPS + Home Pi):** Set `SIP_BRIDGE_CONTROL_URL=wss://your-vps.example.com/unhold/sip-bridge/control` and `MCP_BEARER_TOKEN=...` on both hosts, and run `unhold --transport sip-bridge` (or `docker compose --profile sip up -d`) on the home host.

**Verify SIP reachability (safe, places no call):**
```bash
uv run python -c '
import socket, uuid
from unhold.config import get_settings
s = get_settings()
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sock.settimeout(5.0)
sock.connect((s.sip_registrar, s.sip_port))
ip, port = sock.getsockname()
msg = (f"OPTIONS sip:{s.sip_registrar} SIP/2.0\r\nVia: SIP/2.0/UDP {ip}:{port};rport;branch=z9hG4bK{uuid.uuid4().hex[:10]}\r\n"
       f"Max-Forwards: 70\r\nFrom: <sip:{s.sip_username}@{s.sip_registrar}>;tag=chk1\r\n"
       f"To: <sip:{s.sip_registrar}>\r\nCall-ID: {uuid.uuid4().hex}@unhold\r\nCSeq: 1 OPTIONS\r\nContent-Length: 0\r\n\r\n").encode()
sock.send(msg)
print(sock.recv(4096).decode(errors="replace").splitlines()[0])
'
```
Expected: `SIP/2.0 200 OK` or `SIP/2.0 407 Proxy Authentication Required` (proves UDP reachability to your SIP registrar).

---

### 4.2 Voice & SMS — Twilio (Outbound, Inbound Receptionist, 3-Way Conferencing, Two-Way SMS)

Twilio unlocks:
1. **Inbound Voice Receptionist** (with automatic ringback pre-warm so Imogen greets callers within ~150 ms of answer, 3-tier caller verification, stereo recording, and post-call urgency triage).
2. **Press-1 3-Way Owner Conferencing** (including PCI-safe `private_payment` mode where your audio never reaches any LLM, STT, or recording).
3. **Two-Way SMS** (owner commands `STATUS`, `GO`, `NEXT`, `CANCEL`, zero-LLM 2FA/OTP replies, and external business SMS).
4. **Outbound Twilio Voice** (fallback or primary carrier if you don't use Local SIP).

#### Step 1: Configure `.env`
```dotenv
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_PHONE_NUMBER=+61485000000
TWILIO_REGION=us1
TWILIO_EDGE=sydney   # pick nearest Twilio edge: sydney, singapore, dublin, ashburn, etc.

# Exact public HTTPS URL where Unhold is reachable — NO trailing slash!
# CRITICAL: Twilio HMAC-SHA1 signatures are computed over this exact URL.
PUBLIC_BASE_URL=https://your-domain.example.com/unhold

# Owner notification targets (optional if already set in profile.yaml)
NOTIFY_ENABLED=true
NOTIFY_EMAIL=you@example.com
NOTIFY_SMS_TO=+61400000000
```

#### Step 2: Configure Twilio Console Webhooks
In **Twilio Console → Phone Numbers → Manage → Active Numbers → [Your Number]**:
- **Voice Configuration → A call comes in:** Webhook, `HTTP POST`
  - URL: `<PUBLIC_BASE_URL>/twilio/voice-inbound`
- **Messaging Configuration → A message comes in:** Webhook, `HTTP POST`
  - URL: `<PUBLIC_BASE_URL>/twilio/sms`

*(You can also set these via the Twilio REST API using `VoiceUrl` and `SmsUrl`.)*

---

### 4.3 Email Channel & Proactive Mailbox Monitor

Create a dedicated Gmail account for your assistant (e.g., `myassistant@gmail.com`) and generate a **16-character Google App Password** (Google Account → Security → 2-Step Verification → App passwords).

```dotenv
EMAIL_SMTP_HOST=smtp.gmail.com
EMAIL_SMTP_PORT=465
EMAIL_IMAP_HOST=imap.gmail.com
EMAIL_IMAP_PORT=993
EMAIL_USERNAME=myassistant@gmail.com
EMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
EMAIL_SENDER_NAME=Imogen Stanley
# Optional: CC yourself on outbound threads so providers see the account holder
EMAIL_CC_ADDRESS=you@example.com
EMAIL_MODEL=gpt-6.2-sol
EMAIL_POLL_INTERVAL_SECS=60
MAILBOX_MONITOR_ENABLED=true
MAILBOX_DAILY_SWEEP_HOUR=9
```

**Verify Email (safe, sends nothing):**
```bash
uv run python scripts/run_live_e2e_suite.py --quick
```
Expected: `Gmail SMTP + IMAP auth: [PASS] SMTP=ok, IMAP=ok`.

---

### 4.4 Webforms, Webchat, Customer Portals & noVNC Live Browser Handoff

Unhold uses Playwright Chromium for public webforms, live webchat widgets, and authenticated portals (including passwordless email-OTP login and PDF receipt capture via `save_page_pdf`).

```dotenv
WEBCHAT_HEADLESS=true
WEBCHAT_MODEL=gpt-6.2-sol
# Optional persistent browser profile (stores cookies/sessions; serialized via FIFO lock):
WEBCHAT_USER_DATA_DIR=~/.local/share/unhold/chromium-profile
WEBCHAT_ALLOW_LOCAL_HTTP=false

# Live noVNC browser takeover for CAPTCHAs, complex 2FA, and PCI payment screens:
WEBCHAT_HANDOFF_ENABLED=true
WEBCHAT_HANDOFF_BASE_URL=https://your-domain.example.com/unhold/handoff
# For Architecture D (Home Server), SSH host alias to reverse-tunnel port 6080 on demand:
WEBCHAT_HANDOFF_SSH_HOST=my-vps
WEBCHAT_HANDOFF_PORT=6080
WEBCHAT_HANDOFF_TIMEOUT_SECS=600
```

- When `WEBCHAT_HANDOFF_ENABLED=true`, Unhold automatically runs Chromium headed inside an isolated `Xvfb` display so it can attach `x11vnc` + `websockify`/noVNC on demand whenever a CAPTCHA, login wall, or PCI payment screen appears (and disables screenshots/DOM capture during payment entry).
- Concurrent browser sessions automatically queue in FIFO order rather than colliding on `WEBCHAT_USER_DATA_DIR`.

---

### 4.5 Two-Way Calendar Sync (Google Calendar + Optional Read-Only iCloud CalDAV)

#### Option 1 (Recommended): Google Cloud Service Account (Zero 7-Day Expiry)
Standard Google OAuth apps in "Testing" mode expire refresh tokens every 7 days. Using a **Google Cloud Service Account** eliminates expiry permanently:

1. In [Google Cloud Console](https://console.cloud.google.com/), create a project and enable the **Google Calendar API**.
2. Go to **IAM & Admin → Service Accounts → Create Service Account** (e.g., `unhold-calendar`).
3. Open the service account → **Keys → Add Key → Create new key (JSON)** and save it to `~/.config/unhold/gcal_token.json` (`chmod 600`).
4. Copy the service account email (e.g., `unhold-calendar@<project-id>.iam.gserviceaccount.com`).
5. In **Google Calendar (web)**, open the calendar Unhold should read/write → **Settings and sharing → Share with specific people or groups → Add people**, paste the service account email, and grant **Make changes to events**.
6. Set in `.env`:
   ```dotenv
   GCAL_TOKEN_FILE=~/.config/unhold/gcal_token.json
   GCAL_CALENDAR_ID=myassistant@gmail.com
   GCAL_FREEBUSY_CALENDAR_IDS=[]
   GCAL_TIMEZONE=Australia/Sydney
   ```

#### Option 2: Standard Google OAuth
If you prefer interactive OAuth (publish your consent screen or re-auth every 7 days in Testing mode):
```bash
uv run python scripts/setup_gcal_oauth.py --client-secret-file /path/to/client_secret.json
```

#### Optional: Read-Only Apple iCloud CalDAV Visibility
To let Unhold see your personal/family Apple Calendar events when checking availability (strictly read-only — Unhold still writes only to Google Calendar, and notes that external work diaries are not included):

1. Go to [account.apple.com](https://account.apple.com/) → **Sign-In and Security → App-Specific Passwords** → generate a password for `Unhold`.
2. Add to `.env`:
   ```dotenv
   ICLOUD_CALDAV_USERNAME=your-apple-id@icloud.com
   ICLOUD_CALDAV_APP_PASSWORD=xxxx-xxxx-xxxx-xxxx
   ICLOUD_CALDAV_CALENDARS=Personal,Family
   ```

**Verify Calendar:**
```bash
uv run python -c '
import asyncio
from unhold.config import get_settings
from unhold.core.calendar import GoogleCalendarClient
async def main():
    cal = GoogleCalendarClient(get_settings())
    avail = await cal.get_availability(days_ahead=7)
    print(
        "Configured:", cal.is_configured,
        "| Explicit:", len(avail.get("explicit_windows", [])),
        "| FreeBusy:", len(avail.get("freebusy_windows", [])),
        "| Caveat:", avail.get("availability_caveat", ""),
    )
asyncio.run(main())
'
```

---

## 5. Reverse Proxy & HTTPS/WSS Routing (Architectures B, C, D)

All external integrations (Twilio Voice/SMS, remote MCP OAuth 2.1, signed attachment downloads, noVNC handoff) require **valid HTTPS + WSS**.

### Required Public Routes

| Path | Protocol | Backend Target | Purpose |
| :--- | :--- | :--- | :--- |
| `/.well-known/oauth-protected-resource` | HTTP | `/:8765/.well-known/oauth-protected-resource` | **Must be at domain root** (RFC 9728) for Gemini/Claude/ChatGPT MCP |
| `/.well-known/oauth-authorization-server` | HTTP | `/:8765/.well-known/oauth-authorization-server` | **Must be at domain root** (RFC 8414) |
| `/.well-known/openid-configuration` | HTTP | `/:8765/.well-known/openid-configuration` | OIDC discovery alias |
| `<prefix>/mcp` | HTTP (streaming) | `/:8765/mcp` | Streamable HTTP MCP endpoint |
| `<prefix>/oauth/*` | HTTP | `/:8765/oauth/*` | Built-in OAuth 2.1 authorize / token / register |
| `<prefix>/attachments/*` | HTTP | `/:8765/attachments/*` | Signed short-lived HMAC attachment downloads |
| `<prefix>/twilio/voice-inbound` | HTTP POST | `/:8765/twilio/voice-inbound` | Twilio inbound voice webhook (ringback pre-warm) |
| `<prefix>/twilio/sms` | HTTP POST | `/:8765/twilio/sms` | Twilio inbound SMS webhook |
| `<prefix>/twilio/owner-conference-*` | HTTP POST | `/:8765/twilio/owner-conference-*` | 3-way owner conference whisper/gather/status |
| `<prefix>/twilio/voice-ws/*` | **WSS** | `ws://:8765/twilio/voice-ws/*` | Inbound Twilio Media Stream WebSocket |
| `<prefix>/twilio/owner-leg-ws/*` | **WSS** | `ws://:8765/twilio/owner-leg-ws/*` | 3-way owner conference Media Stream WebSocket |
| `<prefix>/ws/*` | **WSS** | `ws://:8765/ws/*` | Outbound Twilio Media Stream WebSocket |
| `<prefix>/twiml/*` & `<prefix>/status-callback/*` | HTTP POST | `/:8765/...` | Outbound Twilio TwiML & status callbacks |
| `<prefix>/sip-bridge/*` | **WSS** | `ws://:8765/sip-bridge/*` | Optional remote SIP bridge control tunnel |
| `<prefix>/handoff/*` | HTTP + **WSS** | `/:6080/<prefix>/handoff/*` | On-demand noVNC browser takeover |

*(For Architecture D via SSH tunnel, replace `8765` with the tunnel's remote port, e.g., `8766`.)*

### Option 1: Caddy (Turnkey Docker Compose — Architecture B)
`deploy/Caddyfile` is ready out of the box:
```bash
UNHOLD_DOMAIN=assistant.example.com docker compose --profile caddy up -d --build
```

### Option 2: Apache 2.4 Subpath Proxy (Architectures C & D)
Include inside your `<VirtualHost *:443>` block (requires `mod_proxy`, `mod_proxy_http`, `mod_proxy_wstunnel`, `mod_rewrite`):

> [!WARNING]
> **Shell-Expansion Trap:** When writing Apache configs from a script or SSH command, ALWAYS use single-quoted heredocs (`<<'EOF'`). Unquoted double-quotes silently expand `$1` to empty, stripping `{session_id}` from WebSocket URLs and causing `403 Forbidden` on Twilio Media Streams!

```apache
ProxyRequests Off
ProxyPreserveHost Off
RewriteEngine On

# WebSocket upgrades (preserve $1!)
RewriteCond %{HTTP:Upgrade} websocket [NC]
RewriteCond %{HTTP:Connection} upgrade [NC]
RewriteRule ^/unhold/ws/(.*)$ ws://127.0.0.1:8766/ws/$1 [P,L]

RewriteCond %{HTTP:Upgrade} websocket [NC]
RewriteCond %{HTTP:Connection} upgrade [NC]
RewriteRule ^/unhold/sip-bridge/(.*)$ ws://127.0.0.1:8766/sip-bridge/$1 [P,L]

RewriteCond %{HTTP:Upgrade} websocket [NC]
RewriteCond %{HTTP:Connection} upgrade [NC]
RewriteRule ^/unhold/handoff/(.*)$ ws://127.0.0.1:6080/unhold/handoff/$1 [P,L]

RewriteCond %{HTTP:Upgrade} websocket [NC]
RewriteCond %{HTTP:Connection} upgrade [NC]
RewriteRule ^/unhold/twilio/voice-ws/(.*)$ ws://127.0.0.1:8766/twilio/voice-ws/$1 [P,L]

RewriteCond %{HTTP:Upgrade} websocket [NC]
RewriteCond %{HTTP:Connection} upgrade [NC]
RewriteRule ^/unhold/twilio/owner-leg-ws/(.*)$ ws://127.0.0.1:8766/twilio/owner-leg-ws/$1 [P,L]

ProxyPassMatch ^/unhold/ws/(.*)$ ws://127.0.0.1:8766/ws/$1
ProxyPassMatch ^/unhold/sip-bridge/(.*)$ ws://127.0.0.1:8766/sip-bridge/$1
ProxyPassMatch ^/unhold/twilio/voice-ws/(.*)$ ws://127.0.0.1:8766/twilio/voice-ws/$1
ProxyPassMatch ^/unhold/twilio/owner-leg-ws/(.*)$ ws://127.0.0.1:8766/twilio/owner-leg-ws/$1

# Root OAuth discovery (required at domain root by MCP OAuth 2.1 clients)
ProxyPass /.well-known/oauth-protected-resource http://127.0.0.1:8766/.well-known/oauth-protected-resource flushpackets=on timeout=30
ProxyPass /.well-known/oauth-authorization-server http://127.0.0.1:8766/.well-known/oauth-authorization-server flushpackets=on timeout=30
ProxyPass /.well-known/openid-configuration http://127.0.0.1:8766/.well-known/openid-configuration flushpackets=on timeout=30

# HTTP routes
ProxyPass /unhold/handoff/ http://127.0.0.1:6080/unhold/handoff/ flushpackets=on timeout=600
ProxyPass /unhold/.well-known/ http://127.0.0.1:8766/.well-known/ flushpackets=on timeout=30
ProxyPass /unhold/oauth/ http://127.0.0.1:8766/oauth/ flushpackets=on timeout=30
ProxyPass /unhold/mcp http://127.0.0.1:8766/mcp flushpackets=on timeout=120
ProxyPass /unhold/attachments/ http://127.0.0.1:8766/attachments/ flushpackets=on timeout=60
ProxyPass /unhold/twilio/ http://127.0.0.1:8766/twilio/ flushpackets=on timeout=30
ProxyPass /unhold/twiml/ http://127.0.0.1:8766/twiml/ flushpackets=on timeout=30
ProxyPass /unhold/status-callback/ http://127.0.0.1:8766/status-callback/ flushpackets=on timeout=30
ProxyPass /unhold/health http://127.0.0.1:8766/health flushpackets=on timeout=30
```

Reload Apache after editing: `sudo apachectl configtest && sudo systemctl reload httpd` (or `apache2`).

---

## 6. Running as Persistent Services (systemd & SSH Tunnel)

### 6.1 Unhold HTTP Daemon (`unhold.service`)
A hardened template is provided in [`deploy/systemd/unhold.service`](../deploy/systemd/unhold.service). For a user-level systemd service on a home Linux server (Architecture D):

```ini
# ~/.config/systemd/user/unhold.service
[Unit]
Description=Unhold Persistent MCP & Voice/Scheduler Server
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/path/to/unhold
Environment=UNHOLD_ENV_FILE=/path/to/unhold/.env
ExecStart=/path/to/unhold/.venv/bin/python -m unhold.app --transport http --host 127.0.0.1 --port 8765
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
```

### 6.2 Persistent Reverse SSH Tunnel (Architecture D Only)
```ini
# ~/.config/systemd/user/unhold-tunnel.service
[Unit]
Description=Persistent Reverse SSH Tunnel for Unhold
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 127.0.0.1:8766:127.0.0.1:8765 my-vps
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
```

Enable lingering so user services survive logout/reboot:
```bash
loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now unhold.service unhold-tunnel.service
```

---

## 7. Connecting MCP Clients

### 7.1 Local MCP (`stdio` — Antigravity, Claude Desktop, Cursor)
- **Standalone local mode (Architecture A — no HTTP daemon running):** Point your client at `.venv/bin/python -m unhold.app --transport stdio`.
- **Shared persistent HTTP daemon (Architectures B / C / D — recommended):** Point your client at `.venv/bin/python -m unhold.mcp.proxy` (with `UNHOLD_MCP_URL=http://127.0.0.1:8765/mcp` and `MCP_BEARER_TOKEN`) so **all** MCP calls forward cleanly into the single running `unhold.service` daemon without spawning a second `SessionScheduler` or `MailboxMonitor`:

```json
{
  "mcpServers": {
    "unhold": {
      "command": "/absolute/path/to/unhold/.venv/bin/python",
      "args": ["-m", "unhold.mcp.proxy"],
      "env": {
        "UNHOLD_ENV_FILE": "/absolute/path/to/unhold/.env",
        "UNHOLD_MCP_URL": "http://127.0.0.1:8765/mcp"
      }
    }
  }
}
```

### 7.2 Remote MCP with OAuth 2.1 (Gemini, Claude Web/Mobile, ChatGPT)
1. Set a strong passphrase (≥ 16 characters) in `.env`:
   ```dotenv
   MCP_OAUTH_PASSPHRASE=your-long-random-owner-passphrase
   MCP_BEARER_TOKEN=your-long-random-static-bearer-token
   ```
2. Restart `unhold.service` and confirm discovery works publicly:
   ```bash
   curl -fsS https://your-domain.example.com/.well-known/oauth-protected-resource
   ```
3. In your MCP client (Gemini / Claude / ChatGPT), add MCP server URL:
   ```text
   https://your-domain.example.com/unhold/mcp
   ```
4. Complete the browser OAuth sign-in screen using your `MCP_OAUTH_PASSPHRASE`.
5. **Fallback if a client fails Dynamic Client Registration (DCR):** Register a client manually via `POST <PUBLIC_BASE_URL>/oauth/register` with the client's `redirect_uris`, then paste the returned `client_id` and `client_secret` into the client's manual OAuth fields.

---

## 8. End-to-End Verification Checklist

Run these checks in order after completing setup. **None of them contact real third-party businesses.**

### 1. Run `unhold --doctor` (Fastest Single-Command Verification)
```bash
# Offline check (schema, permissions, binaries, security flags — zero network calls):
uv run unhold --doctor --offline

# Full read-only live check (adds OpenAI model access, SMTP/IMAP, SIP OPTIONS,
# Twilio Console webhook URL parity, Calendar, and public /health + OAuth discovery):
uv run unhold --doctor
```
Expected: `0 failed`. Fix any `[FAIL]` remediation line before proceeding.

### 2. Hermetic Unit & E2E Suite (No External Calls)
```bash
uv run ruff check src tests scripts
uv run python scripts/check_secrets_and_pii.py --ci
uv run pytest -q
```
Covers OAuth 2.1 + MCP HTTP, Email/Case attachments, SMS webhook + Mission GO/cancel, Scheduler/voice queue, Playwright webform + PDF upload, Local SIP → Pipecat voice pipeline, and inbound ringback pre-warm.

### 2. Live API & Infrastructure Smoke Suite
```bash
# Fast check (~7s): /health, OAuth discovery, Gmail SMTP/IMAP, Calendar, OpenAI models
uv run python scripts/run_live_e2e_suite.py --quick

# Full check (~90s): adds a live full-duplex gpt-live-1.2 simulated voice call
uv run python scripts/run_live_e2e_suite.py --full
```

### 3. Live IVR, Hold Filtering & Engine Crossover
```bash
uv run python scripts/test_live_ivr_and_hold.py --live
```
Verifies keypad DTMF, hold-loop filtering, voice IVR, human pickup, and `gpt-live-1.2` → `gpt-realtime-2.1` cutover.

### 4. Public Proxy & Webhook Enforcement
```bash
# Health & OAuth discovery should return 200; unsigned Twilio webhooks MUST return 403
curl -sS -o /dev/null -w "health:%{http_code} " https://your-domain.example.com/unhold/health
curl -sS -o /dev/null -w "oauth:%{http_code} "  https://your-domain.example.com/.well-known/oauth-protected-resource
curl -sS -o /dev/null -w "sms-unsigned:%{http_code}\n" -X POST https://your-domain.example.com/unhold/twilio/sms
```
Expected: `health:200 oauth:200 sms-unsigned:403`.

### 5. Live Signed Inbound Voice & SMS Test
1. **SMS:** Text `STATUS` from your mobile (`NOTIFY_SMS_TO`) to your `TWILIO_PHONE_NUMBER`. You should immediately receive an SMS listing active and scheduled sessions.
2. **Voice:** Call your `TWILIO_PHONE_NUMBER` from your mobile. You should hear ~1.5 normal rings while `gpt-live-1.2` pre-warms, followed immediately on answer by your assistant's greeting (`"Hi, this is ..."`), and a stereo WAV recording saved in `RECORDINGS_DIR`.
3. **Go live:** Once verified, set `SAFE_MODE=false` in `.env` and restart `unhold.service`.

---

## 9. Troubleshooting Playbook

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| Inbound call rings, `POST /twilio/voice-inbound` is `200`, then `WebSocket /twilio/voice-ws/` returns `403` | Apache/Nginx WebSocket rule stripped `{session_id}` (often `$1` eaten by shell double-quotes) | Verify `RewriteRule` / `ProxyPassMatch` preserves `$1`, reload proxy, and confirm FastAPI logs show `/twilio/voice-ws/<session_id>` |
| `POST /twilio/voice-inbound` or `/twilio/sms` returns `403 Invalid Twilio signature` | `PUBLIC_BASE_URL` does not exactly match the URL in Twilio Console (trailing slash, `http` vs `https`, or wrong path prefix) | Match `PUBLIC_BASE_URL` (no trailing slash) + `/twilio/...` identically in `.env` and Twilio Console |
| Google Calendar stops working after 7 days (`invalid_grant`) | Standard OAuth app in Google Cloud "Testing" mode expires refresh tokens weekly | Switch to a **Google Cloud Service Account JSON** (Section 4.5 Option 1) — zero expiry |
| `get_case_attachment` returns empty text for PDFs | `pdftotext` (`poppler-utils`) not installed and PDF uses complex encoding | `sudo apt-get install -y poppler-utils` |
| Signed attachment download URL returns `404` | Reverse proxy missing `/attachments/` route or `PUBLIC_BASE_URL` points to placeholder `example.com` | Add `ProxyPass <prefix>/attachments/` to your proxy and set real `PUBLIC_BASE_URL` |
| `noVNC` handoff link fails to load | `xvfb`, `x11vnc`, or `websockify` missing, or SSH tunnel to port `6080` blocked | Install `xvfb x11vnc novnc websockify` and verify `WEBCHAT_HANDOFF_SSH_HOST` key auth |
| `403 Forbidden` on static site / files on AlmaLinux / RHEL | SELinux context mismatch after copying files | Run `sudo restorecon -Rv /var/www/html/...` |
| `OpenAIRealtimeLLMService` rejects `voice='pearl'` | `pearl` is supported by `gpt-live-1.2`, not `gpt-realtime` | Unhold handles this automatically via `resolve_realtime_voice()`; ensure you are on the latest `main` |
