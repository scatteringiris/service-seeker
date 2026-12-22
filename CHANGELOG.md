# Changelog

All notable changes to **Unhold** are documented in this file.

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
