# Unhold Engineering & AI Harness Guide (`AGENTS.md`)

This repository is built for both human contributors and AI coding harnesses (Antigravity, Claude Code, Codex, Cursor). Follow these rules on every change to keep documentation, internationalization, deployment topologies, and test coverage in sync without wasting paid API credits.

---

## 1. Definition of Done (Change-Type Checklist)

| If you change... | You MUST also update / verify... |
| :--- | :--- |
| **`Settings` in `src/unhold/config.py`** | Add/update the env var in `.env.example`, map any persistent `*_state_file` / `*_dir` / `*_token_file` in `docker-compose.yml`, document it in `docs/SETUP.md`, and add a check in `src/unhold/doctor.py` if it affects readiness. |
| **HTTP or WebSocket routes (`app.py`, `webhooks.py`, `inbound.py`, `handoff.py`)** | Update both `deploy/Caddyfile` (root-domain Docker) and `deploy/apache/unhold.conf` (subpath proxy), and verify both root (`https://assistant.test`) and subpath (`https://portal.test/unhold`) modes work. |
| **Phone, SIP, Email, Calendar, or Prompts** | Never hardcode Australia (`+61`, `0011`, `sydney`, `"Australian English"`) or Gmail (`mx.google.com`). Test across **AU (`+61`)**, **US (`+1`)**, and **UK (`+44`)** plus non-Gmail IMAP (`Fastmail` / multi-part ccTLDs like `.com.au` / `.co.uk`). |
| **OS binary or runtime dependency** | Update `Dockerfile`, `docs/SETUP.md`, and `src/unhold/doctor.py`. |
| **Core architecture or security boundary** | Append a numbered ADR in `docs/DESIGN_DECISIONS.md` and update `docs/ARCHITECTURE.md` / `docs/SECURITY.md`. |

---

## 2. Cost-Aware Testing Tiers (Sparing Paid API Usage)

Run the **lowest tier** that covers your change. Never burn paid OpenAI Realtime/Live credits on changes that hermetic tests already cover.

### Tier 0 — Always Run (\$0, Required on Every Commit & CI)
```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run python scripts/check_secrets_and_pii.py --ci
uv run pytest -q
uv run unhold --doctor --offline
```
Covers all unit tests, hermetic E2E suites (OAuth 2.1, MCP HTTP, Playwright webforms, Local SIP → Pipecat, Email/Case/Attachments, SMS/Mission webhooks), and repo hygiene contract tests (`tests/unit/test_repo_hygiene.py`).

### Tier 1 — Live Infra / Zero-Token Checks (~\$0.00, Run After Proxy/Config/Channel Wiring Changes)
```bash
uv run unhold --doctor
# or:
uv run python scripts/run_live_e2e_suite.py --quick
```
Uses metadata/auth probes only (`models.list()`, SMTP/IMAP login, SIP `OPTIONS`, Twilio webhook GET, Calendar read, `/health`, OAuth discovery) — **zero LLM or audio generation tokens**.

### Tier 2 — Live Paid-API Telephony E2E (Run **ONLY** When Needed)
```bash
uv run python scripts/run_live_e2e_suite.py --full
uv run python scripts/test_live_ivr_and_hold.py --live
```
**Run Tier 2 ONLY when:**
- Modifying the live voice audio/VAD/engine pipeline (`pipeline.py`, `hold_gate.py`, `inbound.py` audio/pre-warm, `conference.py`).
- Upgrading OpenAI voice/LLM models (`gpt-live-*`, `gpt-realtime-*`, `gpt-6*`) or bumping `pipecat-ai` in `pyproject.toml` / `uv.lock`.
- Preparing a major release or when explicitly requested by the owner.

**Do NOT run Tier 2** for docs, tests, Docker/Caddy/Apache templates, minor prompt copy edits, Calendar/Email/Portal/SMS/MCP changes, or refactors covered by Tier 0.

---

## 3. Hard Safety & Privacy Invariants

- Never commit `.env`, `profile.yaml`, `gcal_token.json`, `oauth_state.json`, or recordings (enforced by `scripts/check_secrets_and_pii.py --ci`).
- Never use real personal phone numbers, emails, or addresses in tests or docs — always use synthetic placeholders (`+14155550100`, `+442079460123`, `+61400111222`, `example.com`).
- Never dial or message real third-party businesses during testing.
- Keep `ALLOW_UNAUTHENTICATED_HTTP=false`, `ALLOW_UNAUTHENTICATED_WEBHOOKS=false`, and `ENABLE_TEST_LOOPBACK_ROUTES=false` in production.
