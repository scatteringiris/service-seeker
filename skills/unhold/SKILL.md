---
name: unhold
description: >-
  Use this skill whenever the user asks to contact, call, chat with, or email a company,
  provider, utility, council, insurer, telco, or business to resolve a customer service
  issue, check a portal/bill, book or reschedule an appointment, or follow up on an
  existing support case via the Unhold MCP server.
---

# Unhold Orchestration Guide

Use the `unhold` MCP tools to handle customer service interactions autonomously across
**Portal**, **Webchat**, **Webform**, **SMS**, **Email**, and **Voice**.

## 1. Channel Priority

1. **Always honour the user's explicit channel choice** (*"call..."* → `voice`, *"email..."* → `email`, *"chat with..."* → `webchat`, *"check my portal..."* → `portal`).
2. **Otherwise prefer faster, lower-cost self-service channels first:**
   - `portal` → self-service lookups, account balances, tracking, and PDF bill/statement downloads. *(Skip `portal` for passkey/WebAuthn-only logins such as myGov — remote Linux/noVNC Chromium cannot complete device passkeys; use another channel or ask the user directly.)*
   - `webchat` / `webform` / `sms` → interactive enquiries, quote requests, and bookings.
   - `email` → formal disputes, attachments, or written paper trails.
   - `voice` → fallback when digital channels are unavailable or phone-only handling is required.
3. **Single provider vs. multi-provider vs. ongoing Case Autopilot:**
   - **Check `list_cases` first** before calling `create_case` or starting a follow-up session, so related calls/emails/chats attach to the existing Case instead of splitting context.
   - Use `start_service_session` for a single provider on a chosen channel (passing `case_id` to carry context across follow-ups; pass `one_shot=True` for trivial stateless lookups).
   - Use `start_mission` (`mode="sequential"` or `"parallel_quotes"`) when contacting multiple providers or when you want hands-off cross-channel fallback with an explicit owner `GO` gate before any binding commitment.
   - Use `start_mission(mode="case_followup", case_id=...)` to put an existing multi-step Case (e.g., an insurance claim or dispute) on autopilot: after each session or inbound provider reply, Unhold dynamically chooses the next channel, counterparty, and business-hours schedule (via `SessionScheduler`), while pausing for owner `GO` approval before contacting any new third party or exceeding `allowed_decisions`.
   - When creating a Case or starting a `case_followup` mission, include `contact_hours` in `references` / `context_facts` if you already know the organisation's published extended or 24/7 phone hours (otherwise Unhold defaults to Mon–Fri 08:30–17:00 local time and caches hours discovered from IVRs or on-demand web lookups).
   - **Booking & drop-off availability:** When the user gives natural-language availability for a Case (e.g. *"Tuesdays ideal, Wednesdays possible except the week of the 18th"*), save the plain-English summary in `update_case(..., references={"availability": ...})` **and** create matching `Available: <topic>` blocks via `create_calendar_event(..., invite_owner=False)` (if calendar is configured) so the user can visually verify and tweak them on their calendar. Use `update_calendar_event` or `delete_calendar_event` to modify or clean up stale blocks when availability changes.
   - **Personal contacts:** Use `list_personal_contacts` and `manage_personal_contact` to seed family/friends or confirm relationships on auto-learned callers for warm inbound greetings.

## 2. Monitoring Sessions Without Stalling

- Right after `start_service_session`, call `get_session_status(session_id=..., since_version=..., wait_for_change_secs=15)` once or twice to catch immediate `needs_user_input` prompts (2FA/OTP, login handoff, CAPTCHA) or fast resolutions.
- **When `state == "needs_user_input"`:**
  - Relay `pending_question` to the user immediately.
  - For **2FA / OTP** pauses, simply ask the user for the code and pass it via `send_session_instruction(session_id=..., instruction=code)` — Unhold types it directly without exposing it to the LLM.
  - For **live browser handoffs** (unsaved login, CAPTCHA, or PCI payment screen), share the `Live browser handoff:` URL (or tell a desktop user to use the open local Chromium window) and wait for them to click **Done — Resume Agent**.
- **Long holds / multi-day email threads:** Let the user know the session is running in the background; avoid tight spin-polling with `wait_for_change_secs=0`.

## 3. Safety & Privacy Defaults

- Never ask for passwords or card numbers in chat — use zero-LLM 2FA, noVNC handoff, or `private_payment=True`; advise against signing into internet banking/brokerage portals inside Unhold.
- Confirm clear decision boundaries (`allowed_decisions` vs. `must_ask_user_for`) before any action that spends money, changes a plan, or cancels a service.
