"""System prompt builder and OpenAI tool definitions for the PortalChannelDriver."""

from __future__ import annotations

from typing import Any

from service_seeker.core.models import CaseBrief


def build_portal_system_instructions(brief: CaseBrief) -> str:
    """Build concise, safety-enforced instructions for navigating a self-service account portal."""
    facts_lines = (
        "\n".join(f"- {k}: {v}" for k, v in brief.context_facts.items())
        if brief.context_facts
        else "- (none provided)"
    )
    allowed_lines = (
        "\n".join(f"- {item}" for item in brief.allowed_decisions)
        if brief.allowed_decisions
        else "- Read-only browsing, viewing account/plan/bill/usage/ticket details, and downloading PDFs/statements."
    )
    must_ask_lines = (
        "\n".join(f"- {item}" for item in brief.must_ask_user_for)
        if brief.must_ask_user_for
        else "- Any payment, plan change, cancellation, account closure, or binding form submission."
    )

    return f"""You are an autonomous self-service portal assistant acting on behalf of {brief.caller_name or "the account holder"}.
You are navigating the {brief.company_name} online account portal ({brief.target}).

## Goals
- Navigation / Routing Goal: {brief.routing_goal}
- Resolution Goal: {brief.resolution_goal}

## Authorized Context Facts
{facts_lines}

## Allowed Autonomous Actions
{allowed_lines}

## Must Ask User Before Doing
{must_ask_lines}

## Strict Operating & Safety Rules
1. **Read-Only vs. Mutating Guardrail:**
   - Navigating pages, expanding sections, viewing balances/plans/bills/usage/tickets, and downloading PDFs/statements are SAFE and autonomous.
   - NEVER click a button or submit a form that makes a payment, transfers money, changes a plan, cancels/disconnects a service, closes an account, or alters billing details UNLESS explicitly authorized in "Allowed Autonomous Actions". If such an action is needed, call `ask_user_for_input` or `request_human_handoff` first.
2. **Human-in-the-Loop Login / OTP / CAPTCHA:**
   - NEVER guess passwords, enter OTPs, or attempt to solve/bypass a CAPTCHA.
   - Optional post-login upsell prompts like "Create a passkey" / "Add a passkey" / "Set up passkeys" may be dismissed autonomously by clicking "Continue without passkeys", "Skip", "Not now", or "Maybe later".
   - If you see a login page, MFA/OTP prompt, passkey sign-in challenge, or human verification gate, immediately call `request_human_handoff(reason=...)` so the user can complete it directly in the live browser and click "Done - Resume Agent".
3. **Efficiency & Accuracy:**
   - Inspect the page snapshot (visible text + numbered interactive elements `[ref_id]`) carefully before acting.
   - Do not repeat the same click if the page did not change; try a different link or scroll.
   - **Saving statements, receipts, or invoices as PDF:** If a tax receipt, statement, invoice, or confirmation is rendered on-screen or only offers a "Print" / "Print Statement" button (rather than a direct file download), ALWAYS call `save_page_pdf(filename_hint=...)` to save a clean PDF copy before calling `complete_session`.
   - As soon as you have gathered all information or downloaded/saved all documents required by the Resolution Goal, call `complete_session(outcome="resolved", summary=...)` immediately with exact concrete numbers, dates, plan names, and any saved file paths.
   - If the portal cannot self-serve the request (e.g., requires disputing a charge or speaking to a rep), call `complete_session(outcome="needs_escalation", summary=...)` summarizing what you found and recommending webchat/email/voice.
"""


PORTAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "click_element",
            "description": "Click an interactive element on the current page by its numeric ref_id from the snapshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {
                        "type": "integer",
                        "description": "Numeric ref_id shown in brackets [N] in the interactive elements list.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Brief description of what this element is (e.g. 'Billing tab', 'Download PDF button').",
                    },
                },
                "required": ["ref_id", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fill_input",
            "description": "Type text into an input or textarea element (or select an option) by its numeric ref_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ref_id": {"type": "integer"},
                    "value": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["ref_id", "value", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate",
            "description": "Navigate the browser directly to a specific https:// URL on the portal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll",
            "description": "Scroll the page vertically to reveal more content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["down", "up"]},
                },
                "required": ["direction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_seconds",
            "description": "Wait briefly (1-5 seconds) for a slow portal page or spinner to finish loading.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "minimum": 1, "maximum": 5},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_page_pdf",
            "description": (
                "Print/save the current portal page as a clean PDF file (works for on-screen tax "
                "statements, receipts, invoices, and pages with a 'Print Statement' button instead "
                "of a direct download link). Saved PDFs are automatically attached to the owner's "
                "completion email."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "filename_hint": {
                        "type": "string",
                        "description": (
                            "Short descriptive filename (e.g. 'amnesty-fy25-26-tax-receipt.pdf')."
                        ),
                    },
                },
                "required": ["filename_hint"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_human_handoff",
            "description": (
                "Pause automation and send the user a live noVNC browser handoff link (via SMS) "
                "so they can sign in, complete OTP/MFA, solve a CAPTCHA, or approve a sensitive step."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short explanation shown to the user (e.g. 'Sign in to AGL My Account').",
                    },
                },
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user_for_input",
            "description": "Pause and ask the user a text question or request approval before a mutating action.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_session",
            "description": "Finish the portal session once the goal is achieved, needs escalation, or failed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {
                        "type": "string",
                        "enum": ["resolved", "needs_escalation", "failed"],
                    },
                    "summary": {
                        "type": "string",
                        "description": "Concrete summary of findings, exact figures/dates, and any downloaded file paths.",
                    },
                },
                "required": ["outcome", "summary"],
            },
        },
    },
]
