"""Regression tests for LiveChat Inc v3 grouped self-echo & chrome quick-reply filtering."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from service_seeker.channels.webchat.adapters import (
    ChatSurface,
    attach_mutation_observer,
    click_quick_reply_in_surface,
    send_message_in_surface,
)


@pytest.mark.asyncio
async def test_livechatinc_self_echo_and_read_receipt_suppressed() -> None:
    from playwright.async_api import async_playwright

    events: list[dict[str, Any]] = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True, args=["--no-sandbox"])
        page = await browser.new_page()
        await page.expose_function("__serviceSeekerOnEvent", lambda ev: events.append(ev))
        await page.set_content(
            """
            <div role="main">
              <button>Show more</button>
              <div role="grid">
                <div role="row">Hi! Choose an option below.</div>
              </div>
              <button>Accounts &amp; Billing</button>
              <button>Close my service</button>
              <textarea placeholder="Write a message..."></textarea>
            </div>
            """
        )
        surface = ChatSurface(
            adapter_name="livechatinc",
            frame=page.main_frame,
            messages_selector="[role='main'] [role='grid']",
            remote_message_selector="[role='grid'] [role='row']",
            input_selector="textarea",
            send_button_selector=None,
            quick_reply_selector="[role='main'] button",
        )
        init_msgs, init_qrs = await attach_mutation_observer(surface)
        assert len(init_msgs) == 1
        assert init_msgs[0]["text"] == "Hi! Choose an option below."
        # "Show more" UI chrome button must be excluded
        assert "Show more" not in init_qrs
        assert "Accounts & Billing" in init_qrs

        # 1. Click quick reply -> LiveChat Inc echoes it with timestamp + Delivered + Read
        await click_quick_reply_in_surface(surface, "Accounts & Billing")
        await page.evaluate(
            """() => {
                const grid = document.querySelector('[role="grid"]');
                const row = document.createElement('div');
                row.setAttribute('role', 'row');
                row.innerText = 'Accounts & Billing\\n10:38 PM\\nDelivered';
                grid.appendChild(row);
            }"""
        )
        await asyncio.sleep(0.25)

        # 2. Send two messages -> grouped in one row with Delivered, then mutated to Read later
        await send_message_in_surface(surface, "Please cancel only 0400000123.")
        await page.evaluate(
            """() => {
                const grid = document.querySelector('[role="grid"]');
                const row = document.createElement('div');
                row.id = 'own-row';
                row.setAttribute('role', 'row');
                row.innerText = 'Please cancel only 0400000123.\\nDelivered';
                grid.appendChild(row);
            }"""
        )
        await asyncio.sleep(0.25)

        # Simulate 36 minutes later: rep reads the message -> Delivered becomes Read!
        await page.evaluate(
            """() => {
                window.__serviceSeekerSentTexts[0].at = Date.now() - 36 * 60 * 1000;
                const row = document.getElementById('own-row');
                row.innerText = 'Please cancel only 0400000123.\\nRead';
            }"""
        )
        await asyncio.sleep(0.25)

        # Zero self-echo events must have been emitted!
        msg_events = [e for e in events if e.get("type") == "message"]
        assert msg_events == []

        # 3. Genuine rep message arrives -> MUST be emitted cleanly!
        await page.evaluate(
            """() => {
                const grid = document.querySelector('[role="grid"]');
                const row = document.createElement('div');
                row.setAttribute('role', 'row');
                row.innerText = 'Hi, I am Pat. I need to send a 6-digit SMS code.';
                grid.appendChild(row);
            }"""
        )
        await asyncio.sleep(0.25)

        msg_events = [e for e in events if e.get("type") == "message"]
        assert len(msg_events) == 1
        assert "6-digit SMS code" in msg_events[0]["text"]

        await browser.close()
