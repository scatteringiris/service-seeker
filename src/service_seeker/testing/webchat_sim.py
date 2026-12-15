"""Local simulated enterprise Webchat Contact Centre for autonomous E2E testing."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

_HOST_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Acme Corp Support</title>
  <style>
    body { font-family: sans-serif; margin: 40px; }
    #launcher {
      position: fixed; bottom: 24px; right: 24px;
      padding: 12px 20px; background: #1a56db; color: #fff;
      border: none; border-radius: 24px; cursor: pointer; font-size: 16px;
    }
    #widget-frame {
      position: fixed; bottom: 80px; right: 24px;
      width: 380px; height: 520px; border: 1px solid #cbd5e1;
      border-radius: 12px; display: none; background: #fff;
    }
  </style>
</head>
<body>
  <h1>Acme Corp Customer Support</h1>
  <p>Need help with billing or technical issues? Start a live chat below.</p>
  <button id="launcher" data-chat-launcher="true" aria-label="Open support chat">
    Chat with us
  </button>
  <iframe id="widget-frame" title="Acme Support Chat"></iframe>
  <script>
    const launcher = document.getElementById('launcher');
    const frame = document.getElementById('widget-frame');
    launcher.addEventListener('click', () => {
      if (!frame.src) {
        frame.src = '/sim/webchat/widget';
      }
      frame.style.display = 'block';
      launcher.style.display = 'none';
    });
  </script>
</body>
</html>
"""

_WIDGET_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Acme Support Widget</title>
  <style>
    body { font-family: sans-serif; margin: 0; display: flex; flex-direction: column; height: 100vh; }
    #header { background: #1a56db; color: #fff; padding: 12px 16px; font-weight: bold; }
    #messages { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
    .message { padding: 8px 12px; border-radius: 10px; max-width: 85%; font-size: 14px; }
    .message.remote, .message.bot, .message.agent { background: #f1f5f9; align-self: flex-start; }
    .message.user { background: #dbeafe; align-self: flex-end; }
    #quick-replies { padding: 6px 12px; display: flex; flex-wrap: wrap; gap: 6px; }
    #quick-replies button {
      padding: 6px 12px; border: 1px solid #1a56db; background: #fff;
      color: #1a56db; border-radius: 16px; cursor: pointer;
    }
    #composer { display: flex; padding: 8px; border-top: 1px solid #e2e8f0; gap: 6px; }
    #chat-input { flex: 1; padding: 8px; border: 1px solid #cbd5e1; border-radius: 6px; }
    #send-btn { padding: 8px 14px; background: #1a56db; color: #fff; border: none; border-radius: 6px; cursor: pointer; }
  </style>
</head>
<body>
  <div id="header">Acme Live Support</div>
  <div id="messages" role="log" aria-live="polite" data-chat-messages="true"></div>
  <div id="quick-replies" data-quick-replies="true"></div>
  <form id="composer">
    <textarea id="chat-input" data-chat-input="true" rows="1" placeholder="Type your message..."></textarea>
    <button id="send-btn" data-chat-send="true" type="submit">Send</button>
  </form>
  <script>
    const messagesEl = document.getElementById('messages');
    const qrEl = document.getElementById('quick-replies');
    const inputEl = document.getElementById('chat-input');
    const formEl = document.getElementById('composer');

    let phase = 'triage_root';
    let inactivityAcked = false;
    let refundDone = false;

    function addMsg(sender, text) {
      const div = document.createElement('div');
      div.className = `message ${sender}`;
      div.setAttribute('data-sender', sender);
      div.textContent = text;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function setQuickReplies(options) {
      qrEl.innerHTML = '';
      for (const opt of options) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'quick-reply';
        btn.setAttribute('data-quick-reply', opt);
        btn.textContent = opt;
        btn.addEventListener('click', () => handleUserInput(opt, true));
        qrEl.appendChild(btn);
      }
    }

    function startQueueSequence() {
      phase = 'queue';
      setQuickReplies([]);
      addMsg('bot', 'Transferring you to a live billing specialist now. You are currently #3 in the queue.');

      setTimeout(() => {
        if (phase !== 'queue') return;
        addMsg('bot', 'You are currently #2 in the queue. All of our agents are currently busy. Thank you for your patience.');
      }, 900);

      setTimeout(() => {
        if (phase !== 'queue') return;
        addMsg('bot', 'Are you still there? Please reply to stay in the queue.');
      }, 1800);

      setTimeout(() => {
        if (phase !== 'queue') return;
        addMsg('bot', 'You are currently #1 in the queue. Estimated wait time is less than 1 minute. An agent will be with you shortly.');
      }, 2800);

      setTimeout(() => {
        if (phase !== 'queue') return;
        phase = 'human_connected';
        addMsg('agent', 'Hi there, this is Sarah from Billing! Thanks for waiting. How can I help you today?');
      }, 3800);
    }

    function processRefundLookup() {
      phase = 'human_hold';
      addMsg('agent', 'Please hold on for just a moment while I look up your account and check that charge.');
      setTimeout(() => {
        addMsg('bot', 'Thank you for your patience while we review your account.');
      }, 600);
      setTimeout(() => {
        phase = 'human_resolved';
        refundDone = true;
        addMsg('agent', 'Hi again! I have verified the duplicate charge and processed a refund of $49.00 back to your card. Your reference number is REF-88421. Is there anything else I can help you with?');
      }, 1500);
    }

    function handleUserInput(text, fromQuickReply) {
      const clean = (text || '').trim();
      if (!clean) return;
      addMsg('user', clean);
      const lower = clean.toLowerCase();

      if (phase === 'triage_root') {
        if (lower.includes('billing') || lower.includes('refund')) {
          phase = 'triage_billing';
          setQuickReplies(['Check Invoice', 'Transfer to Billing Specialist']);
          addMsg('bot', 'Got it — Billing & Refunds. How would you like to proceed?');
        } else if (lower.includes('agent') || lower.includes('specialist')) {
          startQueueSequence();
        } else {
          addMsg('bot', 'Please select Billing & Refunds or Technical Support to continue.');
        }
        return;
      }

      if (phase === 'triage_billing') {
        if (lower.includes('transfer') || lower.includes('specialist') || lower.includes('agent')) {
          startQueueSequence();
        } else {
          addMsg('bot', 'To dispute or refund a charge, please select Transfer to Billing Specialist.');
        }
        return;
      }

      if (phase === 'queue') {
        if (lower.includes('still here') || lower.includes('yes')) {
          inactivityAcked = true;
        }
        return;
      }

      if (phase === 'human_connected') {
        if (/acc[- ]?\d+|\d{5,}/i.test(clean)) {
          processRefundLookup();
        } else {
          phase = 'human_awaiting_account';
          addMsg('agent', "I'd be happy to look into that for you! Could I please get your account number?");
        }
        return;
      }

      if (phase === 'human_awaiting_account') {
        processRefundLookup();
        return;
      }

      if (phase === 'human_resolved') {
        addMsg('agent', "You're very welcome! Have a wonderful day.");
      }
    }

    formEl.addEventListener('submit', (e) => {
      e.preventDefault();
      const val = inputEl.value;
      inputEl.value = '';
      handleUserInput(val, false);
    });

    inputEl.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        formEl.requestSubmit();
      }
    });

    // Initial triage bot greeting
    addMsg('bot', 'Welcome to Acme Support! Please choose a topic below to get started.');
    setQuickReplies(['Billing & Refunds', 'Technical Support', 'General Inquiry']);
  </script>
</body>
</html>
"""

_CAPTCHA_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Security Check</title>
</head>
<body>
  <h1>Verify you are human</h1>
  <p>Please complete the security check before accessing live chat.</p>
  <div class="cf-turnstile" data-sitekey="sim-test-key"></div>
</body>
</html>
"""

_PRECHAT_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Support Pre-Chat Verification</title>
</head>
<body>
  <form id="prechat-form">
    <p>Before we connect you, please verify your identity:</p>
    <label for="name">Name:</label>
    <input id="name" name="name" type="text" required />
    <label for="email">E-mail:</label>
    <input id="email" name="email" type="email" required />
    <label for="dob_field">Date of Birth (DD/MM/YYYY):</label>
    <input id="dob_field" name="dob_field" type="text" required />
    <button type="submit">Start the chat</button>
  </form>
  <script>
    document.getElementById('prechat-form').addEventListener('submit', (e) => {
      e.preventDefault();
      window.location.href = '/sim/webchat/widget';
    });
  </script>
</body>
</html>
"""


_WAF_BLOCKED_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Access Denied</title>
</head>
<body>
  <h1>Access Denied</h1>
  <p>You don't have permission to access "http://www.example.com/support" on this server.</p>
  <p>Reference #18.a1b2c3d4.1700000000.1234abcd</p>
</body>
</html>
"""


_PRECHAT_TRICKY_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Tricky Pre-Chat Form</title>
</head>
<body>
  <form id="prechat-tricky">
    <label for=":r0:">E-mail:</label>
    <input id=":r0:" name="user[email]" type="email" required />
    <label for=":r1:">Topic:</label>
    <select id=":r1:" name="topic" required>
      <option value="">Choose...</option>
      <option value="billing">Billing Support</option>
      <option value="tech">Technical Support</option>
    </select>
    <label for=":r2:">Promo Code (optional):</label>
    <input id=":r2:" name="promo" type="text" placeholder="Optional promo code" />
    <button type="submit">Let's chat</button>
  </form>
  <script>
    document.getElementById('prechat-tricky').addEventListener('submit', (e) => {
      e.preventDefault();
      window.location.href = '/sim/webchat/widget';
    });
  </script>
</body>
</html>
"""

_STREAMING_WIDGET_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Streaming Widget</title>
</head>
<body>
  <div id="messages" role="log" data-chat-messages="true"></div>
  <form id="composer">
    <textarea id="chat-input" data-chat-input="true" rows="1"></textarea>
    <button id="send-btn" data-chat-send="true" type="submit">Send</button>
  </form>
  <script>
    const messagesEl = document.getElementById('messages');
    const inputEl = document.getElementById('chat-input');
    const formEl = document.getElementById('composer');
    let round = 0;

    function addBotBubble(text) {
      const div = document.createElement('div');
      div.className = 'message bot';
      div.setAttribute('data-sender', 'bot');
      div.textContent = text;
      messagesEl.appendChild(div);
      return div;
    }

    // Streaming message starting with typing indicator '...'
    setTimeout(() => {
      const streamDiv = addBotBubble('...');
      setTimeout(() => { streamDiv.textContent = 'Hello'; }, 35);
      setTimeout(() => { streamDiv.textContent = 'Hello, how can I help?'; }, 70);
    }, 150);

    formEl.addEventListener('submit', (e) => {
      e.preventDefault();
      const clean = (inputEl.value || '').trim();
      inputEl.value = '';
      if (!clean) return;

      // Echo customer's own message using data-author-type="customer" (must NOT self-echo!)
      const echo = document.createElement('div');
      echo.className = 'message';
      echo.setAttribute('data-testid', 'message-bubble');
      echo.setAttribute('data-author-type', 'customer');
      echo.textContent = clean;
      messagesEl.appendChild(echo);

      round += 1;
      if (round === 1) {
        addBotBubble('Yes');
        setTimeout(() => addBotBubble('Yes'), 320);
        setTimeout(() => addBotBubble('All done, reference REF-999.'), 700);
      }
    });
  </script>
</body>
</html>
"""


def create_webchat_sim_app() -> FastAPI:
    """Create a standalone FastAPI app simulating an enterprise webchat contact centre."""
    sim_app = FastAPI(title="Service Seeker Webchat Simulator")

    @sim_app.get("/sim/webchat", response_class=HTMLResponse)
    async def host_page() -> HTMLResponse:
        return HTMLResponse(_HOST_PAGE_HTML)

    @sim_app.get("/sim/webchat/widget", response_class=HTMLResponse)
    async def widget_page() -> HTMLResponse:
        return HTMLResponse(_WIDGET_HTML)

    @sim_app.get("/sim/webchat/captcha", response_class=HTMLResponse)
    async def captcha_page() -> HTMLResponse:
        return HTMLResponse(_CAPTCHA_PAGE_HTML)

    @sim_app.get("/sim/webchat/prechat", response_class=HTMLResponse)
    async def prechat_page() -> HTMLResponse:
        return HTMLResponse(_PRECHAT_PAGE_HTML)

    @sim_app.get("/sim/webchat/prechat-tricky", response_class=HTMLResponse)
    async def prechat_tricky_page() -> HTMLResponse:
        return HTMLResponse(_PRECHAT_TRICKY_HTML)

    @sim_app.get("/sim/webchat/streaming", response_class=HTMLResponse)
    async def streaming_widget_page() -> HTMLResponse:
        return HTMLResponse(_STREAMING_WIDGET_HTML)

    @sim_app.get("/sim/webchat/waf-blocked", response_class=HTMLResponse)
    async def waf_blocked_page() -> HTMLResponse:
        return HTMLResponse(_WAF_BLOCKED_HTML, status_code=403)

    return sim_app
