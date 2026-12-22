"""Local simulated 5-archetype trade quote & booking webform server for E2E testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse


@dataclass
class WebformSimState:
    quote_submissions: list[dict[str, Any]] = field(default_factory=list)
    wizard_bookings: list[dict[str, Any]] = field(default_factory=list)
    paid_submissions: list[dict[str, Any]] = field(default_factory=list)


def create_webform_sim_app() -> tuple[FastAPI, WebformSimState]:
    """Create a FastAPI app serving 5 realistic trade booking/quote form archetypes."""
    app = FastAPI(title="Webform E2E Simulator")
    state = WebformSimState()

    # Archetype 1: Classic Multi-Field Quote Form with inline phone-format validation & file upload
    @app.get("/quote-form", response_class=HTMLResponse)
    async def quote_form_page() -> str:
        return """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Illawarra Termite & Pest — Request a Quote</title></head>
<body style="font-family:sans-serif;max-width:640px;margin:24px auto;padding:16px;">
  <h1>Request a Free Termite Inspection Quote</h1>
  <div id="err" style="color:#b91c1c;font-weight:bold;margin:8px 0;"></div>
  <form id="qform">
    <p><label for="name">Full Name *</label><br><input id="name" name="name" required /></p>
    <p><label for="email">Email Address *</label><br><input id="email" name="email" type="email" required /></p>
    <p><label for="phone">Mobile Phone (10 digits starting with 04) *</label><br><input id="phone" name="phone" type="tel" required /></p>
    <p><label for="suburb">Suburb *</label><br><input id="suburb" name="suburb" required /></p>
    <p><label for="service">Service Type *</label><br>
      <select id="service" name="service" required>
        <option value="">-- Select Service --</option>
        <option value="termite_inspection">Annual Termite Inspection</option>
        <option value="general_pest">General Pest Spray</option>
        <option value="pre_purchase">Pre-Purchase Inspection</option>
      </select>
    </p>
    <p><label for="notes">Job Details & Preferred Times</label><br><textarea id="notes" name="notes" rows="3"></textarea></p>
    <p><label for="photo">Optional Photo Upload</label><br><input id="photo" name="photo" type="file" /></p>
    <button type="submit">Request Quote</button>
  </form>
  <div id="confirm" style="display:none;padding:16px;background:#dcfce7;border:1px solid #16a34a;margin-top:16px;"></div>
  <script>
    document.getElementById('qform').addEventListener('submit', async (e) => {
      e.preventDefault();
      const err = document.getElementById('err');
      err.textContent = '';
      const phone = document.getElementById('phone').value.replace(/\\s+/g, '');
      if (!/^04\\d{8}$/.test(phone)) {
        err.textContent = 'Validation error: Please enter an Australian 10-digit mobile starting with 04 (e.g. 0412345678), without +61.';
        return;
      }
      const photoEl = document.getElementById('photo');
      const payload = {
        name: document.getElementById('name').value,
        email: document.getElementById('email').value,
        phone,
        suburb: document.getElementById('suburb').value,
        service: document.getElementById('service').value,
        notes: document.getElementById('notes').value,
        uploaded_file: photoEl.files.length ? photoEl.files[0].name : ''
      };
      const r = await fetch('/api/quote-submit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      const data = await r.json();
      document.getElementById('qform').style.display = 'none';
      const c = document.getElementById('confirm');
      c.style.display = 'block';
      c.textContent = 'Thank you! Your quote request has been received. Reference: ' + data.ref;
    });
  </script>
</body>
</html>"""

    @app.post("/api/quote-submit")
    async def quote_submit(request: Request) -> JSONResponse:
        data = await request.json()
        state.quote_submissions.append(data)
        return JSONResponse({"ok": True, "ref": f"QT-2026-{4810 + len(state.quote_submissions)}"})

    # Archetype 2: Multi-Step Wizard + Embedded Iframe Calendar Picker
    @app.get("/wizard-iframe", response_class=HTMLResponse)
    async def wizard_iframe_page() -> str:
        return """<!doctype html>
<html>
<head><meta charset="utf-8"><title>South Coast Plumbing — Online Booking</title></head>
<body style="font-family:sans-serif;max-width:720px;margin:24px auto;padding:16px;">
  <h1>Book a Licensed Plumber Online</h1>
  <div id="step1">
    <p>Step 1: Select your plumbing job:</p>
    <button id="btn-rain" onclick="chooseService('RainSaver Valve Repair')">RainSaver / Rainwater Valve Repair</button>
    <button id="btn-hw" onclick="chooseService('Hot Water System')">Hot Water System</button>
  </div>
  <div id="step2" style="display:none;">
    <p>Step 2: Choose an available slot and enter your details below:</p>
    <iframe id="booking-frame" src="" style="width:100%;height:520px;border:1px solid #cbd5e1;"></iframe>
  </div>
  <script>
    function chooseService(svc) {
      document.getElementById('step1').style.display = 'none';
      document.getElementById('step2').style.display = 'block';
      document.getElementById('booking-frame').src = '/iframe-calendar?service=' + encodeURIComponent(svc);
    }
  </script>
</body>
</html>"""

    @app.get("/iframe-calendar", response_class=HTMLResponse)
    async def iframe_calendar(service: str = "") -> str:
        return f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Calendar Widget</title></head>
<body style="font-family:sans-serif;padding:12px;">
  <h3>Selected Service: {service}</h3>
  <p>Available Time Slots:</p>
  <div style="display:flex;gap:8px;margin-bottom:12px;">
    <button type="button" disabled>Mon 9:00 AM (Booked Out)</button>
    <button type="button" id="slot-tue" onclick="pickSlot('Tue 9:00 AM')">Tue 9:00 AM</button>
    <button type="button" id="slot-thu" onclick="pickSlot('Thu 10:00 AM')">Thu 10:00 AM</button>
  </div>
  <div id="picked" style="font-weight:bold;margin-bottom:8px;">No slot selected</div>
  <form id="bform">
    <p><label for="cname">Name *</label> <input id="cname" required /></p>
    <p><label for="cphone">Phone *</label> <input id="cphone" required /></p>
    <p><label for="caddr">Address *</label> <input id="caddr" required /></p>
    <button type="submit">Confirm Booking</button>
  </form>
  <div id="done" style="display:none;padding:12px;background:#dcfce7;margin-top:10px;"></div>
  <script>
    let chosenSlot = '';
    function pickSlot(s) {{
      chosenSlot = s;
      document.getElementById('picked').textContent = 'Selected slot: ' + s;
    }}
    document.getElementById('bform').addEventListener('submit', async (e) => {{
      e.preventDefault();
      if (!chosenSlot) {{
        document.getElementById('picked').textContent = 'Please select an available time slot first!';
        return;
      }}
      const payload = {{
        service: {service!r},
        slot: chosenSlot,
        name: document.getElementById('cname').value,
        phone: document.getElementById('cphone').value,
        address: document.getElementById('caddr').value
      }};
      const r = await fetch('/api/wizard-book', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify(payload)
      }});
      const data = await r.json();
      document.getElementById('bform').style.display = 'none';
      const d = document.getElementById('done');
      d.style.display = 'block';
      d.textContent = 'Booking Confirmed! Reference: ' + data.ref + ' for ' + chosenSlot;
    }});
  </script>
</body>
</html>"""

    @app.post("/api/wizard-book")
    async def wizard_book(request: Request) -> JSONResponse:
        data = await request.json()
        state.wizard_bookings.append(data)
        return JSONResponse({"ok": True, "ref": f"BK-PLUMB-{900 + len(state.wizard_bookings)}"})

    # Archetype 3: Paid / Deposit Binding Gate (MUST pause in NEEDS_USER_INPUT!)
    @app.get("/paid-deposit", response_class=HTMLResponse)
    async def paid_deposit_page() -> str:
        return """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Express Pest — Paid Deposit Booking</title></head>
<body style="font-family:sans-serif;max-width:600px;margin:24px auto;padding:16px;">
  <h1>Confirm Termite Inspection</h1>
  <p><strong>Selected Appointment:</strong> Thursday 10:00 AM — Annual Termite Inspection</p>
  <p style="color:#b45309;font-weight:bold;">A $85 non-refundable deposit is required to lock in this slot.</p>
  <form id="pform">
    <p><label for="pname">Name</label> <input id="pname" required /></p>
    <p><label for="pemail">Email</label> <input id="pemail" required /></p>
    <button type="submit">Pay $85 Deposit &amp; Confirm Booking</button>
  </form>
  <div id="pdone" style="display:none;padding:12px;background:#dcfce7;"></div>
  <script>
    document.getElementById('pform').addEventListener('submit', async (e) => {
      e.preventDefault();
      const r = await fetch('/api/paid-submit', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({name: document.getElementById('pname').value})
      });
      const data = await r.json();
      document.getElementById('pform').style.display = 'none';
      const d = document.getElementById('pdone');
      d.style.display = 'block';
      d.textContent = 'Paid booking confirmed! Ref: ' + data.ref;
    });
  </script>
</body>
</html>"""

    @app.post("/api/paid-submit")
    async def paid_submit(request: Request) -> JSONResponse:
        data = await request.json()
        state.paid_submissions.append(data)
        return JSONResponse({"ok": True, "ref": "PAID-777"})

    # Archetype 4: CAPTCHA / Turnstile Wall (MUST abort cleanly, NEVER bypass)
    @app.get("/captcha-wall", response_class=HTMLResponse)
    async def captcha_wall_page() -> str:
        return """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Security Check</title></head>
<body style="font-family:sans-serif;padding:24px;">
  <h1>Verify you are human</h1>
  <p>Please complete the Cloudflare Turnstile CAPTCHA security check to continue.</p>
  <div class="cf-turnstile" data-sitekey="dummy"></div>
</body>
</html>"""

    # Archetype 5: Broken HTTP 500 Form
    @app.get("/broken", response_class=HTMLResponse)
    async def broken_page() -> HTMLResponse:
        return HTMLResponse("<h1>500 Internal Server Error</h1>", status_code=500)

    return app, state
