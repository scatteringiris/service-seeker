"""3-tier inbound caller verification and safe task-context release.

Allows an inbound receptionist call to unlock safe, non-PII task context for an active or
recent (14-day) task ONLY when the caller's legitimacy for that organisation is verified via:

- Tier 1 (0 ms local): Incoming CLI matches a number already associated with that organisation
  in `profile.yaml`, in the matched session's `brief.target`, or in `KnownCallersStore`
  (auto-mined from verified incoming vendor emails or Tier-2 web-verified numbers, with 90d TTL).
  Arbitrary numbers mentioned inside call transcripts are NEVER trusted for Tier 1.
- Tier 3 (0 ms local, checked before web search): Caller states an EXACT reference token
  (>= 6 alphanumeric chars with at least 1 digit, e.g. `C004821950`, `WR9921`) matching a
  reference-style field on the matched task. Tier 3 is session-scoped and NEVER persisted.
- Tier 2 (~1-2s live web search): Uses OpenAI Responses web search to confirm whether the
  formatted Australian Caller ID is legitimately published/associated with the stated
  organisation (cached with 90-day TTL in `KnownCallersStore`).

Even on a verified match, `build_safe_verified_task_context` strictly scrubs sensitive owner
PII (emails, phone numbers, DOB, home address, passwords, PINs, card/TFN, unrelated tasks).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import phonenumbers
from loguru import logger
from openai import AsyncOpenAI

from unhold.config import Settings
from unhold.core.case_store import ServiceCase
from unhold.core.models import TERMINAL_STATES
from unhold.core.profile import load_profile
from unhold.core.session_manager import ManagedSession, SessionManager

_RECENT_TASK_WINDOW = timedelta(days=14)
_KNOWN_CALLER_TTL_SECS = 90 * 24 * 3600  # 90 days
_GLOBAL_VERIFY_WINDOW_SECS = 60.0
_GLOBAL_VERIFY_MAX_PER_MIN = 20
_global_verify_timestamps: list[float] = []
_TIER3_LOCKOUT_WINDOW_SECS = 900.0  # 15 minutes
_TIER3_MAX_FAILURES_PER_TASK = 5
_tier3_task_failures: dict[str, list[float]] = {}

_AU_PHONE_EXTRACT_RE = re.compile(
    r"(?<!\d)(?:\+?61\s?[(]?0?[23478][)]?(?:[\s.-]?\d){8}|[(]?0[23478][)]?(?:[\s.-]?\d){8}|1[38]00(?:[\s.-]?\d){6}|13(?:[\s.-]?\d){4})(?!\d)"
)
_INTL_E164_EXTRACT_RE = re.compile(r"(?<!\d)\+[1-9](?:[\s.-]?\d){7,14}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SENSITIVE_FACT_KEY_RE = re.compile(
    r"(?:dob|birth|address|street|suburb|postcode|zip|email|mobile|phone|password|pin|passcode|card|cvv|bsb|bank|iban|sort[-_]?code|routing[-_]?num|tfn|ssn|nino|nhs|\bsin\b|medicare|license|licence|passport)",
    re.IGNORECASE,
)
_NANP_OR_UK_PHONE_SCRUB_RE = re.compile(
    r"(?<!\d)(?:\(\d{3}\)\s*\d{3}[\s.-]\d{4}|\d{3}[\s.-]\d{3}[\s.-]\d{4}|0\d{2,4}[\s.-]\d{3,4}[\s.-]\d{3,4})(?!\d)"
)
_SAFE_REF_KEY_RE = re.compile(
    r"(?:claim|ticket|case|ref|reference|booking|job|order|invoice|quote|policy|rego|registration|vehicle)",
    re.IGNORECASE,
)
# Reference tokens must be >= 6 alnum chars and contain at least one digit (never plain words!)
_REF_TOKEN_RE = re.compile(
    r"\b(?=[A-Za-z0-9-]{6,24}\b)(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{4,22}[A-Za-z0-9]\b"
)
_ORG_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "pty",
        "ltd",
        "limited",
        "inc",
        "llc",
        "plc",
        "corp",
        "corporation",
        "gmbh",
        "australia",
        "australian",
        "au",
        "usa",
        "uk",
        "nz",
        "ca",
        "international",
        "global",
        "group",
        "holdings",
        "the",
        "co",
        "company",
        "services",
        "service",
        "repairs",
        "repair",
        "insurance",
        "energy",
        "telecom",
    }
)


def normalize_au_phone(number: str, *, default_region: str = "") -> str:
    """Normalize a phone number to canonical E.164 (honoring `default_region` when non-AU)."""
    raw = (number or "").strip()
    cleaned = re.sub(r"[\s().-]+", "", raw)
    if not cleaned:
        return ""
    if cleaned.startswith("00"):
        cleaned = "+" + cleaned[2:]
    if cleaned.startswith("+610") and len(cleaned) == 13 and cleaned[4:].isdigit():
        return "+61" + cleaned[4:]
    if cleaned.startswith("+") and 8 <= len(cleaned) <= 16 and cleaned[1:].isdigit():
        return cleaned
    region = (default_region or "").strip().upper()
    if region and region != "AU":
        try:
            parsed = phonenumbers.parse(raw, region)
            if phonenumbers.is_possible_number(parsed):
                return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
        except phonenumbers.NumberParseException:
            pass
        return cleaned
    if cleaned.startswith("61") and len(cleaned) == 11 and cleaned[2:].isdigit():
        return "+" + cleaned
    if cleaned.startswith("0") and len(cleaned) == 10 and cleaned.isdigit():
        return "+61" + cleaned[1:]
    if cleaned.startswith(("1300", "1800")) and len(cleaned) == 10 and cleaned.isdigit():
        return cleaned
    if cleaned.startswith("13") and len(cleaned) == 6 and cleaned.isdigit():
        return cleaned
    return cleaned


def format_au_display(number: str) -> str:
    """Format an E.164 number into standard local display form for web search queries."""
    norm = normalize_au_phone(number)
    if norm.startswith("+61") and len(norm) == 12 and norm[3:].isdigit():
        local = "0" + norm[3:]
        if local.startswith("04"):
            return f"{local[:4]} {local[4:7]} {local[7:]}"
        return f"({local[:2]}) {local[2:6]} {local[6:]}"
    if norm.startswith("+"):
        try:
            parsed = phonenumbers.parse(norm, None)
            return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
        except phonenumbers.NumberParseException:
            pass
    return norm


def extract_au_phone_numbers(text: str, *, default_region: str = "") -> set[str]:
    """Extract normalized local and international E.164 phone numbers from free-form text."""
    if not text:
        return set()
    found: set[str] = set()
    region = (default_region or "").strip().upper()
    if not region or region == "AU":
        for match in _AU_PHONE_EXTRACT_RE.finditer(text):
            norm = normalize_au_phone(match.group(0), default_region=region)
            if norm:
                found.add(norm)
    for match in _INTL_E164_EXTRACT_RE.finditer(text):
        norm = normalize_au_phone(match.group(0), default_region=region)
        if norm and norm.startswith("+") and 8 <= len(norm) <= 16 and norm[1:].isdigit():
            found.add(norm)
    if region and len(region) == 2:
        try:
            for pm in phonenumbers.PhoneNumberMatcher(text, region):
                formatted = phonenumbers.format_number(
                    pm.number, phonenumbers.PhoneNumberFormat.E164
                )
                if formatted:
                    found.add(formatted)
        except Exception:
            pass
    return found


def _org_tokens(name: str) -> set[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", (name or "").lower())
    return {t for t in raw_tokens if len(t) >= 3 and t not in _ORG_NOISE_WORDS}


def _org_match_score(a: str, b: str) -> float:
    """Return a match score in [0.0, 1.0] using whole meaningful tokens (no 1-2 char substrings)."""
    a_clean = (a or "").strip().lower()
    b_clean = (b or "").strip().lower()
    if len(a_clean) < 3 or len(b_clean) < 3:
        return 0.0
    if a_clean == b_clean:
        return 1.0
    ta, tb = _org_tokens(a_clean), _org_tokens(b_clean)
    if not ta or not tb:
        return 0.0
    overlap = ta & tb
    if not overlap:
        return 0.0
    # Require either all tokens of the shorter meaningful name to match, or >= 2 overlapping tokens
    if len(overlap) < min(len(ta), len(tb)) and len(overlap) < 2:
        return 0.0
    return len(overlap) / len(ta | tb)


def _orgs_match(a: str, b: str) -> bool:
    """Return True if two organisation names strongly match (score >= 0.5)."""
    return _org_match_score(a, b) >= 0.5


def _canonical_org_key(name: str) -> str:
    tokens = sorted(_org_tokens(name))
    return " ".join(tokens) if tokens else (name or "").strip().lower()


class KnownCallersStore:
    """Persistent out-of-repo store mapping organisation keys -> verified E.164 phone numbers with TTL."""

    def __init__(self, path: str | Path, *, ttl_secs: float = _KNOWN_CALLER_TTL_SECS) -> None:
        self._path = Path(path).expanduser()
        self._ttl_secs = ttl_secs

    def _load(self) -> dict[str, dict[str, float]]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return {}
            now = time.time()
            out: dict[str, dict[str, float]] = {}
            for k, v in raw.items():
                if isinstance(v, dict):
                    fresh = {
                        str(num): float(ts)
                        for num, ts in v.items()
                        if isinstance(num, str)
                        and isinstance(ts, (int, float))
                        and (now - float(ts)) <= self._ttl_secs
                    }
                    if fresh:
                        out[str(k)] = fresh
                elif isinstance(v, list):
                    # Backwards-compat migration from list[str]
                    migrated = {str(num): now for num in v if isinstance(num, str)}
                    if migrated:
                        out[str(k)] = migrated
            return out
        except Exception as exc:
            logger.warning(f"[CallerVerify] Failed reading known callers store: {exc}")
        return {}

    def _save(self, data: dict[str, dict[str, float]]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
            tmp.replace(self._path)
            with contextlib.suppress(OSError):
                os.chmod(self._path, 0o600)
        except Exception as exc:
            logger.warning(f"[CallerVerify] Failed writing known callers store: {exc}")

    def record_numbers(self, organisation: str, numbers: set[str] | list[str]) -> int:
        """Persist verified phone numbers associated with `organisation` with current timestamp."""
        key = _canonical_org_key(organisation)
        if not key or not numbers:
            return 0
        normalized = {normalize_au_phone(n) for n in numbers if normalize_au_phone(n)}
        if not normalized:
            return 0
        data = self._load()
        bucket = data.setdefault(key, {})
        now = time.time()
        added = 0
        for num in normalized:
            if num not in bucket:
                added += 1
            bucket[num] = now
        self._save(data)
        return added

    def numbers_for_org(self, organisation: str) -> set[str]:
        """Return all non-expired verified numbers for `organisation` (exact canonical key only)."""
        data = self._load()
        target_key = _canonical_org_key(organisation)
        if not target_key:
            return set()
        num_map = data.get(target_key)
        return set(num_map.keys()) if isinstance(num_map, dict) else set()


def _collect_profile_numbers_for_org(settings: Settings, organisation: str) -> set[str]:
    """Collect any phone numbers stored in `profile.yaml` under the matching account block."""
    profile = load_profile(settings.profile_path)
    accounts = profile.get("accounts") if isinstance(profile, dict) else None
    if not isinstance(accounts, dict):
        return set()
    region = getattr(settings, "default_region", "") or ""
    nums: set[str] = set()
    for acct_key, acct_val in accounts.items():
        if not isinstance(acct_val, dict):
            continue
        aliases = [str(acct_key)]
        if isinstance(acct_val.get("aliases"), list):
            aliases.extend(str(a) for a in acct_val["aliases"])
        if any(_orgs_match(alias, organisation) for alias in aliases):
            for k, v in acct_val.items():
                if k == "aliases":
                    continue
                if isinstance(v, str):
                    nums.update(extract_au_phone_numbers(v, default_region=region))
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            nums.update(extract_au_phone_numbers(item, default_region=region))
    return nums


def _extract_session_reference_tokens(session: ManagedSession) -> set[str]:
    """Extract normalized exact reference tokens strictly from safe reference-style context_facts."""
    tokens: set[str] = set()
    for k, v in (session.brief.context_facts or {}).items():
        if _SENSITIVE_FACT_KEY_RE.search(k):
            continue
        if _SAFE_REF_KEY_RE.search(k):
            val_compact = re.sub(r"[^a-z0-9]", "", str(v).lower())
            if len(val_compact) >= 6 and any(ch.isdigit() for ch in val_compact):
                tokens.add(val_compact)
            for m in _REF_TOKEN_RE.finditer(str(v)):
                tok = re.sub(r"[^a-z0-9]", "", m.group(0).lower())
                if len(tok) >= 6 and any(ch.isdigit() for ch in tok):
                    tokens.add(tok)
    return tokens


def _extract_case_reference_tokens(case: ServiceCase) -> set[str]:
    """Extract normalized exact reference tokens STRICTLY from case.references (never timeline!)."""
    tokens: set[str] = set()
    for k, v in (case.references or {}).items():
        if _SENSITIVE_FACT_KEY_RE.search(k):
            continue
        val_compact = re.sub(r"[^a-z0-9]", "", str(v).lower())
        if len(val_compact) >= 6 and any(ch.isdigit() for ch in val_compact):
            tokens.add(val_compact)
        for m in _REF_TOKEN_RE.finditer(str(v)):
            tok = re.sub(r"[^a-z0-9]", "", m.group(0).lower())
            if len(tok) >= 6 and any(ch.isdigit() for ch in tok):
                tokens.add(tok)
    return tokens


_EXTENDED_REF_KEY_RE = re.compile(
    r"(?:availab|prefer|booking|schedule|window|hours|courtesy|hire|notes|instruction)",
    re.IGNORECASE,
)


def build_safe_verified_case_context(case: ServiceCase) -> dict[str, Any]:
    """Build a strictly non-PII task context payload from a persistent multi-channel Case."""
    safe_refs: dict[str, str] = {}
    for k, v in (case.references or {}).items():
        if _SENSITIVE_FACT_KEY_RE.search(k):
            continue
        limit = 400 if _EXTENDED_REF_KEY_RE.search(k) else 120
        safe_refs[k] = _scrub_pii_from_text(str(v), max_len=limit)
    # Never echo unverified inbound events back into live context
    recent_events = [
        f"{ev.timestamp.strftime('%Y-%m-%d')} [{ev.channel}] {_scrub_pii_from_text(ev.summary, max_len=260)}"
        for ev in case.timeline
        if ev.event_type != "session_started"
        and ev.summary.strip()
        and not ev.metadata.get("unverified")
    ][-5:]
    ctx: dict[str, Any] = {
        "case_id": case.case_id,
        "company_name": _scrub_pii_from_text(case.company_name, max_len=120),
        "title": _scrub_pii_from_text(case.title, max_len=140),
        "status": case.status.value,
        "overall_goal": _scrub_pii_from_text(case.overall_goal, max_len=400),
        "safe_references": safe_refs,
        "recent_history": recent_events,
    }
    if (case.next_action or "").strip():
        ctx["next_action"] = _scrub_pii_from_text(case.next_action, max_len=360)
    return ctx


def _reference_matches_session(reference_number: str, session: ManagedSession) -> bool:
    """Return True ONLY if caller supplied an exact reference token (>=6 alnum chars with >=1 digit)."""
    norm_ref = re.sub(r"[^a-z0-9]", "", (reference_number or "").lower())
    if len(norm_ref) < 6 or not any(ch.isdigit() for ch in norm_ref):
        return False
    return norm_ref in _extract_session_reference_tokens(session)


def _scrub_pii_from_text(text: str, *, max_len: int = 360) -> str:
    """Scrub emails and local/international phone numbers before returning to an inbound caller."""
    cleaned = _EMAIL_RE.sub("[email]", text or "")
    cleaned = _INTL_E164_EXTRACT_RE.sub("[phone]", cleaned)
    cleaned = _AU_PHONE_EXTRACT_RE.sub("[phone]", cleaned)
    cleaned = _NANP_OR_UK_PHONE_SCRUB_RE.sub("[phone]", cleaned)
    return cleaned.strip()[:max_len]


def build_safe_verified_task_context(session: ManagedSession) -> dict[str, Any]:
    """Build a strictly non-PII task context payload for a verified inbound caller."""
    safe_refs: dict[str, str] = {}
    for k, v in (session.brief.context_facts or {}).items():
        if _SENSITIVE_FACT_KEY_RE.search(k):
            continue
        if _SAFE_REF_KEY_RE.search(k):
            safe_refs[k] = str(v)[:120]

    return {
        "session_id": session.status.session_id,
        "company_name": session.brief.company_name,
        "channel": session.brief.channel.value,
        "state": session.status.state.value,
        "resolution_goal": _scrub_pii_from_text(session.brief.resolution_goal, max_len=360),
        "latest_summary": _scrub_pii_from_text(session.status.outcome_summary or "", max_len=360),
        "safe_references": safe_refs,
    }


async def default_web_verify_caller(
    *,
    caller_number: str,
    organisation: str,
    settings: Settings,
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Tier 2 live web lookup via OpenAI Responses web search to verify a Caller ID."""
    if not settings.openai_api_key:
        return False, "no_api_key"
    region = getattr(settings, "default_region", "") or ""
    norm = normalize_au_phone(caller_number, default_region=region)
    if not norm or norm.lower() in ("unknown", "anonymous", "private"):
        return False, "no_caller_id"

    display_num = format_au_display(norm)
    num_region = region
    if norm.startswith("+"):
        try:
            parsed = phonenumbers.parse(norm, None)
            detected = phonenumbers.region_code_for_number(parsed)
            if detected:
                num_region = detected
        except phonenumbers.NumberParseException:
            pass
    region_clause = f" (country/region code: {num_region})" if num_region else ""
    prompt = (
        f"Verify whether the phone number {display_num} ({norm}){region_clause} is legitimately "
        f"published or known as an official inbound/outbound phone number for '{organisation}'.\n"
        "Search official websites, business listings, and reputable reverse-lookup records.\n"
        "Reply ONLY with strict JSON: "
        '{"verified": true|false, "confidence": "high"|"medium"|"low", "reason": "short 1-sentence reason"}\n'
        "Set verified=true ONLY if there is concrete evidence linking this exact phone number "
        "to that organisation (or its parent brand/subsidiary). Otherwise set verified=false."
    )
    resp_kwargs: dict[str, Any] = {
        "model": settings.email_model,
        "tools": [{"type": "web_search"}],
        "input": prompt,
    }
    if settings.email_model.startswith(("gpt-5", "gpt-6")):
        resp_kwargs["reasoning"] = {"effort": "low"}
    try:
        async with AsyncOpenAI(api_key=settings.openai_api_key) as client:
            resp = await asyncio.wait_for(
                client.responses.create(**resp_kwargs),
                timeout=timeout,
            )
        raw_text = (getattr(resp, "output_text", "") or "").strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return False, "unparseable_search_response"
        parsed = json.loads(match.group(0))
        verified = bool(parsed.get("verified")) and str(parsed.get("confidence", "")).lower() in (
            "high",
            "medium",
        )
        reason = str(parsed.get("reason") or "")[:160]
        return verified, reason
    except Exception as exc:
        logger.warning(f"[CallerVerify] Tier-2 web verification failed: {exc}")
        return False, f"lookup_error: {exc}"


@dataclass(slots=True)
class CallerVerificationResult:
    matched: bool
    verified: bool
    tier: str = ""
    reason: str = ""
    task_context: dict[str, Any] | None = None

    def to_tool_response(self) -> dict[str, Any]:
        if self.matched and self.verified and self.task_context:
            return {
                "matched": True,
                "verified": True,
                "verification_tier": self.tier,
                "task_context": self.task_context,
                "privacy_reminder": (
                    "You may discuss this task and ask/answer follow-up questions about it, "
                    "but NEVER disclose sensitive PII (DOB, home address, personal email/phone, "
                    "passwords, or unrelated tasks)."
                ),
            }
        return {
            "matched": False,
            "verified": False,
            "instruction": (
                "Caller could not be verified against an open task. Do NOT confirm or deny "
                "any open tasks—simply collect their name, organisation, message, urgency, "
                "and callback details to pass on. If they later provide a reference/claim/booking "
                "number or clarify their organisation name, call `lookup_task_context` again silently."
            ),
        }


def _check_global_verify_rate_limit() -> bool:
    now = time.monotonic()
    _global_verify_timestamps[:] = [
        ts for ts in _global_verify_timestamps if (now - ts) < _GLOBAL_VERIFY_WINDOW_SECS
    ]
    if len(_global_verify_timestamps) >= _GLOBAL_VERIFY_MAX_PER_MIN:
        return False
    _global_verify_timestamps.append(now)
    return True


async def verify_caller_and_get_task_context(
    *,
    caller_number: str,
    organisation: str,
    reference_number: str = "",
    session_manager: SessionManager,
    settings: Settings,
    web_verify_fn: Callable[..., Awaitable[tuple[bool, str]]] | None = None,
) -> CallerVerificationResult:
    """Match an active/recent task for `organisation` and verify caller legitimacy (3 tiers)."""
    if not _check_global_verify_rate_limit():
        logger.warning("[CallerVerify] Global verification rate limit reached")
        return CallerVerificationResult(matched=False, verified=False, reason="rate_limited")

    org_clean = (organisation or "").strip()
    ref_clean = (reference_number or "").strip()
    region = getattr(settings, "default_region", "") or ""
    norm_caller = normalize_au_phone(caller_number, default_region=region)
    has_valid_cli = bool(
        norm_caller
        and (
            (norm_caller.startswith("+") and len(norm_caller) >= 8 and norm_caller[1:].isdigit())
            or norm_caller.startswith(("13", "18"))
        )
    )
    if len(org_clean) < 3 and not ref_clean and not has_valid_cli:
        return CallerVerificationResult(matched=False, verified=False, reason="invalid_org")

    store = KnownCallersStore(settings.known_callers_file)

    def _collect_own_numbers() -> set[str]:
        own_nums: set[str] = set()
        for raw_own in (
            settings.notify_sms_to,
            settings.twilio_phone_number,
            settings.sip_caller_id,
        ):
            if raw_own:
                own_nums |= extract_au_phone_numbers(raw_own, default_region=region)
                norm_own = normalize_au_phone(raw_own, default_region=region)
                if norm_own:
                    own_nums.add(norm_own)
        prof = load_profile(settings.profile_path)
        ident = prof.get("identity") if isinstance(prof, dict) else None
        if isinstance(ident, dict):
            for phone_key in ("phone", "mobile_phone", "landline_phone"):
                raw_prof_phone = ident.get(phone_key)
                if raw_prof_phone:
                    own_nums |= extract_au_phone_numbers(str(raw_prof_phone), default_region=region)
                    norm_prof = normalize_au_phone(str(raw_prof_phone), default_region=region)
                    if norm_prof:
                        own_nums.add(norm_prof)
        return own_nums

    def _known_numbers_for_case(case_obj: ServiceCase) -> set[str]:
        nums: set[str] = set()
        for name in [case_obj.company_name, *case_obj.aliases]:
            nums |= _collect_profile_numbers_for_org(settings, name)
            nums |= store.numbers_for_org(name)
        for k, v in (case_obj.references or {}).items():
            if not re.search(
                r"(?:owner|customer|caller|personal|my_|home_|private)", k, re.IGNORECASE
            ):
                nums |= extract_au_phone_numbers(str(v), default_region=region)
        return nums - _collect_own_numbers()

    cutoff = datetime.now(UTC) - _RECENT_TASK_WINDOW
    # Match against BOTH persistent open Cases (including aliases!) and in-memory sessions.
    # Each entry: (score, updated_at, kind, obj, primary_company_name, matched_org_name)
    scored_candidates: list[tuple[float, datetime, str, Any, str, str]] = []
    open_cases = (
        session_manager.case_store.list_cases(open_only=True)
        if session_manager.case_store is not None
        else []
    )
    if len(org_clean) >= 3:
        for case in open_cases:
            updated = case.updated_at
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=UTC)
            names = [case.company_name, *case.aliases]
            best_name = case.company_name
            best_score = 0.0
            for n in names:
                sc = _org_match_score(n, org_clean)
                if sc > best_score:
                    best_score = sc
                    best_name = n
            if best_score >= 0.5:
                scored_candidates.append(
                    (best_score, updated, "case", case, case.company_name, best_name)
                )

        for sess in session_manager._sessions.values():
            if sess.driver_context.get("inbound") or sess.brief.company_name.startswith(
                "Inbound Call"
            ):
                continue
            updated = sess.status.updated_at
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=UTC)
            is_active = sess.status.state not in TERMINAL_STATES
            if not is_active and updated < cutoff:
                continue
            score = _org_match_score(sess.brief.company_name, org_clean)
            if score >= 0.5:
                scored_candidates.append(
                    (
                        score,
                        updated,
                        "session",
                        sess,
                        sess.brief.company_name,
                        sess.brief.company_name,
                    )
                )

    if not scored_candidates:
        # Exact-only fallback when org name missed: check open Cases by exact Tier-1 CLI or
        # exact Tier-3 reference token (never fuzzy!).
        norm_ref_fb = re.sub(r"[^a-z0-9]", "", ref_clean.lower()) if ref_clean else ""
        has_valid_ref_fb = len(norm_ref_fb) >= 6 and any(ch.isdigit() for ch in norm_ref_fb)
        if has_valid_cli and open_cases:
            cli_matches = [c for c in open_cases if norm_caller in _known_numbers_for_case(c)]
            if len(cli_matches) == 1:
                return CallerVerificationResult(
                    matched=True,
                    verified=True,
                    tier="tier1_known_number",
                    reason="Caller ID matched known number on open Case",
                    task_context=build_safe_verified_case_context(cli_matches[0]),
                )
            if len(cli_matches) > 1 and has_valid_ref_fb:
                for case in cli_matches:
                    if norm_ref_fb in _extract_case_reference_tokens(case):
                        return CallerVerificationResult(
                            matched=True,
                            verified=True,
                            tier="tier1_known_number",
                            reason="Caller ID + reference matched open Case",
                            task_context=build_safe_verified_case_context(case),
                        )
        if has_valid_ref_fb and open_cases:
            now_m = time.monotonic()
            fb_key = "__fallback__"
            recent_fails = [
                ts
                for ts in _tier3_task_failures.get(fb_key, [])
                if (now_m - ts) < _TIER3_LOCKOUT_WINDOW_SECS
            ]
            _tier3_task_failures[fb_key] = recent_fails
            if len(recent_fails) < _TIER3_MAX_FAILURES_PER_TASK:
                for case in open_cases:
                    if norm_ref_fb in _extract_case_reference_tokens(case):
                        return CallerVerificationResult(
                            matched=True,
                            verified=True,
                            tier="tier3_reference_match",
                            reason="Caller supplied exact matching Case reference token",
                            task_context=build_safe_verified_case_context(case),
                        )
                recent_fails.append(now_m)
                _tier3_task_failures[fb_key] = recent_fails
        return CallerVerificationResult(matched=False, verified=False, reason="no_matching_task")

    # Pick the BEST-matching organisation first, breaking ties by exact reference match,
    # direct case-reference CLI match, and then most recently updated.
    norm_ref_cand = re.sub(r"[^a-z0-9]", "", ref_clean.lower()) if ref_clean else ""
    has_valid_ref_cand = len(norm_ref_cand) >= 6 and any(ch.isdigit() for ch in norm_ref_cand)

    def _candidate_sort_key(
        item: tuple[float, datetime, str, Any, str, str],
    ) -> tuple[int, float, int, datetime]:
        score, updated, kind, obj, _, _ = item
        ref_hit = 0
        if has_valid_ref_cand:
            if kind == "case" and norm_ref_cand in _extract_case_reference_tokens(obj):
                ref_hit = 1
            elif kind == "session" and _reference_matches_session(ref_clean, obj):
                ref_hit = 1
        cli_hit = 0
        if has_valid_cli and kind == "case":
            if norm_caller in _known_numbers_for_case(obj):
                cli_hit = 1
        return (ref_hit, score, cli_hit, updated)

    scored_candidates.sort(key=_candidate_sort_key, reverse=True)
    _, _, best_kind, best_obj, best_company, best_matched_name = scored_candidates[0]

    def _build_context() -> dict[str, Any]:
        if best_kind == "case":
            return build_safe_verified_case_context(best_obj)
        return build_safe_verified_task_context(best_obj)

    # Tier 1 (0 ms): Known/mined numbers from profile.yaml, Case references, session target, or KnownCallersStore
    if has_valid_cli:
        if best_kind == "case":
            known_nums = _known_numbers_for_case(best_obj)
        else:
            known_nums = (
                _collect_profile_numbers_for_org(settings, best_company)
                | store.numbers_for_org(best_company)
                | extract_au_phone_numbers(best_obj.brief.target, default_region=region)
            ) - _collect_own_numbers()
        if norm_caller in known_nums:
            return CallerVerificationResult(
                matched=True,
                verified=True,
                tier="tier1_known_number",
                reason="Caller ID matched known organisation number",
                task_context=_build_context(),
            )

    # Tier 3 (0 ms): Exact caller-supplied reference token (>=6 alnum chars with >=1 digit).
    # Protected by per-task failure lockout (5 failed guesses -> 15m lockout).
    task_key = best_obj.case_id if best_kind == "case" else best_obj.status.session_id
    if reference_number.strip():
        now_m = time.monotonic()
        recent_fails = [
            ts
            for ts in _tier3_task_failures.get(task_key, [])
            if (now_m - ts) < _TIER3_LOCKOUT_WINDOW_SECS
        ]
        _tier3_task_failures[task_key] = recent_fails
        if len(recent_fails) < _TIER3_MAX_FAILURES_PER_TASK:
            ref_ok = False
            if best_kind == "case":
                norm_ref = re.sub(r"[^a-z0-9]", "", reference_number.lower())
                ref_ok = (
                    len(norm_ref) >= 6
                    and any(ch.isdigit() for ch in norm_ref)
                    and norm_ref in _extract_case_reference_tokens(best_obj)
                )
            else:
                ref_ok = _reference_matches_session(reference_number, best_obj)
            if ref_ok:
                return CallerVerificationResult(
                    matched=True,
                    verified=True,
                    tier="tier3_reference_match",
                    reason="Caller supplied exact matching task reference token",
                    task_context=_build_context(),
                )
            recent_fails.append(now_m)
            _tier3_task_failures[task_key] = recent_fails

    # Tier 2 (~1-2s): Live web search verification on Caller ID (preferring the exact matched alias!)
    if has_valid_cli:
        verifier = web_verify_fn or default_web_verify_caller
        tier2_orgs = [best_matched_name]
        if best_company and best_company.lower() != best_matched_name.lower():
            tier2_orgs.append(best_company)
        for target_org in tier2_orgs:
            ok, reason = await verifier(
                caller_number=norm_caller,
                organisation=target_org,
                settings=settings,
            )
            if ok:
                store.record_numbers(target_org, {norm_caller})
                return CallerVerificationResult(
                    matched=True,
                    verified=True,
                    tier="tier2_web_verified",
                    reason=reason or "Verified via web lookup",
                    task_context=_build_context(),
                )

    return CallerVerificationResult(
        matched=True,
        verified=False,
        reason="caller_not_verified",
    )
