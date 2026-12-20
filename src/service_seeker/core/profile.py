"""Out-of-repo personal profile and per-company account context loader."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from service_seeker.core.models import CaseBrief

DEFAULT_PROFILE_PATH = Path.home() / ".config" / "service-seeker" / "profile.yaml"

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_company_key(name: str) -> str:
    return _NON_ALNUM_RE.sub("", name.strip().lower())


def _is_populated_value(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).strip()
    if not text:
        return False
    if text.startswith("<") and text.endswith(">"):
        return False
    return True


def _flatten_fact_dict(raw: dict[str, Any]) -> dict[str, str]:
    facts: dict[str, str] = {}
    for key, val in raw.items():
        if key == "aliases" or isinstance(val, (dict, list)):
            continue
        if _is_populated_value(val):
            facts[str(key).strip()] = str(val).strip()
    return facts


def load_profile(profile_path: str | Path | None = None) -> dict[str, Any]:
    """Load the user's personal profile YAML if present; return empty dict if absent."""
    path = Path(profile_path).expanduser() if profile_path else DEFAULT_PROFILE_PATH
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"[Profile] Failed to parse {path}: {exc}")
        return {}
    return data if isinstance(data, dict) else {}


def _find_matching_account(accounts: dict[str, Any], company_name: str) -> dict[str, Any]:
    target_norm = _normalize_company_key(company_name)
    if not target_norm:
        return {}

    for key, block in accounts.items():
        if not isinstance(block, dict):
            continue
        if _normalize_company_key(str(key)) == target_norm:
            return block
        aliases = block.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if _normalize_company_key(str(alias)) == target_norm:
                    return block

    # Substring fallback only when a configured key/alias (>=4 chars) appears inside company_name
    for key, block in accounts.items():
        if not isinstance(block, dict):
            continue
        candidates = [str(key)]
        aliases = block.get("aliases")
        if isinstance(aliases, list):
            candidates.extend(str(alias) for alias in aliases)
        for candidate in candidates:
            cand_norm = _normalize_company_key(candidate)
            if len(cand_norm) >= 4 and cand_norm in target_norm:
                return block

    return {}


def enrich_brief_from_profile(
    brief: CaseBrief,
    *,
    profile_path: str | Path | None = None,
) -> CaseBrief:
    """Merge general `identity` + matching `accounts[company]` + `guardrails` into `CaseBrief`.

    Precedence (highest to lowest):
      1. Explicit fields already passed in `brief`
      2. Matching company block under `accounts`
      3. General `identity` block
    Unrelated company blocks are never included.
    """
    profile = load_profile(profile_path)
    if not profile:
        return brief

    merged_facts: dict[str, str] = {}

    identity = profile.get("identity")
    if isinstance(identity, dict):
        merged_facts.update(_flatten_fact_dict(identity))

    matched_voice_engine = ""
    accounts = profile.get("accounts")
    if isinstance(accounts, dict):
        matched_account = _find_matching_account(accounts, brief.company_name)
        if matched_account:
            raw_ve = str(matched_account.get("voice_engine") or "").strip().lower()
            if raw_ve in ("live", "realtime"):
                matched_voice_engine = raw_ve
            merged_facts.update(_flatten_fact_dict(matched_account))
            merged_facts.pop("voice_engine", None)

    # Explicit brief context_facts always win
    merged_facts.update(brief.context_facts)

    updates: dict[str, Any] = {"context_facts": merged_facts}
    if brief.voice_engine == "auto" and matched_voice_engine:
        updates["voice_engine"] = matched_voice_engine

    if isinstance(identity, dict) and not brief.caller_name.strip():
        preferred = identity.get("preferred_name") or identity.get("full_name")
        if _is_populated_value(preferred):
            updates["caller_name"] = str(preferred).strip()

    guardrails = profile.get("guardrails")
    if isinstance(guardrails, dict):
        extra_allowed = [
            str(x).strip()
            for x in (guardrails.get("allowed_decisions") or [])
            if _is_populated_value(x)
        ]
        if extra_allowed:
            combined_allowed = list(brief.allowed_decisions)
            for item in extra_allowed:
                if item not in combined_allowed:
                    combined_allowed.append(item)
            updates["allowed_decisions"] = combined_allowed

        extra_must_ask = [
            str(x).strip()
            for x in (guardrails.get("must_ask_user_for") or [])
            if _is_populated_value(x)
        ]
        if extra_must_ask:
            combined_must_ask = list(brief.must_ask_user_for)
            for item in extra_must_ask:
                if item not in combined_must_ask:
                    combined_must_ask.append(item)
            updates["must_ask_user_for"] = combined_must_ask

    return brief.model_copy(update=updates)
