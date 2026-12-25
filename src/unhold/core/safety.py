"""Target validation and dialing safety guardrails."""

import ipaddress
import re
from typing import Any
from urllib.parse import urlparse

import phonenumbers

from unhold.core.models import CaseBrief, ChannelType

_E164_RE = re.compile(r"^\+[1-9]\d{6,14}$")
_STRIP_PHONE_CHARS_RE = re.compile(r"[\s\-()]+")
_AU_DOMESTIC_13_RE = re.compile(r"^13(?!00)\d{4}$")
_AU_DOMESTIC_1300_RE = re.compile(r"^1300\d{6}$")
_AU_DOMESTIC_1800_RE = re.compile(r"^1800\d{6}$")
_AU_E164_INN_RE = re.compile(r"^\+61(?:13(?!00)\d{4}|1300\d{6}|1800\d{6})$")
_AU_E164_GEO_OR_MOBILE_RE = re.compile(r"^\+61[23478]\d{8}$")

EMERGENCY_SHORTCODES: frozenset[str] = frozenset({"000", "911", "112", "999", "106", "111"})
_EMERGENCY_PREFIXED_RE = re.compile(r"^\+\d{1,3}(?:000|911|112|999|106|111)$")
_EMERGENCY_E164_PREFIXES: tuple[str, ...] = (
    "+1911",
    "+61000",
    "+61106",
    "+61112",
    "+44999",
    "+44112",
    "+64111",
)

_PREMIUM_RATE_PREFIXES: tuple[str, ...] = (
    "+61190",
    "+1900",
    "+1976",
    "+449",
    "+49900",
)


class SafetyError(ValueError):
    """Raised when a target fails safety, formatting, or allowlist validation."""


def _strip_phone_formatting(phone: str) -> str:
    return _STRIP_PHONE_CHARS_RE.sub("", phone.strip())


def normalize_e164(phone: str, *, default_region: str = "") -> str:
    """Strip common formatting characters and validate E.164 (or domestic numbers with default_region)."""
    if not isinstance(phone, str):
        raise SafetyError("Phone number must be a string.")
    cleaned = _strip_phone_formatting(phone)
    region = (default_region or "").strip().upper()
    if (not region or region == "AU") and (
        _AU_DOMESTIC_13_RE.fullmatch(cleaned)
        or _AU_DOMESTIC_1300_RE.fullmatch(cleaned)
        or _AU_DOMESTIC_1800_RE.fullmatch(cleaned)
    ):
        return f"+61{cleaned}"
    if _E164_RE.fullmatch(cleaned):
        return cleaned
    if region and len(region) == 2:
        try:
            parsed = phonenumbers.parse(phone.strip(), region)
            if phonenumbers.is_possible_number(parsed):
                formatted = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                if _E164_RE.fullmatch(formatted):
                    return formatted
        except phonenumbers.NumberParseException:
            pass
    raise SafetyError(
        f"Invalid E.164 phone number: {phone!r}. Expected format like '+14155550199' or '+61280001234'."
    )


def is_australian_inn_number(e164: str) -> bool:
    """Return True if the number is an Australian 13, 1300, or 1800 INN number."""
    if not isinstance(e164, str):
        return False
    cleaned = _strip_phone_formatting(e164)
    if (
        _AU_DOMESTIC_13_RE.fullmatch(cleaned)
        or _AU_DOMESTIC_1300_RE.fullmatch(cleaned)
        or _AU_DOMESTIC_1800_RE.fullmatch(cleaned)
    ):
        cleaned = f"+61{cleaned}"
    return bool(_AU_E164_INN_RE.fullmatch(cleaned))


def e164_to_aussie_dial_string(e164: str) -> str:
    """Convert a validated E.164 number to an Australian domestic/international SIP dial string."""
    normalized = validate_voice_target(e164)
    if normalized.startswith("+6113") or normalized.startswith("+611800"):
        return normalized[3:]
    if normalized.startswith("+61") and len(normalized) > 3 and normalized[3] in "23478":
        return f"0{normalized[3:]}"
    if normalized.startswith("+61"):
        raise SafetyError(f"Invalid or disallowed Australian phone number: {normalized!r}.")
    return f"0011{normalized[1:]}"


def format_sip_dial_string(
    e164: str,
    *,
    dial_format: str = "auto",
    sip_registrar: str = "",
    sip_caller_id: str = "",
    default_region: str = "",
) -> str:
    """Format a validated E.164 target for SIP INVITE according to `dial_format`.

    Supported formats:
    - ``e164``: standard RFC 3261 E.164 with leading ``+`` (e.g. ``+14155550100``).
    - ``strip_plus``: digits only without ``+`` (e.g. ``14155550100``).
    - ``au_domestic``: Australian ISP SIP format (``0...``, ``13...``, ``0011...``).
    - ``auto``: selects ``au_domestic`` for ``.au`` / AussieBB registrars or AU caller IDs,
      otherwise ``e164``.
    """
    normalized = validate_voice_target(e164, default_region=default_region)
    fmt = (dial_format or "auto").strip().lower()
    if fmt == "auto":
        reg_low = (sip_registrar or "").strip().lower()
        cid_clean = re.sub(r"[\s().-]+", "", (sip_caller_id or "").strip())
        region = (default_region or "").strip().upper()
        is_au_trunk = (
            reg_low.endswith(".au")
            or "aussiebb" in reg_low
            or cid_clean.startswith("+61")
            or (region == "AU" and cid_clean.startswith(("02", "03", "04", "07", "08")))
        )
        fmt = "au_domestic" if is_au_trunk else "e164"
    if fmt == "au_domestic":
        return e164_to_aussie_dial_string(normalized)
    if fmt == "strip_plus":
        return normalized.lstrip("+")
    return normalized


def _check_not_emergency(raw_cleaned: str) -> None:
    bare = raw_cleaned.lstrip("+")
    if bare in EMERGENCY_SHORTCODES or _EMERGENCY_PREFIXED_RE.fullmatch(raw_cleaned):
        raise SafetyError(f"Emergency numbers are strictly blocked: {raw_cleaned!r}.")
    if raw_cleaned.startswith(_EMERGENCY_E164_PREFIXES):
        raise SafetyError(f"Emergency numbers are strictly blocked: {raw_cleaned!r}.")


def validate_voice_target(
    phone: str,
    *,
    safe_mode: bool = False,
    allowed_numbers: list[str] | None = None,
    default_region: str = "",
) -> str:
    """Validate and normalize a voice target against emergency, premium, and safe-mode rules."""
    if not isinstance(phone, str) or not phone.strip():
        raise SafetyError("Phone number must be a non-empty string.")

    raw_cleaned = _strip_phone_formatting(phone)
    _check_not_emergency(raw_cleaned)

    normalized = normalize_e164(phone.strip(), default_region=default_region)
    _check_not_emergency(normalized)

    if normalized.startswith(_PREMIUM_RATE_PREFIXES):
        raise SafetyError(f"Premium-rate numbers are blocked: {normalized!r}.")

    if normalized.startswith("+61") and not (
        _AU_E164_GEO_OR_MOBILE_RE.fullmatch(normalized) or _AU_E164_INN_RE.fullmatch(normalized)
    ):
        raise SafetyError(f"Invalid or disallowed Australian phone number: {normalized!r}.")

    if safe_mode:
        normalized_allowlist = {
            normalize_e164(entry, default_region=default_region)
            for entry in (allowed_numbers or [])
            if entry.strip()
        }
        if normalized not in normalized_allowlist:
            raise SafetyError(f"Target {normalized!r} is not in safe_mode_allowed_numbers.")

    return normalized


def is_disallowed_ip(ip_str: str) -> bool:
    """Return True if `ip_str` is a loopback, private, link-local, multicast, or reserved IP."""
    ip = ipaddress.ip_address(ip_str)
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_https_url(url: str, *, allow_local_http: bool = False) -> str:
    """Validate that a webchat or portal target is a well-formed public HTTPS URL.

    When `allow_local_http=True` (for local simulators/tests), `http(s)://127.0.0.1`,
    `http(s)://localhost`, and `http(s)://[::1]` are also permitted.
    """
    if not isinstance(url, str) or not url.strip():
        raise SafetyError("Target URL must be a non-empty string.")
    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise SafetyError(f"Target URL must not contain whitespace: {url!r}.")
    parsed = urlparse(cleaned)
    if parsed.username is not None or parsed.password is not None:
        raise SafetyError(f"Target URL must not contain embedded credentials: {url!r}.")
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower().rstrip(".")
    is_local_http = (
        allow_local_http
        and scheme in ("http", "https")
        and hostname in {"127.0.0.1", "localhost", "::1"}
    )
    if is_local_http and parsed.netloc and hostname:
        return cleaned
    if scheme != "https" or not parsed.netloc or not hostname:
        raise SafetyError(f"Webchat/portal targets must use a valid https:// URL: {url!r}.")
    if hostname == "localhost" or hostname.endswith((".localhost", ".local", ".internal")):
        raise SafetyError(
            f"Webchat/portal targets must not point to local or internal hostnames: {url!r}."
        )
    try:
        ip_literal_disallowed = is_disallowed_ip(hostname)
    except ValueError:
        ip_literal_disallowed = False
    if ip_literal_disallowed:
        raise SafetyError(
            "Webchat/portal targets must not point to private, loopback, or link-local addresses."
        )
    return cleaned


_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def validate_email_target(
    email_addr: str,
    *,
    safe_mode: bool = False,
    allowed_emails: list[str] | None = None,
) -> str:
    """Validate and normalize an email target address against formatting and safe-mode rules."""
    if not isinstance(email_addr, str) or not email_addr.strip():
        raise SafetyError("Target email address must be a non-empty string.")
    cleaned = email_addr.strip()
    if any(ch.isspace() or ch in "\r\n,;<>()" for ch in cleaned):
        raise SafetyError(f"Invalid email address (unsafe characters): {email_addr!r}.")
    if not _EMAIL_RE.fullmatch(cleaned):
        raise SafetyError(f"Invalid email address format: {email_addr!r}.")
    normalized = cleaned.lower()
    if safe_mode:
        allowlist = {e.strip().lower() for e in (allowed_emails or []) if e.strip()}
        if normalized not in allowlist:
            raise SafetyError(f"Target email {normalized!r} is not in safe_mode_allowed_emails.")
    return normalized


def validate_target(
    brief: CaseBrief,
    *,
    safe_mode: bool = False,
    allowed_numbers: list[str] | None = None,
    allowed_emails: list[str] | None = None,
    allow_local_http: bool = False,
    default_region: str = "",
) -> str:
    """Validate a CaseBrief target according to its channel type."""
    if brief.channel == ChannelType.VOICE:
        return validate_voice_target(
            brief.target,
            safe_mode=safe_mode,
            allowed_numbers=allowed_numbers,
            default_region=default_region,
        )
    if brief.channel == ChannelType.EMAIL:
        return validate_email_target(
            brief.target,
            safe_mode=safe_mode,
            allowed_emails=allowed_emails,
        )
    if brief.channel in (ChannelType.WEBCHAT, ChannelType.PORTAL, ChannelType.WEBFORM):
        return validate_https_url(brief.target, allow_local_http=allow_local_http)
    if brief.channel == ChannelType.SMS:
        return validate_voice_target(
            brief.target,
            safe_mode=safe_mode,
            allowed_numbers=allowed_numbers,
            default_region=default_region,
        )
    if brief.channel == ChannelType.MESSAGING:
        if brief.target.strip().lower().startswith(("https://", "http://")):
            return validate_https_url(brief.target, allow_local_http=allow_local_http)
        return validate_voice_target(
            brief.target,
            safe_mode=safe_mode,
            allowed_numbers=allowed_numbers,
            default_region=default_region,
        )
    raise SafetyError(f"Unsupported channel type: {brief.channel!r}.")


DEFAULT_MAX_EMAIL_ATTACHMENT_BYTES = 13 * 1024 * 1024  # ~17.3 MB base64 (under Gmail 25 MB cap)
DEFAULT_MAX_TOTAL_ATTACHMENT_BYTES = 13 * 1024 * 1024
DEFAULT_MAX_ATTACHMENT_FILES = 5
DEFAULT_MAX_WEBCHAT_ATTACHMENT_BYTES = 10 * 1024 * 1024

_SENSITIVE_DIR_PARTS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".aws",
        ".azure",
        ".kube",
        ".docker",
        ".git",
        ".mozilla",
        ".gcloud",
        "recordings",
        "unhold",
    }
)
_SENSITIVE_SYSTEM_PREFIXES: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/root/",
    "/var/",
    "/run/secrets/",
)
_SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".pgpass",
        ".bashrc",
        ".bash_profile",
        ".zshrc",
        ".profile",
        ".gitconfig",
        ".git-credentials",
        ".bash_history",
        ".zsh_history",
        ".python_history",
        "profile.yaml",
        "profile.yml",
        "email_sessions.json",
        "mailbox_state.json",
        "scheduled_sessions.json",
        "known_callers.json",
        "personal_contacts.json",
        "cases.json",
        "missions.json",
        "oauth_state.json",
        "gcal_token.json",
        "client_secret.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "known_hosts",
        "credentials",
        "credentials.json",
    }
)
_SENSITIVE_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx", ".kdbx")


def _is_sensitive_attachment_path(
    resolved_path: Any,
    *,
    case_attachments_root: Any | None = None,
    recordings_root: Any | None = None,
) -> str | None:
    """Return a reason string if a resolved Path points to a sensitive/secret location."""
    norm_str = str(resolved_path)
    for prefix in _SENSITIVE_SYSTEM_PREFIXES:
        if norm_str.startswith(prefix):
            return f"system path ({prefix})"
    in_case_attachments = bool(
        case_attachments_root is not None and resolved_path.is_relative_to(case_attachments_root)
    )
    in_recordings = bool(
        recordings_root is not None and resolved_path.is_relative_to(recordings_root)
    )
    parts_lower = {part.lower() for part in resolved_path.parts}
    if in_recordings:
        dir_blocklist = _SENSITIVE_DIR_PARTS - {"unhold", "recordings"}
    elif in_case_attachments:
        dir_blocklist = _SENSITIVE_DIR_PARTS - {"unhold"}
    else:
        dir_blocklist = _SENSITIVE_DIR_PARTS
    blocked_dir = parts_lower & dir_blocklist
    if blocked_dir:
        return f"sensitive directory ({next(iter(blocked_dir))})"
    name_lower = resolved_path.name.lower()
    if (
        name_lower in _SENSITIVE_FILENAMES
        or name_lower.startswith(".env.")
        or (name_lower.startswith("client_secret") and name_lower.endswith(".json"))
        or name_lower.endswith(".apps.googleusercontent.com.json")
        or name_lower.startswith(("id_rsa", "id_ed25519", "id_ecdsa"))
        or name_lower.endswith(_SENSITIVE_SUFFIXES)
    ):
        return f"sensitive file ({resolved_path.name})"
    return None


def validate_attachment_paths(
    paths: list[str] | None,
    *,
    max_bytes: int = DEFAULT_MAX_EMAIL_ATTACHMENT_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_ATTACHMENT_BYTES,
    max_files: int = DEFAULT_MAX_ATTACHMENT_FILES,
    allowed_dirs: list[str] | None = None,
    extra_blocked_paths: list[str] | None = None,
    case_attachments_dir: str | None = None,
) -> list[str]:
    """Validate and canonicalize user-supplied local attachment file paths."""
    from pathlib import Path

    resolved_allowed_dirs = [
        Path(d).expanduser().resolve() for d in (allowed_dirs or []) if str(d).strip()
    ]
    resolved_blocked = [
        Path(b).expanduser().resolve() for b in (extra_blocked_paths or []) if str(b).strip()
    ]
    if case_attachments_dir is None:
        from unhold.config import get_settings

        case_attachments_dir = get_settings().case_attachments_dir
    resolved_case_att_root = (
        Path(case_attachments_dir).expanduser().resolve()
        if (case_attachments_dir or "").strip()
        else None
    )

    resolved: list[str] = []
    seen: set[str] = set()
    total_size = 0
    for raw in paths or []:
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        p = Path(cleaned).expanduser().resolve()
        sensitive_reason = _is_sensitive_attachment_path(
            p, case_attachments_root=resolved_case_att_root
        )
        if sensitive_reason:
            raise SafetyError(f"Refused attachment {p.name!r}: {sensitive_reason} is blocked.")
        if any(p == b or p.is_relative_to(b) for b in resolved_blocked):
            raise SafetyError(
                f"Refused attachment {p.name!r}: configured sensitive path is blocked."
            )
        if resolved_allowed_dirs and not any(
            p.is_relative_to(root) for root in resolved_allowed_dirs
        ):
            raise SafetyError(
                f"Attachment {p.name!r} is outside configured attachment_allowed_dirs."
            )
        if not p.exists() or not p.is_file():
            raise SafetyError(f"Attachment not found or not a regular file: {cleaned!r}")
        size = p.stat().st_size
        if size > max_bytes:
            raise SafetyError(
                f"Attachment {p.name!r} is {size} bytes (exceeds limit of {max_bytes} bytes)."
            )
        norm = str(p)
        if norm not in seen:
            if len(resolved) >= max_files:
                raise SafetyError(f"Too many attachments (maximum {max_files} files allowed).")
            total_size += size
            if total_size > max_total_bytes:
                raise SafetyError(
                    f"Total attachment size ({total_size} bytes) exceeds limit of "
                    f"{max_total_bytes} bytes."
                )
            seen.add(norm)
            resolved.append(norm)
    return resolved


def resolve_allowed_attachments(
    requested: list[str] | None,
    allowed: list[str] | None,
    *,
    max_bytes: int = DEFAULT_MAX_EMAIL_ATTACHMENT_BYTES,
) -> list[str]:
    """Resolve LLM-requested attachment names/paths strictly against the user-authorized allowlist."""
    from pathlib import Path

    if not requested:
        return []
    allowed_resolved = validate_attachment_paths(allowed, max_bytes=max_bytes)
    if not allowed_resolved:
        raise SafetyError("No attachments are authorized for this session.")

    by_path = {p: p for p in allowed_resolved}
    by_name: dict[str, list[str]] = {}
    for p in allowed_resolved:
        by_name.setdefault(Path(p).name.lower(), []).append(p)

    selected: list[str] = []
    seen: set[str] = set()
    for raw in requested:
        cleaned = str(raw or "").strip()
        if not cleaned:
            continue
        match: str | None = None
        cand_path = str(Path(cleaned).expanduser().resolve())
        if cand_path in by_path:
            match = by_path[cand_path]
        else:
            name_hits = by_name.get(Path(cleaned).name.lower(), [])
            if len(name_hits) == 1:
                match = name_hits[0]
            elif len(name_hits) > 1:
                raise SafetyError(
                    f"Ambiguous attachment filename {cleaned!r}; specify the full authorized path."
                )
        if not match:
            raise SafetyError(
                f"Attachment {cleaned!r} is not in the user-authorized attachments list."
            )
        if match not in seen:
            seen.add(match)
            selected.append(match)
    return selected
