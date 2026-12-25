"""Safe Case/Portal attachment lookup, text extraction, and short-lived download tokens.

Enables remote MCP clients (Claude, ChatGPT, Gemini) to list, inspect, and download files
saved under `case_attachments_dir` (forwarded email attachments, portal downloads, and
`save_page_pdf` statements) without ever exposing arbitrary local filesystem paths.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import mimetypes
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from unhold.core.safety import SafetyError, _is_sensitive_attachment_path

_TEXT_EXTENSIONS = frozenset({".txt", ".csv", ".json", ".md", ".html", ".htm", ".xml", ".eml"})
_RECORDING_EXTENSIONS = frozenset({".wav", ".mp3", ".ogg", ".m4a", ".json"})
_DEFAULT_TOKEN_TTL_SECS = 900.0  # 15 minutes
_MAX_ACTIVE_TOKENS = 200


class AttachmentTokenStore:
    """Stateless HMAC-SHA256 signed download tokens (with per-process fallback secret).

    When initialized with a shared `secret` (e.g. `mcp_oauth_passphrase` or `mcp_bearer_token`),
    download tokens survive daemon restarts and work seamlessly across separate `stdio` and
    HTTP MCP processes with zero shared memory.
    """

    def __init__(self, *, secret: str = "", max_tokens: int = _MAX_ACTIVE_TOKENS) -> None:
        self._max_tokens = max_tokens
        raw_secret = (secret or "").strip()
        self._key = (
            hashlib.sha256(f"unhold-attach-v1:{raw_secret}".encode()).digest()
            if raw_secret
            else secrets.token_bytes(32)
        )

    def issue_token(
        self,
        file_path: Path,
        *,
        case_attachments_dir: str = "",
        recordings_dir: str = "",
        ttl_secs: float = _DEFAULT_TOKEN_TTL_SECS,
    ) -> tuple[str, int]:
        """Issue a signed URL-safe download token valid for `ttl_secs` seconds."""
        ttl_int = int(max(30.0, float(ttl_secs)))
        exp = int(time.time()) + ttl_int
        resolved = file_path.resolve()
        rel = ""
        if (case_attachments_dir or "").strip():
            root = Path(case_attachments_dir).expanduser().resolve()
            if resolved.is_relative_to(root):
                rel = str(resolved.relative_to(root))
        if not rel and (recordings_dir or "").strip():
            rec_root = Path(recordings_dir).expanduser().resolve()
            if resolved.is_relative_to(rec_root):
                rel = f"rec/{resolved.relative_to(rec_root)}"
        if not rel:
            if (case_attachments_dir or "").strip() or (recordings_dir or "").strip():
                raise SafetyError(
                    f"Refused token for {resolved.name!r}: outside allowed attachment/recording dirs."
                )
            rel = str(resolved)
        payload = f"{exp}:{rel}".encode()
        payload_b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        sig = hmac.new(self._key, payload_b64.encode("ascii"), hashlib.sha256).digest()[:18]
        sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
        return f"{payload_b64}.{sig_b64}", ttl_int

    def resolve_token(
        self,
        token: str,
        *,
        case_attachments_dir: str,
        recordings_dir: str = "",
    ) -> Path | None:
        """Verify HMAC signature & expiry and resolve inside `case_attachments_dir` or `recordings_dir`."""
        cleaned = (token or "").strip()
        if not cleaned or "." not in cleaned:
            return None
        payload_b64, sig_b64 = cleaned.split(".", 1)
        expected_sig = hmac.new(self._key, payload_b64.encode("ascii"), hashlib.sha256).digest()[
            :18
        ]
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_b64):
            return None
        try:
            pad = "=" * (-len(payload_b64) % 4)
            decoded = base64.urlsafe_b64decode(payload_b64 + pad).decode("utf-8")
            exp_str, rel_path = decoded.split(":", 1)
            exp = int(exp_str)
        except Exception:
            return None
        if exp <= int(time.time()):
            return None
        try:
            if rel_path.startswith("rec/"):
                return _resolve_in_root(
                    rel_path[4:],
                    recordings_dir,
                    allowed_extensions=_RECORDING_EXTENSIONS,
                    dir_label="recordings_dir",
                )
            return resolve_safe_case_attachment(rel_path, case_attachments_dir)
        except SafetyError:
            return None


def fence_untrusted_attachment_text(text: str) -> str:
    """Wrap extracted attachment text in an untrusted fence safe for MCP/LLM consumption."""
    if not text:
        return ""
    safe = re.sub(
        r"</untrusted_attachment_text>",
        r"<\/untrusted_attachment_text>",
        text,
        flags=re.IGNORECASE,
    )
    return f"<untrusted_attachment_text>\n{safe}\n</untrusted_attachment_text>"


def _resolve_in_root(
    raw: str,
    root_raw: str,
    *,
    allowed_extensions: frozenset[str] | None = None,
    dir_label: str = "case_attachments_dir",
) -> Path:
    root_str = (root_raw or "").strip()
    if not root_str:
        raise SafetyError(f"{dir_label} is not configured.")
    root = Path(root_str).expanduser().resolve()

    candidate: Path | None = None
    p = Path(raw).expanduser()
    if p.is_absolute():
        resolved = p.resolve()
        if resolved.is_relative_to(root):
            candidate = resolved
    else:
        direct = (root / raw).resolve()
        if direct.is_relative_to(root) and direct.is_file():
            candidate = direct
        elif "/" not in raw and "\\" not in raw:
            if root.exists():
                for match in sorted(root.rglob(raw)):
                    resolved_match = match.resolve()
                    if resolved_match.is_relative_to(root) and resolved_match.is_file():
                        candidate = resolved_match
                        break

    if candidate is None or not candidate.is_relative_to(root):
        raise SafetyError(f"Refused attachment {raw!r}: path must reside inside {dir_label}.")
    if not candidate.exists() or not candidate.is_file():
        raise SafetyError(f"Attachment not found: {raw!r}")
    if allowed_extensions is not None:
        if candidate.name.startswith("."):
            raise SafetyError(f"Refused hidden recording {candidate.name!r}.")
        if candidate.suffix.lower() not in allowed_extensions:
            raise SafetyError(
                f"Refused recording {candidate.name!r}: extension {candidate.suffix!r} is not allowed."
            )
        sensitive = _is_sensitive_attachment_path(candidate, recordings_root=root)
    else:
        sensitive = _is_sensitive_attachment_path(candidate, case_attachments_root=root)
    if sensitive:
        raise SafetyError(f"Refused attachment {candidate.name!r}: {sensitive} is blocked.")
    return candidate


def resolve_safe_case_attachment(
    path_or_name: str,
    case_attachments_dir: str,
    *,
    recordings_dir: str = "",
) -> Path:
    """Resolve `path_or_name` inside `case_attachments_dir` (or audio/JSON inside `recordings_dir`)."""
    raw = (path_or_name or "").strip()
    if not raw or "\x00" in raw:
        raise SafetyError("Attachment path or filename is required.")
    first_err: SafetyError | None = None
    if (case_attachments_dir or "").strip():
        try:
            return _resolve_in_root(raw, case_attachments_dir, dir_label="case_attachments_dir")
        except SafetyError as exc:
            first_err = exc
    if (recordings_dir or "").strip():
        try:
            return _resolve_in_root(
                raw,
                recordings_dir,
                allowed_extensions=_RECORDING_EXTENSIONS,
                dir_label="recordings_dir",
            )
        except SafetyError as exc:
            if first_err is None:
                raise
            # If the caller explicitly passed a path inside recordings_dir, surface that error
            p = Path(raw).expanduser()
            rec_root = Path(recordings_dir).expanduser().resolve()
            if p.is_absolute() and p.resolve().is_relative_to(rec_root):
                raise exc from None
    if first_err is not None:
        raise first_err
    raise SafetyError("case_attachments_dir is not configured.")


def list_safe_case_attachments(
    case_attachments_dir: str,
    *,
    case_id: str = "",
    session_id: str = "",
    limit: int = 30,
) -> list[dict[str, Any]]:
    """List saved attachments under `case_attachments_dir` (newest first)."""
    root_raw = (case_attachments_dir or "").strip()
    if not root_raw:
        return []
    root = Path(root_raw).expanduser().resolve()
    if not root.exists():
        return []

    cid = case_id.strip().lower()
    sid = session_id.strip().lower()
    found: list[tuple[float, dict[str, Any]]] = []

    for entry in root.rglob("*"):
        try:
            resolved = entry.resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                continue
            if _is_sensitive_attachment_path(resolved, case_attachments_root=root):
                continue
            rel = str(resolved.relative_to(root))
            rel_lower = rel.lower()
            if cid and cid not in rel_lower:
                continue
            if sid and sid not in rel_lower:
                continue
            st = resolved.stat()
            mime, _ = mimetypes.guess_type(resolved.name)
            found.append(
                (
                    st.st_mtime,
                    {
                        "filename": resolved.name,
                        "relative_path": rel,
                        "path": str(resolved),
                        "size_bytes": st.st_size,
                        "mime_type": mime or "application/octet-stream",
                    },
                )
            )
        except OSError:
            continue

    found.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in found[: max(1, min(limit, 100))]]


def extract_attachment_text(file_path: Path, *, max_chars: int = 12000) -> str:
    """Best-effort text extraction for plain-text files and PDFs (never raises)."""
    suffix = file_path.suffix.lower()
    if suffix in _TEXT_EXTENSIONS:
        with contextlib.suppress(Exception):
            return file_path.read_text(encoding="utf-8", errors="replace")[:max_chars]
        return ""

    if suffix == ".pdf":
        # 1. Optional pypdf if installed
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(str(file_path))
            parts = [(page.extract_text() or "").strip() for page in reader.pages[:25]]
            text = "\n\n".join(p for p in parts if p)
            if text:
                return text[:max_chars]
        except Exception:
            pass
        # 2. Optional pdftotext CLI if installed on host
        if shutil.which("pdftotext"):
            with contextlib.suppress(Exception):
                proc = subprocess.run(
                    ["pdftotext", "-layout", str(file_path), "-"],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return proc.stdout.strip()[:max_chars]
    return ""
