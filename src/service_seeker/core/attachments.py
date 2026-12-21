"""Safe Case/Portal attachment lookup, text extraction, and short-lived download tokens.

Enables remote MCP clients (Claude, ChatGPT, Gemini) to list, inspect, and download files
saved under `case_attachments_dir` (forwarded email attachments, portal downloads, and
`save_page_pdf` statements) without ever exposing arbitrary local filesystem paths.
"""

from __future__ import annotations

import contextlib
import mimetypes
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from service_seeker.core.safety import SafetyError, _is_sensitive_attachment_path

_TEXT_EXTENSIONS = frozenset({".txt", ".csv", ".json", ".md", ".html", ".htm", ".xml", ".eml"})
_DEFAULT_TOKEN_TTL_SECS = 900.0  # 15 minutes
_MAX_ACTIVE_TOKENS = 200


class AttachmentTokenStore:
    """In-memory store of short-lived, unguessable download tokens for case attachments."""

    def __init__(self, *, max_tokens: int = _MAX_ACTIVE_TOKENS) -> None:
        self._max_tokens = max_tokens
        self._tokens: dict[str, tuple[Path, float]] = {}

    def _prune(self, now: float) -> None:
        expired = [tok for tok, (_p, exp) in self._tokens.items() if exp <= now]
        for tok in expired:
            self._tokens.pop(tok, None)
        if len(self._tokens) > self._max_tokens:
            # Evict oldest-expiring entries first
            by_exp = sorted(self._tokens.items(), key=lambda kv: kv[1][1])
            for tok, _ in by_exp[: len(self._tokens) - self._max_tokens]:
                self._tokens.pop(tok, None)

    def issue_token(
        self, file_path: Path, *, ttl_secs: float = _DEFAULT_TOKEN_TTL_SECS
    ) -> tuple[str, int]:
        """Issue a random URL-safe download token valid for `ttl_secs` seconds."""
        now = time.monotonic()
        self._prune(now)
        token = secrets.token_urlsafe(24)
        self._tokens[token] = (file_path.resolve(), now + max(30.0, float(ttl_secs)))
        return token, int(max(30.0, float(ttl_secs)))

    def resolve_token(self, token: str, *, case_attachments_dir: str) -> Path | None:
        """Resolve a valid, non-expired token back to a verified path inside `case_attachments_dir`."""
        cleaned = (token or "").strip()
        if not cleaned:
            return None
        now = time.monotonic()
        self._prune(now)
        entry = self._tokens.get(cleaned)
        if entry is None:
            return None
        path, exp = entry
        if exp <= now:
            self._tokens.pop(cleaned, None)
            return None
        try:
            return resolve_safe_case_attachment(str(path), case_attachments_dir)
        except SafetyError:
            self._tokens.pop(cleaned, None)
            return None


def resolve_safe_case_attachment(path_or_name: str, case_attachments_dir: str) -> Path:
    """Resolve `path_or_name` strictly inside `case_attachments_dir`, failing closed on escapes."""
    root_raw = (case_attachments_dir or "").strip()
    if not root_raw:
        raise SafetyError("case_attachments_dir is not configured.")
    root = Path(root_raw).expanduser().resolve()
    raw = (path_or_name or "").strip()
    if not raw or "\x00" in raw:
        raise SafetyError("Attachment path or filename is required.")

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
            # Allow basename lookup across subdirectories (e.g. `portal/` or `<case_id>/`)
            if root.exists():
                for match in sorted(root.rglob(raw)):
                    resolved_match = match.resolve()
                    if resolved_match.is_relative_to(root) and resolved_match.is_file():
                        candidate = resolved_match
                        break

    if candidate is None or not candidate.is_relative_to(root):
        raise SafetyError(
            f"Refused attachment {raw!r}: path must reside inside case_attachments_dir."
        )
    if not candidate.exists() or not candidate.is_file():
        raise SafetyError(f"Attachment not found: {raw!r}")

    sensitive = _is_sensitive_attachment_path(candidate, case_attachments_root=root)
    if sensitive:
        raise SafetyError(f"Refused attachment {candidate.name!r}: {sensitive} is blocked.")
    return candidate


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
