"""Outbound written text normalization for natural, human-sounding messages."""

from __future__ import annotations

import re

# Spaced em/en-dashes -> plain spaced hyphen
_SPACED_DASH_RE = re.compile(r"\s*[—–]\s*")
# En/em-dash directly between digits or alphanumeric tokens (e.g. FY25–26, 1–3) -> tight hyphen
_TIGHT_DASH_RE = re.compile(r"(?<=[0-9A-Za-z])[—–](?=[0-9A-Za-z])")


def sanitize_written_text(text: str) -> str:
    """Replace AI-style punctuation (em/en-dashes, curly quotes, ellipsis) with plain ASCII."""
    if not text:
        return text
    out = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2026", "...")
    )
    out = _TIGHT_DASH_RE.sub("-", out)
    out = _SPACED_DASH_RE.sub(" - ", out)
    return out
