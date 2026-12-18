"""Generic secret and dynamic local-PII guard for CI and git pre-commit hooks.

Contains ZERO personal data itself:
- In `--ci` mode (GitHub Actions): blocks tracked sensitive filenames and real API/private key patterns.
- In `--staged` mode (local `.git/hooks/pre-commit`): also dynamically loads out-of-repo
  `~/.config/service-seeker/profile.yaml` and `.env` (if present) and blocks any staged diff
  containing personal identity values, phone numbers, emails, account numbers, or private hosts.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml

_FORBIDDEN_FILENAMES = frozenset(
    {
        ".env",
        "profile.yaml",
        "profile.yml",
        "gcal_token.json",
        "client_secret.json",
        "cases.json",
        "missions.json",
        "known_callers.json",
        "oauth_state.json",
        "email_sessions.json",
        "mailbox_state.json",
        "scheduled_sessions.json",
    }
)

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("OpenAI API key", re.compile(r"sk-(?:proj|live|svcacct)-[A-Za-z0-9_-]{20,}")),
    ("Google API key", re.compile(r"AIzaSy[0-9A-Za-z_-]{30,}")),
    ("Google OAuth client secret", re.compile(r"GOCSPX-[0-9A-Za-z_-]{16,}")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]

_SAFE_GENERIC_HOSTS = frozenset(
    {
        "localhost",
        "127.0.0.1",
        "example.com",
        "assistant.example.com",
        "your-vps.example.com",
        "your-domain.example.com",
    }
)


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _check_forbidden_filenames(paths: list[str]) -> list[str]:
    violations: list[str] = []
    for p in paths:
        name = Path(p).name.lower()
        if (
            name in _FORBIDDEN_FILENAMES
            or (name.startswith("client_secret") and name.endswith(".json"))
            or name.endswith(".apps.googleusercontent.com.json")
            or name.endswith((".pem", ".key", ".p12", ".pfx"))
        ):
            violations.append(f"Forbidden sensitive file tracked/staged: {p}")
    return violations


def _collect_local_pii_terms(repo_root: Path) -> list[tuple[str, str]]:
    """Dynamically extract personal terms from local profile.yaml and .env (never stored in git)."""
    terms: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(label: str, raw: str, *, min_len: int = 5) -> None:
        val = (raw or "").strip()
        if len(val) < min_len:
            return
        key = val.lower()
        if key in seen:
            return
        seen.add(key)
        terms.append((label, val))

    profile_path = Path(
        os.environ.get("PROFILE_PATH", "~/.config/service-seeker/profile.yaml")
    ).expanduser()
    if profile_path.is_file():
        try:
            data = yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {}
            ident = data.get("identity") or {}
            for field in (
                "full_name",
                "legal_name_with_middle",
                "email",
                "date_of_birth",
                "street_address",
                "suburb",
            ):
                _add(f"profile.identity.{field}", str(ident.get(field) or ""))
            full = str(ident.get("full_name") or "").strip()
            parts = full.split()
            if len(parts) >= 2:
                _add("profile.surname", parts[-1], min_len=4)
                _add("profile.first_name", parts[0], min_len=4)
            for phone_field in ("mobile_phone", "landline_phone"):
                raw_phone = str(ident.get(phone_field) or "").strip()
                digits = re.sub(r"\D", "", raw_phone)
                if len(digits) >= 8:
                    _add(f"profile.{phone_field}", raw_phone)
                    _add(f"profile.{phone_field}_digits", digits[-8:])
            for acct_name, acct_data in (data.get("accounts") or {}).items():
                if not isinstance(acct_data, dict):
                    continue
                for k, v in acct_data.items():
                    if any(
                        tok in str(k).lower()
                        for tok in ("number", "id", "ref", "policy", "claim", "order", "email")
                    ):
                        _add(f"profile.accounts.{acct_name}.{k}", str(v or ""), min_len=6)
        except Exception:
            pass

    env_path = repo_root / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if not v:
                    continue
                if k in (
                    "TWILIO_PHONE_NUMBER",
                    "NOTIFY_SMS_TO",
                    "NOTIFY_EMAIL",
                    "EMAIL_ADDRESS",
                    "SIP_USERNAME",
                    "SIP_CALLER_ID",
                ):
                    _add(f".env.{k}", v, min_len=6)
                    digits = re.sub(r"\D", "", v)
                    if len(digits) >= 8:
                        _add(f".env.{k}_digits", digits[-8:])
                elif k in ("PUBLIC_BASE_URL", "WEBCHAT_HANDOFF_BASE_URL"):
                    host = (urlparse(v).hostname or "").strip().lower()
                    if (
                        host
                        and host not in _SAFE_GENERIC_HOSTS
                        and not host.endswith(".example.com")
                    ):
                        _add(f".env.{k}_host", host, min_len=5)
                elif k in (
                    "OPENAI_API_KEY",
                    "GEMINI_API_KEY",
                    "TWILIO_AUTH_TOKEN",
                    "MCP_BEARER_TOKEN",
                ):
                    _add(f".env.{k}", v, min_len=12)
        except Exception:
            pass

    return terms


def _scan_text(label: str, text: str, pii_terms: list[tuple[str, str]]) -> list[str]:
    violations: list[str] = []
    for pat_name, pat in _SECRET_PATTERNS:
        if pat.search(text):
            violations.append(f"{label}: matched secret pattern ({pat_name})")
    low = text.lower()
    for term_label, term in pii_terms:
        if term.lower() in low:
            violations.append(f"{label}: matched local private value ({term_label})")
    return violations


def _check_commit_emails_ci() -> list[str]:
    """Ensure repo owner commits use GitHub noreply addresses rather than personal emails."""
    violations: list[str] = []
    try:
        log_out = _git("log", "--format=%h\t%an\t%ae\t%ce", "-n", "50")
    except Exception:
        return violations
    for line in log_out.splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        sha, author_name, author_email, committer_email = parts
        if author_name.strip().lower() == "scatteringiris":
            ae = author_email.strip().lower()
            if ae and not ae.endswith(("@users.noreply.github.com", "@github.com")):
                violations.append(
                    f"commit {sha}: author email {author_email!r} is not a GitHub noreply address"
                )
        if (
            committer_email.strip().lower()
            and committer_email.strip().lower() == author_email.strip().lower()
        ):
            pass
    return violations


def _run_ci(repo_root: Path) -> int:
    tracked = [p for p in _git("ls-files").splitlines() if p.strip()]
    violations = _check_forbidden_filenames(tracked)
    violations.extend(_check_commit_emails_ci())
    for rel in tracked:
        if rel == "uv.lock" or rel.endswith((".png", ".jpg", ".wav", ".ico", ".pdf")):
            continue
        fp = repo_root / rel
        if not fp.is_file():
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        violations.extend(_scan_text(rel, text, []))
    if violations:
        print("ERROR: Secret/sensitive-file check failed:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print(f"Secret/sensitive-file check passed ({len(tracked)} tracked files scanned).")
    return 0


def _run_staged(repo_root: Path) -> int:
    staged = [
        p for p in _git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines() if p
    ]
    if not staged:
        return 0
    violations = _check_forbidden_filenames(staged)
    pii_terms = _collect_local_pii_terms(repo_root)
    for env_key in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        val = os.environ.get(env_key, "").strip()
        if val:
            violations.extend(_scan_text(env_key, val, pii_terms))
    try:
        cfg_email = _git("config", "user.email").strip()
        if cfg_email:
            violations.extend(_scan_text("git config user.email", cfg_email, pii_terms))
    except Exception:
        pass
    for rel in staged:
        if rel == "uv.lock":
            continue
        diff_text = _git("diff", "--cached", "-U0", "--", rel)
        added_lines = "\n".join(
            line[1:]
            for line in diff_text.splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        violations.extend(_scan_text(rel, added_lines, pii_terms))
    if violations:
        print(
            "BLOCKED COMMIT: Sensitive or personal data detected in staged changes:",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        print(
            "Scrub the value (use synthetic placeholders) or unstage before committing.",
            file=sys.stderr,
        )
        return 1
    return 0


def _install_hook(repo_root: Path) -> int:
    hook_path = repo_root / ".git" / "hooks" / "pre-commit"
    hook_path.parent.mkdir(parents=True, exist_ok=True)
    hook_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'ROOT="$(git rev-parse --show-toplevel)"\n'
        'PY="$ROOT/.venv/bin/python"\n'
        'if [ ! -x "$PY" ]; then PY="python3"; fi\n'
        'exec "$PY" "$ROOT/scripts/check_secrets_and_pii.py" --staged\n',
        encoding="utf-8",
    )
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed pre-commit PII/secret hook at {hook_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check repo/staged changes for secrets & local PII."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ci", action="store_true", help="Scan all tracked files for secrets.")
    group.add_argument(
        "--staged", action="store_true", help="Scan staged diff for secrets & local PII."
    )
    group.add_argument("--install-hook", action="store_true", help="Install .git/hooks/pre-commit.")
    args = parser.parse_args()
    repo_root = Path(_git("rev-parse", "--show-toplevel").strip())
    if args.install_hook:
        return _install_hook(repo_root)
    if args.ci:
        return _run_ci(repo_root)
    return _run_staged(repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
