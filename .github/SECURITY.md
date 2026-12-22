# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use **GitHub Private Vulnerability Reporting** on this repository (`Security` → `Advisories` → `Report a vulnerability`). Please include:
- A clear description of the vulnerability and affected component/route.
- Minimal reproduction steps or proof-of-concept.
- Potential impact (e.g., credential/PII exposure, auth bypass, SSRF, or prompt injection).

## Security Architecture & Guardrails

For Unhold's full threat model, trust boundaries, 3-tier inbound caller verification, zero-LLM 2FA/OTP and PCI payment handoffs, OAuth 2.1 PKCE implementation, and deployment hardening checklist, see **[docs/SECURITY.md](../docs/SECURITY.md)**.
