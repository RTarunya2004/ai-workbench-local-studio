# Security Policy

## Scope & Security Standards

**AI Workbench — Local AI Studio** is designed as a localhost-only, offline-first Windows desktop application aligned with:

- OWASP Top 10 for Large Language Model Applications
- OWASP AI Agent Security Cheat Sheet

Security controls are enforced deterministically in application code rather than relying on model instructions.

## Implemented Controls

- **Deny-by-default Tool Authorization (`app/core/auth_broker.py`):** Structured parameter/type allowlists, undeclared parameter rejection, permission levels `L1`–`L5` (auto-execution capped at `L2`), explicit user approval for `L3+`, and rate limits (`40 calls/min`, `20 calls/task`).
- **Workspace & File-System Protection (`app/core/security.py`):** Canonical path validation, workspace-root enforcement, symlink/reparse-point ancestor checks, sensitive directory denylists (`Windows`, `Program Files`, `.ssh`, `.gnupg`, `.aws`, browser profiles, credential stores), atomic file writes, and pre-patch backups.
- **Process Sandbox (`app/core/sandbox_win.py`):** Windows Job Objects enforcing memory limit (`512 MB`), active process limit (`4`), and `KILL_ON_JOB_CLOSE`.
- **Network & SSRF Protection (`app/core/security.py`, `app/config.py`):** Localhost-only Ollama endpoint enforcement by default; opt-in Online Research Mode requires public `http`/`https`, resolves DNS to block loopback/private/link-local/metadata IPs, and re-validates redirects.
- **Prompt-Injection Defenses:** Retrieved web pages, documents, repos, images, and transcripts are wrapped with untrusted-content delimiters (`wrap_untrusted_content()`) and scanned (`detect_prompt_injection()`). Imported skills start as `needs_review` and receive SHA-256 hash pinning in `skill_hashes` upon approval.
- **Secrets & Backups (`app/core/secrets_dpapi.py`, `app/core/backup_manager.py`):** Secrets use Windows DPAPI (`CryptProtectData`); logs run through `redact_secrets()`; backup archives use `PBKDF2-HMAC-SHA256` (390,000 iterations) + `Fernet` AEAD + SHA-256 manifests + zip-slip checks.
- **Supply-Chain & Model Controls (`app/providers/registry.py`):** Exact pinned versions in `requirements.txt`, no automatic model downloads, `:cloud` / `-cloud` variants flagged and blocked offline, and a 10-point pre-download policy gate.

## Known Residual Risks

- Windows Job Objects are **not** full Hyper-V VM or container isolation. Untrusted third-party repositories should be reviewed manually before execution.
- `workbench.sqlite` uses WAL mode and backups are encrypted with `Fernet`, but full-database transparent encryption at rest is not enabled.
- `tests/run_v2_acceptance.py` and `tests/run_v4_verification.py` contain clearly synthetic placeholder test strings used solely to verify backup encryption, DPAPI round-trips, and secret redaction regexes. They are not real credentials.

## Reporting a Vulnerability

If you discover a security vulnerability, please report it privately to the repository maintainer (**@RTarunya2004**) via GitHub Private Vulnerability Reporting or direct contact rather than opening a public issue. Include:

- Affected version/commit and module
- Minimal reproduction steps (using synthetic data only)
- Expected vs. actual behavior and estimated impact
