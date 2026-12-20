# Contributing to AI Workbench — Local AI Studio

Thank you for your interest in contributing to **AI Workbench — Local AI Studio**.

## Core Engineering Principles

1. **Offline-first & privacy-first:** All default inference must remain localhost-only (`127.0.0.1` / `localhost`). Do not add mandatory cloud APIs, telemetry, or `:cloud` model tags as offline defaults.
2. **Preserve working functionality:** Prefer incremental, backward-compatible upgrades and schema migrations (`ON CONFLICT ... DO UPDATE` instead of destructive `INSERT OR REPLACE` on tables with foreign-key cascades).
3. **Never block the Qt UI thread:** Run LLM calls, RAG indexing, file generation, web fetches, and subprocesses through `TaskManager` (`QThreadPool`) with progress/error/cancel signals.
4. **Deterministic security boundaries:** Enforce permissions, workspace jails, SSRF blocks, parameter validation, and secret redaction in Python code (`app/core/auth_broker.py`, `app/core/security.py`, `app/core/sandbox_win.py`) — never rely on prompt text alone.
5. **Truthful verification:** Never claim a feature, model capability, or test passed without actually running it.

## Development Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Making Changes

1. Create a feature or fix branch from `master`.
2. Keep provider-specific code inside `app/providers/` implementing `ModelProvider` or `EmbeddingProvider` (`app/providers/base.py`).
3. Keep tool execution routed through `ToolAuthorizationBroker` (`app/core/auth_broker.py`) with explicit permission levels (`L1`–`L5`).
4. Do not commit `.venv/`, `*.sqlite*`, `*.log`, `*.aiwbenc`, `.env`, private datasets, API keys, or generated user artifacts.
5. Run relevant test suites before opening a pull request:
   ```powershell
   .\.venv\Scripts\python.exe main.py --smoke-test
   .\.venv\Scripts\python.exe tests\run_all_tests.py
   .\.venv\Scripts\python.exe tests\run_v2_acceptance.py
   .\.venv\Scripts\python.exe tests\test_context_rag_patch.py
   .\.venv\Scripts\python.exe tests\run_v4_verification.py
   ```
6. Note hardware details (OS, RAM, GPU, Ollama version) and exact pass/fail output in your PR description.

## Security Issues

Do **not** open public issues containing credentials, exploit payloads against live hosts, or private data. See [SECURITY.md](SECURITY.md).
