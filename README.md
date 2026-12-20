# AI Workbench — Local AI Studio

**Version:** `4.0.0` (Windows Desktop Application)  
**Status:** Verified local release (`v4.0.0`) — offline-first, privacy-first local AI operating environment powered by **PySide6** and **Ollama**.

---

## 1. Project Overview

**AI Workbench — Local AI Studio** is a native-feeling Windows desktop application that brings local LLM chat, coding assistance, multi-stage research, hybrid Retrieval-Augmented Generation (RAG), skill learning, controlled AI agents, document generation (PowerPoint, Excel, Word, PDF, CSV, code), and OWASP-aligned security hardening into a single offline-first workspace.

All inference runs locally over `http://localhost:11434` through a provider-independent `ModelProvider` and `EmbeddingProvider` architecture. No paid API keys, cloud accounts, or subscriptions are required.

---

## 2. Problem Statement

Local AI workflows on consumer Windows laptops commonly suffer from five practical failures:

1. **Tight OS drive pressure and scattered caches:** Default installers place multi-gigabyte model weights, Python/npm caches, and repos on `C:\` or inside cloud-synced folders (such as Google Drive), risking disk exhaustion and sync-induced corruption.
2. **Frozen desktop UIs:** Synchronous calls to LLMs, document extractors, or file generators block the Qt event loop and trigger Windows *Not Responding* dialogs.
3. **Context-window overflows (`HTTP 400`):** Naive research pipelines stuff full scraped webpages or PDFs into a single prompt, exceeding the model's active `num_ctx`.
4. **Tight model coupling and unverified capabilities:** Hardcoding model names or assuming capabilities (such as native tool calling or vision) from tag strings leads to silent runtime failures.
5. **Unbounded agent and execution risks:** Letting model output execute shell commands, access arbitrary paths, follow injected instructions from documents/websites, or silently invoke cloud-hosted `:cloud` endpoints compromises privacy and host safety.

---

## 3. Objectives

- Keep all application state, model weights, caches, and generated artifacts organized off the OS drive (`D:\AI-Workspace\` and `D:\AI_Hub\`), never inside cloud-synced folders.
- Eliminate UI freezing via non-blocking `QThreadPool` background workers, streaming generation, and cancellation controls.
- Decouple inference and embeddings behind universal `ModelProvider` and `EmbeddingProvider` contracts so new local models and servers require minimal or zero code changes.
- Prevent `HTTP 400` context overflows through dynamic `/api/show` detection, conservative token budgeting, hybrid RAG compression, and an 8-stage research pipeline.
- Enforce deterministic, deny-by-default security boundaries in application code (not prompt instructions alone).
- Generate and structurally validate real editable files (`.pptx`, `.xlsx`, `.docx`, `.pdf`, `.csv`, `.py`, etc.) rather than printing code snippets and claiming success.

---

## 4. Key Features

The PySide6 desktop shell provides **17 sidebar studios** (inside a scrollable sidebar suited to compact laptop displays):

| Studio | Core Capabilities |
|---|---|
| **Home** | Live Ollama status, active model, workspace storage, recent files, and system summary |
| **AI Chat** | Streaming responses, TTFT/tok-per-sec telemetry, cancellation, thinking toggle, context usage indicator, local SQLite history, export |
| **Code Studio** | Multi-language editor, generation/explain/debug/refactor, repository map, backup-first multi-file patching, explicit approval gate before execution |
| **Research Studio** | Offline mode or opt-in HTTPS online research; HTML boilerplate cleaning, metadata extraction, 8-stage context-budgeted synthesis, source citations |
| **Learning Studio** | Import PDF/DOCX/PPTX/XLSX/images/audio/video/URLs/repos; FFmpeg + `faster-whisper` transcription & Vision keyframe extraction into candidate skills |
| **Skill Library** | Structured versioned `SKILL.md` library with `ON CONFLICT` history preservation, security scan, SHA-256 hash pinning on approval, import/export |
| **Knowledge Library** | Structure-aware document ingestion, page-level PDF provenance, hybrid BM25 + dense vector + RRF retrieval, versioned embedding collections |
| **Agent Workspace** | Multi-role orchestration (`UNDERSTAND → PLAN → SELECT MODEL → SELECT TOOLS → CHECK PERMISSIONS → EXECUTE → OBSERVE → VALIDATE → COMPLETE`) with step caps |
| **PowerPoint Creator** | Editable `.pptx` generation (`python-pptx`) with slides, tables, charts, layouts, validation |
| **Excel Creator** | Editable `.xlsx` workbooks (`openpyxl` / `pandas`) with live formulas, formatting, multiple sheets, charts, validation |
| **Word Creator** | Editable `.docx` documents (`python-docx`) with headings, tables, headers/footers, validation |
| **PDF Creator** | Report generation (`reportlab`) with layouts, tables, metadata, extracted-text validation |
| **File Manager** | Workspace-jailed browser for generated artifacts and approved project folders |
| **Model Manager** | Persistent `ModelRegistry` (14 seeded profiles incl. Gemma 4, DeepSeek-R1, Qwen 3.5, GPT-OSS, EmbeddingGemma), capability verification, 10-point pre-download gate, `:cloud` blocking |
| **Task History** | Persistent task states, event timelines, and recovery across restarts |
| **Settings** | Theme (dark/light), Model Performance (`num_ctx`, output reserve, `rag_top_k`, history window), offline/online toggles, Ollama paths, backup directory |
| **Security Center** | Permission policies, audit event viewer, encrypted backups (`PBKDF2-HMAC-SHA256` + `Fernet`), DPAPI secret vault status, STRIDE security register |

---

## 5. System Architecture

```mermaid
flowchart TD
    UI["PySide6 17-Studio UI"] --> TM["TaskManager (QThreadPool)"]
    UI --> CHAT["Chat / Code / Research / Learning / Doc Studios"]
    CHAT --> ORCH["AgentOrchestrator (Role-Based Loop)"]
    ORCH --> ROUTER["IntelligentModelRouter"]
    ORCH --> BROKER["ToolAuthorizationBroker (Deny-by-Default)"]
    BROKER --> TOOLS["ToolRegistry (Levels L1-L5)"]
    TOOLS --> SANDBOX["Windows Job Object Sandbox"]
    TOOLS --> FS["Canonical Path & Reparse-Point Guard"]
    ROUTER --> REG["ModelRegistry (SQLite WAL v3)"]
    ROUTER --> PREQ["ProviderRegistry"]
    PREQ --> OLLAMA["OllamaProvider (ACTIVE - localhost:11434)"]
    PREQ --> STUBS["llama.cpp / LM Studio / LocalAI (Inactive Stubs)"]
    CHAT --> CTX["ContextManager (/api/show Budgets & Overflow Recovery)"]
    RAG["LocalRAGEngine (Hybrid BM25 + Vector + RRF)"] --> EMB["EmbeddingProvider"]
    EMB --> OEMB["OllamaEmbeddingProvider (nomic-embed-text / EmbeddingGemma)"]
    EMB --> HEMB["LocalHashEmbeddingProvider (384-d Offline Fallback)"]
    RAG --> VCOL["Versioned vector_collections (Rollback Safe)"]
    SEC["DPAPISecretStore + Audit Events + Fernet Backups"] --> DB["SQLite WAL Schema v3 (26 Tables)"]
```

### Universal Provider & Embedding Contracts

- **`ModelProvider` (`app/providers/base.py`):** Defines 13 provider-agnostic operations (`health_check`, `list_models`, `inspect_model`, `get_model_metadata`, `get_supported_capabilities`, `chat`, `chat_stream`, `generate`, `structured_output`, `tool_call`, `generate_embeddings`, `cancel_generation`, `unload_model`).
- **`EmbeddingProvider` (`app/providers/base.py`):** Completely separated from chat routing (`embed`, `embed_batch`, `embed_query`, `validate_dimension`, `normalize`). Incompatible dimensions/models are never mixed; switching models builds a versioned `vector_collections` index with rollback support.
- **Persistence (`app/storage.py`):** SQLite in WAL mode (`PRAGMA foreign_keys=ON`, schema v3, **26 tables**: `schema_migrations`, `conversations`, `messages`, `projects`, `artifacts`, `tasks`, `task_events`, `memories`, `documents`, `document_chunks`, `embeddings_meta`, `skills`, `skill_versions`, `skill_tests`, `tool_registry`, `tool_executions`, `user_permissions`, `audit_events`, `settings_kv`, `benchmarks`, `model_registry`, `model_capabilities`, `vector_collections`, `secret_refs`, `security_register`, `skill_hashes`).

---

## 6. Technologies and Frameworks

- **Language & Runtime:** Python `3.12` (tested on `3.12.10` in an isolated `.venv`)
- **Desktop GUI:** `PySide6==6.12.1`
- **Local LLM Engine:** Ollama (`0.40.25` verified), HTTP API via `httpx==0.29.0`
- **Document & Data Engines:** `python-pptx==1.0.2`, `openpyxl==3.1.5`, `pandas==3.1.2`, `python-docx==1.2.0`, `reportlab==5.1.3`, `matplotlib==3.11.2`, `pillow==13.0.0`, `pypdf==7.4.2`, `numpy==2.5.5`, `lxml==6.2.1`, `xlsxwriter==3.3.7`
- **System, Security & Research:** `psutil==7.2.2`, `cryptography==51.0.1` (`PBKDF2-HMAC-SHA256` + `Fernet`), `beautifulsoup4==4.15.0`, Windows DPAPI (`CryptProtectData`), Windows Job Objects
- **Local Media / Optional OCR:** `faster-whisper==1.2.1` (with `ctranslate2==4.9.4`, `onnxruntime==1.32.0`), `pytesseract==0.3.13`, plus external portable **FFmpeg** and **WinLibs GCC/G++** when present on `PATH` or under `D:\AI_Hub\tools\apps\`

---

## 7. Project Directory Structure

```text
AI_Workbench/
├── main.py                          # Application entry point & --smoke-test mode
├── launch_ai_workbench.bat          # Windows launcher setting off-C: env vars
├── requirements.txt                 # Exact tested Python dependency versions
├── .env.example                     # Placeholder environment variable reference
├── .gitignore                       # Excludes .venv, SQLite DBs, logs, encrypted backups, secrets
├── README.md                        # Project documentation
├── CONTRIBUTING.md                  # Contribution and verification workflow
├── SECURITY.md                      # OWASP-aligned security model & reporting
├── assets/
│   └── ai_workbench.ico             # Application icon
├── app/
│   ├── config.py                    # Workspace paths, settings validation, Ollama launcher
│   ├── ollama_client.py             # Low-level localhost Ollama HTTP/streaming client
│   ├── storage.py                   # SQLite WAL v3 schema (26 tables), migrations, backups
│   ├── core/
│   │   ├── auth_broker.py           # Deny-by-default ToolAuthorizationBroker & rate limits
│   │   ├── backup_manager.py        # PBKDF2-HMAC-SHA256 + Fernet encrypted backup/restore
│   │   ├── context_manager.py       # /api/show budgeter, memory window, HTTP 400 recovery
│   │   ├── memory_manager.py        # 4-tier memory (conversation/user/project/procedural)
│   │   ├── model_manager.py         # Single-model lifecycle & keep_alive management
│   │   ├── orchestrator.py          # Multi-role AgentOrchestrator & default tool wiring
│   │   ├── performance.py           # Hardware snapshot & responsiveness metrics
│   │   ├── sandbox_win.py           # Windows Job Object process/memory/timeout sandbox
│   │   ├── secrets_dpapi.py         # DPAPISecretStore & log secret redaction
│   │   ├── security.py              # Path jail, reparse checks, SSRF guard, prompt-injection scan
│   │   ├── task_manager.py          # Non-blocking QThreadPool task queue
│   │   └── tool_registry.py         # Structured L1-L5 tool definitions & schemas
│   ├── providers/
│   │   ├── base.py                  # ModelProvider, EmbeddingProvider, CapabilityStatus contracts
│   │   ├── ollama_provider.py       # Active Ollama provider adapter (localhost:11434)
│   │   ├── registry.py              # Persistent ModelRegistry, SEED_CATALOG & 10-point download gate
│   │   ├── router.py                # IntelligentModelRouter (task/capability/cloud-block routing)
│   │   ├── scanner.py               # Active capability verification scanner
│   │   └── stubs.py                 # Inactive stubs: llama.cpp, LM Studio, LocalAI
│   ├── engines/
│   │   ├── agent_engine.py          # Controlled agent action helpers
│   │   ├── artifacts.py             # PPTX / XLSX / DOCX / PDF / CSV / Chart generators & validators
│   │   ├── code_runner.py           # Approval-gated workspace code execution
│   │   ├── coding_agent.py          # Repo mapper, backup-first multi-file patcher, test runner
│   │   ├── doc_reader.py            # Local PDF/DOCX/PPTX/XLSX/CSV/text/Vision OCR reader
│   │   ├── learning_studio.py       # Audio/video/document extraction & skill drafting
│   │   ├── rag_engine.py            # Hybrid BM25 + vector + RRF + rerank + versioned migration
│   │   ├── research_engine.py       # 8-stage budgeted research pipeline & HTML cleaner
│   │   └── skill_library.py         # Versioned SKILL.md storage, security scan, SHA-256 pinning
│   └── ui/
│       ├── main_window.py           # 17-section MainWindow & UI heartbeat probe
│       ├── pages_chat_code.py       # Home, AI Chat, Code Studio
│       ├── pages_docs.py            # PowerPoint, Excel, Word, PDF studios
│       ├── pages_v2.py              # Research, Learning, Skills, Knowledge, Agents, History, Security
│       ├── pages_workspace.py       # File Manager, Model Manager, Settings
│       ├── themes.py                # Dark & Light QSS themes
│       └── widgets.py               # Shared reusable UI widgets
└── tests/
    ├── run_all_tests.py             # V1.0 core verification suite (12 checks)
    ├── run_v2_acceptance.py         # V2.0 end-to-end acceptance suite (22 checks)
    ├── test_context_rag_patch.py    # Context length & RAG optimization tests (8 checks)
    └── run_v4_verification.py       # V4.0 provider/registry/routing & 14 adversarial security tests
```

---

## 8. Installation Instructions

### Prerequisites

- Windows 10 or Windows 11 (64-bit)
- Python `3.12` (recommended)
- [Ollama](https://ollama.com/) installed locally (ideally off `C:\`, e.g. `D:\AI_Hub\tools\ollama\ollama.exe`)
- Optional portable tools for Learning Studio & C/C++ execution: `FFmpeg`, `WinLibs (gcc/g++)`, and `Tesseract OCR`

### Setup Steps

1. **Clone the repository** onto a non-synced local drive (avoid cloud-synced folders such as Google Drive):
   ```powershell
   git clone https://github.com/RTarunya2004/ai-workbench-local-studio.git D:\AI-Workspace\12_Repositories\AI_Workbench
   cd D:\AI-Workspace\12_Repositories\AI_Workbench
   ```

2. **Create and activate an isolated Python virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Pull local Ollama models** (never use `:cloud` tags for offline use):
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull qwen2.5-coder:3b
   ollama pull nomic-embed-text
   ```

5. **Review environment variables** (copy `.env.example` as a reference and set Windows User-scope variables — see Section 9).

---

## 9. Environment Configuration

AI Workbench defaults to `D:\AI-Workspace\` for app data/outputs and `D:\AI_Hub\` for Ollama binaries, models, and caches (`app/config.py`). See [`.env.example`](.env.example) for placeholder variable names.

Recommended Windows User-scope environment variables to keep `C:\` clean:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\AI_Hub\models\ollama", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "5m", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
[Environment]::SetEnvironmentVariable("HF_HOME", "D:\AI_Hub\models\huggingface", "User")
[Environment]::SetEnvironmentVariable("PIP_CACHE_DIR", "D:\AI_Hub\caches\pip", "User")
[Environment]::SetEnvironmentVariable("UV_CACHE_DIR", "D:\AI_Hub\caches\uv", "User")
[Environment]::SetEnvironmentVariable("XDG_CACHE_HOME", "D:\AI_Hub\caches\xdg", "User")
[Environment]::SetEnvironmentVariable("npm_config_cache", "D:\AI_Hub\caches\npm", "User")
```

> **Note:** On first launch, `app/config.py` creates runtime directories automatically under `D:\AI-Workspace\`, including `03_AI_Applications\AI_Workbench\{Config,Logs,Release,Skills,Knowledge,Research}`, `06_Projects\Generated_Files\{PowerPoint,Excel,Word,PDF,Code,CSV,Charts,Projects}`, `08_Cache_Temp\AI_Workbench`, and `00_Control_Center\{Reports,Backups}`.

---

## 10. Usage & Execution Commands

### Launch Application

```powershell
# Standard Windows launcher (sets off-C: temp & Ollama env vars)
.\launch_ai_workbench.bat

# Direct Python launch
.\.venv\Scripts\python.exe main.py

# Automated 3-second GUI smoke test (exits cleanly with code 0)
.\.venv\Scripts\python.exe main.py --smoke-test
```

### Run Verification Test Suites

Ensure `ollama serve` is running on `http://localhost:11434` with the baseline models pulled:

```powershell
.\.venv\Scripts\python.exe tests\run_all_tests.py
.\.venv\Scripts\python.exe tests\run_v2_acceptance.py
.\.venv\Scripts\python.exe tests\test_context_rag_patch.py
.\.venv\Scripts\python.exe tests\run_v4_verification.py
```

### Operating Modes

- **Offline Mode (default):** Local Ollama inference, local SQLite database, local RAG, local skills, document generation, and local code tools. Online URL fetching is deterministically blocked.
- **Online Research Mode (opt-in):** Uses public HTTPS fetching with SSRF/DNS/redirect validation while keeping **all LLM inference local** via Ollama. Retrieved content is wrapped as untrusted data.

---

## 11. Inputs and Outputs

| Input Types | Output Artifacts |
|---|---|
| Text prompts, conversations, system instructions | Local SQLite conversations, Markdown/JSON exports |
| Code files & local repositories | Patched source files (with backups), execution logs, diff inspection |
| PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, JSON, HTML | Indexed RAG chunks with page/section provenance & cited answers |
| Images, screenshots, MP3/WAV audio, MP4 video | Transcriptions, Vision descriptions, versioned `SKILL.md` definitions |
| Presentation / workbook / report specifications | Validated `.pptx`, `.xlsx`, `.docx`, `.pdf`, `.csv`, charts (`.png`) under `06_Projects\Generated_Files\` |
| Backup passphrase (user-supplied) | Encrypted `.aiwbenc` archives (`PBKDF2-HMAC-SHA256` + `Fernet` + SHA-256 manifest) |

---

## 12. Models, Routing, and RAG Architecture

### Installed & Verified Baseline Models

| Model Tag | Family / Size | Quant | Role | Verified Capabilities |
|---|---|---|---|---|
| `qwen3.5:4b` | `qwen35` (4.2B, 3.17 GB) | `Q4_K_M` | Default general, vision & tools | Text `8.9 tok/s`, structured output `SUPPORTED`, tool calling `SUPPORTED (native=1)` |
| `qwen2.5-coder:3b` | `qwen2` (3.1B, 1.84 GB) | `Q4_K_M` | Default coding & fast replies | Text `64.3 tok/s` (100% GPU on GTX 1650), structured output `SUPPORTED`, tool calling `UNSUPPORTED (native=0)` |
| `nomic-embed-text:latest` | `nomic-bert` (137M, 0.26 GB) | `F16` | Dedicated RAG embeddings | Embedding `SUPPORTED` (`dim=768`, separated from chat routing) |

> On 4 GB VRAM systems, thinking mode defaults to `False` for `qwen3`/`gemma4` models to keep responses responsive; users can toggle it on explicitly.

### Catalog-Registered Candidates (Not Auto-Downloaded)

`app/providers/registry.py` registers **14 model profiles** for hardware-gated discovery and opt-in installation via **Model Manager** (enforcing a 10-point pre-download gate and blocking `:cloud` tags offline):

- **Google Gemma 4:** `gemma4:e2b` (first candidate), `gemma4:e4b`, `gemma4:12b`, `gemma4:26b`, `gemma4:31b`, and `gemma4:cloud` (flagged & blocked for offline use)
- **Reasoning / General:** `deepseek-r1:8b`, `qwen3.5:9b`, `gpt-oss:20b`
- **Embeddings:** `embeddinggemma`, `embeddinggemma-2`

Every capability starts as `PENDING_VERIFICATION` or `UNKNOWN` and is only promoted to `SUPPORTED` after active API test verification.

### Hybrid RAG & Context-Overflow Prevention

1. **Ingestion:** Structure-aware chunking preserving PDF page numbers, headings, metadata, and file hashes.
2. **HTML Cleaning:** Strips navigation, headers, footers, asides, ads, cookie banners, and duplicate lines; preserves URLs and publication dates.
3. **Retrieval & Compression:** Hybrid BM25 + dense vector search → Reciprocal Rank Fusion (RRF) → Jaccard deduplication → local reranking → query-focused sentence compression.
4. **Budgeted Context Manager:** Reads model limits via `/api/show`, reserves output tokens, compacts conversation history into a recent window + older summary, and runs a bounded 3-step recovery on `HTTP 400` context overflows instead of hard-failing or dropping citations silently.
5. **8-Stage Research Pipeline:** Splits research across budgeted stages with intermediate JSON persistence rather than one oversized prompt.

---

## 13. Evaluation Methodology

All verification suites execute real local calls (Ollama HTTP/streaming, SQLite WAL migrations, document file creation & reopen validation, process isolation, and adversarial security probes) against the target hardware without mocked inference:

- **Reference Test Hardware:** AMD Ryzen 5 4600H (6C/12T), `7.42 GB` usable RAM, NVIDIA GeForce GTX 1650 (`4,096 MiB` VRAM), Windows, Ollama `0.40.25`.
- **Artifact Validation:** Generated `.pptx`, `.xlsx`, `.docx`, `.pdf`, and `.csv` files are reopened with their respective parsers to confirm slides, live formulas, charts, paragraphs, extracted PDF text, and data rows.
- **Security Testing:** 14 adversarial checks execute directly against `ToolAuthorizationBroker`, path/reparse guards, SSRF validators, Windows Job Object limits, DPAPI storage, secret redaction, SHA-256 skill pinning, and atomic writes.

---

## 14. Verified Results and Performance

Results below are copied verbatim from actual local verification logs executed on **2026-12-20** on the reference hardware above:

| Suite | Result | Selected Verified Highlights |
|---|---|---|
| **V1.0 Core Suite** (`tests/run_all_tests.py`) | **12 / 12 PASS** | Ollama `0.40.25` connect; 5-slide `.pptx` (`63,839 B`); `.xlsx` (`16` formulas + chart); `.docx` (`11` paragraphs, `1` table); `.pdf` (`1` page, `628` chars); `.csv` (`3` rows); doc reader (5 formats); settings persistence; localhost guard; code approval gate |
| **V2.0 Acceptance Suite** (`tests/run_v2_acceptance.py`) | **22 / 22 PASS** | Streaming `60.8 tok/s` (TTFT `11,212.7 ms`); cancel after `4` tokens; PDF RAG `13.26 ms` w/ page citations; offline Vision chart OCR; MP4 audio + keyframe learning via FFmpeg + `faster-whisper tiny.en`; `SKILL.md` v2 history preservation (`ON CONFLICT DO UPDATE`); encrypted backup (`51,876 B`, wrong passphrase blocked); DB latency `1.29 ms`, RAG latency `8.14 ms` |
| **Context & RAG Patch** (`tests/test_context_rag_patch.py`) | **8 / 8 PASS** | Dynamic `/api/show` detection (`num_ctx=4096`); long prompt compressed `8,603 tok → 247 tok` (zero `HTTP 400`); 4-page PDF `23` chunks ingested w/ `nomic-embed-text`; bounded 3-step `HTTP 400` recovery verified; GUI smoke test exit `0` |
| **V4.0 Verification & Security** (`tests/run_v4_verification.py`) | **11 / 11 PASS** (**14 / 14** adversarial security tests) | Schema v3 WAL (`docs=16`, `artifacts=7`, `integrity=ok`); 14 registered models (`gemma4:cloud` flagged); capability scans verified; router & 10-point policy gate verified; versioned RAG migration (`84` chunks, `384-d`); 14/14 security checks passed; GUI smoke test exit `0` (`10,084 ms`) |

*Note: Speeds and latencies reflect the specific 7.42 GB RAM / 4 GB VRAM test laptop above and will differ on other hardware.*

---

## 15. Visual Illustrations

UI screenshots are **not** bundled in this repository at this time. The system architecture is documented via the Mermaid diagram in [Section 5](#5-system-architecture).

---

## 16. Limitations

- **Hardware constraints:** Default workspace paths and conservative `num_ctx=4096` settings target Windows machines with `8 GB` RAM / `4 GB` VRAM. Larger catalog models (`gemma4:e4b/12b/26b/31b`, `qwen3.5:9b`, `gpt-oss:20b`) exceed 7.42 GB RAM.
- **Job Object vs. VM isolation:** Windows Job Objects enforce memory (`512 MB`), process count (`4`), and kill-on-close limits — they are **not** full Hyper-V VM or container isolation. Untrusted third-party repositories still require manual review.
- **Database encryption at rest:** SQLite metadata uses WAL mode and backups use `PBKDF2-HMAC-SHA256` + `Fernet` encryption; secrets use Windows DPAPI. Full-database transparent encryption at rest is not enabled.
- **Windows-specific components:** DPAPI (`CryptProtectData`), Job Objects, and `launch_ai_workbench.bat` target Windows 10/11.
- **Optional Tesseract OCR:** Local image OCR uses Vision (`qwen3.5:4b`) out of the box; `pytesseract` requires a separate Tesseract binary installation (not bundled).
- **Inactive provider stubs:** `llama.cpp`, `LM Studio`, and `LocalAI` implement the `ModelProvider` contract as inactive stubs until locally configured and verified.
- **Catalog models:** `gemma4:e2b`, `deepseek-r1:8b`, `embeddinggemma`, and `embeddinggemma-2` are registered in `ModelRegistry` but **not** automatically downloaded; each requires user approval in **Model Manager**.

---

## 17. Future Improvements

- Activate and verify `llama.cpp`, `LM Studio`, and `LocalAI` provider adapters behind `ModelProvider`.
- Benchmark and verify `gemma4:e2b`, `deepseek-r1:8b`, `embeddinggemma`, and `embeddinggemma-2` once approved for download.
- Add optional Hyper-V / Windows Sandbox / container runner backend for untrusted repository execution.
- Make default workspace root configurable via CLI flag or `.env` override instead of hardcoded `D:\AI-Workspace\` constants in `app/config.py`.
- Add cross-encoder reranking as an opt-in module for research-heavy workflows on higher-RAM workstations.
- Add automated UI screenshots and end-to-end Qt widget tests in CI (with mocked local endpoints).

---

## 18. Contribution Guidelines

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, coding conventions, security boundaries, and the verification checklist.

---

## 19. Security

See [SECURITY.md](SECURITY.md) for the STRIDE threat summary, OWASP-aligned controls, and responsible vulnerability reporting.

---

## 20. License

No open-source `LICENSE` file has been added to this repository yet. All rights remain reserved by the author until a license (for example, MIT or Apache 2.0) is explicitly chosen and committed.

---

## 21. Author

**Tarunya Ray** — GitHub: [@RTarunya2004](https://github.com/RTarunya2004)
