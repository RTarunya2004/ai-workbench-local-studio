"""Configuration, paths, workspace security guards, and Ollama lifecycle helpers (V2.0)."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse

APP_NAME = "AI Workbench — Local AI Studio"
APP_VERSION = "2.0.0"

WORKSPACE_ROOT = Path(r"D:\AI-Workspace")
CONTROL_CENTER = WORKSPACE_ROOT / "00_Control_Center"
REPORTS_DIR = CONTROL_CENTER / "Reports"
BACKUPS_DIR = CONTROL_CENTER / "Backups"

REPO_ROOT = WORKSPACE_ROOT / "12_Repositories" / "AI_Workbench"
APP_ROOT = WORKSPACE_ROOT / "03_AI_Applications" / "AI_Workbench"
CONFIG_DIR = APP_ROOT / "Config"
LOGS_DIR = APP_ROOT / "Logs"
RELEASE_DIR = APP_ROOT / "Release"
SKILLS_DIR = APP_ROOT / "Skills"
KNOWLEDGE_DIR = APP_ROOT / "Knowledge"
RESEARCH_DIR = APP_ROOT / "Research"
TEMP_DIR = WORKSPACE_ROOT / "08_Cache_Temp" / "AI_Workbench"
GENERATED_ROOT = WORKSPACE_ROOT / "06_Projects" / "Generated_Files"

PPT_DIR = GENERATED_ROOT / "PowerPoint"
EXCEL_DIR = GENERATED_ROOT / "Excel"
WORD_DIR = GENERATED_ROOT / "Word"
PDF_DIR = GENERATED_ROOT / "PDF"
CODE_DIR = GENERATED_ROOT / "Code"
CSV_DIR = GENERATED_ROOT / "CSV"
CHARTS_DIR = GENERATED_ROOT / "Charts"
PROJECTS_DIR = GENERATED_ROOT / "Projects"

SETTINGS_PATH = CONFIG_DIR / "settings.json"
DB_PATH = CONFIG_DIR / "workbench.sqlite"
LOG_PATH = LOGS_DIR / "ai_workbench.log"
ICON_PATH = REPO_ROOT / "assets" / "ai_workbench.ico"

# Preserve actual installed off-C:\ Ollama hub (do not duplicate or move models).
DEFAULT_OLLAMA_EXE = Path(r"D:\AI_Hub\tools\ollama\ollama.exe")
DEFAULT_OLLAMA_MODELS = Path(r"D:\AI_Hub\models\ollama")
DEFAULT_HF_HOME = Path(r"D:\AI_Hub\models\huggingface")
DEFAULT_APPS_DIR = Path(r"D:\AI_Hub\tools\apps")
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_GENERAL_MODEL = "qwen3.5:4b"
DEFAULT_CODING_MODEL = "qwen2.5-coder:3b"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_MIRROR_BACKUP_DIR = Path(r"G:\My Drive\AI_Mirror\backups\AI_Workbench")

ALLOWED_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def find_tool_binary(exe_name: str, search_subdir: str) -> Optional[Path]:
    """Locate portable tools installed under D:\\AI_Hub\\tools\\apps\\ or on PATH."""
    found = shutil.which(exe_name)
    if found:
        return Path(found)
    base = DEFAULT_APPS_DIR / search_subdir
    if base.exists():
        matches = list(base.rglob(exe_name))
        if matches:
            return matches[0]
    return None


def configure_runtime_env() -> None:
    """Expose off-C: portable tools (FFmpeg, WinLibs GCC/G++, Tesseract) and HF_HOME to this process."""
    if DEFAULT_HF_HOME.exists() or DEFAULT_HF_HOME.parent.exists():
        os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    extra_bins: list[str] = []
    for exe_name, sub in (("ffmpeg.exe", "ffmpeg"), ("g++.exe", "winlibs"), ("tesseract.exe", "tesseract")):
        p = find_tool_binary(exe_name, sub)
        if p and str(p.parent) not in os.environ.get("PATH", ""):
            extra_bins.append(str(p.parent))
    if extra_bins:
        os.environ["PATH"] = ";".join(extra_bins) + ";" + os.environ.get("PATH", "")


def ensure_directories() -> None:
    for path in (
        CONTROL_CENTER,
        REPORTS_DIR,
        BACKUPS_DIR,
        CONFIG_DIR,
        LOGS_DIR,
        RELEASE_DIR,
        SKILLS_DIR,
        KNOWLEDGE_DIR,
        RESEARCH_DIR,
        TEMP_DIR,
        GENERATED_ROOT,
        PPT_DIR,
        EXCEL_DIR,
        WORD_DIR,
        PDF_DIR,
        CODE_DIR,
        CSV_DIR,
        CHARTS_DIR,
        PROJECTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    ollama_url: str = DEFAULT_OLLAMA_URL
    ollama_exe: str = str(DEFAULT_OLLAMA_EXE)
    ollama_models_dir: str = str(DEFAULT_OLLAMA_MODELS)
    default_general_model: str = DEFAULT_GENERAL_MODEL
    default_coding_model: str = DEFAULT_CODING_MODEL
    active_model: str = DEFAULT_GENERAL_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL  # True local semantic embeddings via Ollama (falls back if absent)
    theme: str = "dark"
    offline_mode: bool = True
    research_online_enabled: bool = False
    thinking_enabled: bool = False
    adaptive_performance: bool = True
    num_ctx: int = 4096
    max_output_tokens: int = 512
    reserved_output_space: int = 640
    rag_top_k: int = 4
    rag_max_chars_per_doc: int = 700
    conversation_history_limit: int = 6
    request_timeout_sec: int = 180
    keep_alive: str = "5m"
    max_agent_steps: int = 8
    agent_timeout_sec: int = 180
    allow_remote_ollama: bool = False
    backup_dir: str = str(DEFAULT_MIRROR_BACKUP_DIR)
    system_prompt: str = (
        "You are AI Workbench, a helpful, concise, privacy-first offline AI assistant "
        "running locally via Ollama. Never invent academic citations or fake metrics."
    )
    last_page_index: int = 0
    recent_models: list[str] = field(default_factory=lambda: [DEFAULT_GENERAL_MODEL, DEFAULT_CODING_MODEL])

    def validate(self) -> None:
        self.ollama_url = self.ollama_url.strip().rstrip("/")
        parsed = urlparse(self.ollama_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            self.ollama_url = DEFAULT_OLLAMA_URL
            parsed = urlparse(self.ollama_url)
        if not self.allow_remote_ollama and parsed.hostname.lower() not in ALLOWED_LOCAL_HOSTS:
            raise ValueError(
                f"Blocked non-localhost Ollama URL '{self.ollama_url}'. "
                "AI Workbench enforces localhost-only inference for privacy."
            )
        if self.theme not in {"dark", "light"}:
            self.theme = "dark"
        if self.num_ctx < 512 or self.num_ctx > 32768:
            self.num_ctx = 4096
        if self.max_output_tokens < 128 or self.max_output_tokens > 8192:
            self.max_output_tokens = 512
        if self.reserved_output_space < 128 or self.reserved_output_space > 8192:
            self.reserved_output_space = 640
        if self.rag_top_k < 1 or self.rag_top_k > 15:
            self.rag_top_k = 4
        if self.rag_max_chars_per_doc < 200 or self.rag_max_chars_per_doc > 4000:
            self.rag_max_chars_per_doc = 700
        if self.conversation_history_limit < 2 or self.conversation_history_limit > 30:
            self.conversation_history_limit = 6
        if self.request_timeout_sec < 15 or self.request_timeout_sec > 600:
            self.request_timeout_sec = 180
        if self.max_agent_steps < 1 or self.max_agent_steps > 25:
            self.max_agent_steps = 8


def load_settings() -> Settings:
    ensure_directories()
    if SETTINGS_PATH.exists():
        try:
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            valid_fields = set(Settings.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            s = Settings(**filtered)
            s.validate()
            return s
        except Exception:
            logging.getLogger(__name__).exception("Failed loading settings.json; using defaults.")
    s = Settings()
    save_settings(s)
    return s


def save_settings(settings: Settings) -> None:
    ensure_directories()
    settings.validate()
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    tmp.replace(SETTINGS_PATH)


def setup_logging() -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger("ai_workbench")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def sanitize_filename(name: str, default: str = "output", max_len: int = 80) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    if not cleaned:
        cleaned = default
    return cleaned[:max_len]


def ensure_within_root(target: Path, root: Path = WORKSPACE_ROOT) -> Path:
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise PermissionError(
            f"Access denied: '{resolved_target}' is outside approved workspace '{resolved_root}'."
        ) from exc
    return resolved_target


def unique_path(directory: Path, stem: str, ext: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    ext = ext if ext.startswith(".") else f".{ext}"
    safe_stem = sanitize_filename(stem, default="artifact")
    candidate = directory / f"{safe_stem}{ext}"
    counter = 1
    while candidate.exists():
        candidate = directory / f"{safe_stem}_{counter}{ext}"
        counter += 1
    return candidate


def check_disk_space_gb(path: Path = WORKSPACE_ROOT) -> Dict[str, float]:
    target = path if path.exists() else Path(path.anchor or "D:\\")
    usage = shutil.disk_usage(target)
    return {
        "total_gb": round(usage.total / (1024**3), 2),
        "used_gb": round(usage.used / (1024**3), 2),
        "free_gb": round(usage.free / (1024**3), 2),
    }


def get_system_ram_gb() -> Dict[str, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        return {
            "total_gb": round(stat.ullTotalPhys / (1024**3), 2),
            "free_gb": round(stat.ullAvailPhys / (1024**3), 2),
            "used_pct": float(stat.dwMemoryLoad),
        }
    except Exception:
        return {"total_gb": 0.0, "free_gb": 0.0, "used_pct": 0.0}


def find_ollama_executable(settings: Optional[Settings] = None) -> Optional[Path]:
    candidates = []
    if settings and settings.ollama_exe:
        candidates.append(Path(settings.ollama_exe))
    candidates.append(DEFAULT_OLLAMA_EXE)
    which = shutil.which("ollama")
    if which:
        candidates.append(Path(which))
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Programs" / "Ollama" / "ollama.exe")
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def start_ollama_server(settings: Settings) -> tuple[bool, str]:
    """Safely launch local Ollama server (`ollama.exe serve`) with off-C: env vars."""
    exe = find_ollama_executable(settings)
    if not exe:
        return False, "Ollama executable not found. Check Settings -> Ollama Executable Path."
    env = os.environ.copy()
    models_dir = settings.ollama_models_dir or str(DEFAULT_OLLAMA_MODELS)
    if Path(models_dir).exists():
        env["OLLAMA_MODELS"] = models_dir
    env.setdefault("OLLAMA_MAX_LOADED_MODELS", "1")
    env.setdefault("OLLAMA_KEEP_ALIVE", settings.keep_alive or "5m")
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    env.setdefault("OLLAMA_KV_CACHE_TYPE", "q8_0")
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    try:
        creationflags = 0
        if os.name == "nt":
            creationflags = (
                subprocess.DETACHED_PROCESS
                | subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW
            )
        log_file = open(LOGS_DIR / "ollama_server.log", "a", encoding="utf-8")
        subprocess.Popen(
            [str(exe), "serve"],
            cwd=str(exe.parent),
            env=env,
            stdout=log_file,
            stderr=log_file,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=True,
        )
        return True, f"Started Ollama server from {exe}"
    except Exception as exc:
        return False, f"Failed to start Ollama: {exc}"
