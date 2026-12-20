"""Local SQLite persistence with WAL mode, schema migrations (v1 -> v2), FTS5, and backups."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import BACKUPS_DIR, DB_PATH, ensure_directories

CURRENT_SCHEMA_VERSION = 3


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class WorkbenchDB:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self._last_query_ms: float = 0.0
        self._migrate_if_needed()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 15000")
        return conn

    def _migrate_if_needed(self) -> None:
        # Ensure WAL mode and schema_migrations table safely without deleting existing data.
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                )"""
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            current_v = int(row["v"]) if row and row["v"] is not None else 0

        if current_v < 1:
            self._apply_v1()
            current_v = 1

        if current_v < 2:
            # Backup existing DB automatically before v2 migration if it already holds data.
            if self.db_path.exists() and self.db_path.stat().st_size > 0:
                self.create_backup(label="pre_v2_migration")
            self._apply_v2()
            current_v = 2

        if current_v < 3:
            if self.db_path.exists() and self.db_path.stat().st_size > 0:
                self.create_backup(label="pre_v3_v4_migration")
            self._apply_v3()

    def _apply_v1(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    model TEXT NOT NULL,
                    system_prompt TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    path TEXT NOT NULL UNIQUE,
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    path TEXT NOT NULL,
                    size_bytes INTEGER DEFAULT 0,
                    model TEXT DEFAULT '',
                    verified INTEGER DEFAULT 0,
                    summary TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, description, applied_at) VALUES (1, 'Initial v1 tables', ?)",
                (_now(),),
            )

    def _apply_v2(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    agent_role TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    plan_json TEXT DEFAULT '{}',
                    status TEXT NOT NULL,
                    current_step INTEGER DEFAULT 0,
                    max_steps INTEGER DEFAULT 8,
                    retry_count INTEGER DEFAULT 0,
                    approval_required INTEGER DEFAULT 0,
                    result_summary TEXT DEFAULT '',
                    error TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    message TEXT NOT NULL,
                    payload_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_type TEXT NOT NULL,
                    scope_id TEXT DEFAULT 'global',
                    content TEXT NOT NULL,
                    source TEXT DEFAULT 'user',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    author TEXT DEFAULT '',
                    sha256 TEXT NOT NULL,
                    version INTEGER DEFAULT 1,
                    page_count INTEGER DEFAULT 0,
                    metadata_json TEXT DEFAULT '{}',
                    is_untrusted INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    parent_id INTEGER,
                    page_num INTEGER,
                    section TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    char_len INTEGER DEFAULT 0,
                    embedding_blob BLOB,
                    embedding_model TEXT DEFAULT '',
                    metadata_json TEXT DEFAULT '{}',
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content,
                    section,
                    doc_title,
                    content='',
                    tokenize='porter unicode61'
                );
                CREATE TABLE IF NOT EXISTS embeddings_meta (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    backend TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS skills (
                    skill_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    version INTEGER DEFAULT 1,
                    approval_status TEXT DEFAULT 'draft',
                    enabled INTEGER DEFAULT 1,
                    skill_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    last_tested_at TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS skill_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    spec_json TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (skill_id) REFERENCES skills(skill_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS skill_tests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    skill_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    test_name TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    details TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (skill_id) REFERENCES skills(skill_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS tool_registry (
                    tool_name TEXT PRIMARY KEY,
                    description TEXT NOT NULL,
                    approval_level INTEGER NOT NULL,
                    enabled INTEGER DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_executions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT DEFAULT '',
                    tool_name TEXT NOT NULL,
                    approval_level INTEGER NOT NULL,
                    approved INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    args_summary TEXT DEFAULT '',
                    result_summary TEXT DEFAULT '',
                    duration_ms REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_permissions (
                    scope TEXT PRIMARY KEY,
                    max_auto_level INTEGER DEFAULT 2,
                    notes TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    severity TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    details_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings_kv (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS benchmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    metric TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    context TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON document_chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_events_task ON task_events(task_id);
                CREATE INDEX IF NOT EXISTS idx_mem_type ON memories(memory_type, scope_id);
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO user_permissions(scope, max_auto_level, notes, updated_at) VALUES ('default', 2, 'Level 1 read-only + Level 2 new files in approved output dirs', ?)",
                (_now(),),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, description, applied_at) VALUES (2, 'V2.0 WAL, Tasks, Memory, RAG+FTS5, Skills, Tools, Permissions, Audit, Benchmarks', ?)",
                (_now(),),
            )

    def _apply_v3(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_registry (
                    model_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_family TEXT DEFAULT '',
                    parameter_size TEXT DEFAULT '',
                    quantization TEXT DEFAULT '',
                    download_size_gb REAL DEFAULT 0.0,
                    context_window INTEGER DEFAULT 4096,
                    configured_ctx INTEGER DEFAULT 4096,
                    is_cloud INTEGER DEFAULT 0,
                    is_installed INTEGER DEFAULT 0,
                    verification_status TEXT DEFAULT 'PENDING_VERIFICATION',
                    profile_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS model_capabilities (
                    model_id TEXT NOT NULL,
                    capability TEXT NOT NULL,
                    status TEXT NOT NULL,
                    evidence TEXT DEFAULT '',
                    tested_at TEXT NOT NULL,
                    PRIMARY KEY (model_id, capability)
                );
                CREATE TABLE IF NOT EXISTS vector_collections (
                    collection_id TEXT PRIMARY KEY,
                    embedding_model TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    is_active INTEGER DEFAULT 0,
                    previous_collection TEXT DEFAULT '',
                    status TEXT DEFAULT 'building',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS secret_refs (
                    name TEXT PRIMARY KEY,
                    cipher_b64 TEXT NOT NULL,
                    backend TEXT DEFAULT 'windows_dpapi',
                    description TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS security_register (
                    threat_id TEXT PRIMARY KEY,
                    stride_category TEXT NOT NULL,
                    title TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    mitigation TEXT NOT NULL,
                    status TEXT DEFAULT 'mitigated',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS skill_hashes (
                    skill_id TEXT PRIMARY KEY,
                    version INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    approved_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, description, applied_at) VALUES (3, 'V4 Universal Model Registry, Capabilities, Vector Collections, DPAPI Secrets, Security Register, Skill Hashes', ?)",
                (_now(),),
            )

    # --- Health & Backup ---
    def journal_mode(self) -> str:
        with self._connect() as conn:
            return str(conn.execute("PRAGMA journal_mode").fetchone()[0])

    def integrity_check(self) -> str:
        t0 = time.perf_counter()
        with self._connect() as conn:
            res = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
        self._last_query_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def last_query_ms(self) -> float:
        return round(self._last_query_ms, 2)

    def schema_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0

    def create_backup(self, label: str = "auto") -> Path:
        BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = BACKUPS_DIR / f"workbench_{label}_{ts}.sqlite"
        with self._connect() as src:
            dst = sqlite3.connect(str(dest))
            try:
                src.backup(dst)
            finally:
                dst.close()
        return dest

    def list_tables_summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        with self._connect() as conn:
            tables = [
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'chunks_fts_%'").fetchall()
            ]
            for t in sorted(tables):
                try:
                    out[t] = int(conn.execute(f"SELECT COUNT(*) FROM [{t}]").fetchone()[0])
                except Exception:
                    out[t] = -1
        return out

    # --- Conversations ---
    def create_conversation(self, title: str, model: str, system_prompt: str = "") -> int:
        ts = _now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO conversations(title, model, system_prompt, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (title.strip() or "New Chat", model, system_prompt, ts, ts),
            )
            return int(cur.lastrowid)

    def list_conversations(self, search: str = "") -> List[Dict[str, Any]]:
        t0 = time.perf_counter()
        with self._connect() as conn:
            if search.strip():
                q = f"%{search.strip()}%"
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE title LIKE ? ORDER BY updated_at DESC, id DESC",
                    (q,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC, id DESC").fetchall()
        self._last_query_ms = (time.perf_counter() - t0) * 1000.0
        return [dict(r) for r in rows]

    def rename_conversation(self, conv_id: int, new_title: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE conversations SET title=?, updated_at=? WHERE id=?", (new_title.strip() or "Untitled Chat", _now(), conv_id))

    def delete_conversation(self, conv_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id=?", (conv_id,))

    def add_message(self, conv_id: int, role: str, content: str, model: str = "") -> int:
        ts = _now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages(conversation_id, role, content, model, created_at) VALUES (?, ?, ?, ?, ?)",
                (conv_id, role, content, model, ts),
            )
            conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (ts, conv_id))
            return int(cur.lastrowid)

    def get_messages(self, conv_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id ASC", (conv_id,)).fetchall()
            return [dict(r) for r in rows]

    # --- Projects & Artifacts ---
    def register_project(self, name: str, path: str, description: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO projects(name, path, description, created_at) VALUES (?, ?, ?, ?)",
                (name, path, description, _now()),
            )

    def list_projects(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def register_artifact(
        self,
        kind: str,
        title: str,
        path: str,
        size_bytes: int = 0,
        model: str = "",
        verified: bool = True,
        summary: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO artifacts(kind, title, path, size_bytes, model, verified, summary, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (kind, title, path, int(size_bytes), model, 1 if verified else 0, summary, _now()),
            )
            return int(cur.lastrowid)

    def list_artifacts(self, limit: int = 50, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if kind:
                rows = conn.execute("SELECT * FROM artifacts WHERE kind=? ORDER BY id DESC LIMIT ?", (kind, limit)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM artifacts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def count_artifacts(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0])

    # --- Tasks & Events ---
    def upsert_task(
        self,
        task_id: str,
        agent_role: str,
        objective: str,
        status: str,
        plan: Optional[Dict[str, Any]] = None,
        current_step: int = 0,
        max_steps: int = 8,
        retry_count: int = 0,
        approval_required: bool = False,
        result_summary: str = "",
        error: str = "",
    ) -> None:
        ts = _now()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO tasks(
                       task_id, agent_role, objective, plan_json, status, current_step,
                       max_steps, retry_count, approval_required, result_summary, error, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(task_id) DO UPDATE SET
                       agent_role=excluded.agent_role,
                       objective=excluded.objective,
                       plan_json=excluded.plan_json,
                       status=excluded.status,
                       current_step=excluded.current_step,
                       max_steps=excluded.max_steps,
                       retry_count=excluded.retry_count,
                       approval_required=excluded.approval_required,
                       result_summary=excluded.result_summary,
                       error=excluded.error,
                       updated_at=excluded.updated_at""",
                (
                    task_id, agent_role, objective, json.dumps(plan or {}), status,
                    current_step, max_steps, retry_count, 1 if approval_required else 0,
                    result_summary, error, ts, ts,
                ),
            )

    def add_task_event(self, task_id: str, phase: str, message: str, payload: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO task_events(task_id, phase, message, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (task_id, phase, message, json.dumps(payload or {}), _now()),
            )

    def list_tasks(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def get_task_events(self, task_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM task_events WHERE task_id=? ORDER BY id ASC", (task_id,)).fetchall()
            return [dict(r) for r in rows]

    # --- Memories ---
    def add_memory(self, memory_type: str, content: str, scope_id: str = "global", source: str = "user") -> int:
        ts = _now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO memories(memory_type, scope_id, content, source, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (memory_type, scope_id, content.strip(), source, ts, ts),
            )
            return int(cur.lastrowid)

    def list_memories(self, memory_type: Optional[str] = None, scope_id: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if memory_type:
            clauses.append("memory_type=?")
            params.append(memory_type)
        if scope_id:
            clauses.append("(scope_id=? OR scope_id='global')")
            params.append(scope_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM memories {where} ORDER BY updated_at DESC", params).fetchall()
            return [dict(r) for r in rows]

    def update_memory(self, mem_id: int, content: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE memories SET content=?, updated_at=? WHERE id=?", (content.strip(), _now(), mem_id))

    def delete_memory(self, mem_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM memories WHERE id=?", (mem_id,))

    # --- Audit, Permissions, Tool Executions, Benchmarks ---
    def log_audit(self, severity: str, category: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_events(severity, category, message, details_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (severity.upper(), category, message, json.dumps(details or {}), _now()),
            )

    def list_audit_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def register_tool_meta(self, tool_name: str, description: str, approval_level: int, enabled: bool = True) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO tool_registry(tool_name, description, approval_level, enabled, updated_at) VALUES (?, ?, ?, ?, ?)",
                (tool_name, description, int(approval_level), 1 if enabled else 0, _now()),
            )

    def log_tool_execution(
        self,
        tool_name: str,
        approval_level: int,
        approved: bool,
        status: str,
        args_summary: str = "",
        result_summary: str = "",
        duration_ms: float = 0.0,
        task_id: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO tool_executions(
                       task_id, tool_name, approval_level, approved, status, args_summary, result_summary, duration_ms, created_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (task_id, tool_name, int(approval_level), 1 if approved else 0, status, args_summary[:500], result_summary[:500], float(duration_ms), _now()),
            )

    def get_max_auto_level(self, scope: str = "default") -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT max_auto_level FROM user_permissions WHERE scope=?", (scope,)).fetchone()
            return int(row["max_auto_level"]) if row else 2

    def set_max_auto_level(self, level: int, scope: str = "default") -> None:
        lvl = min(2, max(1, int(level)))  # Never allow auto-approval above Level 2
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO user_permissions(scope, max_auto_level, notes, updated_at) VALUES (?, ?, ?, ?)",
                (scope, lvl, "Capped at Level 2 (new files in approved dirs only).", _now()),
            )

    def record_benchmark(self, metric: str, value: float, unit: str, context: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO benchmarks(metric, value, unit, context, created_at) VALUES (?, ?, ?, ?, ?)",
                (metric, float(value), unit, context, _now()),
            )

    def list_benchmarks(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM benchmarks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
