"""Antigravity-style Coding Agent: repo map, search, multi-file unified diff patch, backup/rollback, tests."""

from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import BACKUPS_DIR, TEMP_DIR, ensure_within_root
from app.engines.code_runner import check_code_safety

IGNORE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", ".pytest_cache", ".mypy_cache"}
EXT_LANG = {
    ".py": "Python", ".c": "C", ".cpp": "C++", ".h": "C/C++ Header", ".java": "Java",
    ".js": "JavaScript", ".ts": "TypeScript", ".sql": "SQL", ".html": "HTML",
    ".css": "CSS", ".ps1": "PowerShell", ".sh": "Bash", ".json": "JSON", ".md": "Markdown",
}


def map_repository(repo_path: str | Path, max_files: int = 300) -> Dict[str, Any]:
    root = Path(repo_path).resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {root}")
    files: List[str] = []
    lang_counts: Dict[str, int] = {}
    entry_points: List[str] = []
    test_files: List[str] = []
    configs: List[str] = []
    readme = ""

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rel = fp.relative_to(root).as_posix()
            files.append(rel)
            ext = fp.suffix.lower()
            if ext in EXT_LANG:
                lang = EXT_LANG[ext]
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
            low = fn.lower()
            if low in {"main.py", "app.py", "index.js", "index.ts", "manage.py", "cli.py"}:
                entry_points.append(rel)
            if low.startswith("test_") or low.endswith("_test.py") or "/tests/" in f"/{rel.lower()}":
                test_files.append(rel)
            if low in {"requirements.txt", "pyproject.toml", "package.json", "cargo.toml", "makefile", "dockerfile"}:
                configs.append(rel)
            if low == "readme.md" and not readme:
                try:
                    readme = fp.read_text(encoding="utf-8", errors="replace")[:1500]
                except Exception:
                    pass
            if len(files) >= max_files:
                break
        if len(files) >= max_files:
            break

    return {
        "root": str(root),
        "total_files_scanned": len(files),
        "languages": dict(sorted(lang_counts.items(), key=lambda x: x[1], reverse=True)),
        "entry_points": entry_points,
        "tests": test_files,
        "configs": configs,
        "readme_preview": readme,
        "files": files[:150],
    }


def search_repository(repo_path: str | Path, query: str, max_hits: int = 30) -> List[Dict[str, Any]]:
    root = Path(repo_path).resolve()
    q = (query or "").lower().strip()
    if not q:
        return []
    hits: List[Dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS]
        for fn in filenames:
            fp = Path(dirpath) / fn
            if fp.suffix.lower() not in EXT_LANG and fp.suffix.lower() not in {".txt", ".toml", ".yaml", ".yml"}:
                continue
            try:
                for ln_no, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                    if q in line.lower():
                        hits.append({"file": fp.relative_to(root).as_posix(), "line": ln_no, "text": line.strip()[:160]})
                        if len(hits) >= max_hits:
                            return hits
            except Exception:
                continue
    return hits


def build_patch_diff(repo_path: str | Path, changes: List[Dict[str, str]]) -> Dict[str, Any]:
    """Generate unified diff preview for proposed multi-file changes without modifying disk yet."""
    root = Path(repo_path).resolve()
    diffs: List[str] = []
    validated: List[Dict[str, str]] = []
    for ch in changes:
        rel = ch["path"].replace("\\", "/").lstrip("/")
        target = ensure_within_root(root / rel, root)
        new_content = ch["content"]
        old_content = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
        diff = list(
            difflib.unified_diff(
                old_content.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        diffs.append("".join(diff) if diff else f"(no changes in {rel})")
        validated.append({"path": rel, "content": new_content, "existed": str(target.exists())})
    return {"root": str(root), "changes": validated, "unified_diff": "\n".join(diffs)}


def apply_patch_with_backup(
    repo_path: str | Path,
    patch: Dict[str, Any],
    user_approved: bool = False,
) -> Dict[str, Any]:
    """Apply multi-file patch ONLY after explicit approval, saving recoverable backups first."""
    if not user_approved:
        raise PermissionError("Refused to patch repository without explicit user approval.")
    root = Path(repo_path).resolve()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bk_dir = BACKUPS_DIR / f"repo_patch_{root.name}_{ts}"
    bk_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    for ch in patch.get("changes") or []:
        target = ensure_within_root(root / ch["path"], root)
        existed = target.exists()
        if existed:
            bk_file = bk_dir / ch["path"]
            bk_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, bk_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(ch["content"], encoding="utf-8")
        manifest.append({"path": ch["path"], "existed": existed})

    (bk_dir / "_patch_manifest.json").write_text(json.dumps({"root": str(root), "files": manifest}, indent=2), encoding="utf-8")
    return {"ok": True, "backup_dir": str(bk_dir), "modified_count": len(manifest)}


def rollback_patch(backup_dir: str | Path) -> Dict[str, Any]:
    bk = Path(backup_dir).resolve()
    manifest = json.loads((bk / "_patch_manifest.json").read_text(encoding="utf-8"))
    root = Path(manifest["root"]).resolve()
    restored = 0
    removed = 0
    for item in manifest["files"]:
        target = ensure_within_root(root / item["path"], root)
        if item["existed"]:
            shutil.copy2(bk / item["path"], target)
            restored += 1
        elif target.exists():
            target.unlink()
            removed += 1
    return {"ok": True, "restored": restored, "removed_new_files": removed}


def run_repo_tests(repo_path: str | Path, user_approved: bool = False, timeout_sec: int = 45) -> Dict[str, Any]:
    """Run Python unittest discovery inside an approved repository with timeout & clean env."""
    if not user_approved:
        raise PermissionError("Running repository tests requires explicit user approval.")
    root = Path(repo_path).resolve()
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "TEMP": str(TEMP_DIR),
        "TMP": str(TEMP_DIR),
        "PYTHONUTF8": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-v"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def get_git_diff(repo_path: str | Path) -> str:
    git = shutil.which("git") or (r"E:\tools\git\cmd\git.exe" if Path(r"E:\tools\git\cmd\git.exe").exists() else None)
    if not git:
        return "git not found."
    proc = subprocess.run([git, "diff"], cwd=str(Path(repo_path).resolve()), capture_output=True, text=True, timeout=10)
    return proc.stdout or proc.stderr or "(no uncommitted git diff)"
