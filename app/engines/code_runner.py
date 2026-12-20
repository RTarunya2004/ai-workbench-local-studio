"""Approval-gated sandboxed code execution helper (never runs automatically)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

from app.config import CODE_DIR, GENERATED_ROOT, TEMP_DIR, configure_runtime_env, ensure_within_root, find_tool_binary

BLOCKED_PATTERNS = [
    r"\bformat\s+[a-z]:",
    r"\bremove-item\b.*-recurse",
    r"\brm\s+-rf\b",
    r"\brmdir\s+/s\b",
    r"\bdel\s+/[fsq]",
    r"\breg\s+(delete|add)\b",
    r"\bshutdown\b",
    r"\brestart-computer\b",
    r"\bdiskpart\b",
    r"\bmklink\b",
    r"\bnet\s+user\b",
]


def check_code_safety(code: str) -> Optional[str]:
    low = (code or "").lower()
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, low, flags=re.IGNORECASE):
            return f"Blocked potentially destructive command matching safety rule: {pat}"
    return None


def _safe_env() -> Dict[str, str]:
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        "PATH": os.environ.get("PATH", ""),
        "PATHEXT": os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"),
        "TEMP": str(TEMP_DIR),
        "TMP": str(TEMP_DIR),
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
    }
    return env


def run_approved_code(
    code: str,
    language: str,
    workspace_dir: Optional[Path] = None,
    user_approved: bool = False,
    timeout_sec: int = 30,
) -> Dict[str, object]:
    """Execute user-approved code strictly inside an approved workspace folder."""
    if not user_approved:
        raise PermissionError(
            "Execution refused: explicit user approval is required before running generated code."
        )
    safety_err = check_code_safety(code)
    if safety_err:
        return {"ok": False, "exit_code": -1, "stdout": "", "stderr": safety_err}

    target_dir = ensure_within_root(Path(workspace_dir or CODE_DIR), root=GENERATED_ROOT)
    target_dir.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    lang = (language or "python").strip().lower()
    env = _safe_env()

    if lang in {"python", "py"}:
        script = target_dir / "_approved_run_tmp.py"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=str(target_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "script_path": str(script),
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -2, "stdout": "", "stderr": f"Timed out after {timeout_sec}s."}
        finally:
            script.unlink(missing_ok=True)

    if lang in {"c", "cpp", "c++"}:
        configure_runtime_env()
        cc_name = "g++.exe" if lang != "c" else "gcc.exe"
        compiler_path = find_tool_binary(cc_name, "winlibs")
        compiler = str(compiler_path) if compiler_path else shutil.which("g++" if lang != "c" else "gcc")
        if not compiler:
            return {
                "ok": False,
                "exit_code": -1,
                "stdout": "",
                "stderr": f"No local {'g++' if lang != 'c' else 'gcc'} compiler found on PATH or D:\\AI_Hub\\tools\\apps\\winlibs.",
            }
        # Ensure WinLibs DLL directory is on subprocess PATH so compiled executables run smoothly
        if compiler_path:
            env["PATH"] = str(compiler_path.parent) + ";" + env["PATH"]
        ext = ".cpp" if lang != "c" else ".c"
        src = target_dir / f"_approved_run_tmp{ext}"
        exe = target_dir / "_approved_run_tmp.exe"
        src.write_text(code, encoding="utf-8")
        try:
            comp = subprocess.run([compiler, str(src), "-o", str(exe)], cwd=str(target_dir), env=env, capture_output=True, text=True, timeout=timeout_sec)
            if comp.returncode != 0:
                return {"ok": False, "exit_code": comp.returncode, "stdout": comp.stdout, "stderr": comp.stderr}
            runp = subprocess.run([str(exe)], cwd=str(target_dir), env=env, capture_output=True, text=True, timeout=timeout_sec)
            return {"ok": runp.returncode == 0, "exit_code": runp.returncode, "stdout": runp.stdout, "stderr": runp.stderr}
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -2, "stdout": "", "stderr": f"Timed out after {timeout_sec}s."}
        finally:
            src.unlink(missing_ok=True)
            exe.unlink(missing_ok=True)

    if lang in {"powershell", "ps1"}:
        script = target_dir / "_approved_run_tmp.ps1"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                cwd=str(target_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -2, "stdout": "", "stderr": f"Timed out after {timeout_sec}s."}
        finally:
            script.unlink(missing_ok=True)

    if lang in {"javascript", "js", "node"}:
        node = shutil.which("node")
        if not node:
            return {"ok": False, "exit_code": -1, "stdout": "", "stderr": "Node.js not found on PATH."}
        script = target_dir / "_approved_run_tmp.js"
        script.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run([node, str(script)], cwd=str(target_dir), env=env, capture_output=True, text=True, timeout=timeout_sec)
            return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -2, "stdout": "", "stderr": f"Timed out after {timeout_sec}s."}
        finally:
            script.unlink(missing_ok=True)

    return {
        "ok": False,
        "exit_code": -1,
        "stdout": "",
        "stderr": f"Direct execution for '{language}' is not enabled. Save the file and open it in its appropriate tool.",
    }
