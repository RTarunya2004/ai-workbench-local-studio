"""Centralized Tool Authorization Broker (deny-by-default, schema validation, path/reparse guard, rate limit)."""

from __future__ import annotations

import os
import stat
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from app.config import WORKSPACE_ROOT, ensure_within_root
from app.core.security import ApprovalLevel, PermissionManager, redact_secrets
from app.storage import WorkbenchDB

SENSITIVE_DIR_MARKERS = (
    r"\windows",
    r"\program files",
    r"\program files (x86)",
    r"\programdata",
    r"\.ssh",
    r"\.gnupg",
    r"\.aws",
    r"\.azure",
    r"\appdata\local\google\chrome",
    r"\appdata\roaming\mozilla",
    r"\appdata\local\microsoft\credentials",
)

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400


def is_reparse_or_symlink(path: Path) -> bool:
    """Detect symlinks, junctions, and Windows reparse points to prevent workspace escape."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)
    except FileNotFoundError:
        return False
    except Exception:
        return False


def validate_safe_file_path(
    target_path: str | Path,
    allowed_root: Path = WORKSPACE_ROOT,
    max_file_bytes: int = 50 * 1024 * 1024,
) -> Path:
    """Canonical path check + workspace root jail + reparse-point block + sensitive Windows denylist."""
    raw = Path(target_path)
    low_raw = str(raw).lower()
    for marker in SENSITIVE_DIR_MARKERS:
        if marker in low_raw:
            raise PermissionError(f"Blocked access to sensitive system/credential directory: '{marker}'.")

    # Walk existing ancestors to reject junctions/symlinks inside the path
    cur = raw.absolute()
    for cand in [cur] + list(cur.parents):
        if cand.exists() and is_reparse_or_symlink(cand):
            raise PermissionError(f"Blocked symlink/reparse point in path: '{cand}'.")

    resolved = ensure_within_root(raw, root=allowed_root)
    low_res = str(resolved).lower()
    for marker in SENSITIVE_DIR_MARKERS:
        if marker in low_res:
            raise PermissionError(f"Blocked resolved path inside sensitive location: '{marker}'.")

    if resolved.exists() and resolved.is_file() and resolved.stat().st_size > max_file_bytes:
        raise ValueError(f"File exceeds size limit ({max_file_bytes // (1024*1024)} MB).")
    return resolved


def atomic_write_text(path: Path, content: str, allowed_root: Path = WORKSPACE_ROOT) -> Path:
    """Write safely via temp sibling + atomic replace inside approved workspace."""
    safe = validate_safe_file_path(path, allowed_root=allowed_root)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_suffix(safe.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(safe)
    return safe


class ToolAuthorizationBroker:
    """Deterministic security gate every tool invocation must pass (OWASP AI Agent Security)."""

    def __init__(self, db: WorkbenchDB, permissions: PermissionManager, max_calls_per_minute: int = 40) -> None:
        self.db = db
        self.permissions = permissions
        self.max_calls_per_minute = max(5, int(max_calls_per_minute))
        self._call_times: Deque[float] = deque()
        self._task_call_counts: Dict[str, int] = {}
        self.max_calls_per_task = 20

    def authorize(
        self,
        *,
        tool_name: str,
        declared_tools: Dict[str, Any],
        args: Dict[str, Any],
        task_id: str = "",
        user_approved: bool = False,
        allowed_params: Optional[Dict[str, type]] = None,
    ) -> Tuple[bool, str]:
        now = time.monotonic()
        # 1. Rate limiting (DoS / runaway loop prevention)
        while self._call_times and (now - self._call_times[0]) > 60.0:
            self._call_times.popleft()
        if len(self._call_times) >= self.max_calls_per_minute:
            msg = f"Rate limit exceeded ({self.max_calls_per_minute} tool calls/min). Possible runaway loop."
            self.db.log_audit("WARNING", "broker", msg, {"tool": tool_name, "task_id": task_id})
            return False, msg
        if task_id:
            cnt = self._task_call_counts.get(task_id, 0) + 1
            if cnt > self.max_calls_per_task:
                msg = f"Task call budget exceeded (>{self.max_calls_per_task} calls in '{task_id}')."
                self.db.log_audit("WARNING", "broker", msg, {"tool": tool_name})
                return False, msg
            self._task_call_counts[task_id] = cnt
        self._call_times.append(now)

        # 2. Deny-by-default tool identity check
        if tool_name not in declared_tools:
            msg = f"DENY (unknown tool): '{tool_name}' is not in the authorized tool registry."
            self.db.log_audit("WARNING", "broker", msg, {"task_id": task_id})
            return False, msg

        tool = declared_tools[tool_name]

        # 3. Block self-modification of security policy
        if any(k in tool_name.lower() for k in ("permission", "policy", "security", "broker", "secret")):
            msg = f"DENY (privilege escalation): model cannot invoke '{tool_name}'."
            self.db.log_audit("CRITICAL", "broker", msg, {"task_id": task_id})
            return False, msg

        # 4. Strict parameter validation (reject undeclared params when schema provided)
        if not isinstance(args, dict):
            return False, "DENY (invalid schema): tool arguments must be a JSON object."
        if allowed_params is not None:
            extra = set(args.keys()) - set(allowed_params.keys())
            if extra:
                msg = f"DENY (undeclared params): {sorted(extra)} not allowed for '{tool_name}'."
                self.db.log_audit("WARNING", "broker", msg, {"tool": tool_name})
                return False, msg
            for k, expected_t in allowed_params.items():
                if k in args and not isinstance(args[k], expected_t):
                    return False, f"DENY (type error): param '{k}' expected {expected_t.__name__}."

        # 5. Path safety check for any path-like arguments
        for pk in ("path", "relative_path", "file_path", "source_path", "out_dir"):
            if pk in args and isinstance(args[pk], str) and args[pk].strip():
                val = args[pk].strip()
                if ".." in Path(val.replace("\\", "/")).parts:
                    msg = f"DENY (path traversal): '..' forbidden in '{pk}'."
                    self.db.log_audit("CRITICAL", "broker", msg, {"tool": tool_name, "value": redact_secrets(val)})
                    return False, msg
                low = val.lower()
                if any(m in low for m in SENSITIVE_DIR_MARKERS):
                    msg = f"DENY (sensitive path): access to '{redact_secrets(val)}' blocked."
                    self.db.log_audit("CRITICAL", "broker", msg, {"tool": tool_name})
                    return False, msg

        # 6. Level 1-5 permission policy check
        ok, reason = self.permissions.check(
            tool_name,
            tool.approval_level,
            user_approved=user_approved,
            details={"task_id": task_id},
        )
        return ok, reason
