"""Formal allowlisted Tool Registry with Approval Levels 1-5 and SQLite audit logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from app.core.security import ApprovalLevel, PermissionManager
from app.storage import WorkbenchDB


@dataclass
class ToolDef:
    name: str
    description: str
    approval_level: ApprovalLevel
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]
    schema_hint: str = ""


class ToolRegistry:
    def __init__(self, db: WorkbenchDB, permissions: PermissionManager) -> None:
        self.db = db
        self.permissions = permissions
        self._tools: Dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool
        self.db.register_tool_meta(tool.name, tool.description, int(tool.approval_level), True)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "approval_level": int(t.approval_level),
                "schema_hint": t.schema_hint,
            }
            for t in sorted(self._tools.values(), key=lambda x: x.name)
        ]

    def get(self, name: str) -> Optional[ToolDef]:
        return self._tools.get(name)

    def invoke(
        self,
        name: str,
        args: Dict[str, Any],
        user_approved: bool = False,
        task_id: str = "",
    ) -> Dict[str, Any]:
        tool = self._tools.get(name)
        if not tool:
            msg = f"Blocked unknown/disallowed tool '{name}'."
            self.db.log_audit("WARNING", "tool", msg, {"args": str(args)[:200]})
            self.db.log_tool_execution(name, 5, False, "BLOCKED", str(args)[:200], msg, 0.0, task_id)
            return {"ok": False, "details": msg, "blocked": True}

        allowed, reason = self.permissions.check(name, tool.approval_level, user_approved=user_approved, details={"task_id": task_id})
        if not allowed:
            self.db.log_tool_execution(name, int(tool.approval_level), False, "DENIED", str(args)[:200], reason, 0.0, task_id)
            return {"ok": False, "details": reason, "needs_approval": True, "approval_level": int(tool.approval_level)}

        t0 = time.perf_counter()
        try:
            res = tool.handler(args)
            ms = (time.perf_counter() - t0) * 1000.0
            status = "OK" if res.get("ok", True) else "FAILED"
            self.db.log_tool_execution(name, int(tool.approval_level), True, status, str(args)[:200], str(res.get("details", ""))[:200], ms, task_id)
            return res
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            self.db.log_tool_execution(name, int(tool.approval_level), True, "ERROR", str(args)[:200], str(exc)[:200], ms, task_id)
            return {"ok": False, "details": str(exc)}
