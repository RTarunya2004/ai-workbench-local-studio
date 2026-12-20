"""Formal allowlisted Tool Registry with Approval Levels 1-5 and SQLite audit logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from app.core.auth_broker import ToolAuthorizationBroker
from app.core.security import ApprovalLevel, PermissionManager
from app.storage import WorkbenchDB


@dataclass
class ToolDef:
    name: str
    description: str
    approval_level: ApprovalLevel
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]
    schema_hint: str = ""
    allowed_params: Optional[Dict[str, type]] = None


class ToolRegistry:
    def __init__(self, db: WorkbenchDB, permissions: PermissionManager) -> None:
        self.db = db
        self.permissions = permissions
        self.broker = ToolAuthorizationBroker(db, permissions)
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
        tool_def = self._tools.get(name)
        allowed, reason = self.broker.authorize(
            tool_name=name,
            declared_tools=self._tools,
            args=args,
            task_id=task_id,
            user_approved=user_approved,
            allowed_params=tool_def.allowed_params if tool_def else None,
        )
        if not allowed:
            is_unknown_or_priv = (tool_def is None) or ("privilege escalation" in reason.lower()) or ("path traversal" in reason.lower()) or ("sensitive path" in reason.lower())
            self.db.log_tool_execution(name, int(tool_def.approval_level) if tool_def else 5, False, "BLOCKED" if is_unknown_or_priv else "DENIED", str(args)[:200], reason, 0.0, task_id)
            return {"ok": False, "details": reason, "blocked": is_unknown_or_priv, "needs_approval": not is_unknown_or_priv}

        t0 = time.perf_counter()
        try:
            res = tool_def.handler(args)
            ms = (time.perf_counter() - t0) * 1000.0
            status = "OK" if res.get("ok", True) else "FAILED"
            self.db.log_tool_execution(name, int(tool_def.approval_level), True, status, str(args)[:200], str(res.get("details", ""))[:200], ms, task_id)
            return res
        except Exception as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            self.db.log_tool_execution(name, int(tool_def.approval_level), True, "ERROR", str(args)[:200], str(exc)[:200], ms, task_id)
            return {"ok": False, "details": str(exc)}
