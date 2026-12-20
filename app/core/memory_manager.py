"""Four-tier Memory Architecture: Conversation, User, Project, and Procedural memory."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.core.context_manager import estimate_tokens, summarize_older_messages
from app.storage import WorkbenchDB

MEMORY_TYPES = ("conversation", "user", "project", "procedural")


class MemoryManager:
    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db

    def add(self, memory_type: str, content: str, scope_id: str = "global", source: str = "user") -> int:
        mt = memory_type.lower().strip()
        if mt not in MEMORY_TYPES:
            raise ValueError(f"Unknown memory type '{mt}'. Expected one of {MEMORY_TYPES}.")
        return self.db.add_memory(mt, content, scope_id=scope_id, source=source)

    def list_all(self, memory_type: Optional[str] = None, scope_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.db.list_memories(memory_type=memory_type, scope_id=scope_id)

    def edit(self, mem_id: int, new_content: str) -> None:
        self.db.update_memory(mem_id, new_content)

    def delete(self, mem_id: int) -> None:
        self.db.delete_memory(mem_id)

    def retrieve_relevant(self, query: str, scope_id: str = "global", limit: int = 5) -> List[Dict[str, Any]]:
        """Keyword-scored selective retrieval so irrelevant memories do not bloat prompts."""
        q_tokens = {t for t in re.findall(r"[a-z0-9_]+", (query or "").lower()) if len(t) > 2}
        candidates = self.db.list_memories(scope_id=scope_id)
        scored: List[tuple[float, Dict[str, Any]]] = []
        for m in candidates:
            # Always keep short explicit user preferences at baseline weight
            base = 0.4 if m["memory_type"] == "user" else (0.2 if m["memory_type"] == "project" else 0.1)
            if q_tokens:
                m_tokens = set(re.findall(r"[a-z0-9_]+", m["content"].lower()))
                overlap = len(q_tokens & m_tokens) / max(1, len(q_tokens))
            else:
                overlap = 0.0
            score = base + overlap
            if score >= 0.35 or m["memory_type"] == "user":
                scored.append((score, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _s, m in scored[:limit]]

    def format_for_prompt(self, query: str, scope_id: str = "global", limit: int = 5) -> str:
        items = self.retrieve_relevant(query, scope_id=scope_id, limit=limit)
        if not items:
            return ""
        lines = ["Relevant local memory (user-editable):"]
        seen = set()
        for it in items:
            key = it["content"].strip().lower()
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- [{it['memory_type']} / {it['scope_id']}] {it['content']}")
        return "\n".join(lines)

    def build_context_window(
        self,
        messages: List[Dict[str, Any]],
        history_limit: int = 6,
        max_history_tokens: int = 900,
    ) -> tuple[str, List[Dict[str, str]]]:
        """Keep recent window + compact older messages into a summary, removing exact duplicates."""
        if not messages:
            return "", []
        deduped: List[Dict[str, str]] = []
        last_sig = None
        for m in messages:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            sig = (role, content.strip().lower())
            if sig == last_sig:
                continue
            last_sig = sig
            deduped.append({"role": role, "content": content})

        lim = max(2, int(history_limit))
        recent = deduped[-lim:]
        older = deduped[:-lim]

        # Trim oldest from recent if still exceeding token budget (move them into summary)
        while len(recent) > 2 and sum(estimate_tokens(m["content"]) for m in recent) > max_history_tokens:
            older.append(recent.pop(0))

        summary = summarize_older_messages(older, max_chars=750) if older else ""
        return summary, recent
