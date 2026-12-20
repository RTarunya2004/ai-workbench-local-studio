"""Dedicated Model Lifecycle Manager: single-model-at-a-time policy, health, routing, GPU/RAM checks."""

from __future__ import annotations

from typing import Any, Dict, List

from app.config import Settings, start_ollama_server
from app.core.performance import get_system_snapshot, recommend_adaptive_profile
from app.ollama_client import OllamaClient, OllamaError


class ModelLifecycleManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def probe_status(self) -> Dict[str, Any]:
        """Full non-GUI snapshot of Ollama health, installed/running models, and hardware pressure."""
        client = OllamaClient(self.settings)
        h = client.health()
        snap = get_system_snapshot(include_gpu=True)
        adaptive = recommend_adaptive_profile(self.settings, snap)
        result: Dict[str, Any] = {
            "online": h["online"],
            "version": h["version"],
            "error": h["error"],
            "models": [],
            "model_names": [],
            "running": [],
            "system": snap,
            "adaptive": adaptive,
            "embedding_models": [],
        }
        if h["online"]:
            try:
                models = client.list_models()
                names = [m.get("name", "") for m in models]
                emb = [n for n in names if "embed" in n.lower() or "bge" in n.lower() or "minilm" in n.lower()]
                result["models"] = models
                result["model_names"] = names
                result["running"] = client.list_running()
                result["embedding_models"] = emb
            except OllamaError as exc:
                result["error"] = str(exc)
        return result

    def route_model(self, task_kind: str, override: str | None = None) -> str:
        """Route tasks to the appropriate installed local model without loading duplicates."""
        if override and override.strip():
            return override.strip()
        kind = (task_kind or "general").lower()
        if any(k in kind for k in ("code", "debug", "refactor", "test", "patch", "repo", "sql")):
            return self.settings.default_coding_model
        return self.settings.default_general_model

    def ensure_single_loaded(self, target_model: str) -> None:
        """Conservative single-model-at-a-time policy to protect 7.42 GB RAM / 4 GB VRAM."""
        client = OllamaClient(self.settings)
        for m in client.list_running():
            name = m.get("name", "")
            if name and name != target_model:
                client.unload_model(name)

    def safe_unload(self, model: str | None = None) -> bool:
        client = OllamaClient(self.settings)
        if model:
            return client.unload_model(model)
        ok_all = True
        for m in client.list_running():
            name = m.get("name", "")
            if name:
                ok_all = client.unload_model(name) and ok_all
        return ok_all

    def start_local_server(self) -> tuple[bool, str]:
        return start_ollama_server(self.settings)

    def adaptive_num_ctx(self) -> int:
        if not self.settings.adaptive_performance:
            return int(self.settings.num_ctx)
        prof = recommend_adaptive_profile(self.settings)
        return int(prof["num_ctx"])
