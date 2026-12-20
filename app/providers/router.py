"""Universal Intelligent Model Router (explains selection & avoids unnecessary model swaps)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.config import Settings
from app.core.performance import get_system_snapshot
from app.providers.base import CapabilityStatus, ModelProfile
from app.providers.registry import ModelRegistry


class IntelligentModelRouter:
    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self.settings = settings
        self.registry = registry

    def select(
        self,
        task_category: str,
        *,
        required_capabilities: Optional[List[str]] = None,
        manual_override: Optional[str] = None,
        currently_loaded: Optional[List[str]] = None,
        prefer_speed: bool = False,
    ) -> Dict[str, Any]:
        req_caps = [c.lower() for c in (required_capabilities or [])]
        cat = (task_category or "general").lower().strip()
        loaded = list(currently_loaded or [])
        snap = get_system_snapshot(include_gpu=False)
        ram_free = float(snap.get("ram_free_gb", 2.0))

        # 1. Dedicated embedding routing (never routes chat to embedding models or vice versa!)
        if cat == "embeddings" or "embedding" in req_caps:
            target = self.settings.embedding_model or "nomic-embed-text:latest"
            emb_models = [p for p in self.registry.list_all(installed_only=True) if not p.is_cloud and (p.embedding_capable in {CapabilityStatus.SUPPORTED.value, CapabilityStatus.PENDING_VERIFICATION.value} or "embed" in p.model_id.lower())]
            chosen = next((p.model_id for p in emb_models if target.split(":")[0] in p.model_id), emb_models[0].model_id if emb_models else "local:hashed_subword_v1")
            return {"model_id": chosen, "reason": f"Embedding task routed exclusively to dedicated embedding model '{chosen}'.", "swap_needed": False}

        # 2. Manual user override (still blocks cloud variants in offline mode!)
        if manual_override and manual_override.strip():
            prof = self.registry.get(manual_override.strip())
            if prof and prof.is_cloud and self.settings.offline_mode:
                return {"model_id": self.settings.default_general_model, "reason": f"Blocked cloud tag '{manual_override}' in Offline Mode; fell back to '{self.settings.default_general_model}'."}
            return {"model_id": manual_override.strip(), "reason": f"User manually selected '{manual_override.strip()}'.", "swap_needed": manual_override.strip() not in loaded}

        # 3. Filter local, installed, non-cloud, non-embedding chat candidates
        candidates = [
            p for p in self.registry.list_all(installed_only=True)
            if not p.is_cloud
            and p.output_modalities != ["embedding"]
            and "embed" not in p.model_id.lower()
        ]
        if not candidates:
            return {"model_id": self.settings.default_general_model, "reason": "No installed local models detected; using configured fallback."}

        # 4. Score candidates by capability match, task preference, RAM safety, loaded reuse, and speed
        scored = []
        for p in candidates:
            score = 0.0
            reasons = []

            if "vision" in req_caps or cat == "vision":
                if p.vision == CapabilityStatus.SUPPORTED.value or "image" in p.input_modalities:
                    score += 3.0
                    reasons.append("vision-capable")
                else:
                    score -= 4.0
            if "tools" in req_caps:
                if p.tool_calling == CapabilityStatus.SUPPORTED.value:
                    score += 2.5
                    reasons.append("verified native tool-calling")
                elif p.tool_calling == CapabilityStatus.UNSUPPORTED.value:
                    score -= 2.0
            if cat in {"coding", "code", "debug", "refactor", "patch"} and ("coding" in p.preferred_tasks or p.model_id == self.settings.default_coding_model):
                score += 2.5
                reasons.append("coding specialist")
            elif cat in {"reasoning", "math", "research"} and ("reasoning" in p.preferred_tasks or "gemma4" in p.model_family or "deepseek" in p.model_family):
                score += 2.0
                reasons.append("reasoning preferred")
            elif cat == "general" and p.model_id == self.settings.default_general_model:
                score += 2.0
                reasons.append("configured general default")

            # Avoid unnecessary model swap during active sessions
            if p.model_id in loaded:
                score += 0.9
                reasons.append("already loaded (avoids swap)")

            # Hardware headroom penalty on memory pressure
            if ram_free < 1.3 and p.estimated_ram_gb > 3.5:
                score -= 1.2
                reasons.append("RAM pressure penalty")
            if prefer_speed and p.tested_tps > 0:
                score += min(2.0, p.tested_tps / 30.0)
                reasons.append(f"{p.tested_tps:.0f} tok/s")

            scored.append((score, p, reasons))

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best, why = scored[0]
        return {
            "model_id": best.model_id,
            "score": round(best_score, 2),
            "reason": f"Selected '{best.model_id}' for '{cat}': {', '.join(why) or 'best available local fit'}.",
            "swap_needed": bool(loaded and best.model_id not in loaded),
            "memory_warning": (best.estimated_ram_gb > snap["ram_total_gb"] * 0.85),
        }
