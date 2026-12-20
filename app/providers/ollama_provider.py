"""OllamaProvider (ModelProvider) + OllamaEmbeddingProvider + LocalHashEmbeddingProvider."""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter
from typing import Any, Callable, Dict, Iterator, List, Optional

import httpx
import numpy as np

from app.config import Settings
from app.ollama_client import OllamaClient, OllamaError
from app.providers.base import CapabilityStatus, EmbeddingProvider, ModelProvider


class OllamaProvider(ModelProvider):
    provider_id = "ollama"
    display_name = "Ollama Local Server (localhost:11434)"
    is_active = True
    is_local = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = OllamaClient(settings)
        self._cancel_event = threading.Event()

    def health_check(self) -> Dict[str, Any]:
        return self.client.health()

    def list_models(self) -> List[Dict[str, Any]]:
        return self.client.list_models()

    def list_running(self) -> List[Dict[str, Any]]:
        return self.client.list_running()

    def inspect_model(self, model_id: str) -> Dict[str, Any]:
        try:
            with httpx.Client(timeout=6.0, trust_env=False) as hc:
                resp = hc.post(f"{self.client.base_url}/api/show", json={"name": model_id})
                if resp.status_code == 404:
                    return {"installed": False, "error": f"Model '{model_id}' not installed."}
                resp.raise_for_status()
                data = resp.json()
                data["installed"] = True
                return data
        except Exception as exc:
            return {"installed": False, "error": str(exc)}

    def get_model_metadata(self, model_id: str) -> Dict[str, Any]:
        raw = self.inspect_model(model_id)
        if not raw.get("installed"):
            return raw
        info = raw.get("model_info") or {}
        details = raw.get("details") or {}
        caps = list(raw.get("capabilities") or [])
        ctx_len = 0
        for k, v in info.items():
            if k.endswith(".context_length") and isinstance(v, (int, float)):
                ctx_len = max(ctx_len, int(v))
        return {
            "model_id": model_id,
            "provider": self.provider_id,
            "family": details.get("family", ""),
            "parameter_size": details.get("parameter_size", ""),
            "quantization": details.get("quantization_level", ""),
            "context_window": ctx_len or self.client.get_model_context_length(model_id),
            "declared_capabilities": caps,
            "license": (raw.get("license") or "")[:300],
            "template_present": bool(raw.get("template")),
        }

    def get_supported_capabilities(self, model_id: str) -> Dict[str, str]:
        meta = self.get_model_metadata(model_id)
        caps = [str(c).lower() for c in (meta.get("declared_capabilities") or [])]
        if not caps:
            return {
                "tool_calling": CapabilityStatus.UNKNOWN.value,
                "thinking": CapabilityStatus.UNKNOWN.value,
                "vision": CapabilityStatus.UNKNOWN.value,
                "embedding": CapabilityStatus.UNKNOWN.value,
                "structured_output": CapabilityStatus.PENDING_VERIFICATION.value,
            }
        return {
            "tool_calling": CapabilityStatus.PENDING_VERIFICATION.value if "tools" in caps else CapabilityStatus.UNKNOWN.value,
            "thinking": CapabilityStatus.PENDING_VERIFICATION.value if "thinking" in caps else CapabilityStatus.UNKNOWN.value,
            "vision": CapabilityStatus.PENDING_VERIFICATION.value if "vision" in caps else CapabilityStatus.UNKNOWN.value,
            "embedding": CapabilityStatus.PENDING_VERIFICATION.value if "embedding" in caps else CapabilityStatus.UNSUPPORTED.value,
            "structured_output": CapabilityStatus.PENDING_VERIFICATION.value,
        }

    def chat(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        *,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        temperature: float = 0.35,
        tools: Optional[List[Dict[str, Any]]] = None,
        format_json: bool = False,
    ) -> Dict[str, Any]:
        return self.client.chat(
            model_id, messages, think=think, tools=tools, format_json=format_json,
            num_ctx=num_ctx, num_predict=num_predict, temperature=temperature,
        )

    def chat_stream(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        *,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Dict[str, Any]]:
        self._cancel_event.clear()

        def combined_cancel() -> bool:
            return self._cancel_event.is_set() or (bool(cancel_flag()) if cancel_flag else False)

        yield from self.client.chat_stream_events(
            model_id, messages, think=think, num_ctx=num_ctx, cancel_flag=combined_cancel
        )

    def generate(
        self,
        model_id: str,
        prompt: str,
        *,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        return self.chat(
            model_id,
            [{"role": "user", "content": prompt}],
            think=False,
            num_ctx=num_ctx,
            num_predict=num_predict,
            temperature=temperature,
        )

    def structured_output(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        *,
        num_ctx: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self.client.generate_json_spec(model_id, system_prompt, user_prompt, num_ctx=num_ctx)

    def tool_call(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        num_ctx: Optional[int] = None,
    ) -> Dict[str, Any]:
        return self.chat(model_id, messages, think=False, tools=tools, num_ctx=num_ctx, temperature=0.1)

    def generate_embeddings(self, model_id: str, texts: List[str]) -> List[List[float]]:
        return self.client.embed(model_id, texts)

    def cancel_generation(self) -> None:
        self._cancel_event.set()

    def unload_model(self, model_id: str) -> bool:
        return self.client.unload_model(model_id)

    def pull_model_stream(self, tag: str) -> Iterator[Dict[str, Any]]:
        if ":cloud" in tag.lower() or "-cloud" in tag.lower():
            raise OllamaError("Blocked cloud variant tag — AI Workbench allows local offline models only.")
        yield from self.client.pull_model_stream(tag)


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Dedicated Ollama /api/embed provider with dimension tracking & normalization."""

    provider_id = "ollama_embed"

    def __init__(self, settings: Settings, model_name: str = "nomic-embed-text", expected_dim: int = 0) -> None:
        self.settings = settings
        self.client = OllamaClient(settings)
        self.model_name = model_name
        self.dimension = expected_dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        raw = self.client.embed(self.model_name, texts)
        out = [self.normalize([float(x) for x in v]) for v in raw]
        if out and self.dimension == 0:
            self.dimension = len(out[0])
        for v in out:
            if not self.validate_dimension(v):
                raise ValueError(f"Embedding dimension mismatch for '{self.model_name}': expected {self.dimension}, got {len(v)}.")
        return out


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Zero-download offline deterministic dense subword embedding fallback (384-d)."""

    provider_id = "local_hash"
    model_name = "hashed_subword_v1"
    dimension = 384

    def embed(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            toks = [t for t in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(t) > 1]
            for tok, cnt in Counter(toks).items():
                w = 1.0 + math.log(cnt)
                h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
                vec[h % self.dimension] += (1.0 if ((h >> 17) & 1) == 0 else -1.0) * w
                if len(tok) >= 4:
                    pad = f"<{tok}>"
                    for i in range(len(pad) - 2):
                        th = int.from_bytes(hashlib.blake2b(pad[i : i + 3].encode("utf-8"), digest_size=8).digest(), "little")
                        vec[th % self.dimension] += 0.35 if ((th >> 13) & 1) == 0 else -0.35
            out.append(self.normalize(vec.tolist()))
        return out
