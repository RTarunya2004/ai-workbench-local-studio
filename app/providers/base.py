"""Abstract ModelProvider & EmbeddingProvider contracts (versioned schema v1.0)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterator, List, Optional

PROVIDER_SCHEMA_VERSION = "1.0"


class CapabilityStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNKNOWN = "UNKNOWN"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"


@dataclass
class ModelProfile:
    model_id: str
    model_name: str
    provider: str = "ollama"
    model_family: str = ""
    parameter_size: str = ""
    quantization: str = ""
    download_size_gb: float = 0.0
    context_window: int = 4096
    configured_context_length: int = 4096
    input_modalities: List[str] = field(default_factory=lambda: ["text"])
    output_modalities: List[str] = field(default_factory=lambda: ["text"])
    tool_calling: str = CapabilityStatus.PENDING_VERIFICATION.value
    thinking: str = CapabilityStatus.PENDING_VERIFICATION.value
    structured_output: str = CapabilityStatus.PENDING_VERIFICATION.value
    vision: str = CapabilityStatus.PENDING_VERIFICATION.value
    audio: str = CapabilityStatus.UNKNOWN.value
    embedding_capable: str = CapabilityStatus.UNSUPPORTED.value
    preferred_tasks: List[str] = field(default_factory=lambda: ["general"])
    estimated_ram_gb: float = 0.0
    estimated_vram_gb: float = 0.0
    is_cloud: bool = False
    is_installed: bool = False
    verification_status: str = CapabilityStatus.PENDING_VERIFICATION.value
    license_info: str = "Unknown — verify model card"
    tested_tps: float = 0.0
    tested_ttft_ms: float = 0.0
    embedding_dim: int = 0
    schema_version: str = PROVIDER_SCHEMA_VERSION
    source_url: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelProvider(ABC):
    """Stable contract implemented by every local model server adapter."""

    provider_id: str = "base"
    display_name: str = "Base Provider"
    is_active: bool = False
    is_local: bool = True
    schema_version: str = PROVIDER_SCHEMA_VERSION

    @abstractmethod
    def health_check(self) -> Dict[str, Any]: ...

    @abstractmethod
    def list_models(self) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def inspect_model(self, model_id: str) -> Dict[str, Any]: ...

    @abstractmethod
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
    ) -> Dict[str, Any]: ...

    @abstractmethod
    def chat_stream(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        *,
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Dict[str, Any]]: ...

    @abstractmethod
    def generate(
        self,
        model_id: str,
        prompt: str,
        *,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        temperature: float = 0.3,
    ) -> Dict[str, Any]: ...

    @abstractmethod
    def structured_output(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        *,
        num_ctx: Optional[int] = None,
    ) -> Dict[str, Any]: ...

    @abstractmethod
    def tool_call(
        self,
        model_id: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        num_ctx: Optional[int] = None,
    ) -> Dict[str, Any]: ...

    @abstractmethod
    def generate_embeddings(self, model_id: str, texts: List[str]) -> List[List[float]]: ...

    @abstractmethod
    def cancel_generation(self) -> None: ...

    @abstractmethod
    def unload_model(self, model_id: str) -> bool: ...

    @abstractmethod
    def get_model_metadata(self, model_id: str) -> Dict[str, Any]: ...

    @abstractmethod
    def get_supported_capabilities(self, model_id: str) -> Dict[str, str]: ...


class EmbeddingProvider(ABC):
    """Independent embedding contract (never mixed with chat inference routing)."""

    provider_id: str = "base_embed"
    model_name: str = ""
    dimension: int = 0
    schema_version: str = PROVIDER_SCHEMA_VERSION

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]: ...

    def embed_batch(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        out: List[List[float]] = []
        bs = max(1, int(batch_size))
        for i in range(0, len(texts), bs):
            out.extend(self.embed(texts[i : i + bs]))
        return out

    def embed_query(self, query: str) -> List[float]:
        vecs = self.embed([query])
        return vecs[0] if vecs else []

    def validate_dimension(self, vec: List[float]) -> bool:
        return self.dimension > 0 and len(vec) == self.dimension

    @staticmethod
    def normalize(vec: List[float]) -> List[float]:
        import math
        n = math.sqrt(sum(v * v for v in vec))
        return [v / n for v in vec] if n > 0 else list(vec)


class ProviderRegistry:
    """Extensible registry allowing future local providers without changing UI/RAG/Agent code."""

    def __init__(self) -> None:
        self._providers: Dict[str, ModelProvider] = {}
        self._active_id: str = ""

    def register(self, provider: ModelProvider, make_active: bool = False) -> None:
        self._providers[provider.provider_id] = provider
        if make_active or not self._active_id:
            if provider.is_active:
                self._active_id = provider.provider_id

    def get(self, provider_id: Optional[str] = None) -> ModelProvider:
        pid = provider_id or self._active_id
        if pid not in self._providers:
            raise KeyError(f"Provider '{pid}' is not registered.")
        return self._providers[pid]

    def list_providers(self) -> List[Dict[str, Any]]:
        return [
            {
                "provider_id": p.provider_id,
                "display_name": p.display_name,
                "is_active": p.is_active,
                "is_local": p.is_local,
                "schema_version": p.schema_version,
            }
            for p in self._providers.values()
        ]
