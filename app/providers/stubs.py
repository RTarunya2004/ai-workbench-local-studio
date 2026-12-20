"""Extension-ready inactive provider adapters (llama.cpp, LM Studio, LocalAI)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional

from app.providers.base import CapabilityStatus, ModelProvider


class _InactiveLocalServerStub(ModelProvider):
    is_active = False
    is_local = True
    _reason = "Adapter registered as future extension interface; not activated or verified yet."

    def health_check(self) -> Dict[str, Any]:
        return {"online": False, "version": "", "error": self._reason}

    def list_models(self) -> List[Dict[str, Any]]:
        return []

    def inspect_model(self, model_id: str) -> Dict[str, Any]:
        return {"installed": False, "error": self._reason}

    def chat(self, model_id: str, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(self._reason)

    def chat_stream(self, model_id: str, messages: List[Dict[str, Any]], **kwargs) -> Iterator[Dict[str, Any]]:
        raise NotImplementedError(self._reason)

    def generate(self, model_id: str, prompt: str, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(self._reason)

    def structured_output(self, model_id: str, system_prompt: str, user_prompt: str, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(self._reason)

    def tool_call(self, model_id: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        raise NotImplementedError(self._reason)

    def generate_embeddings(self, model_id: str, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError(self._reason)

    def cancel_generation(self) -> None:
        return None

    def unload_model(self, model_id: str) -> bool:
        return False

    def get_model_metadata(self, model_id: str) -> Dict[str, Any]:
        return {"model_id": model_id, "provider": self.provider_id, "active": False}

    def get_supported_capabilities(self, model_id: str) -> Dict[str, str]:
        return {"status": CapabilityStatus.UNKNOWN.value}


class LlamaCppProvider(_InactiveLocalServerStub):
    provider_id = "llama_cpp"
    display_name = "llama.cpp Server (Extension — Inactive)"


class LMStudioProvider(_InactiveLocalServerStub):
    provider_id = "lm_studio"
    display_name = "LM Studio Local Server (Extension — Inactive)"


class LocalAIProvider(_InactiveLocalServerStub):
    provider_id = "local_ai"
    display_name = "LocalAI Server (Extension — Inactive)"
