"""Localhost-only Ollama HTTP client with streaming telemetry, Vision, Embeddings, and retry."""

from __future__ import annotations

import base64
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from urllib.parse import urlparse

import httpx

from app.config import ALLOWED_LOCAL_HOSTS, Settings


class OllamaError(RuntimeError):
    """Human-readable Ollama client error."""


def extract_json_object(text: str) -> Dict[str, Any]:
    raw = (text or "").strip()
    if not raw:
        raise OllamaError("Model returned an empty response when JSON was expected.")
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Model returned malformed JSON: {exc}") from exc
    raise OllamaError("Could not find a valid JSON object in the model response.")


class OllamaClient:
    _context_cache: Dict[str, int] = {}

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._enforce_host_policy()

    def get_model_context_length(self, model: str) -> int:
        """Read selected model's maximum context length via Ollama /api/show (cached, conservative fallback)."""
        if model in self._context_cache:
            return self._context_cache[model]
        ctx_len = 4096  # conservative fallback — never assume unlimited
        try:
            with httpx.Client(timeout=4.0, trust_env=False) as client:
                resp = client.post(f"{self.base_url}/api/show", json={"name": model})
                if resp.status_code == 200:
                    data = resp.json()
                    info = data.get("model_info") or {}
                    for k, v in info.items():
                        if k.endswith(".context_length") and isinstance(v, (int, float)) and v >= 512:
                            ctx_len = int(v)
                            break
                    # Check explicit Modelfile PARAMETER num_ctx if lower
                    params = str(data.get("parameters") or "")
                    m = re.search(r"num_ctx\s+(\d+)", params)
                    if m:
                        p_ctx = int(m.group(1))
                        if p_ctx >= 512:
                            ctx_len = min(ctx_len, p_ctx) if ctx_len > p_ctx else p_ctx
        except Exception:
            pass
        self._context_cache[model] = ctx_len
        return ctx_len

    def _enforce_host_policy(self) -> None:
        parsed = urlparse(self.settings.ollama_url)
        host = (parsed.hostname or "").lower()
        if not self.settings.allow_remote_ollama and host not in ALLOWED_LOCAL_HOSTS:
            raise OllamaError(
                f"Privacy guard blocked non-local Ollama URL: {self.settings.ollama_url}"
            )

    @property
    def base_url(self) -> str:
        self._enforce_host_policy()
        return self.settings.ollama_url.rstrip("/")

    def health(self) -> Dict[str, Any]:
        try:
            with httpx.Client(timeout=2.5, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/version")
                resp.raise_for_status()
                return {"online": True, "version": resp.json().get("version", "unknown"), "error": ""}
        except httpx.ConnectError:
            return {"online": False, "version": "", "error": "Ollama server is not running on localhost:11434."}
        except Exception as exc:
            return {"online": False, "version": "", "error": str(exc)}

    def list_models(self) -> List[Dict[str, Any]]:
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                return resp.json().get("models", [])
        except httpx.ConnectError as exc:
            raise OllamaError("Ollama is not running. Click 'Start Ollama' to launch it locally.") from exc
        except Exception as exc:
            raise OllamaError(f"Failed listing local models: {exc}") from exc

    def list_running(self) -> List[Dict[str, Any]]:
        try:
            with httpx.Client(timeout=4.0, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/ps")
                resp.raise_for_status()
                return resp.json().get("models", [])
        except Exception:
            return []

    def is_model_installed(self, tag: str) -> bool:
        try:
            names = {m.get("name", "") for m in self.list_models()}
            return tag in names or (":" not in tag and f"{tag}:latest" in names)
        except OllamaError:
            return False

    def unload_model(self, model: str) -> bool:
        try:
            with httpx.Client(timeout=8.0, trust_env=False) as client:
                resp = client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": model, "keep_alive": 0, "prompt": ""},
                )
                return resp.status_code == 200
        except Exception:
            return False

    def _build_chat_payload(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        stream: bool,
        think: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        format_json: bool = False,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        opts: Dict[str, Any] = {
            "num_ctx": int(num_ctx or self.settings.num_ctx or 4096),
            "temperature": temperature,
        }
        max_out = num_predict if num_predict is not None else getattr(self.settings, "max_output_tokens", None)
        if max_out:
            opts["num_predict"] = int(max_out)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.settings.keep_alive or "5m",
            "options": opts,
        }
        use_think = self.settings.thinking_enabled if think is None else think
        if "qwen3" in model.lower() or "gemma4" in model.lower():
            payload["think"] = bool(use_think)
        if format_json:
            payload["format"] = "json"
        if tools:
            payload["tools"] = tools
        return payload

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        think: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        format_json: bool = False,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        payload = self._build_chat_payload(
            model=model,
            messages=messages,
            stream=False,
            think=think,
            tools=tools,
            format_json=format_json,
            num_ctx=num_ctx,
            num_predict=num_predict,
            temperature=temperature,
        )
        try:
            with httpx.Client(timeout=float(self.settings.request_timeout_sec), trust_env=False) as client:
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code == 404:
                    raise OllamaError(f"Model '{model}' is not installed locally. Open Model Manager to install or switch models.")
                resp.raise_for_status()
                return resp.json()
        except OllamaError:
            raise
        except httpx.TimeoutException as exc:
            raise OllamaError(
                f"Ollama request timed out after {self.settings.request_timeout_sec}s. "
                "Try qwen2.5-coder:3b for faster GPU replies or disable Thinking."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaError("Cannot reach Ollama on localhost:11434. Start Ollama first.") from exc
        except httpx.HTTPStatusError as exc:
            body = exc.response.text[:300]
            if "memory" in body.lower() or "oom" in body.lower():
                raise OllamaError(f"Insufficient RAM/VRAM for '{model}': {body}") from exc
            raise OllamaError(f"Ollama HTTP {exc.response.status_code}: {body}") from exc

    def chat_stream_events(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        think: Optional[bool] = None,
        num_ctx: Optional[int] = None,
        cancel_flag: Optional[Callable[[], bool]] = None,
        max_retries: int = 1,
    ) -> Iterator[Dict[str, Any]]:
        """Yield structured streaming events: status, token, metrics, cancelled, done."""
        payload = self._build_chat_payload(model=model, messages=messages, stream=True, think=think, num_ctx=num_ctx)
        t_start = time.perf_counter()
        first_token_ts: Optional[float] = None
        token_count = 0
        yield {"type": "status", "text": f"Loading '{model}' on localhost..."}

        attempt = 0
        while True:
            try:
                with httpx.Client(timeout=float(self.settings.request_timeout_sec), trust_env=False) as client:
                    with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                        if resp.status_code == 404:
                            raise OllamaError(f"Model '{model}' is not installed locally.")
                        resp.raise_for_status()
                        yield {"type": "status", "text": f"Streaming from '{model}'..."}
                        for line in resp.iter_lines():
                            if cancel_flag and cancel_flag():
                                elapsed = max(0.001, time.perf_counter() - t_start)
                                ttft_ms = ((first_token_ts - t_start) * 1000.0) if first_token_ts else 0.0
                                tps = token_count / max(0.001, (time.perf_counter() - (first_token_ts or t_start)))
                                yield {
                                    "type": "cancelled",
                                    "ttft_ms": round(ttft_ms, 1),
                                    "tps": round(tps, 1),
                                    "tokens": token_count,
                                    "elapsed_s": round(elapsed, 2),
                                }
                                return
                            if not line:
                                continue
                            chunk = json.loads(line)
                            if chunk.get("error"):
                                raise OllamaError(str(chunk["error"]))
                            msg = chunk.get("message") or {}
                            tok = msg.get("content") or ""
                            if tok:
                                now = time.perf_counter()
                                if first_token_ts is None:
                                    first_token_ts = now
                                    yield {"type": "status", "text": f"Generating ({model})..."}
                                token_count += 1
                                yield {"type": "token", "text": tok}
                            if chunk.get("done"):
                                eval_count = int(chunk.get("eval_count") or token_count)
                                eval_dur = float(chunk.get("eval_duration") or 0)
                                load_dur = float(chunk.get("load_duration") or 0)
                                tps = (eval_count / (eval_dur / 1e9)) if eval_dur > 0 else (token_count / max(0.001, time.perf_counter() - (first_token_ts or t_start)))
                                ttft_ms = ((first_token_ts - t_start) * 1000.0) if first_token_ts else 0.0
                                yield {
                                    "type": "done",
                                    "ttft_ms": round(ttft_ms, 1),
                                    "tps": round(tps, 1),
                                    "tokens": eval_count,
                                    "load_ms": round(load_dur / 1e6, 1),
                                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                                }
                                return
                return
            except (httpx.ConnectError, httpx.ReadTimeout) as exc:
                if attempt < max_retries and token_count == 0 and not (cancel_flag and cancel_flag()):
                    attempt += 1
                    yield {"type": "status", "text": f"Reconnecting to Ollama (retry {attempt}/{max_retries})..."}
                    time.sleep(1.2)
                    continue
                raise OllamaError(f"Connection interrupted: {exc}") from exc

    def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        think: Optional[bool] = None,
        cancel_flag: Optional[Callable[[], bool]] = None,
    ) -> Iterator[str]:
        """Backwards-compatible token iterator."""
        for evt in self.chat_stream_events(model, messages, think=think, cancel_flag=cancel_flag):
            if evt["type"] == "token":
                yield evt["text"]

    def chat_with_image(
        self,
        model: str,
        prompt: str,
        image_path: str | Path,
        num_ctx: Optional[int] = 2048,
    ) -> Dict[str, Any]:
        """Analyze a local image offline via Ollama Vision models (e.g., qwen3.5:4b)."""
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        messages = [{"role": "user", "content": prompt, "images": [b64]}]
        return self.chat(model=model, messages=messages, think=False, num_ctx=num_ctx, temperature=0.2)

    def embed(self, model: str, texts: List[str]) -> List[List[float]]:
        """Call local Ollama /api/embed if an embedding model is installed."""
        with httpx.Client(timeout=60.0, trust_env=False) as client:
            resp = client.post(f"{self.base_url}/api/embed", json={"model": model, "input": texts})
            if resp.status_code == 404:
                raise OllamaError(f"Embedding model '{model}' not installed.")
            resp.raise_for_status()
            data = resp.json()
            return data.get("embeddings") or []

    def generate_json_spec(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        num_ctx: Optional[int] = None,
    ) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        res = self.chat(
            model=model,
            messages=messages,
            think=False,
            format_json=True,
            num_ctx=num_ctx or 4096,
            temperature=0.25,
        )
        content = (res.get("message") or {}).get("content", "")
        return extract_json_object(content)

    def pull_model_stream(self, tag: str) -> Iterator[Dict[str, Any]]:
        """Explicit user-approved model download only (never called automatically)."""
        if ":cloud" in tag.lower():
            raise OllamaError("Blocked ':cloud' tag — AI Workbench is configured for free offline local models.")
        try:
            with httpx.Client(timeout=1800.0, trust_env=False) as client:
                with client.stream("POST", f"{self.base_url}/api/pull", json={"name": tag, "stream": True}) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        yield json.loads(line)
        except Exception as exc:
            raise OllamaError(f"Model pull failed for '{tag}': {exc}") from exc
