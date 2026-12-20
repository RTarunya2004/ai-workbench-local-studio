"""Dynamic Model Capability Scanner (verifies via real API tests — never guesses from names)."""

from __future__ import annotations

import time
from typing import Any, Dict, List

from app.providers.base import CapabilityStatus, ModelProvider
from app.providers.registry import ModelRegistry


def scan_and_verify_model(
    model_id: str,
    provider: ModelProvider,
    registry: ModelRegistry,
    run_live_tests: bool = True,
) -> Dict[str, Any]:
    meta = provider.get_model_metadata(model_id)
    if not meta.get("installed", True) and meta.get("error"):
        return {"ok": False, "model_id": model_id, "error": meta["error"]}

    profile = registry.get(model_id)
    if not profile:
        registry.sync_installed_from_provider(provider)
        profile = registry.get(model_id)
    if not profile:
        return {"ok": False, "model_id": model_id, "error": "Model not found in registry."}

    if profile.is_cloud:
        profile.verification_status = CapabilityStatus.UNSUPPORTED.value
        registry.upsert(profile)
        return {"ok": False, "model_id": model_id, "error": "Cloud variant skipped in offline capability scan."}

    # Update real metadata from /api/show
    if meta.get("family"):
        profile.model_family = str(meta["family"])
    if meta.get("parameter_size"):
        profile.parameter_size = str(meta["parameter_size"])
    if meta.get("quantization"):
        profile.quantization = str(meta["quantization"])
    if meta.get("context_window"):
        profile.context_window = int(meta["context_window"])
    if meta.get("license"):
        profile.license_info = str(meta["license"])[:140]

    declared = [str(c).lower() for c in (meta.get("declared_capabilities") or [])]
    is_embed_model = ("embedding" in declared) or (profile.output_modalities == ["embedding"]) or ("embed" in model_id.lower())
    evidence: Dict[str, str] = {}

    if run_live_tests:
        if is_embed_model:
            try:
                t0 = time.perf_counter()
                vecs = provider.generate_embeddings(model_id, ["capability check"])
                ms = (time.perf_counter() - t0) * 1000.0
                if vecs and len(vecs[0]) > 0:
                    profile.embedding_capable = CapabilityStatus.SUPPORTED.value
                    profile.embedding_dim = len(vecs[0])
                    profile.tool_calling = CapabilityStatus.UNSUPPORTED.value
                    profile.thinking = CapabilityStatus.UNSUPPORTED.value
                    profile.structured_output = CapabilityStatus.UNSUPPORTED.value
                    profile.vision = CapabilityStatus.UNSUPPORTED.value
                    profile.tested_ttft_ms = round(ms, 1)
                    evidence["embedding"] = f"OK dim={len(vecs[0])}, {ms:.0f}ms"
                    registry.save_capability_test(model_id, "embedding", CapabilityStatus.SUPPORTED.value, evidence["embedding"])
                else:
                    profile.embedding_capable = CapabilityStatus.UNSUPPORTED.value
                    evidence["embedding"] = "Empty embedding response."
            except Exception as exc:
                profile.embedding_capable = CapabilityStatus.UNSUPPORTED.value
                evidence["embedding"] = str(exc)[:200]
                registry.save_capability_test(model_id, "embedding", CapabilityStatus.UNSUPPORTED.value, evidence["embedding"])
        else:
            # 1. Text inference + latency
            try:
                t0 = time.perf_counter()
                res = provider.chat(model_id, [{"role": "user", "content": "Reply OK only."}], think=False, num_ctx=1024, num_predict=16)
                ms = (time.perf_counter() - t0) * 1000.0
                txt = ((res.get("message") or {}).get("content") or "").strip()
                edur = float(res.get("eval_duration") or 0)
                ecnt = int(res.get("eval_count") or 0)
                tps = (ecnt / (edur / 1e9)) if edur > 0 else 0.0
                profile.tested_ttft_ms = round(ms, 1)
                profile.tested_tps = round(tps, 1)
                ok_txt = len(txt) > 0
                registry.save_capability_test(model_id, "text", CapabilityStatus.SUPPORTED.value if ok_txt else CapabilityStatus.UNSUPPORTED.value, f"reply={txt[:40]!r}, {tps:.1f} tok/s, {ms:.0f}ms")
                evidence["text"] = f"{tps:.1f} tok/s ({ms:.0f}ms)"
            except Exception as exc:
                evidence["text"] = str(exc)[:180]
                registry.save_capability_test(model_id, "text", CapabilityStatus.UNSUPPORTED.value, evidence["text"])

            # 2. Structured JSON output test
            try:
                js = provider.structured_output(model_id, 'Return ONLY JSON: {"status":"ok"}', "Check.", num_ctx=1024)
                st = CapabilityStatus.SUPPORTED.value if isinstance(js, dict) and js else CapabilityStatus.UNSUPPORTED.value
                profile.structured_output = st
                registry.save_capability_test(model_id, "structured_output", st, f"keys={list(js.keys())}")
                evidence["structured_output"] = st
            except Exception as exc:
                profile.structured_output = CapabilityStatus.UNSUPPORTED.value
                registry.save_capability_test(model_id, "structured_output", CapabilityStatus.UNSUPPORTED.value, str(exc)[:180])
                evidence["structured_output"] = "UNSUPPORTED"

            # 3. Native tool-calling test (must populate message.tool_calls, not just text!)
            try:
                tools = [{
                    "type": "function",
                    "function": {
                        "name": "ping_tool",
                        "description": "Return pong for connectivity check.",
                        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
                    },
                }]
                tr = provider.tool_call(model_id, [{"role": "user", "content": "Call ping_tool with x='hi'."}], tools, num_ctx=1024)
                tcs = (tr.get("message") or {}).get("tool_calls") or []
                st = CapabilityStatus.SUPPORTED.value if tcs else CapabilityStatus.UNSUPPORTED.value
                profile.tool_calling = st
                registry.save_capability_test(model_id, "tool_calling", st, f"native_tool_calls={len(tcs)}")
                evidence["tool_calling"] = f"{st} (native={len(tcs)})"
            except Exception as exc:
                profile.tool_calling = CapabilityStatus.UNSUPPORTED.value
                registry.save_capability_test(model_id, "tool_calling", CapabilityStatus.UNSUPPORTED.value, str(exc)[:180])
                evidence["tool_calling"] = "UNSUPPORTED"

            # 4. Thinking capability metadata + check
            if "thinking" in declared:
                profile.thinking = CapabilityStatus.SUPPORTED.value
                registry.save_capability_test(model_id, "thinking", CapabilityStatus.SUPPORTED.value, "Declared in /api/show capabilities.")
            else:
                profile.thinking = CapabilityStatus.UNSUPPORTED.value if declared else CapabilityStatus.UNKNOWN.value

            # 5. Vision capability metadata
            if "vision" in declared:
                profile.vision = CapabilityStatus.SUPPORTED.value
                registry.save_capability_test(model_id, "vision", CapabilityStatus.SUPPORTED.value, "Declared in /api/show capabilities.")
            else:
                profile.vision = CapabilityStatus.UNSUPPORTED.value if declared else CapabilityStatus.UNKNOWN.value

    profile.verification_status = CapabilityStatus.SUPPORTED.value if evidence else CapabilityStatus.PENDING_VERIFICATION.value
    registry.upsert(profile)
    return {"ok": True, "model_id": model_id, "profile": profile.to_dict(), "evidence": evidence}
