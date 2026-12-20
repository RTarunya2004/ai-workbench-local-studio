"""Persistent Model Registry + Gemma 4 / DeepSeek-R1 / EmbeddingGemma catalog + 10-point download gate."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import DEFAULT_OLLAMA_MODELS, Settings, check_disk_space_gb
from app.core.performance import get_system_snapshot
from app.providers.base import CapabilityStatus, ModelProfile
from app.storage import WorkbenchDB

# Curated catalog of candidate models (NONE are auto-downloaded; capabilities stay PENDING_VERIFICATION until tested!)
SEED_CATALOG: List[ModelProfile] = [
    # --- Currently installed models ---
    ModelProfile(
        model_id="qwen3.5:4b", model_name="Qwen 3.5 4B", model_family="qwen35",
        parameter_size="4.2B", quantization="Q4_K_M", download_size_gb=3.17, context_window=262144,
        configured_context_length=4096, input_modalities=["text", "image"], output_modalities=["text"],
        preferred_tasks=["general", "multimodal", "vision", "tools"], estimated_ram_gb=4.2, estimated_vram_gb=3.5,
        license_info="Open-weight (check Ollama card)", source_url="https://ollama.com/library/qwen3.5",
        notes="Installed general default; disable thinking for fast replies on 4 GB VRAM.",
    ),
    ModelProfile(
        model_id="qwen2.5-coder:3b", model_name="Qwen 2.5 Coder 3B", model_family="qwen2",
        parameter_size="3.1B", quantization="Q4_K_M", download_size_gb=1.84, context_window=32768,
        configured_context_length=4096, input_modalities=["text"], output_modalities=["text"],
        preferred_tasks=["coding", "fast_chat", "structured"], estimated_ram_gb=2.2, estimated_vram_gb=2.1,
        license_info="Qwen Research License", source_url="https://ollama.com/library/qwen2.5-coder",
        notes="Installed coding default; fits 100% in GTX 1650 VRAM (~58-60 tok/s).",
    ),
    ModelProfile(
        model_id="nomic-embed-text:latest", model_name="Nomic Embed Text", model_family="nomic-bert",
        parameter_size="137M", quantization="F16", download_size_gb=0.26, context_window=8192,
        configured_context_length=2048, input_modalities=["text"], output_modalities=["embedding"],
        tool_calling=CapabilityStatus.UNSUPPORTED.value, thinking=CapabilityStatus.UNSUPPORTED.value,
        vision=CapabilityStatus.UNSUPPORTED.value, embedding_capable=CapabilityStatus.PENDING_VERIFICATION.value,
        preferred_tasks=["embeddings"], estimated_ram_gb=0.5, estimated_vram_gb=0.4,
        license_info="Apache 2.0", source_url="https://ollama.com/library/nomic-embed-text",
        notes="Installed dedicated RAG embedding model (separate from chat routing).",
    ),
    # --- Google Gemma 4 Family (Part 3) ---
    ModelProfile(
        model_id="gemma4:e2b", model_name="Gemma 4 E2B (First Candidate)", model_family="gemma4",
        parameter_size="E2B", quantization="Q4 (tag default)", download_size_gb=4.0, context_window=131072,
        configured_context_length=2048, input_modalities=["text", "image", "audio*"], output_modalities=["text"],
        preferred_tasks=["reasoning", "vision", "general"], estimated_ram_gb=4.8, estimated_vram_gb=3.8,
        license_info="Verify Gemma 4 model card", source_url="https://ollama.com/library/gemma4",
        notes="First Gemma 4 install candidate; start at num_ctx=2048. Audio subject to Ollama runtime support.",
    ),
    ModelProfile(
        model_id="gemma4:e4b", model_name="Gemma 4 E4B", model_family="gemma4",
        parameter_size="E4B", quantization="Q4 (tag default)", download_size_gb=9.6, context_window=131072,
        configured_context_length=2048, input_modalities=["text", "image", "audio*"], output_modalities=["text"],
        preferred_tasks=["reasoning", "vision", "general"], estimated_ram_gb=10.5, estimated_vram_gb=8.0,
        license_info="Verify Gemma 4 model card", source_url="https://ollama.com/library/gemma4",
        notes="Exceeds current 7.42 GB RAM / 4 GB VRAM — workstation candidate.",
    ),
    ModelProfile(
        model_id="gemma4:12b", model_name="Gemma 4 12B", model_family="gemma4",
        parameter_size="12B", quantization="Q4 (tag default)", download_size_gb=7.6, context_window=262144,
        configured_context_length=4096, input_modalities=["text", "image"], output_modalities=["text"],
        preferred_tasks=["reasoning", "coding", "vision"], estimated_ram_gb=12.0, estimated_vram_gb=9.0,
        license_info="Verify Gemma 4 model card", source_url="https://ollama.com/library/gemma4",
        notes="Requires 16 GB+ RAM / high VRAM.",
    ),
    ModelProfile(
        model_id="gemma4:26b", model_name="Gemma 4 26B (MoE)", model_family="gemma4",
        parameter_size="26B-A4B", quantization="Q4 (tag default)", download_size_gb=18.0, context_window=262144,
        configured_context_length=4096, input_modalities=["text", "image"], output_modalities=["text"],
        preferred_tasks=["reasoning", "coding", "vision"], estimated_ram_gb=22.0, estimated_vram_gb=18.0,
        license_info="Apache 2.0 (verify card)", source_url="https://ollama.com/library/gemma4",
        notes="Desktop/server model — incompatible with 7.42 GB RAM.",
    ),
    ModelProfile(
        model_id="gemma4:31b", model_name="Gemma 4 31B", model_family="gemma4",
        parameter_size="31B", quantization="Q4 (tag default)", download_size_gb=20.0, context_window=262144,
        configured_context_length=4096, input_modalities=["text", "image"], output_modalities=["text"],
        preferred_tasks=["reasoning", "coding"], estimated_ram_gb=26.0, estimated_vram_gb=24.0,
        license_info="Verify Gemma 4 model card", source_url="https://ollama.com/library/gemma4",
        notes="High-end 24 GB GPU / server model — incompatible with 7.42 GB RAM.",
    ),
    ModelProfile(
        model_id="gemma4:cloud", model_name="Gemma 4 Cloud (BLOCKED OFFLINE)", model_family="gemma4",
        parameter_size="Cloud", quantization="Hosted", download_size_gb=0.0, context_window=262144,
        configured_context_length=4096, is_cloud=True,
        preferred_tasks=[], estimated_ram_gb=0.0, estimated_vram_gb=0.0,
        license_info="Ollama Cloud terms", source_url="https://ollama.com/library/gemma4",
        notes="CLOUD-ONLY variant. Never represented as offline; blocked from default download/routing.",
    ),
    # --- Additional Reasoning Candidates (Part 4) ---
    ModelProfile(
        model_id="deepseek-r1:8b", model_name="DeepSeek-R1 8B", model_family="deepseek-r1",
        parameter_size="8B", quantization="Q4_K_M", download_size_gb=4.9, context_window=131072,
        configured_context_length=2048, input_modalities=["text"], output_modalities=["text"],
        tool_calling=CapabilityStatus.UNSUPPORTED.value, vision=CapabilityStatus.UNSUPPORTED.value,
        preferred_tasks=["reasoning", "math", "research"], estimated_ram_gb=6.2, estimated_vram_gb=5.5,
        license_info="MIT (verify tag card)", source_url="https://ollama.com/library/deepseek-r1",
        notes="Borderline on 7.42 GB RAM. Stock Ollama tag lacks native structured tool-calling.",
    ),
    ModelProfile(
        model_id="qwen3.5:9b", model_name="Qwen 3.5 9B", model_family="qwen35",
        parameter_size="9B", quantization="Q4_K_M", download_size_gb=7.0, context_window=262144,
        configured_context_length=4096, input_modalities=["text", "image"], output_modalities=["text"],
        preferred_tasks=["reasoning", "general", "coding", "vision"], estimated_ram_gb=9.5, estimated_vram_gb=7.5,
        license_info="Open-weight (verify card)", source_url="https://ollama.com/library/qwen3.5",
        notes="Requires 16 GB+ RAM for smooth inference.",
    ),
    ModelProfile(
        model_id="gpt-oss:20b", model_name="GPT-OSS 20B", model_family="gpt-oss",
        parameter_size="20B", quantization="MXFP4", download_size_gb=14.0, context_window=131072,
        configured_context_length=4096, input_modalities=["text"], output_modalities=["text"],
        preferred_tasks=["reasoning", "general"], estimated_ram_gb=18.0, estimated_vram_gb=16.0,
        license_info="Apache 2.0", source_url="https://ollama.com/library/gpt-oss",
        notes="Requires 24 GB+ RAM — incompatible with 7.42 GB RAM.",
    ),
    # --- Dedicated Embedding Candidates (Part 5) ---
    ModelProfile(
        model_id="embeddinggemma", model_name="EmbeddingGemma (300M)", model_family="embeddinggemma",
        parameter_size="300M", quantization="Default", download_size_gb=0.62, context_window=2048,
        configured_context_length=2048, input_modalities=["text"], output_modalities=["embedding"],
        tool_calling=CapabilityStatus.UNSUPPORTED.value, thinking=CapabilityStatus.UNSUPPORTED.value,
        vision=CapabilityStatus.UNSUPPORTED.value, embedding_capable=CapabilityStatus.PENDING_VERIFICATION.value,
        preferred_tasks=["embeddings"], estimated_ram_gb=0.8, estimated_vram_gb=0.6, embedding_dim=768,
        license_info="Verify Gemma terms", source_url="https://ollama.com/library/embeddinggemma",
        notes="Primary EmbeddingGemma candidate (768-d text embeddings, MRL-capable).",
    ),
    ModelProfile(
        model_id="embeddinggemma-2", model_name="EmbeddingGemma 2 (270M-740M)", model_family="embeddinggemma2",
        parameter_size="270M-740M", quantization="Default", download_size_gb=0.9, context_window=8192,
        configured_context_length=2048, input_modalities=["text", "image", "audio*"], output_modalities=["embedding"],
        tool_calling=CapabilityStatus.UNSUPPORTED.value, thinking=CapabilityStatus.UNSUPPORTED.value,
        embedding_capable=CapabilityStatus.PENDING_VERIFICATION.value,
        preferred_tasks=["embeddings"], estimated_ram_gb=1.2, estimated_vram_gb=1.0, embedding_dim=768,
        license_info="Verify Gemma terms", source_url="https://ollama.com/library/embeddinggemma-2",
        notes="Unified 768-d MRL space (128/256/512/768d). Separate versioned RAG index required on switch.",
    ),
]


class ModelRegistry:
    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db
        self.seed_defaults()

    def seed_defaults(self) -> None:
        for p in SEED_CATALOG:
            if not self.get(p.model_id):
                self.upsert(p)

    def upsert(self, profile: ModelProfile) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.db._connect() as conn:
            conn.execute(
                """INSERT INTO model_registry(
                       model_id, provider, model_name, model_family, parameter_size, quantization,
                       download_size_gb, context_window, configured_ctx, is_cloud, is_installed,
                       verification_status, profile_json, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(model_id) DO UPDATE SET
                       provider=excluded.provider,
                       model_name=excluded.model_name,
                       model_family=excluded.model_family,
                       parameter_size=excluded.parameter_size,
                       quantization=excluded.quantization,
                       download_size_gb=excluded.download_size_gb,
                       context_window=excluded.context_window,
                       configured_ctx=excluded.configured_ctx,
                       is_cloud=excluded.is_cloud,
                       is_installed=excluded.is_installed,
                       verification_status=excluded.verification_status,
                       profile_json=excluded.profile_json,
                       updated_at=excluded.updated_at""",
                (
                    profile.model_id, profile.provider, profile.model_name, profile.model_family,
                    profile.parameter_size, profile.quantization, float(profile.download_size_gb),
                    int(profile.context_window), int(profile.configured_context_length),
                    1 if profile.is_cloud else 0, 1 if profile.is_installed else 0,
                    profile.verification_status, json.dumps(profile.to_dict()), ts,
                ),
            )

    def get(self, model_id: str) -> Optional[ModelProfile]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT profile_json FROM model_registry WHERE model_id=?", (model_id,)).fetchone()
            if not row:
                return None
            return ModelProfile(**json.loads(row["profile_json"]))

    def list_all(self, family: str = "", capability: str = "", installed_only: bool = False) -> List[ModelProfile]:
        with self.db._connect() as conn:
            rows = conn.execute("SELECT profile_json FROM model_registry ORDER BY is_installed DESC, is_cloud ASC, download_size_gb ASC").fetchall()
        profiles = [ModelProfile(**json.loads(r["profile_json"])) for r in rows]
        out: List[ModelProfile] = []
        for p in profiles:
            if installed_only and not p.is_installed:
                continue
            if family and family.lower() not in {"all", p.model_family.lower()}:
                continue
            if capability and capability.lower() != "all":
                cap = capability.lower()
                if cap == "reasoning" and "reasoning" not in p.preferred_tasks and "math" not in p.preferred_tasks:
                    continue
                if cap == "coding" and "coding" not in p.preferred_tasks:
                    continue
                if cap == "vision" and p.vision != CapabilityStatus.SUPPORTED.value and "image" not in p.input_modalities:
                    continue
                if cap == "embedding" and p.embedding_capable not in {CapabilityStatus.SUPPORTED.value, CapabilityStatus.PENDING_VERIFICATION.value}:
                    continue
                if cap == "multimodal" and len(p.input_modalities) < 2:
                    continue
            out.append(p)
        return out

    def sync_installed_from_provider(self, provider) -> List[str]:
        """Mark actually installed local models & register any newly discovered future model automatically."""
        try:
            installed_rows = provider.list_models()
        except Exception:
            return []
        installed_names = {m.get("name", "") for m in installed_rows}
        # Mark existing profiles
        for p in self.list_all():
            is_inst = p.model_id in installed_names or (":" not in p.model_id and f"{p.model_id}:latest" in installed_names)
            if p.is_installed != is_inst:
                p.is_installed = is_inst
                self.upsert(p)
        # Auto-register any brand-new future model discovered from Ollama with ZERO code changes!
        for m in installed_rows:
            name = m.get("name", "")
            if not name or self.get(name):
                continue
            det = m.get("details") or {}
            sz_gb = round(float(m.get("size") or 0) / (1024**3), 2)
            fam = str(det.get("family") or "custom")
            is_cld = (":cloud" in name.lower()) or ("-cloud" in name.lower())
            self.upsert(ModelProfile(
                model_id=name,
                model_name=name,
                provider=provider.provider_id,
                model_family=fam,
                parameter_size=str(det.get("parameter_size") or ""),
                quantization=str(det.get("quantization_level") or ""),
                download_size_gb=sz_gb,
                is_cloud=is_cld,
                is_installed=True,
                estimated_ram_gb=round(sz_gb * 1.25, 2),
                estimated_vram_gb=round(sz_gb * 1.1, 2),
                notes="Auto-discovered via provider inventory. Run Verify to test capabilities.",
            ))
        return sorted(installed_names)

    def save_capability_test(self, model_id: str, cap_name: str, status: str, evidence: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.db._connect() as conn:
            conn.execute(
                """INSERT INTO model_capabilities(model_id, capability, status, evidence, tested_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(model_id, capability) DO UPDATE SET
                       status=excluded.status, evidence=excluded.evidence, tested_at=excluded.tested_at""",
                (model_id, cap_name, status, evidence[:400], ts),
            )

    def get_capabilities(self, model_id: str) -> Dict[str, Dict[str, str]]:
        with self.db._connect() as conn:
            rows = conn.execute("SELECT capability, status, evidence, tested_at FROM model_capabilities WHERE model_id=?", (model_id,)).fetchall()
        return {r["capability"]: {"status": r["status"], "evidence": r["evidence"], "tested_at": r["tested_at"]} for r in rows}

    def assess_download_policy(self, model_id: str, settings: Settings) -> Dict[str, Any]:
        """10-point Pre-Download Policy Gate (Part 4)."""
        profile = self.get(model_id)
        snap = get_system_snapshot(include_gpu=True)
        disk = check_disk_space_gb(DEFAULT_OLLAMA_MODELS)
        gpu = snap.get("gpu") or {}
        checks: List[Dict[str, Any]] = []
        blockers: List[str] = []
        warnings: List[str] = []

        is_cloud = (":cloud" in model_id.lower()) or ("-cloud" in model_id.lower()) or (profile and profile.is_cloud)
        if is_cloud:
            blockers.append("Cloud variant blocked from offline/default download policy.")

        est_dl = profile.download_size_gb if profile else 0.0
        est_ram = profile.estimated_ram_gb if profile else 0.0
        already = bool(profile and profile.is_installed)
        if already:
            blockers.append(f"'{model_id}' is already installed (duplicate download prevented).")
        if est_dl > 0 and disk["free_gb"] < est_dl + 10.0:
            blockers.append(f"Insufficient D:\\ headroom ({disk['free_gb']} GB free vs {est_dl + 10.0:.1f} GB needed).")
        if est_ram > snap["ram_total_gb"] * 0.92:
            warnings.append(f"Estimated RAM ({est_ram} GB) exceeds safe limit on {snap['ram_total_gb']} GB RAM — expect heavy swapping or failure.")
        if profile and profile.estimated_vram_gb > (gpu.get("vram_total_mb", 0) / 1024.0):
            warnings.append(f"Estimated VRAM ({profile.estimated_vram_gb} GB) exceeds GTX 1650 ({gpu.get('vram_total_mb',0)} MiB) — will offload to CPU.")

        checks = [
            {"check": "drive_space_D_gb", "value": disk["free_gb"]},
            {"check": "ram_total_free_gb", "value": f"{snap['ram_free_gb']}/{snap['ram_total_gb']}"},
            {"check": "gpu_vram_total_free_mb", "value": f"{gpu.get('vram_free_mb',0)}/{gpu.get('vram_total_mb',0)}"},
            {"check": "cpu_pct", "value": snap["cpu_pct"]},
            {"check": "ollama_models_dir", "value": settings.ollama_models_dir},
            {"check": "quantization", "value": profile.quantization if profile else "Unknown"},
            {"check": "estimated_download_gb", "value": est_dl},
            {"check": "estimated_inference_ram_gb", "value": est_ram},
            {"check": "already_installed", "value": already},
            {"check": "requires_user_approval", "value": True},
        ]
        return {
            "model_id": model_id,
            "allowed_with_approval": len(blockers) == 0,
            "blockers": blockers,
            "warnings": warnings,
            "checks": checks,
        }
