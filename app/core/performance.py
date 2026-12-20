"""Adaptive hardware-aware configuration and live performance telemetry monitor."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List

import psutil

from app.config import WORKSPACE_ROOT, Settings, check_disk_space_gb


def query_gpu_metrics() -> Dict[str, Any]:
    """Read NVIDIA GPU utilization/VRAM via nvidia-smi if present (non-fatal)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "name": "N/A", "vram_total_mb": 0, "vram_used_mb": 0, "vram_free_mb": 0, "util_pct": 0}
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "name": "N/A", "vram_total_mb": 0, "vram_used_mb": 0, "vram_free_mb": 0, "util_pct": 0}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "available": True,
            "name": parts[0],
            "vram_total_mb": int(float(parts[1])),
            "vram_used_mb": int(float(parts[2])),
            "vram_free_mb": int(float(parts[3])),
            "util_pct": int(float(parts[4])),
        }
    except Exception:
        return {"available": False, "name": "N/A", "vram_total_mb": 0, "vram_used_mb": 0, "vram_free_mb": 0, "util_pct": 0}


def get_system_snapshot(include_gpu: bool = True) -> Dict[str, Any]:
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=None)
    disk = check_disk_space_gb(WORKSPACE_ROOT)
    snap: Dict[str, Any] = {
        "cpu_pct": round(cpu_pct, 1),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_free_gb": round(vm.available / (1024**3), 2),
        "ram_used_pct": round(vm.percent, 1),
        "disk_free_gb": disk["free_gb"],
        "disk_total_gb": disk["total_gb"],
        "ts": time.time(),
    }
    snap["gpu"] = query_gpu_metrics() if include_gpu else {"available": False}
    return snap


def recommend_adaptive_profile(settings: Settings, snap: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Adapt context window, concurrency, RAG candidates, and embedding batch size to live hardware."""
    s = snap or get_system_snapshot(include_gpu=True)
    ram_free = float(s.get("ram_free_gb", 2.0))
    ram_total = float(s.get("ram_total_gb", 8.0))
    gpu = s.get("gpu") or {}
    vram_total = int(gpu.get("vram_total_mb", 0))

    if ram_total <= 9.0 or vram_total <= 4500:
        tier = "conservative"
        num_ctx = 2048 if ram_free < 1.8 else 4096
        max_workers = 2
        rag_top_k = 4
        embed_batch = 8
        keep_alive = "3m" if ram_free < 1.3 else "5m"
        pressure = ram_free < 1.0
    elif ram_total <= 18.0:
        tier = "balanced"
        num_ctx = 4096
        max_workers = 3
        rag_top_k = 6
        embed_batch = 16
        keep_alive = "5m"
        pressure = ram_free < 1.5
    else:
        tier = "workstation"
        num_ctx = 8192
        max_workers = 4
        rag_top_k = 8
        embed_batch = 32
        keep_alive = "10m"
        pressure = ram_free < 2.5

    return {
        "tier": tier,
        "num_ctx": num_ctx if settings.adaptive_performance else settings.num_ctx,
        "max_concurrent_tasks": max_workers,
        "rag_top_k": rag_top_k,
        "embed_batch_size": embed_batch,
        "keep_alive": keep_alive,
        "memory_pressure": pressure,
        "recommended_model": settings.default_coding_model if pressure else settings.active_model,
    }


class PerformanceMonitor:
    """Thread-safe rolling metrics tracker for UI Diagnostics dashboard."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.Lock()
        self.events: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self.last_ttft_ms: float = 0.0
        self.last_tps: float = 0.0
        self.last_load_ms: float = 0.0
        self.last_rag_ms: float = 0.0
        self.last_doc_gen_ms: float = 0.0
        self.last_ui_heartbeat_ms: float = 0.0

    def record(self, metric: str, value: float, unit: str = "ms", context: str = "") -> None:
        with self._lock:
            if metric == "ttft":
                self.last_ttft_ms = round(value, 1)
            elif metric == "tps":
                self.last_tps = round(value, 1)
            elif metric == "model_load":
                self.last_load_ms = round(value, 1)
            elif metric == "rag_query":
                self.last_rag_ms = round(value, 1)
            elif metric == "doc_gen":
                self.last_doc_gen_ms = round(value, 1)
            elif metric == "ui_heartbeat":
                self.last_ui_heartbeat_ms = round(value, 1)
            self.events.append({"metric": metric, "value": round(value, 2), "unit": unit, "context": context, "ts": time.time()})

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "last_ttft_ms": self.last_ttft_ms,
                "last_tps": self.last_tps,
                "last_load_ms": self.last_load_ms,
                "last_rag_ms": self.last_rag_ms,
                "last_doc_gen_ms": self.last_doc_gen_ms,
                "last_ui_heartbeat_ms": self.last_ui_heartbeat_ms,
                "recent": list(self.events)[-20:],
            }
