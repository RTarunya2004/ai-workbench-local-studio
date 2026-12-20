"""Upgraded async Model Manager, File Manager, and Settings (with 4-tier Memory Editor)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import (
    GENERATED_ROOT,
    SETTINGS_PATH,
    WORKSPACE_ROOT,
    Settings,
    ensure_within_root,
    save_settings,
)
from app.core.memory_manager import MEMORY_TYPES, MemoryManager
from app.core.model_manager import ModelLifecycleManager
from app.core.task_manager import TaskManager
from app.ollama_client import OllamaClient
from app.providers.base import ModelProfile, ProviderRegistry
from app.providers.ollama_provider import OllamaProvider
from app.providers.registry import ModelRegistry
from app.providers.scanner import scan_and_verify_model
from app.providers.stubs import LMStudioProvider, LlamaCppProvider, LocalAIProvider
from app.storage import WorkbenchDB
from app.ui.widgets import format_bytes, open_path_os, reveal_in_explorer


class ModelManagerPage(QWidget):
    def __init__(
        self,
        settings: Settings,
        models_mgr: ModelLifecycleManager,
        tasks: TaskManager,
        on_models_changed: Callable[[List[str]], None],
        db: Optional[WorkbenchDB] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.models_mgr = models_mgr
        self.tasks = tasks
        self.on_models_changed = on_models_changed
        self.db = db or WorkbenchDB()
        self.provider = OllamaProvider(settings)
        self.provider_reg = ProviderRegistry()
        self.provider_reg.register(self.provider, make_active=True)
        self.provider_reg.register(LlamaCppProvider())
        self.provider_reg.register(LMStudioProvider())
        self.provider_reg.register(LocalAIProvider())
        self.registry = ModelRegistry(self.db)
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        t = QLabel("Universal Model Registry & Provider Manager (V4)")
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        b_reg = QPushButton("+ Register Model")
        b_reg.clicked.connect(self._register_custom)
        sb = QPushButton("Start Ollama")
        sb.setObjectName("accent")
        sb.clicked.connect(self._start_ollama)
        rb = QPushButton("Refresh (Async)")
        rb.clicked.connect(self.refresh)
        hdr.addWidget(b_reg)
        hdr.addWidget(sb)
        hdr.addWidget(rb)
        lay.addLayout(hdr)

        flt = QHBoxLayout()
        flt.addWidget(QLabel("Family:"))
        self.fam_filter = QComboBox()
        self.fam_filter.addItems(["All", "gemma4", "qwen35", "qwen2", "deepseek-r1", "gpt-oss", "embeddinggemma", "embeddinggemma2", "nomic-bert"])
        self.fam_filter.currentTextChanged.connect(self._render_registry)
        flt.addWidget(self.fam_filter)
        flt.addWidget(QLabel("Capability:"))
        self.cap_filter = QComboBox()
        self.cap_filter.addItems(["All", "Reasoning", "Coding", "Vision", "Embedding", "Multimodal"])
        self.cap_filter.currentTextChanged.connect(self._render_registry)
        flt.addWidget(self.cap_filter)
        self.inst_only_chk = QCheckBox("Installed only")
        self.inst_only_chk.toggled.connect(self._render_registry)
        flt.addWidget(self.inst_only_chk)
        flt.addStretch()
        prov_lbl = QLabel("Providers: Ollama (ACTIVE) | llama.cpp / LM Studio / LocalAI (inactive stubs)")
        prov_lbl.setObjectName("muted")
        flt.addWidget(prov_lbl)
        lay.addLayout(flt)

        self.status_lbl = QLabel("Probing local providers & registry...")
        self.status_lbl.setObjectName("muted")
        self.status_lbl.setWordWrap(True)
        lay.addWidget(self.status_lbl)

        self.tbl = QTableWidget(0, 7)
        self.tbl.setHorizontalHeaderLabels(["Model Tag", "Family / Params", "Size / Est. RAM", "Ctx (Win / Cfg)", "Status", "Verification", "Modalities / Notes"])
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self.tbl, 1)

        act = QHBoxLayout()
        b_insp = QPushButton("Inspect")
        b_insp.clicked.connect(self._inspect_selected)
        b_ver = QPushButton("Verify Capabilities")
        b_ver.setObjectName("accent")
        b_ver.clicked.connect(self._verify_selected)
        b_gen = QPushButton("Set General")
        b_gen.clicked.connect(lambda: self._set_default("general"))
        b_cod = QPushButton("Set Coding")
        b_cod.clicked.connect(lambda: self._set_default("coding"))
        b_unl = QPushButton("Unload")
        b_unl.clicked.connect(self._unload_async)
        b_unl_all = QPushButton("Unload All")
        b_unl_all.clicked.connect(lambda: self._unload_async(all_models=True))
        for b in (b_insp, b_ver, b_gen, b_cod, b_unl, b_unl_all):
            act.addWidget(b)
        act.addStretch()
        lay.addLayout(act)

        pr = QHBoxLayout()
        self.pull_edit = QLineEdit()
        self.pull_edit.setPlaceholderText("Manual local model tag (e.g., nomic-embed-text or qwen3.5:2b) — ':cloud' blocked")
        self.pull_btn = QPushButton("Pull Model (Approval Required)")
        self.pull_btn.setObjectName("primary")
        self.pull_btn.clicked.connect(self._pull_approved)
        pr.addWidget(self.pull_edit, 1)
        pr.addWidget(self.pull_btn)
        lay.addLayout(pr)

        self.log_lbl = QLabel("")
        self.log_lbl.setObjectName("muted")
        self.log_lbl.setWordWrap(True)
        lay.addWidget(self.log_lbl)

    def _start_ollama(self) -> None:
        ok, msg = self.models_mgr.start_local_server()
        QMessageBox.information(self, "Ollama", msg) if ok else QMessageBox.warning(self, "Ollama", msg)

    def _selected_tag(self) -> Optional[str]:
        r = self.tbl.currentRow()
        return self.tbl.item(r, 0).text().strip() if r >= 0 and self.tbl.item(r, 0) else None

    def _set_default(self, which: str) -> None:
        tag = self._selected_tag()
        if not tag:
            return
        if which == "general":
            self.settings.default_general_model = tag
            self.settings.active_model = tag
        else:
            self.settings.default_coding_model = tag
        save_settings(self.settings)
        self.refresh()

    def _unload_async(self, all_models: bool = False) -> None:
        tag = None if all_models else (self._selected_tag() or self.settings.active_model)
        self.log_lbl.setText(f"Unloading {'all running models' if all_models else tag}...")
        self.tasks.submit(
            "Unload Model",
            lambda _t, _p: self.models_mgr.safe_unload(tag),
            on_done=lambda ok: (self.log_lbl.setText(f"Unload complete (ok={ok})."), self.refresh()),
            on_error=lambda e: self.log_lbl.setText(f"[UNLOAD ERROR] {e}"),
        )

    def _pull_approved(self) -> None:
        tag = self.pull_edit.text().strip() or (self._selected_tag() or "")
        if not tag:
            return
        policy = self.registry.assess_download_policy(tag, self.settings)
        if not policy["allowed_with_approval"]:
            QMessageBox.warning(self, "Pre-Download Policy Blocked", "\n".join(policy["blockers"]))
            return
        warn_txt = ("\n\nWARNINGS:\n" + "\n".join(policy["warnings"])) if policy["warnings"] else ""
        if QMessageBox.question(
            self,
            "10-Point Pre-Download Check — Approve?",
            f"Download local model '{tag}' to {self.settings.ollama_models_dir}?\n"
            f"Checks: {len(policy['checks'])} passed.{warn_txt}",
        ) != QMessageBox.StandardButton.Yes:
            return
        self.pull_btn.setEnabled(False)
        client = OllamaClient(self.settings)

        def do_pull(tok, prog):
            last = ""
            for evt in client.pull_model_stream(tag):
                if tok.is_cancelled():
                    return "Cancelled"
                last = evt.get("status", last)
                prog(f"{tag}: {last}")
            return last or "Completed"

        self.tasks.submit(
            f"Pull {tag}",
            do_pull,
            on_progress=self.log_lbl.setText,
            on_done=lambda m: (self.pull_btn.setEnabled(True), self.log_lbl.setText(f"Pulled '{tag}': {m}"), self.refresh()),
            on_error=lambda e: (self.pull_btn.setEnabled(True), self.log_lbl.setText(f"[PULL ERROR] {e}")),
        )

    def _register_custom(self) -> None:
        mid, ok = QInputDialog.getText(self, "Register Future Model", "Model tag (e.g. llama4:8b):")
        if not ok or not mid.strip():
            return
        fam, _ = QInputDialog.getText(self, "Model Family", "Family:", text="custom")
        is_cld = (":cloud" in mid.lower()) or ("-cloud" in mid.lower())
        self.registry.upsert(ModelProfile(model_id=mid.strip(), model_name=mid.strip(), model_family=fam.strip() or "custom", is_cloud=is_cld, notes="User-registered future model (zero code changes)."))
        self._render_registry()

    def _inspect_selected(self) -> None:
        tag = self._selected_tag()
        if not tag:
            return
        p = self.registry.get(tag)
        caps = self.registry.get_capabilities(tag)
        if p:
            import json
            QMessageBox.information(self, f"Inspect: {tag}", json.dumps({"profile": p.to_dict(), "verified_capabilities": caps}, indent=2)[:3000])

    def _verify_selected(self) -> None:
        tag = self._selected_tag()
        if not tag:
            return
        self.log_lbl.setText(f"Running live API capability scan on '{tag}'...")
        self.tasks.submit(
            f"Verify {tag}",
            lambda _t, _p: scan_and_verify_model(tag, self.provider, self.registry, run_live_tests=True),
            on_done=lambda r: (self.log_lbl.setText(f"Verify '{tag}': {r.get('evidence', r.get('error',''))}"), self._render_registry()),
            on_error=lambda e: self.log_lbl.setText(f"[VERIFY ERROR] {e}"),
        )

    def _render_registry(self) -> None:
        profs = self.registry.list_all(
            family=self.fam_filter.currentText(),
            capability=self.cap_filter.currentText(),
            installed_only=self.inst_only_chk.isChecked(),
        )
        self.tbl.setRowCount(len(profs))
        for r, p in enumerate(profs):
            st_parts = []
            if p.is_cloud:
                st_parts.append("CLOUD-ONLY (BLOCKED)")
            elif p.is_installed:
                st_parts.append("Installed")
            else:
                st_parts.append("Candidate")
            if p.model_id == self.settings.default_general_model:
                st_parts.append("Gen")
            if p.model_id == self.settings.default_coding_model:
                st_parts.append("Code")
            self.tbl.setItem(r, 0, QTableWidgetItem(p.model_id))
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{p.model_family} / {p.parameter_size}"))
            self.tbl.setItem(r, 2, QTableWidgetItem(f"{p.download_size_gb:.2f} GB / ~{p.estimated_ram_gb:.1f} GB"))
            self.tbl.setItem(r, 3, QTableWidgetItem(f"{p.context_window} / {p.configured_context_length}"))
            self.tbl.setItem(r, 4, QTableWidgetItem(", ".join(st_parts)))
            self.tbl.setItem(r, 5, QTableWidgetItem(p.verification_status))
            self.tbl.setItem(r, 6, QTableWidgetItem(f"{','.join(p.input_modalities)} — {p.notes}"))

    def refresh(self) -> None:
        self._render_registry()
        self.tasks.submit(
            "Probe Ollama Models",
            lambda _t, _p: self._probe_and_sync(),
            on_done=self._apply_probe,
            on_error=lambda e: self.status_lbl.setText(f"[ERROR] {e}"),
        )

    def _probe_and_sync(self) -> Dict[str, Any]:
        st = self.models_mgr.probe_status()
        if st.get("online"):
            self.registry.sync_installed_from_provider(self.provider)
        return st

    def _apply_probe(self, st: Dict[str, Any]) -> None:
        if not st["online"]:
            self.status_lbl.setText(f"OFFLINE — {st['error']} (showing cached Model Registry)")
            self._render_registry()
            return
        adap = st["adaptive"]
        gpu = st["system"].get("gpu") or {}
        gpu_txt = f"VRAM {gpu.get('vram_free_mb',0)} MiB free" if gpu.get("available") else "GPU N/A"
        self.status_lbl.setText(
            f"ONLINE (Ollama {st['version']}) • {len(st['models'])} installed • {gpu_txt} • "
            f"RAM {st['system']['ram_free_gb']} GB free • Adaptive tier: {adap['tier']} (num_ctx={adap['num_ctx']})"
        )
        self._render_registry()
        self.on_models_changed(st["model_names"])


class FileManagerPage(QWidget):
    def __init__(self, settings: Settings, db: WorkbenchDB, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.db = db
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        hdr = QHBoxLayout()
        t = QLabel("Generated Files Manager")
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["All", "PowerPoint", "Excel", "Word", "PDF", "Code", "CSV", "Charts", "Projects"])
        self.filter_combo.currentTextChanged.connect(self.refresh)
        ref_b = QPushButton("Refresh")
        ref_b.clicked.connect(self.refresh)
        exp_b = QPushButton("Open Generated_Files\\")
        exp_b.clicked.connect(lambda: reveal_in_explorer(GENERATED_ROOT))
        hdr.addWidget(self.filter_combo)
        hdr.addWidget(ref_b)
        hdr.addWidget(exp_b)
        lay.addLayout(hdr)

        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["Folder", "File Name", "Size", "Full Path"])
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.cellDoubleClicked.connect(lambda _r, _c: self._open_selected())
        lay.addWidget(self.tbl, 1)

        row = QHBoxLayout()
        op = QPushButton("Open File")
        op.setObjectName("primary")
        op.clicked.connect(self._open_selected)
        rv = QPushButton("Reveal in Explorer")
        rv.clicked.connect(self._reveal_selected)
        dl = QPushButton("Delete File (Confirm)")
        dl.setObjectName("danger")
        dl.clicked.connect(self._delete_selected)
        row.addWidget(op)
        row.addWidget(rv)
        row.addWidget(dl)
        row.addStretch()
        lay.addLayout(row)

    def _selected_path(self) -> Optional[Path]:
        r = self.tbl.currentRow()
        it = self.tbl.item(r, 3) if r >= 0 else None
        return Path(it.text()) if it else None

    def _open_selected(self) -> None:
        p = self._selected_path()
        if p and p.exists():
            open_path_os(p)

    def _reveal_selected(self) -> None:
        p = self._selected_path()
        if p and p.exists():
            reveal_in_explorer(p)

    def _delete_selected(self) -> None:
        p = self._selected_path()
        if not p or not p.exists():
            return
        safe_p = ensure_within_root(p, GENERATED_ROOT)
        if QMessageBox.question(self, "Confirm Delete", f"Permanently delete?\n\n{safe_p}") == QMessageBox.StandardButton.Yes:
            safe_p.unlink(missing_ok=True)
            self.db.log_audit("WARNING", "file_delete", f"User deleted {safe_p}")
            self.refresh()

    def refresh(self) -> None:
        flt = self.filter_combo.currentText()
        base = GENERATED_ROOT if flt == "All" else (GENERATED_ROOT / flt)
        files = [p for p in sorted(base.rglob("*")) if p.is_file()] if base.exists() else []
        self.tbl.setRowCount(len(files))
        for r, p in enumerate(files):
            rel = str(p.parent.relative_to(GENERATED_ROOT)) if p.parent != GENERATED_ROOT else "."
            self.tbl.setItem(r, 0, QTableWidgetItem(rel))
            self.tbl.setItem(r, 1, QTableWidgetItem(p.name))
            self.tbl.setItem(r, 2, QTableWidgetItem(format_bytes(p.stat().st_size)))
            self.tbl.setItem(r, 3, QTableWidgetItem(str(p)))


class SettingsPage(QWidget):
    def __init__(self, settings: Settings, memory: MemoryManager, on_saved: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.memory = memory
        self.on_saved = on_saved
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        t = QLabel("Settings & 4-Tier Memory Manager")
        t.setObjectName("pageTitle")
        lay.addWidget(t)

        tabs = QTabWidget()
        t1 = QWidget()
        form = QFormLayout(t1)
        form.setSpacing(9)
        self.url_edit = QLineEdit(self.settings.ollama_url)
        self.exe_edit = QLineEdit(self.settings.ollama_exe)
        self.models_edit = QLineEdit(self.settings.ollama_models_dir)
        self.gen_edit = QLineEdit(self.settings.default_general_model)
        self.cod_edit = QLineEdit(self.settings.default_coding_model)
        self.emb_edit = QLineEdit(self.settings.embedding_model)
        self.emb_edit.setPlaceholderText("Optional Ollama embedding model (blank = built-in offline hashed vectors)")
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        self.theme_combo.setCurrentText(self.settings.theme)
        self.ctx_spin = QSpinBox()
        self.ctx_spin.setRange(512, 32768)
        self.ctx_spin.setSingleStep(512)
        self.ctx_spin.setValue(self.settings.num_ctx)
        self.max_steps_spin = QSpinBox()
        self.max_steps_spin.setRange(1, 25)
        self.max_steps_spin.setValue(self.settings.max_agent_steps)
        self.bk_edit = QLineEdit(self.settings.backup_dir)
        self.adap_chk = QCheckBox("Adaptive hardware-aware context & concurrency (recommended on 8 GB RAM)")
        self.adap_chk.setChecked(self.settings.adaptive_performance)
        self.offline_chk = QCheckBox("Offline Mode indicator enabled (no cloud AI / no telemetry)")
        self.offline_chk.setChecked(self.settings.offline_mode)
        self.research_chk = QCheckBox("Allow Online Research Mode fetches (HTTPS public URLs only)")
        self.research_chk.setChecked(self.settings.research_online_enabled)
        self.think_chk = QCheckBox("Enable thinking mode by default (slower on 4 GB VRAM)")
        self.think_chk.setChecked(self.settings.thinking_enabled)
        self.sys_edit = QLineEdit(self.settings.system_prompt)

        form.addRow("Ollama URL (localhost only):", self.url_edit)
        form.addRow("Ollama Executable:", self.exe_edit)
        form.addRow("Ollama Models Dir:", self.models_edit)
        form.addRow("Default General Model:", self.gen_edit)
        form.addRow("Default Coding Model:", self.cod_edit)
        form.addRow("RAG Embedding Model:", self.emb_edit)
        form.addRow("Theme:", self.theme_combo)
        form.addRow("Base Context (num_ctx):", self.ctx_spin)
        form.addRow("Max Agent Steps:", self.max_steps_spin)
        form.addRow("Encrypted Backup Dir:", self.bk_edit)
        form.addRow("Default System Prompt:", self.sys_edit)
        form.addRow("", self.adap_chk)
        form.addRow("", self.offline_chk)
        form.addRow("", self.research_chk)
        form.addRow("", self.think_chk)

        sb = QPushButton("Save Settings")
        sb.setObjectName("primary")
        sb.clicked.connect(self._save)
        form.addRow("", sb)
        info = QLabel(f"Settings: {SETTINGS_PATH}  •  Workspace: {WORKSPACE_ROOT}")
        info.setObjectName("muted")
        form.addRow("", info)
        tabs.addTab(t1, "General & Performance")

        # Model Performance Tab (Context & RAG Budget Controls)
        t_perf = QWidget()
        pf = QFormLayout(t_perf)
        pf.setSpacing(10)
        self.perf_ctx_spin = QSpinBox()
        self.perf_ctx_spin.setRange(512, 32768)
        self.perf_ctx_spin.setSingleStep(512)
        self.perf_ctx_spin.setValue(self.settings.num_ctx)
        self.max_out_spin = QSpinBox()
        self.max_out_spin.setRange(128, 4096)
        self.max_out_spin.setSingleStep(64)
        self.max_out_spin.setValue(self.settings.max_output_tokens)
        self.res_out_spin = QSpinBox()
        self.res_out_spin.setRange(128, 4096)
        self.res_out_spin.setSingleStep(64)
        self.res_out_spin.setValue(self.settings.reserved_output_space)
        self.rag_k_spin = QSpinBox()
        self.rag_k_spin.setRange(1, 15)
        self.rag_k_spin.setValue(self.settings.rag_top_k)
        self.rag_chars_spin = QSpinBox()
        self.rag_chars_spin.setRange(200, 4000)
        self.rag_chars_spin.setSingleStep(100)
        self.rag_chars_spin.setValue(self.settings.rag_max_chars_per_doc)
        self.hist_lim_spin = QSpinBox()
        self.hist_lim_spin.setRange(2, 30)
        self.hist_lim_spin.setValue(self.settings.conversation_history_limit)
        self.ctx_bar = QProgressBar()
        self.ctx_bar.setRange(0, 100)
        self.ctx_bar_lbl = QLabel("")
        self.ctx_bar_lbl.setObjectName("muted")
        self.ctx_bar_lbl.setWordWrap(True)

        pf.addRow("Context Length (num_ctx):", self.perf_ctx_spin)
        pf.addRow("Max Output Tokens (num_predict):", self.max_out_spin)
        pf.addRow("Reserved Output Space (tokens):", self.res_out_spin)
        pf.addRow("Retrieval Document Count (top_k):", self.rag_k_spin)
        pf.addRow("Max Retrieved Text / Doc (chars):", self.rag_chars_spin)
        pf.addRow("Conversation History Limit (msgs):", self.hist_lim_spin)
        pf.addRow("Estimated Context Usage:", self.ctx_bar)
        pf.addRow("", self.ctx_bar_lbl)
        b_save_perf = QPushButton("Save Model Performance Settings")
        b_save_perf.setObjectName("primary")
        b_save_perf.clicked.connect(self._save_perf)
        pf.addRow("", b_save_perf)
        for sp in (self.perf_ctx_spin, self.max_out_spin, self.res_out_spin, self.rag_k_spin, self.rag_chars_spin, self.hist_lim_spin):
            sp.valueChanged.connect(self._update_ctx_indicator)
        self._update_ctx_indicator()
        tabs.addTab(t_perf, "Model Performance")

        # 4-Tier Memory Tab
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        self.mem_tbl = QTableWidget(0, 4)
        self.mem_tbl.setHorizontalHeaderLabels(["ID", "Type", "Scope", "Content"])
        self.mem_tbl.horizontalHeader().setStretchLastSection(True)
        self.mem_tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        l2.addWidget(self.mem_tbl, 1)
        mb = QHBoxLayout()
        b_add = QPushButton("+ Add Memory")
        b_add.setObjectName("primary")
        b_add.clicked.connect(self._add_mem)
        b_edit = QPushButton("Edit Selected")
        b_edit.clicked.connect(self._edit_mem)
        b_del = QPushButton("Delete Selected")
        b_del.setObjectName("danger")
        b_del.clicked.connect(self._del_mem)
        mb.addWidget(b_add)
        mb.addWidget(b_edit)
        mb.addWidget(b_del)
        mb.addStretch()
        l2.addLayout(mb)
        tabs.addTab(t2, "4-Tier Memory Inspector")
        lay.addWidget(tabs, 1)
        self.refresh_memories()

    def _update_ctx_indicator(self) -> None:
        from app.core.context_manager import estimate_tokens
        eff_ctx = self.perf_ctx_spin.value()
        reserved = min(max(self.max_out_spin.value(), self.res_out_spin.value()), int(eff_ctx * 0.45))
        safe_in = max(256, eff_ctx - reserved - max(64, int(eff_ctx * 0.06)))
        est_rag = estimate_tokens("x" * (self.rag_k_spin.value() * self.rag_chars_spin.value()))
        est_sys = estimate_tokens(self.settings.system_prompt)
        used = est_sys + est_rag
        pct = min(100, int((used / max(1, safe_in)) * 100))
        self.ctx_bar.setValue(pct)
        note = f"Safe input budget: {safe_in} tok (of {eff_ctx} ctx, {reserved} reserved). Est. RAG+sys: {used} tok ({pct}%)."
        if eff_ctx > 4096:
            note += " Warning: >4096 may increase RAM/VRAM pressure on 7.42 GB RAM / 4 GB GPU."
        if used > safe_in:
            note += " OVERFLOW RISK: lower top_k or max chars/doc!"
        self.ctx_bar_lbl.setText(note)

    def _save_perf(self) -> None:
        self.settings.num_ctx = self.perf_ctx_spin.value()
        self.ctx_spin.setValue(self.settings.num_ctx)
        self.settings.max_output_tokens = self.max_out_spin.value()
        self.settings.reserved_output_space = self.res_out_spin.value()
        self.settings.rag_top_k = self.rag_k_spin.value()
        self.settings.rag_max_chars_per_doc = self.rag_chars_spin.value()
        self.settings.conversation_history_limit = self.hist_lim_spin.value()
        save_settings(self.settings)
        self._update_ctx_indicator()
        self.on_saved()
        QMessageBox.information(self, "Saved", "Model Performance & context budget settings saved.")

    def _save(self) -> None:
        self.settings.ollama_url = self.url_edit.text().strip()
        self.settings.ollama_exe = self.exe_edit.text().strip()
        self.settings.ollama_models_dir = self.models_edit.text().strip()
        self.settings.default_general_model = self.gen_edit.text().strip()
        self.settings.default_coding_model = self.cod_edit.text().strip()
        self.settings.active_model = self.settings.default_general_model
        self.settings.embedding_model = self.emb_edit.text().strip()
        self.settings.theme = self.theme_combo.currentText()
        self.settings.num_ctx = self.ctx_spin.value()
        self.settings.max_agent_steps = self.max_steps_spin.value()
        self.settings.backup_dir = self.bk_edit.text().strip()
        self.settings.adaptive_performance = self.adap_chk.isChecked()
        self.settings.offline_mode = self.offline_chk.isChecked()
        self.settings.research_online_enabled = self.research_chk.isChecked()
        self.settings.thinking_enabled = self.think_chk.isChecked()
        self.settings.system_prompt = self.sys_edit.text().strip()
        try:
            save_settings(self.settings)
            self.on_saved()
            QMessageBox.information(self, "Settings Saved", f"Saved to:\n{SETTINGS_PATH}")
        except Exception as exc:
            QMessageBox.warning(self, "Validation Error", str(exc))

    def refresh_memories(self) -> None:
        items = self.memory.list_all()
        self.mem_tbl.setRowCount(len(items))
        for r, m in enumerate(items):
            self.mem_tbl.setItem(r, 0, QTableWidgetItem(str(m["id"])))
            self.mem_tbl.setItem(r, 1, QTableWidgetItem(m["memory_type"]))
            self.mem_tbl.setItem(r, 2, QTableWidgetItem(m["scope_id"]))
            self.mem_tbl.setItem(r, 3, QTableWidgetItem(m["content"]))

    def _add_mem(self) -> None:
        mtype, ok = QInputDialog.getItem(self, "Memory Type", "Select tier:", list(MEMORY_TYPES), 1, False)
        if not ok:
            return
        txt, ok2 = QInputDialog.getMultiLineText(self, "Add Memory", "Content (user-approved preference or project note):")
        if ok2 and txt.strip():
            self.memory.add(mtype, txt.strip())
            self.refresh_memories()

    def _edit_mem(self) -> None:
        r = self.mem_tbl.currentRow()
        if r < 0:
            return
        mid = int(self.mem_tbl.item(r, 0).text())
        old = self.mem_tbl.item(r, 3).text()
        txt, ok = QInputDialog.getMultiLineText(self, "Edit Memory", "Updated content:", old)
        if ok and txt.strip():
            self.memory.edit(mid, txt.strip())
            self.refresh_memories()

    def _del_mem(self) -> None:
        r = self.mem_tbl.currentRow()
        if r >= 0:
            mid = int(self.mem_tbl.item(r, 0).text())
            if QMessageBox.question(self, "Delete Memory", f"Delete memory #{mid}?") == QMessageBox.StandardButton.Yes:
                self.memory.delete(mid)
                self.refresh_memories()
