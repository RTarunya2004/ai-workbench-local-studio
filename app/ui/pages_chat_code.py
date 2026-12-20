"""Upgraded V2.0 non-blocking pages: Home + Diagnostics, AI Chat (telemetry + RAG + partial save), Code Studio + Repo Agent."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import (
    CODE_DIR,
    GENERATED_ROOT,
    PROJECTS_DIR,
    WORKSPACE_ROOT,
    Settings,
)
from app.core.memory_manager import MemoryManager
from app.core.model_manager import ModelLifecycleManager
from app.core.performance import PerformanceMonitor
from app.core.security import wrap_untrusted_content
from app.core.task_manager import TaskManager
from app.engines.artifacts import LANG_EXTENSIONS, create_code_file, create_project_folder
from app.engines.code_runner import run_approved_code
from app.engines.coding_agent import (
    apply_patch_with_backup,
    build_patch_diff,
    get_git_diff,
    map_repository,
    rollback_patch,
    run_repo_tests,
    search_repository,
)
from app.engines.doc_reader import read_document
from app.engines.rag_engine import LocalRAGEngine
from app.ollama_client import OllamaClient
from app.storage import WorkbenchDB
from app.ui.widgets import Card, CodeEditor, format_bytes, open_path_os, reveal_in_explorer


class _StreamEventWorker(QThread):
    event = Signal(dict)
    failed = Signal(str)

    def __init__(self, settings: Settings, model: str, messages: List[Dict[str, Any]], think: bool, num_ctx: int, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.model = model
        self.messages = messages
        self.think = think
        self.num_ctx = num_ctx
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            client = OllamaClient(self.settings)
            for evt in client.chat_stream_events(
                self.model,
                self.messages,
                think=self.think,
                num_ctx=self.num_ctx,
                cancel_flag=lambda: self._cancelled,
            ):
                self.event.emit(evt)
        except Exception as exc:
            self.failed.emit(str(exc))


class HomePage(QWidget):
    """Non-blocking dashboard with live hardware/performance diagnostics."""

    def __init__(
        self,
        settings: Settings,
        db: WorkbenchDB,
        models_mgr: ModelLifecycleManager,
        tasks: TaskManager,
        perf: PerformanceMonitor,
        navigate: Callable[[int], None],
        refresh_global: Callable[[], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.db = db
        self.models_mgr = models_mgr
        self.tasks = tasks
        self.perf = perf
        self.navigate = navigate
        self.refresh_global = refresh_global
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)

        hdr = QHBoxLayout()
        tb = QVBoxLayout()
        t = QLabel("AI Workbench V2.0 — Command Center")
        t.setObjectName("pageTitle")
        sub = QLabel(f"Workspace: {WORKSPACE_ROOT}  •  Async Non-Blocking Architecture  •  Localhost Only")
        sub.setObjectName("muted")
        tb.addWidget(t)
        tb.addWidget(sub)
        hdr.addLayout(tb)
        hdr.addStretch()

        self.start_ollama_btn = QPushButton("Start Ollama")
        self.start_ollama_btn.setObjectName("accent")
        self.start_ollama_btn.clicked.connect(self._start_ollama)
        ref_b = QPushButton("Refresh Diagnostics")
        ref_b.clicked.connect(self.refresh_async)
        hdr.addWidget(self.start_ollama_btn)
        hdr.addWidget(ref_b)
        lay.addLayout(hdr)

        grid = QGridLayout()
        grid.setSpacing(10)
        self.c_ollama = Card("Ollama Status", "Checking...", "localhost:11434")
        self.c_model = Card("Active Model", self.settings.active_model, "Adaptive single-model policy")
        self.c_hw = Card("CPU / RAM", "—", "Adaptive profile pending")
        self.c_gpu = Card("GPU VRAM", "—", "nvidia-smi monitor")
        self.c_perf = Card("Latency / Speed", "—", "TTFT • tok/s • UI heartbeat")
        self.c_db = Card("DB / Knowledge", "—", "WAL • FTS5 • Artifacts")
        grid.addWidget(self.c_ollama, 0, 0)
        grid.addWidget(self.c_model, 0, 1)
        grid.addWidget(self.c_hw, 0, 2)
        grid.addWidget(self.c_gpu, 1, 0)
        grid.addWidget(self.c_perf, 1, 1)
        grid.addWidget(self.c_db, 1, 2)
        lay.addLayout(grid)

        quick = QHBoxLayout()
        for label, idx in [
            ("💬 Chat", 1), ("💻 Code", 2), ("🔎 Research", 3), ("🎓 Learn", 4),
            ("📚 RAG", 6), ("🤖 Agents", 7), ("📊 PPTX", 8), ("📈 XLSX", 9),
        ]:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, i=idx: self.navigate(i))
            quick.addWidget(b)
        lay.addLayout(quick)

        split = QSplitter(Qt.Orientation.Horizontal)
        lw = QWidget()
        ll = QVBoxLayout(lw)
        ll.setContentsMargins(0, 0, 4, 0)
        ll.addWidget(QLabel("Recent Generated Files (double-click to open)"))
        self.files_tbl = QTableWidget(0, 4)
        self.files_tbl.setHorizontalHeaderLabels(["Type", "Title", "Size", "Created"])
        self.files_tbl.horizontalHeader().setStretchLastSection(True)
        self.files_tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.files_tbl.cellDoubleClicked.connect(self._open_artifact)
        ll.addWidget(self.files_tbl)
        split.addWidget(lw)

        rw = QWidget()
        rl = QVBoxLayout(rw)
        rl.setContentsMargins(4, 0, 0, 0)
        rl.addWidget(QLabel("Live Performance & Job Queue"))
        self.diag_box = QPlainTextEdit()
        self.diag_box.setReadOnly(True)
        rl.addWidget(self.diag_box)
        split.addWidget(rw)
        split.setSizes([580, 390])
        lay.addWidget(split, 1)

    def _start_ollama(self) -> None:
        ok, msg = self.models_mgr.start_local_server()
        QMessageBox.information(self, "Ollama Starting", f"{msg}\n\nRefresh in ~3-5 seconds.") if ok else QMessageBox.warning(self, "Start Failed", msg)
        self.refresh_global()

    def _open_artifact(self, row: int, _col: int) -> None:
        it = self.files_tbl.item(row, 1)
        if it:
            p = it.data(Qt.ItemDataRole.UserRole)
            if p and Path(p).exists():
                open_path_os(p)

    def apply_status_snapshot(self, status: Dict[str, Any]) -> None:
        if status.get("online"):
            self.c_ollama.value_lbl.setText(f"Online ({status['version']})")
            self.c_ollama.sub_lbl.setText(f"{len(status['model_names'])} model(s) installed")
            self.start_ollama_btn.setVisible(False)
        else:
            self.c_ollama.value_lbl.setText("Offline")
            self.c_ollama.sub_lbl.setText("Click 'Start Ollama' to launch locally")
            self.start_ollama_btn.setVisible(True)

        self.c_model.value_lbl.setText(self.settings.active_model)
        adap = status.get("adaptive") or {}
        self.c_model.sub_lbl.setText(f"Tier: {adap.get('tier','—')} • num_ctx={adap.get('num_ctx','—')}")

        sys_s = status.get("system") or {}
        self.c_hw.value_lbl.setText(f"CPU {sys_s.get('cpu_pct', 0)}% • {sys_s.get('ram_free_gb', 0)} GB free")
        self.c_hw.sub_lbl.setText(f"RAM {sys_s.get('ram_used_pct', 0)}% of {sys_s.get('ram_total_gb', 0)} GB • D:\\ {sys_s.get('disk_free_gb', 0)} GB free")

        gpu = sys_s.get("gpu") or {}
        if gpu.get("available"):
            self.c_gpu.value_lbl.setText(f"{gpu['vram_free_mb']} MiB free")
            self.c_gpu.sub_lbl.setText(f"{gpu['name']} ({gpu['util_pct']}% util)")
        else:
            self.c_gpu.value_lbl.setText("N/A")
            self.c_gpu.sub_lbl.setText("CUDA metrics unavailable")

        ps = self.perf.summary()
        self.c_perf.value_lbl.setText(f"TTFT {ps['last_ttft_ms']}ms • {ps['last_tps']} tok/s")
        self.c_perf.sub_lbl.setText(f"UI beat: {ps['last_ui_heartbeat_ms']}ms • RAG: {ps['last_rag_ms']}ms")

        tbl_sum = status.get("db_summary") or {}
        self.c_db.value_lbl.setText(f"{tbl_sum.get('artifacts', 0)} files • {tbl_sum.get('documents', 0)} docs")
        self.c_db.sub_lbl.setText(f"SQLite {status.get('journal_mode','?').upper()} v{status.get('schema_v', 0)} • {tbl_sum.get('skills', 0)} skill(s)")

        arts = status.get("recent_artifacts") or []
        self.files_tbl.setRowCount(len(arts))
        for r, a in enumerate(arts):
            self.files_tbl.setItem(r, 0, QTableWidgetItem(a["kind"].upper()))
            ti = QTableWidgetItem(a["title"])
            ti.setData(Qt.ItemDataRole.UserRole, a["path"])
            self.files_tbl.setItem(r, 1, ti)
            self.files_tbl.setItem(r, 2, QTableWidgetItem(format_bytes(a["size_bytes"])))
            self.files_tbl.setItem(r, 3, QTableWidgetItem(a["created_at"]))

        jobs = self.tasks.active_jobs()
        lines = [
            f"Active Background Jobs: {len(jobs)}",
            *[f"  • [{j['job_id']}] {j['label']}" for j in jobs],
            f"Adaptive Memory Pressure: {adap.get('memory_pressure', False)}",
            f"Last Model Load: {ps['last_load_ms']} ms | Last Doc Gen: {ps['last_doc_gen_ms']} ms",
            f"Last DB Check: {self.db.last_query_ms()} ms | RAG Latency: {ps['last_rag_ms']} ms",
            "",
            "Recent Metrics:",
        ]
        for ev in ps["recent"][-8:]:
            lines.append(f"  {ev['metric']}: {ev['value']} {ev['unit']} ({ev['context']})")
        self.diag_box.setPlainText("\n".join(lines))

    def refresh_async(self) -> None:
        self.tasks.submit(
            "Dashboard Diagnostics Probe",
            lambda _tok, _prog: self._collect_snapshot(),
            on_done=self.apply_status_snapshot,
        )

    def _collect_snapshot(self) -> Dict[str, Any]:
        snap = self.models_mgr.probe_status()
        snap["db_summary"] = self.db.list_tables_summary()
        snap["journal_mode"] = self.db.journal_mode()
        snap["schema_v"] = self.db.schema_version()
        snap["recent_artifacts"] = self.db.list_artifacts(limit=15)
        return snap


class ChatPage(QWidget):
    def __init__(
        self,
        settings: Settings,
        db: WorkbenchDB,
        memory: MemoryManager,
        rag: LocalRAGEngine,
        models_mgr: ModelLifecycleManager,
        perf: PerformanceMonitor,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.db = db
        self.memory = memory
        self.rag = rag
        self.models_mgr = models_mgr
        self.perf = perf
        self.current_conv_id: Optional[int] = None
        self.worker: Optional[_StreamEventWorker] = None
        self._partial_buf: List[str] = []
        self._active_model: str = settings.active_model
        self.attached_context: str = ""
        self._build_ui()
        self.reload_conversations()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        left = QWidget()
        left.setMaximumWidth(250)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        t_new = QPushButton("+ New Conversation")
        t_new.setObjectName("primary")
        t_new.clicked.connect(self.new_conversation)
        ll.addWidget(t_new)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search history...")
        self.search_edit.textChanged.connect(self.reload_conversations)
        ll.addWidget(self.search_edit)
        self.conv_list = QListWidget()
        self.conv_list.currentItemChanged.connect(self._on_select_conv)
        ll.addWidget(self.conv_list, 1)
        rb = QHBoxLayout()
        ren = QPushButton("Rename")
        ren.clicked.connect(self.rename_conversation)
        dele = QPushButton("Delete")
        dele.setObjectName("danger")
        dele.clicked.connect(self.delete_conversation)
        rb.addWidget(ren)
        rb.addWidget(dele)
        ll.addLayout(rb)
        root.addWidget(left)

        right = QVBoxLayout()
        hdr = QHBoxLayout()
        title = QLabel("AI Chat (Streaming + Memory + RAG)")
        title.setObjectName("pageTitle")
        hdr.addWidget(title)
        hdr.addStretch()
        self.rag_chk = QCheckBox("Use Knowledge RAG")
        self.think_chk = QCheckBox("Thinking")
        self.think_chk.setChecked(self.settings.thinking_enabled)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(170)
        self.model_combo.addItems([self.settings.default_general_model, self.settings.default_coding_model])
        hdr.addWidget(self.rag_chk)
        hdr.addWidget(self.think_chk)
        hdr.addWidget(self.model_combo)
        attach_b = QPushButton("Attach")
        attach_b.clicked.connect(self._attach_file)
        copy_b = QPushButton("Copy Last")
        copy_b.clicked.connect(self._copy_last)
        exp_b = QPushButton("Export MD")
        exp_b.clicked.connect(self._export_chat)
        hdr.addWidget(attach_b)
        hdr.addWidget(copy_b)
        hdr.addWidget(exp_b)
        right.addLayout(hdr)

        self.sys_edit = QLineEdit(self.settings.system_prompt)
        right.addWidget(self.sys_edit)

        self.metrics_lbl = QLabel("Idle — Ready for local streaming inference.")
        self.metrics_lbl.setObjectName("muted")
        right.addWidget(self.metrics_lbl)

        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        right.addWidget(self.transcript, 1)

        inp = QHBoxLayout()
        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setMaximumHeight(88)
        self.prompt_edit.setPlaceholderText("Ask anything offline (supports citations if Knowledge RAG is checked)...")
        inp.addWidget(self.prompt_edit, 1)
        btns = QVBoxLayout()
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("primary")
        self.send_btn.clicked.connect(self.send_message)
        self.stop_btn = QPushButton("Cancel")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop_stream)
        btns.addWidget(self.send_btn)
        btns.addWidget(self.stop_btn)
        inp.addLayout(btns)
        right.addLayout(inp)
        root.addLayout(right, 1)

    def sync_models(self, models: List[str]) -> None:
        if not models:
            return
        cur = self.model_combo.currentText()
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if cur in models:
            self.model_combo.setCurrentText(cur)
        elif self.settings.active_model in models:
            self.model_combo.setCurrentText(self.settings.active_model)

    def reload_conversations(self) -> None:
        search = self.search_edit.text() if hasattr(self, "search_edit") else ""
        self.conv_list.blockSignals(True)
        self.conv_list.clear()
        convs = self.db.list_conversations(search=search)
        for c in convs:
            it = QListWidgetItem(c["title"])
            it.setData(Qt.ItemDataRole.UserRole, c["id"])
            self.conv_list.addItem(it)
        self.conv_list.blockSignals(False)
        if convs:
            self.conv_list.setCurrentRow(0)
            self._load_conversation(convs[0]["id"])
        else:
            self.current_conv_id = None
            self.transcript.clear()

    def new_conversation(self) -> None:
        cid = self.db.create_conversation("New Chat", self.model_combo.currentText() or self.settings.active_model, self.sys_edit.text())
        self.search_edit.clear()
        self.reload_conversations()
        for i in range(self.conv_list.count()):
            if self.conv_list.item(i).data(Qt.ItemDataRole.UserRole) == cid:
                self.conv_list.setCurrentRow(i)
                break
        self.attached_context = ""

    def rename_conversation(self) -> None:
        if not self.current_conv_id:
            return
        new_t, ok = QInputDialog.getText(self, "Rename Conversation", "New title:")
        if ok and new_t.strip():
            self.db.rename_conversation(self.current_conv_id, new_t.strip())
            self.reload_conversations()

    def delete_conversation(self) -> None:
        if not self.current_conv_id:
            return
        if QMessageBox.question(self, "Delete Conversation", "Delete this local conversation permanently?") == QMessageBox.StandardButton.Yes:
            self.db.delete_conversation(self.current_conv_id)
            self.reload_conversations()

    def _on_select_conv(self, cur: Optional[QListWidgetItem], _prev) -> None:
        if cur:
            self._load_conversation(int(cur.data(Qt.ItemDataRole.UserRole)))

    def _load_conversation(self, cid: int) -> None:
        self.current_conv_id = cid
        msgs = self.db.get_messages(cid)
        parts = [f"[{'YOU' if m['role']=='user' else 'AI ('+(m.get('model') or 'local')+')'}]\n{m['content']}\n" for m in msgs]
        self.transcript.setPlainText("\n".join(parts))
        self.transcript.verticalScrollBar().setValue(self.transcript.verticalScrollBar().maximum())

    def _attach_file(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Attach Local Document (Read-Only)", str(GENERATED_ROOT))
        if not fp:
            return
        try:
            doc = read_document(fp, max_chars=10000)
            wrapped, flags = wrap_untrusted_content(doc["meta"]["name"], doc["text"])
            self.attached_context = f"\n\n{wrapped}"
            warn = f" • {len(flags)} injection signal(s) quarantined" if flags else ""
            self.metrics_lbl.setText(f"Attached: {doc['meta']['name']} ({doc['meta']['char_count']} chars{warn})")
        except Exception as exc:
            QMessageBox.warning(self, "Read Failed", str(exc))

    def _copy_last(self) -> None:
        if not self.current_conv_id:
            return
        msgs = [m for m in self.db.get_messages(self.current_conv_id) if m["role"] == "assistant"]
        if msgs:
            QApplication.clipboard().setText(msgs[-1]["content"])

    def _export_chat(self) -> None:
        if not self.current_conv_id:
            return
        fp, _ = QFileDialog.getSaveFileName(self, "Export Conversation", str(GENERATED_ROOT / "chat_export.md"), "Markdown (*.md);;Text (*.txt)")
        if fp:
            Path(fp).write_text(self.transcript.toPlainText(), encoding="utf-8")

    def send_message(self) -> None:
        text = self.prompt_edit.toPlainText().strip()
        if not text or (self.worker and self.worker.isRunning()):
            return
        if not self.current_conv_id:
            title = text[:40] + ("..." if len(text) > 40 else "")
            self.current_conv_id = self.db.create_conversation(title, self.model_combo.currentText(), self.sys_edit.text())

        model = self.model_combo.currentText() or self.settings.active_model
        self._active_model = model
        self._partial_buf = []
        rag_note = ""
        user_payload = text + self.attached_context
        self.attached_context = ""

        if self.rag_chk.isChecked():
            from app.core.context_manager import pack_chunks_to_budget
            hits = self.rag.hybrid_search(text, top_k=max(4, self.settings.rag_top_k * 2))
            self.perf.record("rag_query", self.rag.last_latency_ms, "ms", f"hits={len(hits)}")
            if hits:
                packed, _tok, _comp = pack_chunks_to_budget(
                    hits, query=text, max_tokens=max(260, int(self.models_mgr.adaptive_num_ctx() * 0.35)),
                    max_chars_per_doc=self.settings.rag_max_chars_per_doc,
                    max_docs=self.settings.rag_top_k, compress=True,
                )
                blocks = []
                for i, h in enumerate(packed, start=1):
                    w, _f = wrap_untrusted_content(f"{h['doc_title']} p.{h['page_num']}", h["packed_text"])
                    blocks.append(f"[{i}] {h['doc_title']} ({h['section']}, p.{h['page_num']}):\n{w}")
                user_payload = f"{user_payload}\n\nGrounded Knowledge Sources (cite [1], [2]...):\n" + "\n\n".join(blocks)
                rag_note = f" • RAG: {len(packed)}/{len(hits)} compressed ({self.rag.last_latency_ms}ms)"

        self.db.add_message(self.current_conv_id, "user", text, model)
        self.prompt_edit.clear()

        from app.core.context_manager import compute_context_budget
        mem_block = self.memory.format_for_prompt(text)
        sys_txt = self.sys_edit.text().strip()
        if mem_block:
            sys_txt = f"{sys_txt}\n\n{mem_block}"
        hist_summary, recent_msgs = self.memory.build_context_window(
            self.db.get_messages(self.current_conv_id)[:-1],
            history_limit=self.settings.conversation_history_limit,
            max_history_tokens=max(300, int(self.models_mgr.adaptive_num_ctx() * 0.25)),
        )
        if hist_summary:
            sys_txt = f"{sys_txt}\n\n{hist_summary}"

        msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_txt}] if sys_txt else []
        msgs.extend(recent_msgs)
        msgs.append({"role": "user", "content": user_payload})

        eff_ctx = self.models_mgr.adaptive_num_ctx()
        b_chat = compute_context_budget(
            model,
            OllamaClient(self.settings).get_model_context_length(model),
            self.settings,
            system_prompt=sys_txt,
            user_prompt=text,
            context_text="\n".join(m["content"] for m in recent_msgs) + (user_payload if len(user_payload) > len(text) else ""),
            effective_ctx_override=eff_ctx,
        )

        self.transcript.appendPlainText(f"[YOU]\n{text}\n")
        self.transcript.appendPlainText(f"[AI ({model})]")
        self.send_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.metrics_lbl.setText(
            f"Ctx: {b_chat.total_input_tokens}/{b_chat.safe_input_budget} tok ({b_chat.usage_pct}%){rag_note} • Starting '{model}'..."
        )

        self.worker = _StreamEventWorker(
            self.settings,
            model,
            msgs,
            think=self.think_chk.isChecked(),
            num_ctx=b_chat.effective_ctx,
            parent=self,
        )
        self.worker.event.connect(self._on_event)
        self.worker.failed.connect(self._on_fail)
        self.worker.start()

    def _on_event(self, evt: Dict[str, Any]) -> None:
        et = evt.get("type")
        if et == "status":
            self.metrics_lbl.setText(evt.get("text", ""))
        elif et == "token":
            tok = evt["text"]
            self._partial_buf.append(tok)
            cur = self.transcript.textCursor()
            cur.movePosition(cur.MoveOperation.End)
            cur.insertText(tok)
            self.transcript.setTextCursor(cur)
            self.transcript.verticalScrollBar().setValue(self.transcript.verticalScrollBar().maximum())
        elif et in {"done", "cancelled"}:
            full = "".join(self._partial_buf)
            if et == "cancelled":
                full += "\n[cancelled — partial response preserved]"
                self.transcript.appendPlainText("\n[cancelled — partial response preserved]\n")
            else:
                self.transcript.appendPlainText("\n")
            if self.current_conv_id and full.strip():
                self.db.add_message(self.current_conv_id, "assistant", full, self._active_model)
            self.perf.record("ttft", float(evt.get("ttft_ms", 0)), "ms", self._active_model)
            self.perf.record("tps", float(evt.get("tps", 0)), "tok/s", self._active_model)
            if evt.get("load_ms"):
                self.perf.record("model_load", float(evt["load_ms"]), "ms", self._active_model)
            self.metrics_lbl.setText(
                f"{et.upper()} • Model: {self._active_model} • TTFT: {evt.get('ttft_ms',0)}ms • "
                f"Speed: {evt.get('tps',0)} tok/s • Tokens: {evt.get('tokens',0)} • {evt.get('elapsed_s',0)}s"
            )
            self.send_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

    def _on_fail(self, err: str) -> None:
        partial = "".join(self._partial_buf)
        if self.current_conv_id and partial.strip():
            self.db.add_message(self.current_conv_id, "assistant", f"{partial}\n[error: {err}]", self._active_model)
        self.transcript.appendPlainText(f"\n[ERROR] {err} (partial output saved if any)\n")
        self.metrics_lbl.setText(f"ERROR: {err}")
        self.send_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def _stop_stream(self) -> None:
        if self.worker:
            self.worker.cancel()


class CodeStudioPage(QWidget):
    """Code Studio + Antigravity-style Repository Agent (repo map, diff patch, backup/rollback, tests)."""

    LANGUAGES = ["Python", "C", "C++", "Java", "JavaScript", "TypeScript", "SQL", "HTML", "CSS", "Bash", "PowerShell"]
    ACTIONS = ["Generate", "Explain", "Debug", "Refactor", "Optimize", "Review Errors", "Explain Algorithm", "Generate Docs"]

    def __init__(self, settings: Settings, db: WorkbenchDB, tasks: TaskManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.db = db
        self.tasks = tasks
        self._last_patch: Optional[Dict[str, Any]] = None
        self._last_backup_dir: Optional[str] = None
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        t = QLabel("Code Studio & Repository Agent")
        t.setObjectName("pageTitle")
        lay.addWidget(t)

        tabs = QTabWidget()
        # --- Tab 1: Single-file studio (preserved from v1.0, now non-blocking!) ---
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        hdr = QHBoxLayout()
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(self.LANGUAGES)
        self.action_combo = QComboBox()
        self.action_combo.addItems(self.ACTIONS)
        self.model_combo = QComboBox()
        self.model_combo.addItems([self.settings.default_coding_model, self.settings.default_general_model])
        hdr.addWidget(QLabel("Lang:"))
        hdr.addWidget(self.lang_combo)
        hdr.addWidget(QLabel("Action:"))
        hdr.addWidget(self.action_combo)
        hdr.addWidget(self.model_combo)
        hdr.addStretch()
        l1.addLayout(hdr)

        pr = QHBoxLayout()
        self.task_input = QLineEdit()
        self.task_input.setPlaceholderText("Describe code to generate, debug, or explain...")
        self.gen_btn = QPushButton("Run Local Coding AI")
        self.gen_btn.setObjectName("primary")
        self.gen_btn.clicked.connect(self._run_ai)
        pr.addWidget(self.task_input, 1)
        pr.addWidget(self.gen_btn)
        l1.addLayout(pr)

        sp = QSplitter(Qt.Orientation.Vertical)
        self.editor = CodeEditor()
        sp.addWidget(self.editor)
        ow = QWidget()
        ol = QVBoxLayout(ow)
        ol.setContentsMargins(0, 4, 0, 0)
        bar = QHBoxLayout()
        self.fname_edit = QLineEdit("solution.py")
        self.fname_edit.setMaximumWidth(200)
        bar.addWidget(QLabel("File:"))
        bar.addWidget(self.fname_edit)
        bar.addStretch()
        cp = QPushButton("Copy")
        cp.clicked.connect(lambda: QApplication.clipboard().setText(self.editor.toPlainText()))
        sv = QPushButton("Save to Code\\")
        sv.setObjectName("accent")
        sv.clicked.connect(self._save_code)
        rn = QPushButton("Run (Approval Required)")
        rn.clicked.connect(self._run_with_approval)
        bar.addWidget(cp)
        bar.addWidget(sv)
        bar.addWidget(rn)
        ol.addLayout(bar)
        self.output_box = QPlainTextEdit()
        self.output_box.setReadOnly(True)
        ol.addWidget(self.output_box)
        sp.addWidget(ow)
        sp.setSizes([380, 180])
        l1.addWidget(sp, 1)
        tabs.addTab(t1, "Single-File Editor")

        # --- Tab 2: Repository Agent (Antigravity-style workflow) ---
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        rb = QHBoxLayout()
        self.repo_edit = QLineEdit(str(PROJECTS_DIR))
        b_pick = QPushButton("Open Repo...")
        b_pick.clicked.connect(self._pick_repo)
        b_map = QPushButton("Map Repo")
        b_map.setObjectName("primary")
        b_map.clicked.connect(self._map_repo)
        b_git = QPushButton("Git Diff")
        b_git.clicked.connect(self._show_git_diff)
        b_test = QPushButton("Run Tests (Approve)")
        b_test.clicked.connect(self._run_tests)
        rb.addWidget(self.repo_edit, 1)
        rb.addWidget(b_pick)
        rb.addWidget(b_map)
        rb.addWidget(b_git)
        rb.addWidget(b_test)
        l2.addLayout(rb)

        sr = QHBoxLayout()
        self.search_q = QLineEdit()
        self.search_q.setPlaceholderText("Search repository symbols/text...")
        b_srch = QPushButton("Search")
        b_srch.clicked.connect(self._search_repo)
        sr.addWidget(self.search_q, 1)
        sr.addWidget(b_srch)
        l2.addLayout(sr)

        self.repo_out = QPlainTextEdit()
        self.repo_out.setReadOnly(True)
        self.repo_out.setPlaceholderText("Repository map, search hits, unified diff, and test output appear here...")
        l2.addWidget(self.repo_out, 1)

        pr2 = QHBoxLayout()
        self.patch_json_edit = QPlainTextEdit('[{"path":"hello.py","content":"def hello():\\n    return \\"hi\\"\\n"}]')
        self.patch_json_edit.setMaximumHeight(95)
        pr2.addWidget(self.patch_json_edit, 1)
        pv = QVBoxLayout()
        b_prev = QPushButton("Preview Diff")
        b_prev.clicked.connect(self._preview_patch)
        b_app = QPushButton("Apply Patch (Backup+Approve)")
        b_app.setObjectName("accent")
        b_app.clicked.connect(self._apply_patch)
        b_rb = QPushButton("Rollback Last Patch")
        b_rb.setObjectName("danger")
        b_rb.clicked.connect(self._rollback)
        pv.addWidget(b_prev)
        pv.addWidget(b_app)
        pv.addWidget(b_rb)
        pr2.addLayout(pv)
        l2.addLayout(pr2)
        tabs.addTab(t2, "Repository Agent & Diff Patch")

        lay.addWidget(tabs, 1)

    def sync_models(self, models: List[str]) -> None:
        if not models:
            return
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if self.settings.default_coding_model in models:
            self.model_combo.setCurrentText(self.settings.default_coding_model)

    def _run_ai(self) -> None:
        task = self.task_input.text().strip()
        existing = self.editor.toPlainText().strip()
        if not task and not existing:
            return
        lang = self.lang_combo.currentText()
        action = self.action_combo.currentText()
        model = self.model_combo.currentText() or self.settings.default_coding_model
        prompt = f"Language: {lang}\nAction: {action}\nInstruction: {task or action + ' the provided code.'}"
        if existing:
            prompt += f"\n\nExisting code:\n```{lang.lower()}\n{existing}\n```"
        if action in {"Generate", "Debug", "Refactor", "Optimize"}:
            prompt += f"\n\nProvide clean working {lang} code in a fenced code block, then briefly explain."
        self.gen_btn.setEnabled(False)
        self.output_box.setPlainText(f"Calling '{model}' asynchronously...")
        client = OllamaClient(self.settings)
        self.tasks.submit(
            f"Code Studio ({action})",
            lambda _t, _p: client.chat(model, [{"role": "system", "content": "Senior software engineer. Write clean, safe code."}, {"role": "user", "content": prompt}], think=False, temperature=0.2),
            on_done=lambda res: self._on_ai_ok(res, action, lang),
            on_error=lambda err: (self.gen_btn.setEnabled(True), self.output_box.setPlainText(f"[ERROR] {err}")),
        )

    def _on_ai_ok(self, res: Dict[str, Any], action: str, lang: str) -> None:
        self.gen_btn.setEnabled(True)
        content = (res.get("message") or {}).get("content", "")
        self.output_box.setPlainText(content)
        m = re.search(r"```[A-Za-z0-9_+#-]*\s*\n(.*?)```", content, flags=re.DOTALL)
        if m and action in {"Generate", "Debug", "Refactor", "Optimize"}:
            self.editor.setPlainText(m.group(1).strip())
            ext = LANG_EXTENSIONS.get(lang.lower(), ".txt")
            if not self.fname_edit.text().endswith(ext):
                self.fname_edit.setText(Path(self.fname_edit.text() or "solution").stem + ext)

    def _save_code(self) -> None:
        code = self.editor.toPlainText()
        if not code.strip():
            return
        res = create_code_file(code, self.fname_edit.text() or "solution.py", language=self.lang_combo.currentText())
        self.db.register_artifact("code", Path(res["path"]).name, res["path"], res["size_bytes"], self.model_combo.currentText(), res["validated"], res["details"])
        QMessageBox.information(self, "Saved", f"{res['details']}\n\n{res['path']}")

    def _run_with_approval(self) -> None:
        code = self.editor.toPlainText()
        if not code.strip():
            return
        lang = self.lang_combo.currentText()
        ans = QMessageBox.question(self, "Approve Code Execution", f"Execute {lang} code in isolated workspace:\n{CODE_DIR}\n(30s timeout)?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if ans != QMessageBox.StandardButton.Yes:
            self.output_box.appendPlainText("\n[CANCELLED] User denied execution.")
            return
        self.output_box.setPlainText("Running approved code asynchronously...")
        self.tasks.submit(
            f"Run {lang} (Approved)",
            lambda _t, _p: run_approved_code(code, lang, workspace_dir=CODE_DIR, user_approved=True, timeout_sec=30),
            on_done=lambda res: self.output_box.setPlainText(f"EXIT={res['exit_code']}\n[STDOUT]\n{res['stdout']}\n[STDERR]\n{res['stderr']}"),
            on_error=lambda err: self.output_box.setPlainText(f"[ERROR] {err}"),
        )

    def _pick_repo(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Local Repository", str(WORKSPACE_ROOT))
        if d:
            self.repo_edit.setText(d)

    def _map_repo(self) -> None:
        rp = self.repo_edit.text().strip()
        self.tasks.submit("Map Repository", lambda _t, _p: map_repository(rp), on_done=lambda info: self.repo_out.setPlainText(json.dumps(info, indent=2)), on_error=lambda e: self.repo_out.setPlainText(f"[ERROR] {e}"))

    def _search_repo(self) -> None:
        rp, q = self.repo_edit.text().strip(), self.search_q.text().strip()
        self.tasks.submit("Search Repo", lambda _t, _p: search_repository(rp, q), on_done=lambda hits: self.repo_out.setPlainText("\n".join(f"{h['file']}:{h['line']}  {h['text']}" for h in hits) or "No matches."), on_error=lambda e: self.repo_out.setPlainText(f"[ERROR] {e}"))

    def _show_git_diff(self) -> None:
        rp = self.repo_edit.text().strip()
        self.tasks.submit("Git Diff", lambda _t, _p: get_git_diff(rp), on_done=self.repo_out.setPlainText, on_error=lambda e: self.repo_out.setPlainText(f"[ERROR] {e}"))

    def _preview_patch(self) -> None:
        try:
            changes = json.loads(self.patch_json_edit.toPlainText())
            patch = build_patch_diff(self.repo_edit.text().strip(), changes)
            self._last_patch = patch
            self.repo_out.setPlainText(patch["unified_diff"])
        except Exception as exc:
            QMessageBox.warning(self, "Patch Preview Error", str(exc))

    def _apply_patch(self) -> None:
        if not self._last_patch:
            self._preview_patch()
        if not self._last_patch:
            return
        ans = QMessageBox.question(self, "Approve Multi-File Patch", f"Apply patch to {len(self._last_patch['changes'])} file(s) in:\n{self._last_patch['root']}\n(Automatic backup created first)?")
        if ans != QMessageBox.StandardButton.Yes:
            return
        res = apply_patch_with_backup(self._last_patch["root"], self._last_patch, user_approved=True)
        self._last_backup_dir = res["backup_dir"]
        self.db.log_audit("INFO", "coding_agent", f"Applied multi-file patch ({res['modified_count']} files); backup={res['backup_dir']}")
        self.repo_out.appendPlainText(f"\n[PATCH APPLIED] Backup: {res['backup_dir']}")

    def _rollback(self) -> None:
        if not self._last_backup_dir:
            QMessageBox.information(self, "No Backup", "No recent patch backup recorded in this session.")
            return
        res = rollback_patch(self._last_backup_dir)
        self.repo_out.appendPlainText(f"\n[ROLLBACK OK] Restored={res['restored']}, removed_new={res['removed_new_files']}")

    def _run_tests(self) -> None:
        rp = self.repo_edit.text().strip()
        if QMessageBox.question(self, "Approve Test Run", f"Run `python -m unittest discover -v` inside:\n{rp}?") != QMessageBox.StandardButton.Yes:
            return
        self.tasks.submit(
            "Repo Unit Tests",
            lambda _t, _p: run_repo_tests(rp, user_approved=True),
            on_done=lambda r: self.repo_out.setPlainText(f"EXIT={r['exit_code']} OK={r['ok']}\n{r['stdout']}\n{r['stderr']}"),
            on_error=lambda e: self.repo_out.setPlainText(f"[ERROR] {e}"),
        )
