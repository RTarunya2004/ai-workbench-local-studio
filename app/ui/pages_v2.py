"""New V2.0 Studio pages: Research, Learning, Skill Library, Knowledge RAG, Agent Workspace, Task History, Security Center."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import GENERATED_ROOT, SKILLS_DIR, TEMP_DIR, Settings, save_settings
from app.core.backup_manager import create_encrypted_backup, verify_and_restore_backup
from app.core.orchestrator import SPECIALIZED_AGENTS, AgentOrchestrator
from app.core.security import ApprovalLevel, detect_prompt_injection
from app.core.task_manager import CancellationToken, TaskManager
from app.engines.learning_studio import detect_media_capabilities, extract_reference_content, learn_skill_from_reference
from app.engines.rag_engine import LocalRAGEngine
from app.engines.research_engine import estimate_research_context, research_urls_locally
from app.engines.skill_library import SKILL_CATEGORIES, SkillLibrary
from app.storage import WorkbenchDB
from app.ui.widgets import format_bytes, reveal_in_explorer


class ResearchStudioPage(QWidget):
    """Offline Knowledge vs Explicit Online Research Mode (local Ollama synthesis only)."""

    def __init__(self, settings: Settings, rag: LocalRAGEngine, tasks: TaskManager, on_mode_change: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.rag = rag
        self.tasks = tasks
        self.on_mode_change = on_mode_change
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        hdr = QHBoxLayout()
        t = QLabel("Research Studio (Offline Inference)")
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        self.online_chk = QCheckBox("Enable Online Research Fetch (HTTPS only)")
        self.online_chk.setChecked(self.settings.research_online_enabled)
        self.online_chk.toggled.connect(self._toggle_online)
        hdr.addWidget(self.online_chk)
        lay.addLayout(hdr)

        sub = QLabel("Fetches ONLY user-approved public URLs when Online Research is enabled, blocks SSRF/private IPs, scans for prompt injection, archives locally, and synthesizes using your local Ollama model.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        form = QFormLayout()
        self.q_edit = QLineEdit()
        self.q_edit.setPlaceholderText("Research question...")
        self.urls_edit = QPlainTextEdit()
        self.urls_edit.setMaximumHeight(90)
        self.urls_edit.setPlaceholderText("Enter one approved public HTTPS URL per line...")
        self.archive_chk = QCheckBox("Archive chunked pages into local Knowledge Library (RAG)")
        self.archive_chk.setChecked(True)
        self.local_only_chk = QCheckBox("Use Existing Local RAG Only (no web fetch)")
        self.ctx_bar = QProgressBar()
        self.ctx_bar.setRange(0, 100)
        self.ctx_lbl = QLabel("Context budget ready — click 'Check Context Budget' before generating.")
        self.ctx_lbl.setObjectName("muted")
        self.ctx_lbl.setWordWrap(True)
        form.addRow("Question:", self.q_edit)
        form.addRow("Approved URLs:", self.urls_edit)
        form.addRow("", self.archive_chk)
        form.addRow("", self.local_only_chk)
        form.addRow("Context Usage:", self.ctx_bar)
        form.addRow("", self.ctx_lbl)
        lay.addLayout(form)

        row = QHBoxLayout()
        b_budget = QPushButton("Check Context Budget")
        b_budget.clicked.connect(self._check_budget)
        self.go_btn = QPushButton("Run 8-Stage Research Pipeline")
        self.go_btn.setObjectName("primary")
        self.go_btn.clicked.connect(self._run_research)
        row.addWidget(b_budget)
        row.addWidget(self.go_btn)
        row.addStretch()
        lay.addLayout(row)

        self.out_view = QPlainTextEdit()
        self.out_view.setReadOnly(True)
        self.out_view.setPlaceholderText("Stage-by-stage progress, cited synthesis, preserved URLs/dates, gaps, and saved run path appear here...")
        lay.addWidget(self.out_view, 1)

    def _toggle_online(self, enabled: bool) -> None:
        self.settings.research_online_enabled = enabled
        save_settings(self.settings)
        self.on_mode_change()

    def _check_budget(self) -> None:
        q = self.q_edit.text().strip() or "Research question"
        urls = [ln.strip() for ln in self.urls_edit.toPlainText().splitlines() if ln.strip()]
        self.tasks.submit(
            "Estimate Research Context",
            lambda _t, _p: estimate_research_context(q, urls, self.settings),
            on_done=self._apply_budget,
            on_error=lambda e: self.ctx_lbl.setText(f"[BUDGET ERROR] {e}"),
        )

    def _apply_budget(self, b: Dict[str, Any]) -> None:
        pct = int(min(100, b.get("usage_pct", 0)))
        self.ctx_bar.setValue(pct)
        self.ctx_lbl.setText(
            f"Model max ctx: {b['model_max_ctx']} | Effective num_ctx: {b['effective_ctx']} | "
            f"Safe input: {b['safe_input_budget']} tok | Est. used: {b['total_input_tokens']} tok ({b['usage_pct']}%) | "
            f"Reserved out: {b['reserved_output_space']} tok"
            + (f" | WARN: {' ; '.join(b['warnings'])}" if b.get("warnings") else "")
        )

    def _run_research(self) -> None:
        q = self.q_edit.text().strip()
        urls = [ln.strip() for ln in self.urls_edit.toPlainText().splitlines() if ln.strip()]
        local_only = self.local_only_chk.isChecked()
        if not q or (not urls and not local_only):
            QMessageBox.information(self, "Missing Input", "Enter a question and at least one approved URL (or check 'Use Existing Local RAG Only').")
            return
        self.go_btn.setEnabled(False)
        self.out_view.setPlainText("Starting 8-stage budgeted research pipeline...")
        self.tasks.submit(
            "8-Stage Research Pipeline",
            lambda _t, prog: research_urls_locally(
                q, urls, self.settings, rag=self.rag,
                archive_to_rag=self.archive_chk.isChecked(),
                progress_cb=prog,
                use_existing_rag_only=local_only,
            ),
            on_progress=self.out_view.appendPlainText,
            on_done=self._on_done,
            on_error=lambda e: (self.go_btn.setEnabled(True), self.out_view.appendPlainText(f"\n[BLOCKED / ERROR] {e}")),
        )

    def _on_done(self, res: Dict[str, Any]) -> None:
        self.go_btn.setEnabled(True)
        b_final = (res.get("budgets") or {}).get("stage8")
        if b_final:
            self._apply_budget(b_final)
        lines = [
            f"=== FINAL REPORT ({res.get('elapsed_ms', 0):.0f} ms) ===",
            res.get("answer", ""),
            "",
            "--- RESEARCH GAPS ---",
            (res.get("stages") or {}).get("7_research_gaps", ""),
            "",
            "--- SOURCES ---",
        ]
        for i, s in enumerate(res.get("sources") or [], start=1):
            lines.append(f"[{i}] {s['title']} | {s['url']} | date: {s['published_date']} | chunks: {s.get('chunks', 0)}")
        if res.get("recovery_events"):
            lines.append(f"\n[RECOVERY] Auto-recovered from {len(res['recovery_events'])} context overflow event(s).")
        if res.get("injection_flags"):
            lines.append(f"\n[SECURITY] Quarantined {len(res['injection_flags'])} potential prompt-injection pattern(s).")
        if res.get("errors"):
            lines.append("\n[ERRORS]\n" + "\n".join(res["errors"]))
        lines.append(f"\nSaved run diagnostics: {res.get('run_file', '')}")
        self.out_view.setPlainText("\n".join(lines))


class LearningStudioPage(QWidget):
    """Reference -> Extract -> Understand -> Generate Skill -> Review -> Publish."""

    def __init__(self, settings: Settings, skills: SkillLibrary, tasks: TaskManager, on_skill_saved: Callable[[], None], parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.skills = skills
        self.tasks = tasks
        self.on_skill_saved = on_skill_saved
        self._extracted_text = ""
        self._source_label = "manual_input"
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        t = QLabel("Learning & Skill Studio")
        t.setObjectName("pageTitle")
        lay.addWidget(t)
        caps = detect_media_capabilities()
        sub = QLabel(
            f"Pipeline: IMPORT -> EXTRACT -> STRUCTURE -> GENERATE SKILL -> REVIEW -> APPROVE  |  "
            f"Vision: ON  •  Whisper: {'YES' if caps.get('faster_whisper') else 'NO'}  •  "
            f"FFmpeg: {'YES' if caps['ffmpeg'] else 'NO'}  •  Tesseract: {'YES' if caps['tesseract'] else 'optional'}"
        )
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        r1 = QHBoxLayout()
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Skill / lesson title (e.g., Excel Charting Workflow)")
        b_imp = QPushButton("1. Import Reference (Doc / Image / Video / SRT)")
        b_imp.clicked.connect(self._import_ref)
        b_gen = QPushButton("2. Generate Draft Skill (AI)")
        b_gen.setObjectName("primary")
        b_gen.clicked.connect(self._generate_skill)
        r1.addWidget(self.title_edit, 1)
        r1.addWidget(b_imp)
        r1.addWidget(b_gen)
        lay.addLayout(r1)

        split = QSplitter()
        self.ref_view = QPlainTextEdit()
        self.ref_view.setPlaceholderText("Extracted reference text / transcript / Vision notes appear here (or paste directly)...")
        self.skill_view = QPlainTextEdit()
        self.skill_view.setReadOnly(True)
        self.skill_view.setPlaceholderText("Generated SKILL.md draft + security scan report appear here...")
        split.addWidget(self.ref_view)
        split.addWidget(self.skill_view)
        lay.addWidget(split, 1)

        self.status_lbl = QLabel("Originals are never modified. New skills enter as 'draft' until approved in Skill Library.")
        self.status_lbl.setObjectName("muted")
        lay.addWidget(self.status_lbl)

    def _import_ref(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Import Reference", str(GENERATED_ROOT))
        if not fp:
            return
        self._source_label = Path(fp).name
        if not self.title_edit.text().strip():
            self.title_edit.setText(Path(fp).stem)
        self.status_lbl.setText(f"Extracting '{self._source_label}' in background...")
        self.tasks.submit(
            f"Extract {self._source_label}",
            lambda _t, _p: extract_reference_content(fp, self.settings),
            on_done=lambda res: (
                self.ref_view.setPlainText(res["text"]),
                self.status_lbl.setText(f"Extracted ({res['kind']}): {res['note']}"),
            ),
            on_error=lambda e: self.status_lbl.setText(f"[EXTRACT ERROR] {e}"),
        )

    def _generate_skill(self) -> None:
        txt = self.ref_view.toPlainText().strip()
        title = self.title_edit.text().strip() or "Learned Skill"
        if not txt:
            QMessageBox.information(self, "No Reference", "Import a reference or paste text first.")
            return
        self.status_lbl.setText("Generating structured SKILL.md draft locally...")
        self.tasks.submit(
            "Generate Learned Skill",
            lambda _t, _p: learn_skill_from_reference(title, txt, self._source_label, self.settings, self.skills),
            on_done=self._on_gen_done,
            on_error=lambda e: self.status_lbl.setText(f"[GEN ERROR] {e}"),
        )

    def _on_gen_done(self, res: Dict[str, Any]) -> None:
        sk = res["skill"]
        scan = res["security_scan"]
        flags = res.get("injection_flags") or []
        self.skill_view.setPlainText(
            f"SAVED DRAFT SKILL: {sk['name']} (v{sk['version']}, status={sk['approval_status']})\n"
            f"Path: {res['md_path']}\n"
            f"Security Scan: {'SAFE' if scan['safe'] else 'NEEDS REVIEW'} | Injection flags: {len(flags)}\n\n"
            f"{json.dumps(sk, indent=2)}"
        )
        self.status_lbl.setText("Draft created! Open Skill Library to review, test, and approve.")
        self.on_skill_saved()


class SkillLibraryPage(QWidget):
    def __init__(self, skills: SkillLibrary, parent=None) -> None:
        super().__init__(parent)
        self.skills = skills
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        hdr = QHBoxLayout()
        t = QLabel("Skill Library (16 Categories • Versioned SKILL.md)")
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        b_new = QPushButton("+ New Skill")
        b_new.setObjectName("primary")
        b_new.clicked.connect(self._create_manual)
        b_imp = QPushButton("Import JSON")
        b_imp.clicked.connect(self._import_pkg)
        b_exp = QPushButton("Export JSON")
        b_exp.clicked.connect(self._export_pkg)
        b_dir = QPushButton("Open Skills\\")
        b_dir.clicked.connect(lambda: reveal_in_explorer(SKILLS_DIR))
        b_ref = QPushButton("Refresh")
        b_ref.clicked.connect(self.refresh)
        for b in (b_new, b_imp, b_exp, b_dir, b_ref):
            hdr.addWidget(b)
        lay.addLayout(hdr)

        split = QSplitter()
        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Skill ID", "Name", "Category", "Version", "Status"])
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.cellClicked.connect(self._on_select)
        split.addWidget(self.tbl)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        split.addWidget(self.detail)
        split.setSizes([540, 420])
        lay.addWidget(split, 1)

        act = QHBoxLayout()
        b_app = QPushButton("Approve Selected")
        b_app.setObjectName("accent")
        b_app.clicked.connect(self._approve)
        b_dis = QPushButton("Disable / Enable")
        b_dis.clicked.connect(self._toggle_enable)
        b_del = QPushButton("Delete (Confirm)")
        b_del.setObjectName("danger")
        b_del.clicked.connect(self._delete)
        act.addWidget(b_app)
        act.addWidget(b_dis)
        act.addWidget(b_del)
        act.addStretch()
        lay.addLayout(act)

    def _selected_id(self) -> Optional[str]:
        r = self.tbl.currentRow()
        return self.tbl.item(r, 0).text() if r >= 0 and self.tbl.item(r, 0) else None

    def refresh(self) -> None:
        items = self.skills.list_skills()
        self.tbl.setRowCount(len(items))
        for r, s in enumerate(items):
            st = f"{s['approval_status']}{' (off)' if not s['enabled'] else ''}"
            self.tbl.setItem(r, 0, QTableWidgetItem(s["skill_id"]))
            self.tbl.setItem(r, 1, QTableWidgetItem(s["name"]))
            self.tbl.setItem(r, 2, QTableWidgetItem(s["category"]))
            self.tbl.setItem(r, 3, QTableWidgetItem(f"v{s['version']}"))
            self.tbl.setItem(r, 4, QTableWidgetItem(st))

    def _on_select(self, row: int, _col: int) -> None:
        sid = self.tbl.item(row, 0).text()
        sp = self.skills.load_skill_spec(sid)
        if sp:
            self.detail.setPlainText(json.dumps(sp, indent=2))

    def _create_manual(self) -> None:
        name, ok = QInputDialog.getText(self, "New Skill", "Skill name:")
        if not ok or not name.strip():
            return
        cat, ok2 = QInputDialog.getItem(self, "Category", "Select category:", SKILL_CATEGORIES, 0, False)
        if not ok2:
            return
        instr, ok3 = QInputDialog.getMultiLineText(self, "Instructions", "Reusable instructions:")
        if not ok3:
            return
        self.skills.save_skill({"name": name, "category": cat, "instructions": instr}, approval_status="draft")
        self.refresh()

    def _approve(self) -> None:
        sid = self._selected_id()
        if not sid:
            return
        sp = self.skills.load_skill_spec(sid)
        scan = self.skills.security_scan(sp or {})
        if not scan["safe"]:
            QMessageBox.warning(self, "Security Warning", f"Skill flagged by scanner: {scan}. Review manually before approving.")
        if QMessageBox.question(self, "Approve Skill", f"Approve skill '{sid}' for reuse in Agent Workspace?") == QMessageBox.StandardButton.Yes:
            self.skills.set_approval(sid, "approved")
            self.refresh()

    def _toggle_enable(self) -> None:
        sid = self._selected_id()
        if not sid:
            return
        row = next((s for s in self.skills.list_skills() if s["skill_id"] == sid), None)
        if row:
            self.skills.set_enabled(sid, not bool(row["enabled"]))
            self.refresh()

    def _delete(self) -> None:
        sid = self._selected_id()
        if sid and QMessageBox.question(self, "Delete Skill", f"Delete skill '{sid}' permanently?") == QMessageBox.StandardButton.Yes:
            self.skills.delete_skill(sid)
            self.detail.clear()
            self.refresh()

    def _import_pkg(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Import Skill JSON", str(SKILLS_DIR), "JSON (*.json)")
        if fp:
            res = self.skills.import_skill_package(Path(fp))
            QMessageBox.information(self, "Imported as Needs Review", f"Imported '{res['skill']['name']}' (status: {res['skill']['approval_status']}).")
            self.refresh()

    def _export_pkg(self) -> None:
        sid = self._selected_id()
        if not sid:
            return
        fp, _ = QFileDialog.getSaveFileName(self, "Export Skill", str(GENERATED_ROOT / f"{sid}.json"), "JSON (*.json)")
        if fp:
            self.skills.export_skill_package(sid, Path(fp))


class KnowledgeLibraryPage(QWidget):
    """Advanced Local Hybrid RAG (SQLite FTS5 BM25 + dense numpy vectors + RRF + exact page citations)."""

    def __init__(self, settings: Settings, rag: LocalRAGEngine, tasks: TaskManager, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.rag = rag
        self.tasks = tasks
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        hdr = QHBoxLayout()
        t = QLabel("Knowledge Library (Hybrid RAG: BM25 + Vector + RRF)")
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        b_add = QPushButton("+ Ingest File (PDF/DOCX/PPTX/XLSX/MD/Code)")
        b_add.setObjectName("primary")
        b_add.clicked.connect(self._ingest)
        b_del = QPushButton("Remove Selected")
        b_del.setObjectName("danger")
        b_del.clicked.connect(self._remove)
        b_ref = QPushButton("Refresh")
        b_ref.clicked.connect(self.refresh)
        hdr.addWidget(b_add)
        hdr.addWidget(b_del)
        hdr.addWidget(b_ref)
        lay.addLayout(hdr)

        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["ID", "Title", "Type", "Pages", "Chunks", "Version"])
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setMaximumHeight(210)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        lay.addWidget(self.tbl)

        qr = QHBoxLayout()
        self.q_edit = QLineEdit()
        self.q_edit.setPlaceholderText("Ask a question grounded in your indexed local library (exact page citations)...")
        b_srch = QPushButton("Hybrid Search")
        b_srch.clicked.connect(self._search_only)
        b_ask = QPushButton("Ask w/ Citations (AI)")
        b_ask.setObjectName("accent")
        b_ask.clicked.connect(self._ask_cited)
        qr.addWidget(self.q_edit, 1)
        qr.addWidget(b_srch)
        qr.addWidget(b_ask)
        lay.addLayout(qr)

        self.out_view = QPlainTextEdit()
        self.out_view.setReadOnly(True)
        self.out_view.setPlaceholderText("Retrieved passages, RRF scores, page numbers, and grounded answers appear here...")
        lay.addWidget(self.out_view, 1)

    def refresh(self) -> None:
        docs = self.rag.list_documents()
        self.tbl.setRowCount(len(docs))
        for r, d in enumerate(docs):
            self.tbl.setItem(r, 0, QTableWidgetItem(str(d["id"])))
            self.tbl.setItem(r, 1, QTableWidgetItem(d["title"]))
            self.tbl.setItem(r, 2, QTableWidgetItem(d["source_type"].upper()))
            self.tbl.setItem(r, 3, QTableWidgetItem(str(d["page_count"])))
            self.tbl.setItem(r, 4, QTableWidgetItem(str(d["chunk_count"])))
            self.tbl.setItem(r, 5, QTableWidgetItem(f"v{d['version']}"))

    def _ingest(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Ingest Local Document", str(GENERATED_ROOT))
        if not fp:
            return
        self.out_view.setPlainText(f"Ingesting '{Path(fp).name}' in background...")
        self.tasks.submit(
            f"Ingest {Path(fp).name}",
            lambda _t, prog: self.rag.ingest_file(fp, progress_cb=prog),
            on_progress=self.out_view.setPlainText,
            on_done=lambda res: (self.out_view.setPlainText(json.dumps(res, indent=2)), self.refresh()),
            on_error=lambda e: self.out_view.setPlainText(f"[INGEST ERROR] {e}"),
        )

    def _remove(self) -> None:
        r = self.tbl.currentRow()
        if r < 0:
            return
        doc_id = int(self.tbl.item(r, 0).text())
        if QMessageBox.question(self, "Remove Document", f"Remove indexed document ID {doc_id} from Knowledge Library? (Original file is NOT deleted.)") == QMessageBox.StandardButton.Yes:
            self.rag.delete_document(doc_id)
            self.refresh()

    def _search_only(self) -> None:
        q = self.q_edit.text().strip()
        if not q:
            return
        self.tasks.submit(
            "Hybrid RAG Search",
            lambda _t, _p: self.rag.hybrid_search(q, top_k=5),
            on_done=lambda hits: self.out_view.setPlainText(
                f"Latency: {self.rag.last_latency_ms} ms | {len(hits)} hit(s)\n\n"
                + "\n\n---\n".join(f"[{i}] {h['doc_title']} | {h['section']} (p.{h['page_num']}, RRF={h['rrf_score']}, sim={h['dense_sim']})\n{h['content']}" for i, h in enumerate(hits, start=1))
            ),
            on_error=lambda e: self.out_view.setPlainText(f"[ERROR] {e}"),
        )

    def _ask_cited(self) -> None:
        q = self.q_edit.text().strip()
        if not q:
            return
        self.out_view.setPlainText("Retrieving passages & generating cited answer locally...")
        self.tasks.submit(
            "RAG Cited Answer",
            lambda _t, _p: self.rag.answer_with_citations(q, top_k=4),
            on_done=lambda res: self.out_view.setPlainText(
                res["answer"]
                + f"\n\n--- CITATIONS (RAG {res['latency_ms']} ms) ---\n"
                + "\n".join(f"[{i}] {c['doc_title']} — {c['section']} (p.{c['page_num']}, path={c['source_path']})" for i, c in enumerate(res["citations"], start=1))
                + (f"\n\n[SECURITY] Quarantined {len(res['injection_flags'])} injection signal(s)." if res["injection_flags"] else "")
            ),
            on_error=lambda e: self.out_view.setPlainText(f"[ERROR] {e}"),
        )


class AgentWorkspacePage(QWidget):
    """Multi-agent Orchestrator with 10 specialized roles, Skill injection, approval gate, and cancel."""

    def __init__(self, orchestrator: AgentOrchestrator, skills: SkillLibrary, tasks: TaskManager, parent=None) -> None:
        super().__init__(parent)
        self.orch = orchestrator
        self.skills = skills
        self.tasks = tasks
        self._active_job_id: Optional[str] = None
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        t = QLabel("Agent Workspace (10 Specialized Roles • Shared Local Model)")
        t.setObjectName("pageTitle")
        lay.addWidget(t)

        r1 = QHBoxLayout()
        self.role_combo = QComboBox()
        self.role_combo.addItems(list(SPECIALIZED_AGENTS.keys()))
        self.skill_combo = QComboBox()
        self.skill_combo.addItem("(No Skill)", "")
        self.refresh_skills()
        r1.addWidget(QLabel("Agent Role:"))
        r1.addWidget(self.role_combo, 1)
        r1.addWidget(QLabel("Approved Skill:"))
        r1.addWidget(self.skill_combo, 1)
        lay.addLayout(r1)

        gr = QHBoxLayout()
        self.goal_edit = QLineEdit()
        self.goal_edit.setPlaceholderText("Describe a multi-step objective (e.g., create a project folder + README + sample CSV)...")
        self.plan_btn = QPushButton("1. Plan")
        self.plan_btn.setObjectName("primary")
        self.plan_btn.clicked.connect(self._plan)
        gr.addWidget(self.goal_edit, 1)
        gr.addWidget(self.plan_btn)
        lay.addLayout(gr)

        sp = QSplitter(Qt.Orientation.Vertical)
        self.plan_edit = QPlainTextEdit()
        self.plan_edit.setPlaceholderText("Execution plan JSON (editable before approval)...")
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Live UNDERSTAND -> PLAN -> CHECK_PERMISSIONS -> EXECUTE -> VALIDATE -> COMPLETE trace...")
        sp.addWidget(self.plan_edit)
        sp.addWidget(self.log_view)
        lay.addWidget(sp, 1)

        br = QHBoxLayout()
        self.exec_btn = QPushButton("2. Approve & Execute Plan")
        self.exec_btn.setObjectName("accent")
        self.exec_btn.setEnabled(False)
        self.exec_btn.clicked.connect(self._execute)
        self.cancel_btn = QPushButton("Cancel Job")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        br.addWidget(self.exec_btn)
        br.addWidget(self.cancel_btn)
        br.addStretch()
        lay.addLayout(br)

    def refresh_skills(self) -> None:
        self.skill_combo.clear()
        self.skill_combo.addItem("(No Skill)", "")
        for s in self.skills.list_skills(enabled_only=True):
            if s["approval_status"] == "approved":
                self.skill_combo.addItem(f"{s['name']} (v{s['version']})", s["skill_id"])

    def _plan(self) -> None:
        obj = self.goal_edit.text().strip()
        if not obj:
            return
        role = self.role_combo.currentText()
        sid = self.skill_combo.currentData() or None
        self.plan_btn.setEnabled(False)
        self.exec_btn.setEnabled(False)
        self.log_view.setPlainText(f"Planning task via {role}...")
        self.tasks.submit(
            f"Agent Plan ({role})",
            lambda _t, _p: self.orch.plan_task(obj, agent_role=role, skill_id=sid),
            on_done=lambda p: (self.plan_btn.setEnabled(True), self.plan_edit.setPlainText(json.dumps(p, indent=2)), self.exec_btn.setEnabled(True), self.log_view.setPlainText(f"Plan ready ({p['task_id']}, {len(p['steps'])} steps). Review & Approve.")),
            on_error=lambda e: (self.plan_btn.setEnabled(True), self.log_view.setPlainText(f"[PLAN ERROR] {e}")),
        )

    def _execute(self) -> None:
        try:
            plan = json.loads(self.plan_edit.toPlainText())
        except json.JSONDecodeError as exc:
            QMessageBox.warning(self, "Invalid Plan JSON", str(exc))
            return
        if QMessageBox.question(self, "Approve Agent Execution", f"Run {len(plan.get('steps') or [])} step(s) for task '{plan.get('task_id','')}'?") != QMessageBox.StandardButton.Yes:
            return
        self.exec_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.log_view.clear()
        self._active_job_id = self.tasks.submit(
            f"Execute {plan.get('task_id','agent')}",
            lambda tok, prog: self.orch.execute_plan(plan, user_approved=True, cancel_token=tok, on_event=prog),
            on_progress=self.log_view.appendPlainText,
            on_done=lambda r: (self.cancel_btn.setEnabled(False), self.exec_btn.setEnabled(True), self.log_view.appendPlainText(f"\nDONE: {r['status']} — {r.get('summary','')}")),
            on_error=lambda e: (self.cancel_btn.setEnabled(False), self.exec_btn.setEnabled(True), self.log_view.appendPlainText(f"\n[ERROR] {e}")),
        )

    def _cancel(self) -> None:
        if self._active_job_id:
            self.tasks.cancel(self._active_job_id)


class TaskHistoryPage(QWidget):
    """Persistent task recovery view backed by SQLite tasks + task_events."""

    def __init__(self, db: WorkbenchDB, parent=None) -> None:
        super().__init__(parent)
        self.db = db
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        hdr = QHBoxLayout()
        t = QLabel("Persistent Task History")
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        b = QPushButton("Refresh")
        b.clicked.connect(self.refresh)
        hdr.addWidget(b)
        lay.addLayout(hdr)

        sp = QSplitter(Qt.Orientation.Vertical)
        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Task ID", "Role", "Status", "Steps", "Updated"])
        self.tbl.horizontalHeader().setStretchLastSection(True)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.cellClicked.connect(self._show_events)
        self.events_view = QPlainTextEdit()
        self.events_view.setReadOnly(True)
        sp.addWidget(self.tbl)
        sp.addWidget(self.events_view)
        lay.addWidget(sp, 1)

    def refresh(self) -> None:
        items = self.db.list_tasks(limit=80)
        self.tbl.setRowCount(len(items))
        for r, t in enumerate(items):
            self.tbl.setItem(r, 0, QTableWidgetItem(t["task_id"]))
            self.tbl.setItem(r, 1, QTableWidgetItem(t["agent_role"]))
            self.tbl.setItem(r, 2, QTableWidgetItem(t["status"]))
            self.tbl.setItem(r, 3, QTableWidgetItem(f"{t['current_step']}/{t['max_steps']}"))
            self.tbl.setItem(r, 4, QTableWidgetItem(t["updated_at"]))

    def _show_events(self, row: int, _col: int) -> None:
        tid = self.tbl.item(row, 0).text()
        evts = self.db.get_task_events(tid)
        self.events_view.setPlainText("\n".join(f"[{e['created_at']}] {e['phase']}: {e['message']}" for e in evts) or "No events.")


class SecurityCenterPage(QWidget):
    """Approval Levels 1-5, Prompt-Injection Scanner, Audit Log, and Encrypted Backup/Restore."""

    def __init__(self, settings: Settings, db: WorkbenchDB, tasks: TaskManager, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.db = db
        self.tasks = tasks
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        t = QLabel("Security Center & Encrypted Backup")
        t.setObjectName("pageTitle")
        lay.addWidget(t)

        tabs = QTabWidget()
        # Policy & Audit
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        pr = QHBoxLayout()
        pr.addWidget(QLabel("Max Auto-Approval Level (hard-capped at Level 2):"))
        self.lvl_combo = QComboBox()
        self.lvl_combo.addItem("Level 1 — Read-only only", 1)
        self.lvl_combo.addItem("Level 2 — Read + New files in Generated_Files", 2)
        self.lvl_combo.setCurrentIndex(max(0, self.db.get_max_auto_level() - 1))
        b_save_lvl = QPushButton("Save Policy")
        b_save_lvl.clicked.connect(lambda: (self.db.set_max_auto_level(int(self.lvl_combo.currentData())), self.db.log_audit("INFO", "policy", f"Updated max auto level to {self.lvl_combo.currentData()}"), self.refresh()))
        pr.addWidget(self.lvl_combo)
        pr.addWidget(b_save_lvl)
        pr.addStretch()
        l1.addLayout(pr)

        inj_row = QHBoxLayout()
        self.inj_in = QLineEdit()
        self.inj_in.setPlaceholderText("Paste untrusted text to test prompt-injection detector...")
        b_scan = QPushButton("Scan Text")
        b_scan.clicked.connect(lambda: QMessageBox.information(self, "Injection Scan", f"Detected patterns: {detect_prompt_injection(self.inj_in.text()) or 'None (clean)'}"))
        inj_row.addWidget(self.inj_in, 1)
        inj_row.addWidget(b_scan)
        l1.addLayout(inj_row)

        self.audit_tbl = QTableWidget(0, 4)
        self.audit_tbl.setHorizontalHeaderLabels(["Time", "Severity", "Category", "Message"])
        self.audit_tbl.horizontalHeader().setStretchLastSection(True)
        self.audit_tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        l1.addWidget(self.audit_tbl, 1)
        tabs.addTab(t1, "Permissions & Audit Log")

        # Encrypted Backup
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        f = QFormLayout()
        self.bk_dir_edit = QLineEdit(self.settings.backup_dir)
        self.bk_pass = QLineEdit()
        self.bk_pass.setEchoMode(QLineEdit.EchoMode.Password)
        self.bk_pass.setPlaceholderText("Passphrase (min 6 chars) — encrypted with PBKDF2-SHA256 + Fernet")
        self.bk_inc_gen = QCheckBox("Include Generated_Files\\")
        f.addRow("Backup Destination:", self.bk_dir_edit)
        f.addRow("Passphrase:", self.bk_pass)
        f.addRow("", self.bk_inc_gen)
        l2.addLayout(f)
        br = QHBoxLayout()
        b_bk = QPushButton("Create Encrypted Backup")
        b_bk.setObjectName("primary")
        b_bk.clicked.connect(self._create_backup)
        b_ver = QPushButton("Verify & Test-Restore Backup...")
        b_ver.setObjectName("accent")
        b_ver.clicked.connect(self._test_restore)
        br.addWidget(b_bk)
        br.addWidget(b_ver)
        br.addStretch()
        l2.addLayout(br)
        self.bk_out = QPlainTextEdit()
        self.bk_out.setReadOnly(True)
        l2.addWidget(self.bk_out, 1)
        tabs.addTab(t2, "Encrypted Backup & Restore")
        lay.addWidget(tabs, 1)

    def refresh(self) -> None:
        evts = self.db.list_audit_events(limit=80)
        self.audit_tbl.setRowCount(len(evts))
        for r, e in enumerate(evts):
            self.audit_tbl.setItem(r, 0, QTableWidgetItem(e["created_at"]))
            self.audit_tbl.setItem(r, 1, QTableWidgetItem(e["severity"]))
            self.audit_tbl.setItem(r, 2, QTableWidgetItem(e["category"]))
            self.audit_tbl.setItem(r, 3, QTableWidgetItem(e["message"]))

    def _create_backup(self) -> None:
        pw = self.bk_pass.text()
        dest = Path(self.bk_dir_edit.text().strip())
        if len(pw) < 6:
            QMessageBox.warning(self, "Weak Passphrase", "Use at least 6 characters.")
            return
        self.bk_out.setPlainText("Creating encrypted backup in background...")
        self.tasks.submit(
            "Encrypted Backup",
            lambda _t, _p: create_encrypted_backup(dest, pw, include_generated=self.bk_inc_gen.isChecked(), db_online_backup_fn=self.db.create_backup),
            on_done=lambda r: (self.db.log_audit("INFO", "backup", f"Created encrypted backup {r['path']}"), self.bk_out.setPlainText(json.dumps(r, indent=2)), self.refresh()),
            on_error=lambda e: self.bk_out.setPlainText(f"[BACKUP ERROR] {e}"),
        )

    def _test_restore(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Select Encrypted Backup", self.bk_dir_edit.text(), "AIWB Backup (*.aiwbenc)")
        if not fp:
            return
        pw = self.bk_pass.text()
        restore_dir = TEMP_DIR / "test_restore"
        self.tasks.submit(
            "Verify Encrypted Backup",
            lambda _t, _p: verify_and_restore_backup(Path(fp), pw, restore_dir),
            on_done=lambda r: self.bk_out.setPlainText(f"RESTORE VERIFIED!\n{json.dumps(r, indent=2)}"),
            on_error=lambda e: self.bk_out.setPlainText(f"[RESTORE FAILED] {e}"),
        )
