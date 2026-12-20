"""Async non-blocking document creator pages: PowerPoint, Excel, Word, and PDF."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.config import EXCEL_DIR, PDF_DIR, PPT_DIR, Settings, WORD_DIR
from app.core.performance import PerformanceMonitor
from app.core.task_manager import TaskManager
from app.engines.artifacts import (
    create_excel_workbook,
    create_pdf_document,
    create_presentation,
    create_word_document,
)
from app.ollama_client import OllamaClient
from app.storage import WorkbenchDB
from app.ui.widgets import open_path_os, reveal_in_explorer


class _AsyncDocCreatorPage(QWidget):
    doc_kind = "doc"
    page_title = "Document Creator"
    default_ext = ".txt"
    target_dir = PPT_DIR

    def __init__(
        self,
        settings: Settings,
        db: WorkbenchDB,
        tasks: TaskManager,
        perf: PerformanceMonitor,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.db = db
        self.tasks = tasks
        self.perf = perf
        self.last_output_path: Optional[str] = None
        self._build_ui()

    def _build_extra_fields(self, form: QFormLayout) -> None:
        pass

    def _sample_spec(self) -> Dict[str, Any]:
        return {}

    def _ai_prompts(self) -> tuple[str, str]:
        return ("Return valid JSON only.", "Create a document.")

    def _export_fn(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        t = QLabel(self.page_title)
        t.setObjectName("pageTitle")
        hdr.addWidget(t)
        hdr.addStretch()
        self.model_combo = QComboBox()
        self.model_combo.addItems([self.settings.default_general_model, self.settings.default_coding_model])
        hdr.addWidget(QLabel("Model:"))
        hdr.addWidget(self.model_combo)
        lay.addLayout(hdr)

        split = QSplitter()
        lw = QWidget()
        form = QFormLayout(lw)
        self.title_edit = QLineEdit()
        self.topic_edit = QLineEdit()
        self.style_combo = QComboBox()
        self.style_combo.addItems(["business", "academic", "teal", "slate"])
        self.audience_edit = QLineEdit("Students, engineers, and stakeholders")
        self.ref_edit = QPlainTextEdit()
        self.ref_edit.setMaximumHeight(80)
        self.ref_edit.setPlaceholderText("Paste reference notes / real citations...")
        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setMaximumHeight(80)
        self.notes_edit.setPlaceholderText("Extra layout/content instructions...")
        form.addRow("Title:", self.title_edit)
        form.addRow("Topic / Goal:", self.topic_edit)
        form.addRow("Style:", self.style_combo)
        form.addRow("Audience:", self.audience_edit)
        self._build_extra_fields(form)
        form.addRow("Reference Notes:", self.ref_edit)
        form.addRow("Instructions:", self.notes_edit)

        br = QHBoxLayout()
        self.draft_btn = QPushButton("1. Draft Preview w/ AI")
        self.draft_btn.setObjectName("primary")
        self.draft_btn.clicked.connect(self._draft_with_ai)
        sb = QPushButton("Load Template")
        sb.clicked.connect(lambda: (self.preview_edit.setPlainText(json.dumps(self._sample_spec(), indent=2)), self.status_lbl.setText("Loaded template JSON.")))
        br.addWidget(self.draft_btn)
        br.addWidget(sb)
        form.addRow("", br)
        split.addWidget(lw)

        rw = QWidget()
        rl = QVBoxLayout(rw)
        rl.setContentsMargins(8, 0, 0, 0)
        rl.addWidget(QLabel("Editable Content Preview (JSON Specification)"))
        self.preview_edit = QPlainTextEdit(json.dumps(self._sample_spec(), indent=2))
        rl.addWidget(self.preview_edit, 1)

        er = QHBoxLayout()
        self.export_btn = QPushButton(f"2. Export Validated {self.default_ext.upper()} (Async)")
        self.export_btn.setObjectName("accent")
        self.export_btn.clicked.connect(self._export_async)
        self.open_btn = QPushButton("Open File")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: self.last_output_path and open_path_os(self.last_output_path))
        fb = QPushButton("Open Folder")
        fb.clicked.connect(lambda: reveal_in_explorer(self.target_dir))
        er.addWidget(self.export_btn)
        er.addWidget(self.open_btn)
        er.addWidget(fb)
        rl.addLayout(er)
        self.status_lbl = QLabel("Ready — non-blocking background export.")
        self.status_lbl.setObjectName("muted")
        self.status_lbl.setWordWrap(True)
        rl.addWidget(self.status_lbl)
        split.addWidget(rw)
        split.setSizes([410, 560])
        lay.addWidget(split, 1)

    def sync_models(self, models: List[str]) -> None:
        if not models:
            return
        cur = self.model_combo.currentText()
        self.model_combo.clear()
        self.model_combo.addItems(models)
        if cur in models:
            self.model_combo.setCurrentText(cur)

    def _draft_with_ai(self) -> None:
        model = self.model_combo.currentText() or self.settings.default_general_model
        sys_p, user_p = self._ai_prompts()
        self.draft_btn.setEnabled(False)
        self.status_lbl.setText(f"Drafting with '{model}' in background...")
        client = OllamaClient(self.settings)
        self.tasks.submit(
            f"Draft {self.doc_kind.upper()} Preview",
            lambda _t, _p: client.generate_json_spec(model, sys_p, user_p, num_ctx=4096),
            on_done=lambda spec: (self.draft_btn.setEnabled(True), self.preview_edit.setPlainText(json.dumps(spec, indent=2)), self.status_lbl.setText("Draft ready — review/edit JSON, then Export.")),
            on_error=lambda err: (self.draft_btn.setEnabled(True), self.status_lbl.setText(f"[ERROR] {err}")),
        )

    def _export_async(self) -> None:
        try:
            spec = json.loads(self.preview_edit.toPlainText())
        except json.JSONDecodeError as exc:
            QMessageBox.warning(self, "Invalid Preview JSON", str(exc))
            return
        self.export_btn.setEnabled(False)
        self.status_lbl.setText(f"Building & validating {self.default_ext.upper()} in background...")
        t0 = time.perf_counter()

        def run_export(_tok, _prog):
            return self._export_fn(spec)

        def on_ok(res: Dict[str, Any]) -> None:
            ms = (time.perf_counter() - t0) * 1000.0
            self.perf.record("doc_gen", ms, "ms", self.doc_kind)
            self.export_btn.setEnabled(True)
            self.last_output_path = res["path"]
            self.open_btn.setEnabled(True)
            title = str(spec.get("title") or Path(res["path"]).stem)
            self.db.register_artifact(self.doc_kind, title, res["path"], res["size_bytes"], self.model_combo.currentText(), res["validated"], res["details"])
            self.status_lbl.setText(f"VERIFIED ({ms:.0f}ms) — {res['details']} Saved: {res['path']}")

        self.tasks.submit(
            f"Export {self.doc_kind.upper()}",
            run_export,
            on_done=on_ok,
            on_error=lambda err: (self.export_btn.setEnabled(True), self.status_lbl.setText(f"[EXPORT FAILED] {err}")),
        )


class PowerPointPage(_AsyncDocCreatorPage):
    doc_kind = "pptx"
    page_title = "PowerPoint Creator (.pptx)"
    default_ext = ".pptx"
    target_dir = PPT_DIR

    def _build_extra_fields(self, form: QFormLayout) -> None:
        self.slide_spin = QSpinBox()
        self.slide_spin.setRange(2, 30)
        self.slide_spin.setValue(6)
        self.lang_edit = QLineEdit("English")
        form.addRow("Slide Count:", self.slide_spin)
        form.addRow("Language:", self.lang_edit)

    def _sample_spec(self) -> Dict[str, Any]:
        return {
            "title": self.title_edit.text().strip() or "Offline AI Systems Overview",
            "subtitle": "Built locally with AI Workbench V2.0",
            "style": self.style_combo.currentText(),
            "author": "AI Workbench User",
            "slides": [
                {"layout": "title", "title": "Offline AI Systems Overview", "subtitle": "Local Inference, RAG, Skills & Agents"},
                {"layout": "content", "title": "Why Local AI Matters", "bullets": ["Privacy-first localhost inference", "Zero recurring API fees", "Works fully offline after setup"]},
                {"layout": "content", "title": "Core Engine Matrix", "table": [["Format", "Engine", "Status"], ["PPTX", "python-pptx", "Verified"], ["XLSX", "openpyxl", "Verified"], ["DOCX / PDF", "python-docx / ReportLab", "Verified"]]},
                {"layout": "thankyou", "title": "Thank You", "subtitle": "Questions & Discussion"},
            ],
        }

    def _ai_prompts(self) -> tuple[str, str]:
        return (
            'Return ONLY valid JSON: {"title":"...","subtitle":"...","style":"business","author":"User","slides":[{"layout":"title|section|content|thankyou","title":"...","bullets":["..."],"table":[["H1","H2"],["a","b"]],"caption":"...","notes":"..."}]}. Keep 3-5 concise bullets per slide. Never invent citations.',
            f"Title: {self.title_edit.text() or 'Presentation'}\nTopic: {self.topic_edit.text()}\nSlides: {self.slide_spin.value()}\nStyle: {self.style_combo.currentText()}\nLang: {self.lang_edit.text()}\nAudience: {self.audience_edit.text()}\nRefs: {self.ref_edit.toPlainText()}\nNotes: {self.notes_edit.toPlainText()}",
        )

    def _export_fn(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return create_presentation(spec)


class ExcelPage(_AsyncDocCreatorPage):
    doc_kind = "xlsx"
    page_title = "Excel Creator (.xlsx)"
    default_ext = ".xlsx"
    target_dir = EXCEL_DIR

    def _build_extra_fields(self, form: QFormLayout) -> None:
        b = QPushButton("Import CSV into Preview")
        b.clicked.connect(self._import_csv)
        form.addRow("Data Source:", b)

    def _import_csv(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(self, "Import CSV", str(EXCEL_DIR.parent), "CSV (*.csv)")
        if not fp:
            return
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            rows_raw = list(csv.reader(f))
        if not rows_raw:
            return
        headers, rows = rows_raw[0], []
        for r in rows_raw[1:500]:
            conv = []
            for v in r:
                try:
                    conv.append(float(v) if "." in v else int(v))
                except ValueError:
                    conv.append(v)
            rows.append(conv)
        spec = {"title": Path(fp).stem, "style": self.style_combo.currentText(), "sheets": [{"name": "Data", "title": Path(fp).stem, "headers": headers, "rows": rows, "add_summary_formulas": True, "conditional_formatting": True, "chart": {"type": "bar", "title": Path(fp).stem, "category_col": 1, "value_col": 2}}]}
        self.preview_edit.setPlainText(json.dumps(spec, indent=2))

    def _sample_spec(self) -> Dict[str, Any]:
        return {
            "title": "Quarterly Budget Sample",
            "style": self.style_combo.currentText(),
            "sheets": [{"name": "Summary", "title": "Illustrative Budget vs Actual", "headers": ["Category", "Planned", "Actual", "Variance"], "rows": [["Hardware", 50000, 46500, "=B4-C4"], ["Software", 12000, 9800, "=B5-C5"]], "number_formats": {"1": "#,##0", "2": "#,##0", "3": "#,##0"}, "add_summary_formulas": True, "conditional_formatting": True, "chart": {"type": "bar", "title": "Planned Budget", "category_col": 1, "value_col": 2}}],
        }

    def _ai_prompts(self) -> tuple[str, str]:
        return (
            'Return ONLY valid JSON with REAL Excel formulas (never hardcoded totals): {"title":"...","style":"business","sheets":[{"name":"Sheet1","title":"...","headers":["A","B","C"],"rows":[["x",10,"=B4*2"]],"add_summary_formulas":true,"conditional_formatting":true,"chart":{"type":"bar|line|pie","title":"...","category_col":1,"value_col":2}}]}. When title is present, headers are row 3 and data starts row 4.',
            f"Title: {self.title_edit.text() or 'Workbook'}\nTopic: {self.topic_edit.text()}\nData: {self.ref_edit.toPlainText()}\nNotes: {self.notes_edit.toPlainText()}",
        )

    def _export_fn(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return create_excel_workbook(spec)


class WordPage(_AsyncDocCreatorPage):
    doc_kind = "docx"
    page_title = "Word Creator (.docx)"
    default_ext = ".docx"
    target_dir = WORD_DIR

    def _sample_spec(self) -> Dict[str, Any]:
        return {"title": "Technical Summary Report", "subtitle": "Offline DOCX Export", "author": "AI Workbench User", "style": "academic", "sections": [{"heading": "1. Overview", "paragraphs": ["Generated locally with python-docx."], "bullets": ["Styles, tables, headers/footers, and page numbers"]}], "references": []}

    def _ai_prompts(self) -> tuple[str, str]:
        return (
            'Return ONLY valid JSON: {"title":"...","subtitle":"...","author":"User","style":"academic","sections":[{"heading":"...","level":1,"paragraphs":["..."],"bullets":["..."],"table":[["H1","H2"],["a","b"]]}],"references":[]}. Never invent references.',
            f"Title: {self.title_edit.text() or 'Report'}\nTopic: {self.topic_edit.text()}\nRefs: {self.ref_edit.toPlainText()}\nNotes: {self.notes_edit.toPlainText()}",
        )

    def _export_fn(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return create_word_document(spec)


class PdfPage(_AsyncDocCreatorPage):
    doc_kind = "pdf"
    page_title = "PDF Creator (.pdf)"
    default_ext = ".pdf"
    target_dir = PDF_DIR

    def _build_extra_fields(self, form: QFormLayout) -> None:
        self.author_edit = QLineEdit("AI Workbench User")
        form.addRow("Author:", self.author_edit)

    def _sample_spec(self) -> Dict[str, Any]:
        return {"title": "Offline PDF Brief", "subtitle": "ReportLab Export", "author": "AI Workbench User", "style": "academic", "sections": [{"heading": "Summary", "paragraphs": ["Compiled locally with ReportLab and verified with pypdf."], "bullets": ["Headers, footers, metadata, and charts"]}], "references": []}

    def _ai_prompts(self) -> tuple[str, str]:
        return (
            'Return ONLY valid JSON: {"title":"...","subtitle":"...","author":"User","subject":"...","style":"academic","sections":[{"heading":"...","paragraphs":["..."],"bullets":["..."],"table":[["H1","H2"],["a","b"]]}],"references":[]}. Never invent citations.',
            f"Title: {self.title_edit.text() or 'PDF Report'}\nAuthor: {self.author_edit.text()}\nTopic: {self.topic_edit.text()}\nRefs: {self.ref_edit.toPlainText()}\nNotes: {self.notes_edit.toPlainText()}",
        )

    def _export_fn(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        return create_pdf_document(spec)
