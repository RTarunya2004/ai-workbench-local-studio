"""MainWindow V2.0 — 17-section Production Local AI Operating Environment (100% non-blocking)."""

from __future__ import annotations

import time
from typing import Any, Dict, List

from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import APP_NAME, APP_VERSION, ICON_PATH, Settings, save_settings
from app.core.memory_manager import MemoryManager
from app.core.model_manager import ModelLifecycleManager
from app.core.orchestrator import AgentOrchestrator, build_default_tool_registry
from app.core.performance import PerformanceMonitor
from app.core.security import PermissionManager
from app.core.task_manager import TaskManager
from app.engines.rag_engine import LocalRAGEngine
from app.engines.skill_library import SkillLibrary
from app.storage import WorkbenchDB
from app.ui.pages_chat_code import ChatPage, CodeStudioPage, HomePage
from app.ui.pages_docs import ExcelPage, PdfPage, PowerPointPage, WordPage
from app.ui.pages_v2 import (
    AgentWorkspacePage,
    KnowledgeLibraryPage,
    LearningStudioPage,
    ResearchStudioPage,
    SecurityCenterPage,
    SkillLibraryPage,
    TaskHistoryPage,
)
from app.ui.pages_workspace import FileManagerPage, ModelManagerPage, SettingsPage
from app.ui.themes import get_stylesheet

NAV_ITEMS = [
    ("🏠  Home", 0),
    ("💬  AI Chat", 1),
    ("💻  Code Studio", 2),
    ("🔎  Research Studio", 3),
    ("🎓  Learning Studio", 4),
    ("🧩  Skill Library", 5),
    ("📚  Knowledge Library", 6),
    ("🤖  Agent Workspace", 7),
    ("📊  PowerPoint", 8),
    ("📈  Excel", 9),
    ("📝  Word", 10),
    ("📄  PDF", 11),
    ("🗂  File Manager", 12),
    ("🧠  Model Manager", 13),
    ("🕒  Task History", 14),
    ("⚙   Settings", 15),
    ("🛡  Security Center", 16),
]


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, db: WorkbenchDB) -> None:
        super().__init__()
        self.settings = settings
        self.db = db
        self.nav_buttons: List[QPushButton] = []

        # Shared V2.0 core services
        self.perf = PerformanceMonitor()
        self.tasks = TaskManager(max_workers=3, parent=self)
        self.permissions = PermissionManager(db)
        self.memory = MemoryManager(db)
        self.models_mgr = ModelLifecycleManager(settings)
        self.rag = LocalRAGEngine(db, settings)
        self.skills = SkillLibrary(db)
        self.tools = build_default_tool_registry(db, self.permissions, self.rag)
        self.orchestrator = AgentOrchestrator(settings, db, self.tools, self.memory, self.skills, self.models_mgr)

        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.resize(1360, 840)
        if ICON_PATH.exists():
            self.setWindowIcon(QIcon(str(ICON_PATH)))
        self._build_ui()
        self.apply_theme()
        self.navigate(0)

        # Non-blocking UI responsiveness heartbeat probe
        self._hb_expected = time.perf_counter() + 1.0
        self._hb_timer = QTimer(self)
        self._hb_timer.setInterval(1000)
        self._hb_timer.timeout.connect(self._heartbeat)
        self._hb_timer.start()

        self.tasks.signals.queue_changed.connect(self._on_queue_changed)
        QTimer.singleShot(200, self.refresh_global_status)

    def _heartbeat(self) -> None:
        now = time.perf_counter()
        drift_ms = max(0.0, (now - self._hb_expected) * 1000.0)
        self.perf.record("ui_heartbeat", drift_ms, "ms", "event_loop")
        self._hb_expected = now + 1.0

    def _on_queue_changed(self, count: int) -> None:
        self.jobs_pill.setText(f"Jobs: {count}" if count > 0 else "Idle")

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Scrollable Sidebar (fits 17 sections cleanly even on 768p laptops!)
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(218)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(10, 12, 10, 12)
        sb.setSpacing(3)

        bt = QLabel("AI WORKBENCH")
        bt.setObjectName("brandTitle")
        bs = QLabel(f"LOCAL STUDIO v{APP_VERSION}")
        bs.setObjectName("brandSub")
        sb.addWidget(bt)
        sb.addWidget(bs)
        sb.addSpacing(8)

        nav_scroll = QScrollArea()
        nav_scroll.setWidgetResizable(True)
        nav_scroll.setFrameShape(nav_scroll.Shape.NoFrame)
        nav_host = QWidget()
        nl = QVBoxLayout(nav_host)
        nl.setContentsMargins(0, 0, 0, 0)
        nl.setSpacing(2)
        for label, idx in NAV_ITEMS:
            btn = QPushButton(label)
            btn.setObjectName("navBtn")
            btn.setProperty("active", False)
            btn.clicked.connect(lambda _=False, i=idx: self.navigate(i))
            nl.addWidget(btn)
            self.nav_buttons.append(btn)
        nl.addStretch()
        nav_scroll.setWidget(nav_host)
        sb.addWidget(nav_scroll, 1)

        foot = QLabel("Localhost Only • No Telemetry")
        foot.setObjectName("muted")
        sb.addWidget(foot)
        outer.addWidget(sidebar)

        # Right area: topbar + 17 pages
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)

        topbar = QWidget()
        topbar.setObjectName("topbar")
        topbar.setFixedHeight(48)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(14, 6, 14, 6)
        self.conn_pill = QLabel("● Checking Ollama...")
        self.mode_pill = QLabel("OFFLINE MODE")
        self.jobs_pill = QLabel("Idle")
        self.jobs_pill.setObjectName("muted")
        self.top_model_combo = QComboBox()
        self.top_model_combo.setMinimumWidth(175)
        self.top_model_combo.addItems([self.settings.default_general_model, self.settings.default_coding_model])
        self.top_model_combo.currentTextChanged.connect(self._on_active_model_changed)
        self.theme_btn = QPushButton("☀ Light" if self.settings.theme == "dark" else "🌙 Dark")
        self.theme_btn.clicked.connect(self._toggle_theme)

        tb.addWidget(self.conn_pill)
        tb.addSpacing(10)
        tb.addWidget(self.mode_pill)
        tb.addSpacing(10)
        tb.addWidget(self.jobs_pill)
        tb.addStretch()
        tb.addWidget(QLabel("Model:"))
        tb.addWidget(self.top_model_combo)
        tb.addSpacing(6)
        tb.addWidget(self.theme_btn)
        right.addWidget(topbar)

        self.stack = QStackedWidget()
        self.home_page = HomePage(self.settings, self.db, self.models_mgr, self.tasks, self.perf, self.navigate, self.refresh_global_status)
        self.chat_page = ChatPage(self.settings, self.db, self.memory, self.rag, self.models_mgr, self.perf)
        self.code_page = CodeStudioPage(self.settings, self.db, self.tasks)
        self.research_page = ResearchStudioPage(self.settings, self.rag, self.tasks, self.apply_theme)
        self.learning_page = LearningStudioPage(self.settings, self.skills, self.tasks, self._on_skills_changed)
        self.skills_page = SkillLibraryPage(self.skills)
        self.knowledge_page = KnowledgeLibraryPage(self.settings, self.rag, self.tasks)
        self.agents_page = AgentWorkspacePage(self.orchestrator, self.skills, self.tasks)
        self.ppt_page = PowerPointPage(self.settings, self.db, self.tasks, self.perf)
        self.excel_page = ExcelPage(self.settings, self.db, self.tasks, self.perf)
        self.word_page = WordPage(self.settings, self.db, self.tasks, self.perf)
        self.pdf_page = PdfPage(self.settings, self.db, self.tasks, self.perf)
        self.files_page = FileManagerPage(self.settings, self.db)
        self.models_page = ModelManagerPage(self.settings, self.models_mgr, self.tasks, self._sync_all_models, db=self.db)
        self.history_page = TaskHistoryPage(self.db)
        self.settings_page = SettingsPage(self.settings, self.memory, self._on_settings_saved)
        self.security_page = SecurityCenterPage(self.settings, self.db, self.tasks)

        for p in (
            self.home_page, self.chat_page, self.code_page, self.research_page,
            self.learning_page, self.skills_page, self.knowledge_page, self.agents_page,
            self.ppt_page, self.excel_page, self.word_page, self.pdf_page,
            self.files_page, self.models_page, self.history_page, self.settings_page,
            self.security_page,
        ):
            self.stack.addWidget(p)

        right.addWidget(self.stack, 1)
        outer.addLayout(right, 1)
        self.setCentralWidget(root)

    def navigate(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", i == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        if index == 0:
            self.home_page.refresh_async()
        elif index == 5:
            self.skills_page.refresh()
        elif index == 6:
            self.knowledge_page.refresh()
        elif index == 7:
            self.agents_page.refresh_skills()
        elif index == 12:
            self.files_page.refresh()
        elif index == 13:
            self.models_page.refresh()
        elif index == 14:
            self.history_page.refresh()
        elif index == 15:
            self.settings_page.refresh_memories()
        elif index == 16:
            self.security_page.refresh()

    def apply_theme(self) -> None:
        app = QApplication.instance()
        if app:
            app.setStyleSheet(get_stylesheet(self.settings.theme))
        self.theme_btn.setText("☀ Light" if self.settings.theme == "dark" else "🌙 Dark")
        if self.settings.research_online_enabled:
            self.mode_pill.setText("ONLINE RESEARCH")
            self.mode_pill.setStyleSheet("background:#D97706;color:#FFFFFF;padding:3px 10px;border-radius:10px;font-weight:700;font-size:10.5px;")
        else:
            self.mode_pill.setText("OFFLINE MODE")
            self.mode_pill.setStyleSheet("background:#0D9488;color:#FFFFFF;padding:3px 10px;border-radius:10px;font-weight:700;font-size:10.5px;")

    def _toggle_theme(self) -> None:
        self.settings.theme = "light" if self.settings.theme == "dark" else "dark"
        save_settings(self.settings)
        self.apply_theme()

    def _on_skills_changed(self) -> None:
        self.skills_page.refresh()
        self.agents_page.refresh_skills()

    def _on_settings_saved(self) -> None:
        self.apply_theme()
        self.research_page.online_chk.setChecked(self.settings.research_online_enabled)
        self.refresh_global_status()

    def _on_active_model_changed(self, model: str) -> None:
        if model and model != self.settings.active_model:
            self.settings.active_model = model
            try:
                save_settings(self.settings)
            except Exception:
                pass
            self.home_page.c_model.value_lbl.setText(model)

    def _sync_all_models(self, names: List[str]) -> None:
        if not names:
            return
        self.top_model_combo.blockSignals(True)
        self.top_model_combo.clear()
        self.top_model_combo.addItems(names)
        if self.settings.active_model in names:
            self.top_model_combo.setCurrentText(self.settings.active_model)
        self.top_model_combo.blockSignals(False)
        for pg in (self.chat_page, self.code_page, self.ppt_page, self.excel_page, self.word_page, self.pdf_page):
            pg.sync_models(names)

    def refresh_global_status(self) -> None:
        self.tasks.submit(
            "Global Status Probe",
            lambda _t, _p: self.home_page._collect_snapshot(),
            on_done=self._apply_global_status,
        )

    def _apply_global_status(self, st: Dict[str, Any]) -> None:
        if st.get("online"):
            self.conn_pill.setText(f"● Ollama Online ({st['version']})")
            self.conn_pill.setStyleSheet("color:#34D399;font-weight:700;")
            self._sync_all_models(st["model_names"])
        else:
            self.conn_pill.setText("● Ollama Offline")
            self.conn_pill.setStyleSheet("color:#F87171;font-weight:700;")
        self.home_page.apply_status_snapshot(st)

    def closeEvent(self, event) -> None:
        self._hb_timer.stop()
        if self.chat_page.worker and self.chat_page.worker.isRunning():
            self.chat_page.worker.cancel()
            self.chat_page.worker.wait(1200)
        self.tasks.cancel_all()
        self.tasks.wait_for_idle(1500)
        super().closeEvent(event)
