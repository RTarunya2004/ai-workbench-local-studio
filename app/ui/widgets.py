"""Reusable PySide6 widgets: Cards, CodeEditor w/ line numbers & syntax highlighting, background workers."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QRect, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QPlainTextEdit,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


def open_path_os(path: str | Path) -> None:
    p = str(path)
    if os.name == "nt":
        os.startfile(p)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", p])


def reveal_in_explorer(path: str | Path) -> None:
    p = Path(path)
    if os.name == "nt":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            subprocess.Popen(["explorer", str(p)])
    else:
        open_path_os(p.parent if p.is_file() else p)


def format_bytes(num: int) -> str:
    n = float(max(0, num))
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{int(num)} B"


class Card(QFrame):
    def __init__(self, title: str = "", value: str = "", subtitle: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(4)
        self.title_lbl = QLabel(title)
        self.title_lbl.setObjectName("cardTitle")
        self.value_lbl = QLabel(value)
        self.value_lbl.setObjectName("cardValue")
        self.value_lbl.setWordWrap(True)
        self.sub_lbl = QLabel(subtitle)
        self.sub_lbl.setObjectName("muted")
        self.sub_lbl.setWordWrap(True)
        if title:
            lay.addWidget(self.title_lbl)
        if value != "":
            lay.addWidget(self.value_lbl)
        if subtitle:
            lay.addWidget(self.sub_lbl)


class MultiLangHighlighter(QSyntaxHighlighter):
    """Lightweight syntax highlighter covering Python, C/C++, JS/TS, Java, SQL, PS1, Bash, JSON."""

    def __init__(self, document) -> None:
        super().__init__(document)
        kw_fmt = QTextCharFormat()
        kw_fmt.setForeground(QColor("#60A5FA"))
        kw_fmt.setFontWeight(QFont.Weight.Bold)

        str_fmt = QTextCharFormat()
        str_fmt.setForeground(QColor("#34D399"))

        num_fmt = QTextCharFormat()
        num_fmt.setForeground(QColor("#FBBF24"))

        cmt_fmt = QTextCharFormat()
        cmt_fmt.setForeground(QColor("#64748B"))
        cmt_fmt.setFontItalic(True)

        fn_fmt = QTextCharFormat()
        fn_fmt.setForeground(QColor("#C084FC"))

        keywords = [
            "def", "class", "import", "from", "return", "if", "elif", "else", "for", "while",
            "try", "except", "finally", "with", "as", "pass", "break", "continue", "lambda",
            "True", "False", "None", "and", "or", "not", "in", "is", "async", "await", "yield",
            "int", "float", "double", "char", "void", "bool", "const", "struct", "include",
            "namespace", "public", "private", "static", "function", "var", "let", "new",
            "SELECT", "FROM", "WHERE", "INSERT", "UPDATE", "DELETE", "CREATE", "TABLE", "JOIN",
            "param", "foreach", "echo", "exit", "true", "false", "null",
        ]
        self.rules: List[tuple[re.Pattern[str], QTextCharFormat]] = [
            (re.compile(r"\b(" + "|".join(keywords) + r")\b"), kw_fmt),
            (re.compile(r"\b[0-9]+(\.[0-9]+)?\b"), num_fmt),
            (re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?=\()"), fn_fmt),
            (re.compile(r'"[^"\\]*(\\.[^"\\]*)*"'), str_fmt),
            (re.compile(r"'[^'\\]*(\\.[^'\\]*)*'"), str_fmt),
            (re.compile(r"(#|//).*$"), cmt_fmt),
        ]

    def highlightBlock(self, text: str) -> None:
        for pat, fmt in self.rules:
            for m in pat.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)


class _LineNumberArea(QWidget):
    def __init__(self, editor: "CodeEditor") -> None:
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self.editor.line_number_area_width(), 0)

    def paintEvent(self, event) -> None:
        self.editor.line_number_area_paint_event(event)


class CodeEditor(QPlainTextEdit):
    """Code editor with line numbers and multi-language syntax highlighting."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        font = QFont("Consolas", 10)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(font)
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabStopDistance(self.fontMetrics().horizontalAdvance(" ") * 4)
        self._line_area = _LineNumberArea(self)
        self.highlighter = MultiLangHighlighter(self.document())
        self.blockCountChanged.connect(self._update_line_number_width)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._highlight_current_line)
        self._update_line_number_width(0)

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_line_number_width(self, _) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int) -> None:
        if dy:
            self._line_area.scroll(0, dy)
        else:
            self._line_area.update(0, rect.y(), self._line_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_line_number_width(0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._line_area.setGeometry(QRect(cr.left(), cr.top(), self.line_number_area_width(), cr.height()))

    def line_number_area_paint_event(self, event) -> None:
        painter = QPainter(self._line_area)
        painter.fillRect(event.rect(), QColor("#0F172A"))
        block = self.firstVisibleBlock()
        block_num = block.blockNumber()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + round(self.blockBoundingRect(block).height())
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.setPen(QColor("#64748B"))
                painter.drawText(
                    0, top, self._line_area.width() - 6, self.fontMetrics().height(),
                    Qt.AlignmentFlag.AlignRight, str(block_num + 1),
                )
            block = block.next()
            top = bottom
            bottom = top + round(self.blockBoundingRect(block).height())
            block_num += 1

    def _highlight_current_line(self) -> None:
        sel = QTextEdit.ExtraSelection()
        sel.format.setBackground(QColor(37, 99, 235, 28))
        sel.format.setProperty(QTextCharFormat.Property.FullWidthSelection, True)
        sel.cursor = self.textCursor()
        sel.cursor.clearSelection()
        self.setExtraSelections([sel])


class TaskWorker(QThread):
    """Run any blocking function off the UI thread."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_ok.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class StreamWorker(QThread):
    """Stream tokens from Ollama chat_stream without freezing the UI."""

    token = Signal(str)
    finished_text = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        stream_factory: Callable[[Callable[[], bool]], Any],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._factory = stream_factory
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self) -> None:
        chunks: List[str] = []
        try:
            for tok in self._factory(self.is_cancelled):
                if self._cancelled:
                    break
                chunks.append(tok)
                self.token.emit(tok)
            self.finished_text.emit("".join(chunks))
        except Exception as exc:
            self.failed.emit(str(exc))
