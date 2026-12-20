"""Modern Dark and Light QSS themes for AI Workbench — Local AI Studio."""

DARK_QSS = """
* {
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
    color: #E2E8F0;
}
QMainWindow, QWidget#root {
    background-color: #0F172A;
}
QWidget#sidebar {
    background-color: #111827;
    border-right: 1px solid #1E293B;
}
QWidget#topbar {
    background-color: #111827;
    border-bottom: 1px solid #1E293B;
}
QLabel#brandTitle {
    color: #F8FAFC;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.4px;
}
QLabel#brandSub {
    color: #38BDF8;
    font-size: 10.5px;
    font-weight: 600;
}
QLabel#pageTitle {
    color: #F8FAFC;
    font-size: 20px;
    font-weight: 700;
}
QLabel#muted {
    color: #94A3B8;
    font-size: 12px;
}
QPushButton#navBtn {
    text-align: left;
    padding: 9px 14px;
    border: none;
    border-radius: 7px;
    color: #CBD5E1;
    background-color: transparent;
    font-weight: 500;
}
QPushButton#navBtn:hover {
    background-color: #1E293B;
    color: #FFFFFF;
}
QPushButton#navBtn[active="true"] {
    background-color: #1D4ED8;
    color: #FFFFFF;
    font-weight: 600;
}
QFrame#card {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
}
QLabel#cardTitle {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
}
QLabel#cardValue {
    color: #F8FAFC;
    font-size: 18px;
    font-weight: 700;
}
QPushButton {
    background-color: #334155;
    color: #F1F5F9;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #475569;
}
QPushButton:disabled {
    background-color: #1E293B;
    color: #64748B;
    border-color: #334155;
}
QPushButton#primary {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}
QPushButton#primary:hover {
    background-color: #1D4ED8;
}
QPushButton#accent {
    background-color: #0D9488;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}
QPushButton#accent:hover {
    background-color: #0F766E;
}
QPushButton#danger {
    background-color: #B91C1C;
    color: #FFFFFF;
    border: none;
}
QPushButton#danger:hover {
    background-color: #991B1B;
}
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox {
    background-color: #0B1220;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 8px;
    color: #F1F5F9;
    selection-background-color: #2563EB;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus {
    border: 1px solid #38BDF8;
}
QComboBox QAbstractItemView {
    background-color: #1E293B;
    color: #F1F5F9;
    selection-background-color: #2563EB;
}
QListWidget, QTableWidget, QTreeWidget {
    background-color: #0B1220;
    border: 1px solid #334155;
    border-radius: 6px;
    alternate-background-color: #111C2E;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    padding: 6px;
    border: none;
    border-bottom: 1px solid #334155;
    font-weight: 600;
}
QScrollBar:vertical {
    background: #0F172A;
    width: 9px;
}
QScrollBar::handle:vertical {
    background: #334155;
    border-radius: 4px;
    min-height: 24px;
}
QProgressBar {
    border: 1px solid #334155;
    border-radius: 5px;
    background-color: #0B1220;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #0D9488;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #334155;
    border-radius: 6px;
    background-color: #0F172A;
}
QTabBar::tab {
    background-color: #1E293B;
    color: #CBD5E1;
    padding: 7px 14px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background-color: #2563EB;
    color: #FFFFFF;
}
QCheckBox {
    spacing: 7px;
}
"""

LIGHT_QSS = """
* {
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
    color: #0F172A;
}
QMainWindow, QWidget#root {
    background-color: #F1F5F9;
}
QWidget#sidebar {
    background-color: #FFFFFF;
    border-right: 1px solid #CBD5E1;
}
QWidget#topbar {
    background-color: #FFFFFF;
    border-bottom: 1px solid #CBD5E1;
}
QLabel#brandTitle {
    color: #0F172A;
    font-size: 15px;
    font-weight: 700;
}
QLabel#brandSub {
    color: #0D9488;
    font-size: 10.5px;
    font-weight: 600;
}
QLabel#pageTitle {
    color: #0F172A;
    font-size: 20px;
    font-weight: 700;
}
QLabel#muted {
    color: #475569;
    font-size: 12px;
}
QPushButton#navBtn {
    text-align: left;
    padding: 9px 14px;
    border: none;
    border-radius: 7px;
    color: #334155;
    background-color: transparent;
    font-weight: 500;
}
QPushButton#navBtn:hover {
    background-color: #E2E8F0;
    color: #0F172A;
}
QPushButton#navBtn[active="true"] {
    background-color: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}
QFrame#card {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
}
QLabel#cardTitle {
    color: #64748B;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
}
QLabel#cardValue {
    color: #0F172A;
    font-size: 18px;
    font-weight: 700;
}
QPushButton {
    background-color: #E2E8F0;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #CBD5E1;
}
QPushButton#primary {
    background-color: #2563EB;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}
QPushButton#primary:hover {
    background-color: #1D4ED8;
}
QPushButton#accent {
    background-color: #0D9488;
    color: #FFFFFF;
    border: none;
    font-weight: 600;
}
QPushButton#danger {
    background-color: #DC2626;
    color: #FFFFFF;
    border: none;
}
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 8px;
    color: #0F172A;
}
QListWidget, QTableWidget, QTreeWidget {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #E2E8F0;
    color: #1E293B;
    padding: 6px;
    border: none;
    font-weight: 600;
}
QProgressBar {
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    background-color: #FFFFFF;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #0D9488;
    border-radius: 4px;
}
"""


def get_stylesheet(theme: str) -> str:
    return LIGHT_QSS if (theme or "").lower() == "light" else DARK_QSS
