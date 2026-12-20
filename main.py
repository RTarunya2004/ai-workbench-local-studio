"""Entry point for AI Workbench — Local AI Studio V2.0."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import (
    APP_NAME,
    APP_VERSION,
    ICON_PATH,
    TEMP_DIR,
    configure_runtime_env,
    ensure_directories,
    load_settings,
    setup_logging,
)

ensure_directories()
configure_runtime_env()
os.environ.setdefault("TEMP", str(TEMP_DIR))
os.environ.setdefault("TMP", str(TEMP_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(TEMP_DIR / "matplotlib"))


def ensure_icon() -> None:
    if ICON_PATH.exists():
        return
    try:
        from PIL import Image, ImageDraw, ImageFont

        ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
        size = 256
        img = Image.new("RGBA", (size, size), (15, 23, 42, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([12, 12, size - 12, size - 12], radius=48, fill=(30, 58, 138, 255), outline=(56, 189, 248, 255), width=8)
        draw.rounded_rectangle([40, 40, size - 40, size - 40], radius=32, fill=(15, 23, 42, 255))
        try:
            font = ImageFont.truetype("arialbd.ttf", 104)
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), "AI", font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((size - tw) / 2, (size - th) / 2 - 14), "AI", font=font, fill=(56, 189, 248, 255))
        draw.rectangle([72, 188, size - 72, 198], fill=(13, 148, 136, 255))
        img.save(str(ICON_PATH), format="ICO", sizes=[(256, 256), (64, 64), (48, 48), (32, 32), (16, 16)])
    except Exception:
        pass


def main() -> int:
    logger = setup_logging()
    ensure_icon()
    settings = load_settings()

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from app.storage import WorkbenchDB
    from app.ui.main_window import MainWindow

    smoke_test = "--smoke-test" in sys.argv
    app = QApplication(sys.argv)
    app.setApplicationName(f"{APP_NAME} v{APP_VERSION}")
    db = WorkbenchDB()
    win = MainWindow(settings, db)
    win.show()
    logger.info(
        "AI Workbench v%s launched (theme=%s, model=%s, db_mode=%s, schema_v=%d, smoke_test=%s)",
        APP_VERSION, settings.theme, settings.active_model, db.journal_mode(), db.schema_version(), smoke_test,
    )

    if smoke_test:
        QTimer.singleShot(3000, app.quit)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
