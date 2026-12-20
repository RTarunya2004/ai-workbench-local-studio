"""Read-only local document parser supporting PDF, DOCX, PPTX, XLSX, CSV, TXT, MD, JSON, and code."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

SUPPORTED_TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".json", ".py", ".c", ".cpp", ".cc", ".cxx",
    ".h", ".hpp", ".java", ".js", ".jsx", ".ts", ".tsx", ".sql", ".html",
    ".htm", ".css", ".sh", ".bash", ".ps1", ".yaml", ".yml", ".toml", ".ini",
    ".xml", ".log", ".csv",
}
ALL_SUPPORTED_EXTS = SUPPORTED_TEXT_EXTS | {".pdf", ".docx", ".pptx", ".xlsx", ".xlsm"}


def read_document(file_path: str | Path, max_chars: int = 35000) -> Dict[str, Any]:
    """Safely read a local document without modifying it."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext not in ALL_SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(ALL_SUPPORTED_EXTS)}")
    size_bytes = path.stat().st_size
    if size_bytes > 50 * 1024 * 1024:
        raise ValueError(f"File exceeds 50 MB read safety limit ({size_bytes / (1024*1024):.1f} MB).")

    text = ""
    meta: Dict[str, Any] = {"name": path.name, "path": str(path), "ext": ext, "size_bytes": size_bytes}

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages: List[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                pages.append(f"--- Page {idx} ---\n{content}")
        text = "\n\n".join(pages)
        meta["pages"] = len(reader.pages)

    elif ext == ".docx":
        from docx import Document

        doc = Document(str(path))
        parts: List[str] = []
        for p in doc.paragraphs:
            if p.text.strip():
                parts.append(p.text.strip())
        for ti, table in enumerate(doc.tables, start=1):
            rows_txt = []
            for row in table.rows:
                rows_txt.append(" | ".join(c.text.strip().replace("\n", " ") for c in row.cells))
            if rows_txt:
                parts.append(f"[Table {ti}]\n" + "\n".join(rows_txt))
        text = "\n\n".join(parts)
        meta["paragraphs"] = len(doc.paragraphs)
        meta["tables"] = len(doc.tables)

    elif ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(path))
        slides_txt: List[str] = []
        for si, slide in enumerate(prs.slides, start=1):
            lines = [f"--- Slide {si} ---"]
            for shape in slide.shapes:
                if shape.has_text_frame:
                    t = shape.text_frame.text.strip()
                    if t:
                        lines.append(t)
                if shape.has_table:
                    for row in shape.table.rows:
                        lines.append(" | ".join(c.text.strip() for c in row.cells))
            slides_txt.append("\n".join(lines))
        text = "\n\n".join(slides_txt)
        meta["slides"] = len(prs.slides)

    elif ext in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), data_only=False, read_only=True)
        sheets_txt: List[str] = []
        meta["sheets"] = list(wb.sheetnames)
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows_out = [f"--- Sheet: {sname} ---"]
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                if r_idx > 200:
                    rows_out.append("... (truncated after 200 rows)")
                    break
                vals = ["" if v is None else str(v) for v in row]
                if any(vals):
                    rows_out.append("\t".join(vals))
            sheets_txt.append("\n".join(rows_out))
        wb.close()
        text = "\n\n".join(sheets_txt)

    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        if ext == ".csv":
            meta["lines"] = text.count("\n") + 1

    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n... [truncated for context safety]"
        truncated = True
    meta["truncated"] = truncated
    meta["char_count"] = len(text)
    return {"meta": meta, "text": text}
