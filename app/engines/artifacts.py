"""Validated offline backend artifact generators (PPTX, XLSX, DOCX, PDF, Chart, Code, CSV, TXT, Project)."""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import (
    CHARTS_DIR,
    CODE_DIR,
    CSV_DIR,
    EXCEL_DIR,
    GENERATED_ROOT,
    PDF_DIR,
    PPT_DIR,
    PROJECTS_DIR,
    WORD_DIR,
    ensure_directories,
    ensure_within_root,
    sanitize_filename,
    unique_path,
)

# Color palettes (hex without #)
PALETTES = {
    "business": {"primary": "1E3A5F", "accent": "0D9488", "bg": "F8FAFC", "text": "1E293B", "muted": "64748B", "light": "E2E8F0"},
    "academic": {"primary": "1E293B", "accent": "4F46E5", "bg": "FFFFFF", "text": "0F172A", "muted": "475569", "light": "E0E7FF"},
    "teal":     {"primary": "0F4C5C", "accent": "E36414", "bg": "F7FAFC", "text": "1A202C", "muted": "4A5568", "light": "D9ECEF"},
    "slate":    {"primary": "334155", "accent": "2563EB", "bg": "F8FAFC", "text": "0F172A", "muted": "64748B", "light": "DBEAFE"},
}

LANG_EXTENSIONS = {
    "python": ".py", "py": ".py", "c": ".c", "cpp": ".cpp", "c++": ".cpp",
    "java": ".java", "javascript": ".js", "js": ".js", "typescript": ".ts",
    "ts": ".ts", "sql": ".sql", "html": ".html", "css": ".css",
    "bash": ".sh", "sh": ".sh", "powershell": ".ps1", "ps1": ".ps1",
    "json": ".json", "markdown": ".md", "md": ".md", "text": ".txt", "txt": ".txt",
}


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _palette(style: str) -> Dict[str, str]:
    key = (style or "business").strip().lower()
    if key in PALETTES:
        return PALETTES[key]
    if "acad" in key:
        return PALETTES["academic"]
    if "teal" in key:
        return PALETTES["teal"]
    return PALETTES["business"]


def _result(kind: str, path: Path, validated: bool, details: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "ok": True,
        "kind": kind,
        "path": str(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "validated": validated,
        "details": details,
        "meta": meta or {},
    }


def create_chart(spec: Dict[str, Any], out_dir: Optional[Path] = None, filename: Optional[str] = None) -> Dict[str, Any]:
    """Generate a high-DPI PNG chart with matplotlib (Agg backend, completely offline)."""
    ensure_directories()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target_dir = ensure_within_root(Path(out_dir or CHARTS_DIR), GENERATED_ROOT)
    title = str(spec.get("title") or "Chart")
    chart_type = str(spec.get("chart_type") or spec.get("type") or "bar").lower()
    labels = [str(x) for x in (spec.get("labels") or [])]
    series = spec.get("series") or []
    values = spec.get("values") or []
    x_label = str(spec.get("x_label") or "")
    y_label = str(spec.get("y_label") or "")
    pal = _palette(str(spec.get("style") or "business"))

    if not series and values:
        series = [{"name": y_label or "Value", "values": values}]
    if not series:
        raise ValueError("Chart specification requires 'values' or 'series'.")

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    colors = [f"#{pal['primary']}", f"#{pal['accent']}", "#2563EB", "#D97706", "#7C3AED", "#DC2626"]

    if chart_type == "pie":
        vals = [float(v) for v in series[0]["values"]]
        pie_labels = labels or [f"Item {i+1}" for i in range(len(vals))]
        ax.pie(vals, labels=pie_labels, autopct="%1.1f%%", startangle=140, colors=colors[: len(vals)])
        ax.axis("equal")
    elif chart_type == "line":
        x = list(range(len(series[0]["values"])))
        for idx, s in enumerate(series):
            vals = [float(v) for v in s["values"]]
            ax.plot(x[: len(vals)], vals, marker="o", linewidth=2.2, label=str(s.get("name", f"Series {idx+1}")), color=colors[idx % len(colors)])
        if labels:
            ax.set_xticks(x[: len(labels)])
            ax.set_xticklabels(labels, rotation=18 if len(labels) > 5 else 0, ha="right" if len(labels) > 5 else "center")
        if len(series) > 1:
            ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
    elif chart_type == "scatter":
        xs = [float(v) for v in (spec.get("x_values") or range(len(series[0]["values"])))]
        ys = [float(v) for v in series[0]["values"]]
        ax.scatter(xs, ys, color=colors[1], s=55, alpha=0.85, edgecolors=colors[0])
        ax.grid(True, linestyle="--", alpha=0.45)
    elif chart_type == "hist":
        vals = [float(v) for v in series[0]["values"]]
        ax.hist(vals, bins=int(spec.get("bins") or 10), color=colors[0], edgecolor="#FFFFFF", alpha=0.9)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
    else:  # bar
        n = len(series[0]["values"])
        x = list(range(n))
        width = 0.72 / max(1, len(series))
        for idx, s in enumerate(series):
            vals = [float(v) for v in s["values"]]
            offsets = [xi + (idx - (len(series) - 1) / 2.0) * width for xi in x[: len(vals)]]
            bars = ax.bar(offsets, vals, width=width, label=str(s.get("name", f"Series {idx+1}")), color=colors[idx % len(colors)], edgecolor="none")
            for b in bars:
                h = b.get_height()
                ax.annotate(f"{h:g}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
        if labels:
            ax.set_xticks(x[: len(labels)])
            ax.set_xticklabels(labels, rotation=18 if len(labels) > 6 else 0, ha="right" if len(labels) > 6 else "center")
        if len(series) > 1:
            ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.45)

    ax.set_title(title, fontsize=13, fontweight="bold", color=f"#{pal['text']}", pad=12)
    if chart_type != "pie":
        if x_label:
            ax.set_xlabel(x_label, fontsize=9.5, color=f"#{pal['muted']}")
        if y_label:
            ax.set_ylabel(y_label, fontsize=9.5, color=f"#{pal['muted']}")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    stem = Path(filename).stem if filename else title
    out_path = unique_path(target_dir, stem, ".png")
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)

    from PIL import Image
    with Image.open(out_path) as img:
        w, h = img.size
    return _result("chart", out_path, w > 0 and h > 0, f"Validated PNG chart ({w}x{h}px).", {"width": w, "height": h, "chart_type": chart_type})


def create_presentation(spec: Dict[str, Any], out_dir: Optional[Path] = None, filename: Optional[str] = None) -> Dict[str, Any]:
    """Create a polished editable 16:9 PPTX presentation and verify its slide count."""
    ensure_directories()
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    target_dir = ensure_within_root(Path(out_dir or PPT_DIR), GENERATED_ROOT)
    title = str(spec.get("title") or "Untitled Presentation")
    subtitle = str(spec.get("subtitle") or "Created locally with AI Workbench")
    author = str(spec.get("author") or "AI Workbench User")
    style = str(spec.get("style") or "business")
    pal = _palette(style)
    c_primary = RGBColor(*_hex_rgb(pal["primary"]))
    c_accent = RGBColor(*_hex_rgb(pal["accent"]))
    c_bg = RGBColor(*_hex_rgb(pal["bg"]))
    c_text = RGBColor(*_hex_rgb(pal["text"]))
    c_muted = RGBColor(*_hex_rgb(pal["muted"]))
    c_light = RGBColor(*_hex_rgb(pal["light"]))
    c_white = RGBColor(255, 255, 255)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = title
    prs.core_properties.author = author
    prs.core_properties.created = datetime.now()
    blank = prs.slide_layouts[6]

    def set_bg(slide, color):
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_footer(slide, num: int, total: int):
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(7.12), Inches(13.333), Inches(0.38))
        bar.fill.solid()
        bar.fill.fore_color.rgb = c_light
        bar.line.fill.background()
        tf = slide.shapes.add_textbox(Inches(0.6), Inches(7.15), Inches(9.5), Inches(0.3)).text_frame
        p = tf.paragraphs[0]
        p.text = f"{title}  |  AI Workbench (Offline)"
        p.font.size = Pt(9)
        p.font.color.rgb = c_muted
        nf = slide.shapes.add_textbox(Inches(11.4), Inches(7.15), Inches(1.4), Inches(0.3)).text_frame
        np_ = nf.paragraphs[0]
        np_.text = f"{num} / {total}"
        np_.alignment = PP_ALIGN.RIGHT
        np_.font.size = Pt(9)
        np_.font.bold = True
        np_.font.color.rgb = c_primary

    slides_spec = list(spec.get("slides") or [])
    if not slides_spec:
        slides_spec = [{"layout": "content", "title": "Overview", "bullets": [subtitle]}]

    # Ensure title slide first if not explicitly specified
    has_title = str(slides_spec[0].get("layout") or "").lower() == "title"
    if not has_title:
        slides_spec.insert(0, {"layout": "title", "title": title, "subtitle": subtitle})

    total_slides = len(slides_spec)
    for idx, sdata in enumerate(slides_spec, start=1):
        slide = prs.slides.add_slide(blank)
        layout = str(sdata.get("layout") or "content").lower()
        stitle = str(sdata.get("title") or f"Slide {idx}")
        bullets = [str(b) for b in (sdata.get("bullets") or []) if str(b).strip()]
        caption = str(sdata.get("caption") or "").strip()

        if layout == "title":
            set_bg(slide, c_primary)
            stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
            stripe.fill.solid()
            stripe.fill.fore_color.rgb = c_accent
            stripe.line.fill.background()

            tb = slide.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(11.0), Inches(1.9))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = stitle
            p.font.size = Pt(40 if len(stitle) < 48 else 32)
            p.font.bold = True
            p.font.color.rgb = c_white

            sb = slide.shapes.add_textbox(Inches(1.0), Inches(4.1), Inches(10.5), Inches(1.2))
            stf = sb.text_frame
            stf.word_wrap = True
            sp = stf.paragraphs[0]
            sp.text = str(sdata.get("subtitle") or subtitle)
            sp.font.size = Pt(20)
            sp.font.color.rgb = c_light

            meta_box = slide.shapes.add_textbox(Inches(1.0), Inches(6.25), Inches(9.0), Inches(0.5))
            mp = meta_box.text_frame.paragraphs[0]
            mp.text = f"{author}  •  {datetime.now().strftime('%B %d, %Y')}"
            mp.font.size = Pt(12)
            mp.font.color.rgb = c_light

        elif layout == "section":
            set_bg(slide, c_accent)
            tb = slide.shapes.add_textbox(Inches(1.1), Inches(2.8), Inches(11.0), Inches(1.5))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = stitle
            p.font.size = Pt(36)
            p.font.bold = True
            p.font.color.rgb = c_white
            if bullets:
                sb = slide.shapes.add_textbox(Inches(1.1), Inches(4.3), Inches(10.0), Inches(1.0))
                sp = sb.text_frame.paragraphs[0]
                sp.text = bullets[0]
                sp.font.size = Pt(18)
                sp.font.color.rgb = c_white
            add_footer(slide, idx, total_slides)

        elif layout == "thankyou":
            set_bg(slide, c_primary)
            tb = slide.shapes.add_textbox(Inches(1.0), Inches(2.7), Inches(11.333), Inches(1.4))
            tf = tb.text_frame
            p = tf.paragraphs[0]
            p.text = stitle or "Thank You"
            p.alignment = PP_ALIGN.CENTER
            p.font.size = Pt(46)
            p.font.bold = True
            p.font.color.rgb = c_white
            if bullets or sdata.get("subtitle"):
                sb = slide.shapes.add_textbox(Inches(1.5), Inches(4.3), Inches(10.333), Inches(1.0))
                sp = sb.text_frame.paragraphs[0]
                sp.text = str(sdata.get("subtitle") or (bullets[0] if bullets else "Questions & Discussion"))
                sp.alignment = PP_ALIGN.CENTER
                sp.font.size = Pt(20)
                sp.font.color.rgb = c_light
        else:
            set_bg(slide, c_bg)
            hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
            hdr.fill.solid()
            hdr.fill.fore_color.rgb = c_primary
            hdr.line.fill.background()
            accent_line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.08))
            accent_line.fill.solid()
            accent_line.fill.fore_color.rgb = c_accent
            accent_line.line.fill.background()

            ht = slide.shapes.add_textbox(Inches(0.65), Inches(0.24), Inches(12.0), Inches(0.65)).text_frame
            hp = ht.paragraphs[0]
            hp.text = stitle
            hp.font.size = Pt(26 if len(stitle) < 55 else 21)
            hp.font.bold = True
            hp.font.color.rgb = c_white

            table_data = sdata.get("table")
            chart_spec = sdata.get("chart")
            image_path = sdata.get("image_path")

            if table_data and isinstance(table_data, list) and len(table_data) >= 2:
                rows_n = len(table_data)
                cols_n = max(len(r) for r in table_data)
                tbl_shape = slide.shapes.add_table(rows_n, cols_n, Inches(0.7), Inches(1.55), Inches(11.9), Inches(min(4.7, 0.52 * rows_n + 0.3)))
                tbl = tbl_shape.table
                for r_i, row_vals in enumerate(table_data):
                    for c_i in range(cols_n):
                        cell = tbl.cell(r_i, c_i)
                        cell.text = str(row_vals[c_i]) if c_i < len(row_vals) else ""
                        para = cell.text_frame.paragraphs[0]
                        para.font.size = Pt(12 if r_i == 0 else 11)
                        cell.fill.solid()
                        if r_i == 0:
                            cell.fill.fore_color.rgb = c_primary
                            para.font.bold = True
                            para.font.color.rgb = c_white
                        else:
                            cell.fill.fore_color.rgb = c_white if r_i % 2 == 1 else c_light
                            para.font.color.rgb = c_text
                if caption:
                    cf = slide.shapes.add_textbox(Inches(0.7), Inches(6.45), Inches(11.9), Inches(0.4)).text_frame
                    cp = cf.paragraphs[0]
                    cp.text = caption
                    cp.font.size = Pt(10)
                    cp.font.italic = True
                    cp.font.color.rgb = c_muted
            elif chart_spec or (image_path and Path(str(image_path)).exists()):
                img_file: Optional[Path] = None
                if chart_spec:
                    ch_res = create_chart(chart_spec, out_dir=CHARTS_DIR)
                    img_file = Path(ch_res["path"])
                elif image_path:
                    img_file = Path(str(image_path))
                if bullets:
                    bt = slide.shapes.add_textbox(Inches(0.65), Inches(1.55), Inches(5.3), Inches(5.1)).text_frame
                    bt.word_wrap = True
                    for bi, btxt in enumerate(bullets[:6]):
                        bp = bt.paragraphs[0] if bi == 0 else bt.add_paragraph()
                        bp.text = f"• {btxt}"
                        bp.font.size = Pt(15 if len(bullets) <= 5 else 13)
                        bp.font.color.rgb = c_text
                        bp.space_after = Pt(10)
                    if img_file:
                        slide.shapes.add_picture(str(img_file), Inches(6.15), Inches(1.65), width=Inches(6.5))
                elif img_file:
                    slide.shapes.add_picture(str(img_file), Inches(1.4), Inches(1.45), width=Inches(10.5))
                if caption:
                    cf = slide.shapes.add_textbox(Inches(0.7), Inches(6.5), Inches(11.9), Inches(0.4)).text_frame
                    cp = cf.paragraphs[0]
                    cp.text = caption
                    cp.font.size = Pt(10)
                    cp.font.italic = True
                    cp.font.color.rgb = c_muted
            else:
                # Non-overcrowded bullet layout
                bt = slide.shapes.add_textbox(Inches(0.85), Inches(1.6), Inches(11.6), Inches(5.1)).text_frame
                bt.word_wrap = True
                shown = bullets[:7]
                font_pt = 19 if len(shown) <= 4 else (16 if len(shown) <= 6 else 14)
                for bi, btxt in enumerate(shown):
                    bp = bt.paragraphs[0] if bi == 0 else bt.add_paragraph()
                    bp.text = f"▪  {btxt}"
                    bp.font.size = Pt(font_pt)
                    bp.font.color.rgb = c_text
                    bp.space_after = Pt(14 if len(shown) <= 5 else 9)
                if caption:
                    cf = slide.shapes.add_textbox(Inches(0.85), Inches(6.45), Inches(11.6), Inches(0.4)).text_frame
                    cp = cf.paragraphs[0]
                    cp.text = caption
                    cp.font.size = Pt(10)
                    cp.font.italic = True
                    cp.font.color.rgb = c_muted

            add_footer(slide, idx, total_slides)

        notes = str(sdata.get("notes") or "").strip()
        if notes:
            slide.notes_slide.notes_text_frame.text = notes

    stem = Path(filename).stem if filename else title
    out_path = unique_path(target_dir, stem, ".pptx")
    prs.save(str(out_path))

    # Validation: reopen PPTX and confirm slide count
    check = Presentation(str(out_path))
    actual_slides = len(check.slides)
    validated = actual_slides == total_slides and actual_slides > 0
    return _result(
        "pptx",
        out_path,
        validated,
        f"Validated editable PPTX with {actual_slides} slide(s).",
        {"slides": actual_slides, "title": title, "style": style},
    )


def create_excel_workbook(spec: Dict[str, Any], out_dir: Optional[Path] = None, filename: Optional[str] = None) -> Dict[str, Any]:
    """Create a formatted multi-sheet XLSX workbook with real Excel formulas, filters, tables, and charts."""
    ensure_directories()
    from openpyxl import Workbook, load_workbook
    from openpyxl.chart import BarChart, LineChart, PieChart, Reference
    from openpyxl.formatting.rule import ColorScaleRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.worksheet.table import Table, TableStyleInfo

    target_dir = ensure_within_root(Path(out_dir or EXCEL_DIR), GENERATED_ROOT)
    title = str(spec.get("title") or "AI Workbench Workbook")
    style = str(spec.get("style") or "business")
    pal = _palette(style)

    wb = Workbook()
    wb.properties.title = title
    wb.properties.creator = "AI Workbench"
    sheets_spec = list(spec.get("sheets") or [])
    if not sheets_spec:
        raise ValueError("Excel specification requires at least one sheet in 'sheets'.")

    header_fill = PatternFill(start_color=pal["primary"], end_color=pal["primary"], fill_type="solid")
    zebra_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    summary_fill = PatternFill(start_color=pal["light"], end_color=pal["light"], fill_type="solid")
    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    formula_count = 0
    chart_count = 0

    for si, sdata in enumerate(sheets_spec):
        raw_name = str(sdata.get("name") or f"Sheet{si+1}")
        sname = sanitize_filename(raw_name, default=f"Sheet{si+1}", max_len=31).replace("_", " ")[:31]
        ws = wb.active if si == 0 else wb.create_sheet(title=sname)
        ws.title = sname

        headers = [str(h) for h in (sdata.get("headers") or [])]
        rows = list(sdata.get("rows") or [])
        num_formats = sdata.get("number_formats") or {}

        start_row = 1
        if sdata.get("title"):
            ws.cell(row=1, column=1, value=str(sdata["title"])).font = Font(size=14, bold=True, color=pal["primary"])
            if len(headers) > 1:
                ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
            start_row = 3

        hdr_row = start_row
        for ci, h in enumerate(headers, start=1):
            cell = ws.cell(row=hdr_row, column=ci, value=h)
            cell.font = Font(bold=True, color="FFFFFF", size=10.5)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border
        ws.row_dimensions[hdr_row].height = 24

        data_start = hdr_row + 1
        for ri, rvals in enumerate(rows):
            excel_row = data_start + ri
            is_formula_summary = any(isinstance(v, str) and v.startswith("=") for v in rvals)
            for ci, val in enumerate(rvals, start=1):
                cell = ws.cell(row=excel_row, column=ci, value=val)
                cell.border = border
                if isinstance(val, str) and val.startswith("="):
                    formula_count += 1
                    cell.font = Font(bold=True, color=pal["primary"])
                if is_formula_summary:
                    cell.fill = summary_fill
                elif ri % 2 == 1:
                    cell.fill = zebra_fill
                fmt = num_formats.get(str(ci - 1)) or num_formats.get(headers[ci - 1] if ci - 1 < len(headers) else "")
                if fmt:
                    cell.number_format = str(fmt)
                elif isinstance(val, float):
                    cell.number_format = "#,##0.00"
                cell.alignment = Alignment(vertical="center")

        last_row = data_start + max(0, len(rows) - 1)

        # Optional summary formula rows (real Excel formulas, never fake constants)
        if sdata.get("add_summary_formulas") and rows and headers:
            sum_row = last_row + 1
            ws.cell(row=sum_row, column=1, value="TOTAL").font = Font(bold=True, color=pal["primary"])
            ws.cell(row=sum_row, column=1).fill = summary_fill
            ws.cell(row=sum_row, column=1).border = border
            avg_row = sum_row + 1
            ws.cell(row=avg_row, column=1, value="AVERAGE").font = Font(bold=True, color=pal["primary"])
            ws.cell(row=avg_row, column=1).fill = summary_fill
            ws.cell(row=avg_row, column=1).border = border

            for ci in range(2, len(headers) + 1):
                col_ltr = get_column_letter(ci)
                is_num = any(isinstance(r[ci - 1], (int, float)) for r in rows if ci - 1 < len(r))
                c_sum = ws.cell(row=sum_row, column=ci)
                c_avg = ws.cell(row=avg_row, column=ci)
                c_sum.fill = summary_fill
                c_avg.fill = summary_fill
                c_sum.border = border
                c_avg.border = border
                if is_num:
                    c_sum.value = f"=SUM({col_ltr}{data_start}:{col_ltr}{last_row})"
                    c_sum.font = Font(bold=True)
                    c_sum.number_format = "#,##0.00"
                    c_avg.value = f"=AVERAGE({col_ltr}{data_start}:{col_ltr}{last_row})"
                    c_avg.font = Font(bold=True)
                    c_avg.number_format = "#,##0.00"
                    formula_count += 2

        # Freeze panes & autofilter
        if headers and rows:
            ws.freeze_panes = f"A{data_start}"
            last_col = get_column_letter(len(headers))
            ws.auto_filter.ref = f"A{hdr_row}:{last_col}{last_row}"
            if sdata.get("as_table", True) and len(rows) >= 1:
                tname = f"Tbl_{si+1}_{sanitize_filename(sname, 'data', 18)}"
                tname = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in tname)
                if not tname[0].isalpha():
                    tname = "T_" + tname
                tbl = Table(displayName=tname, ref=f"A{hdr_row}:{last_col}{last_row}")
                tbl.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showFirstColumn=False, showLastColumn=False, showRowStripes=True, showColumnStripes=False)
                ws.add_table(tbl)

        # Conditional formatting for numeric columns if requested
        if sdata.get("conditional_formatting") and rows and len(headers) >= 2:
            for ci in range(2, len(headers) + 1):
                if any(isinstance(r[ci - 1], (int, float)) for r in rows if ci - 1 < len(r)):
                    col_ltr = get_column_letter(ci)
                    ws.conditional_formatting.add(
                        f"{col_ltr}{data_start}:{col_ltr}{last_row}",
                        ColorScaleRule(start_type="min", start_color="FEE2E2", mid_type="percentile", mid_value=50, mid_color="FEF3C7", end_type="max", end_color="DCFCE7"),
                    )

        # Optional data validation list
        for dv_spec in (sdata.get("validations") or []):
            col_idx = int(dv_spec.get("col_index", 1))
            options = ",".join(str(o) for o in (dv_spec.get("options") or []))
            if options and rows:
                col_ltr = get_column_letter(col_idx)
                dv = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True)
                ws.add_data_validation(dv)
                dv.add(f"{col_ltr}{data_start}:{col_ltr}{last_row}")

        # Auto-fit column widths
        for ci in range(1, max(1, len(headers)) + 1):
            col_ltr = get_column_letter(ci)
            max_w = len(headers[ci - 1]) if ci - 1 < len(headers) else 10
            for r in rows[:50]:
                if ci - 1 < len(r) and r[ci - 1] is not None:
                    val_str = str(r[ci - 1])
                    if not val_str.startswith("="):
                        max_w = max(max_w, len(val_str))
            ws.column_dimensions[col_ltr].width = min(42, max(12, max_w + 4))

        # Embedded native Excel chart
        ch = sdata.get("chart")
        if ch and rows and len(headers) >= 2:
            ctype = str(ch.get("type") or "bar").lower()
            val_col = int(ch.get("value_col") or 2)
            cat_col = int(ch.get("category_col") or 1)
            chart_obj = LineChart() if ctype == "line" else (PieChart() if ctype == "pie" else BarChart())
            chart_obj.title = str(ch.get("title") or f"{sname} Chart")
            if ctype != "pie":
                chart_obj.y_axis.title = str(ch.get("y_title") or headers[val_col - 1])
                chart_obj.x_axis.title = str(ch.get("x_title") or headers[cat_col - 1])
            data_ref = Reference(ws, min_col=val_col, min_row=hdr_row, max_row=last_row)
            cats_ref = Reference(ws, min_col=cat_col, min_row=data_start, max_row=last_row)
            chart_obj.add_data(data_ref, titles_from_data=True)
            chart_obj.set_categories(cats_ref)
            chart_obj.width = 16
            chart_obj.height = 9
            anchor = f"{get_column_letter(len(headers) + 2)}{hdr_row}"
            ws.add_chart(chart_obj, anchor)
            chart_count += 1

    stem = Path(filename).stem if filename else title
    out_path = unique_path(target_dir, stem, ".xlsx")
    wb.save(str(out_path))

    # Validation: reopen workbook and inspect sheets, formulas, charts
    check = load_workbook(str(out_path), data_only=False)
    verified_sheets = list(check.sheetnames)
    verified_formulas = 0
    for sn in verified_sheets:
        for row in check[sn].iter_rows(values_only=True):
            for v in row:
                if isinstance(v, str) and v.startswith("="):
                    verified_formulas += 1
    check.close()
    validated = len(verified_sheets) == len(sheets_spec) and verified_formulas == formula_count
    return _result(
        "xlsx",
        out_path,
        validated,
        f"Validated XLSX: {len(verified_sheets)} sheet(s), {verified_formulas} formula(s), {chart_count} chart(s).",
        {"sheets": verified_sheets, "formulas": verified_formulas, "charts": chart_count},
    )


def _add_page_number_field(paragraph) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for fld_text in ("PAGE", " / ", "NUMPAGES"):
        if fld_text == " / ":
            paragraph.add_run(" / ")
            continue
        run = paragraph.add_run()
        fld_begin = OxmlElement("w:fldChar")
        fld_begin.set(qn("w:fldCharType"), "begin")
        instr = OxmlElement("w:instrText")
        instr.set(qn("xml:space"), "preserve")
        instr.text = f" {fld_text} "
        fld_end = OxmlElement("w:fldChar")
        fld_end.set(qn("w:fldCharType"), "end")
        run._r.append(fld_begin)
        run._r.append(instr)
        run._r.append(fld_end)


def create_word_document(spec: Dict[str, Any], out_dir: Optional[Path] = None, filename: Optional[str] = None) -> Dict[str, Any]:
    """Create a polished editable DOCX document with headings, header/footer, page numbers, tables, and images."""
    ensure_directories()
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    target_dir = ensure_within_root(Path(out_dir or WORD_DIR), GENERATED_ROOT)
    title = str(spec.get("title") or "Untitled Document")
    subtitle = str(spec.get("subtitle") or "")
    author = str(spec.get("author") or "AI Workbench User")
    pal = _palette(str(spec.get("style") or "academic"))
    c_primary = RGBColor(*_hex_rgb(pal["primary"]))
    c_muted = RGBColor(*_hex_rgb(pal["muted"]))

    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.author = author

    # Margins & Header/Footer with real page numbers
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

    hdr = section.header.paragraphs[0]
    hdr.text = f"{title} — AI Workbench"
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if hdr.runs:
        hdr.runs[0].font.size = Pt(8.5)
        hdr.runs[0].font.color.rgb = c_muted

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = ftr.add_run("Page ")
    r.font.size = Pt(8.5)
    r.font.color.rgb = c_muted
    _add_page_number_field(ftr)

    # Cover / Title heading
    p_title = doc.add_heading(title, level=0)
    p_title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if p_title.runs:
        p_title.runs[0].font.color.rgb = c_primary
    if subtitle:
        sp = doc.add_paragraph(subtitle)
        sp.runs[0].font.size = Pt(12.5)
        sp.runs[0].font.color.rgb = c_muted
    meta_p = doc.add_paragraph(f"Author: {author}   |   Date: {datetime.now().strftime('%B %d, %Y')}")
    meta_p.runs[0].font.size = Pt(9.5)
    meta_p.runs[0].font.italic = True
    meta_p.runs[0].font.color.rgb = c_muted
    doc.add_paragraph("")

    sections = list(spec.get("sections") or [])
    for sec in sections:
        heading = str(sec.get("heading") or "").strip()
        level = int(sec.get("level") or 1)
        if heading:
            h = doc.add_heading(heading, level=min(3, max(1, level)))
            if h.runs:
                h.runs[0].font.color.rgb = c_primary
        for para_text in (sec.get("paragraphs") or []):
            p = doc.add_paragraph(str(para_text))
            p.paragraph_format.space_after = Pt(6)
        for btxt in (sec.get("bullets") or []):
            doc.add_paragraph(str(btxt), style="List Bullet")

        tbl_data = sec.get("table")
        if tbl_data and isinstance(tbl_data, list) and len(tbl_data) >= 1:
            cols_n = max(len(r) for r in tbl_data)
            table = doc.add_table(rows=len(tbl_data), cols=cols_n)
            table.style = "Light Grid Accent 1"
            for r_i, row_vals in enumerate(tbl_data):
                for c_i in range(cols_n):
                    cell = table.cell(r_i, c_i)
                    cell.text = str(row_vals[c_i]) if c_i < len(row_vals) else ""
                    if r_i == 0 and cell.paragraphs[0].runs:
                        cell.paragraphs[0].runs[0].font.bold = True
            doc.add_paragraph("")

        chart_spec = sec.get("chart")
        img_path = sec.get("image_path")
        caption = str(sec.get("caption") or "").strip()
        if chart_spec:
            ch_res = create_chart(chart_spec, out_dir=CHARTS_DIR)
            img_path = ch_res["path"]
        if img_path and Path(str(img_path)).exists():
            doc.add_picture(str(img_path), width=Inches(6.1))
            if caption:
                cp = doc.add_paragraph(caption)
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.runs[0].font.size = Pt(9)
                cp.runs[0].font.italic = True
                cp.runs[0].font.color.rgb = c_muted

    refs = list(spec.get("references") or [])
    if refs:
        doc.add_heading("References", level=1)
        for ref in refs:
            doc.add_paragraph(str(ref), style="List Number")

    stem = Path(filename).stem if filename else title
    out_path = unique_path(target_dir, stem, ".docx")
    doc.save(str(out_path))

    # Validation: reopen DOCX
    check = Document(str(out_path))
    pcount = len(check.paragraphs)
    tcount = len(check.tables)
    validated = pcount > 0
    return _result(
        "docx",
        out_path,
        validated,
        f"Validated DOCX: {pcount} paragraph(s), {tcount} table(s).",
        {"paragraphs": pcount, "tables": tcount},
    )


def create_pdf_document(spec: Dict[str, Any], out_dir: Optional[Path] = None, filename: Optional[str] = None) -> Dict[str, Any]:
    """Create a professional PDF report using ReportLab and verify pages via pypdf."""
    ensure_directories()
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    target_dir = ensure_within_root(Path(out_dir or PDF_DIR), GENERATED_ROOT)
    title = str(spec.get("title") or "AI Workbench Report")
    subtitle = str(spec.get("subtitle") or "")
    author = str(spec.get("author") or "AI Workbench User")
    subject = str(spec.get("subject") or title)
    pal = _palette(str(spec.get("style") or "academic"))
    c_primary = colors.HexColor(f"#{pal['primary']}")
    c_accent = colors.HexColor(f"#{pal['accent']}")
    c_light = colors.HexColor(f"#{pal['light']}")
    c_muted = colors.HexColor(f"#{pal['muted']}")

    stem = Path(filename).stem if filename else title
    out_path = unique_path(target_dir, stem, ".pdf")

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        rightMargin=0.72 * inch,
        leftMargin=0.72 * inch,
        topMargin=0.82 * inch,
        bottomMargin=0.78 * inch,
        title=title,
        author=author,
        subject=subject,
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("WBTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=22, textColor=c_primary, alignment=0, spaceAfter=6)
    s_sub = ParagraphStyle("WBSub", parent=styles["Normal"], fontName="Helvetica", fontSize=11.5, textColor=c_muted, spaceAfter=14)
    s_h1 = ParagraphStyle("WBH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=14, textColor=c_primary, spaceBefore=14, spaceAfter=6)
    s_body = ParagraphStyle("WBBody", parent=styles["Normal"], fontName="Helvetica", fontSize=10, leading=14.5, spaceAfter=6)
    s_bullet = ParagraphStyle("WBBullet", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=4)
    s_cap = ParagraphStyle("WBCap", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.5, textColor=c_muted, alignment=1, spaceAfter=10)

    story: List[Any] = [Paragraph(escape(title), s_title)]
    if subtitle:
        story.append(Paragraph(escape(subtitle), s_sub))
    story.append(Paragraph(escape(f"Author: {author}  |  Generated: {datetime.now().strftime('%B %d, %Y')} (Offline)"), s_sub))
    story.append(Spacer(1, 8))

    for sec in (spec.get("sections") or []):
        heading = str(sec.get("heading") or "").strip()
        if heading:
            story.append(Paragraph(escape(heading), s_h1))
        for para_text in (sec.get("paragraphs") or []):
            story.append(Paragraph(escape(str(para_text)), s_body))
        for btxt in (sec.get("bullets") or []):
            story.append(Paragraph(f"• {escape(str(btxt))}", s_bullet))

        tbl_data = sec.get("table")
        if tbl_data and isinstance(tbl_data, list) and len(tbl_data) >= 1:
            safe_rows = [[Paragraph(escape(str(cell)), s_body) for cell in row] for row in tbl_data]
            t = Table(safe_rows, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), c_primary),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_light]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.append(Spacer(1, 6))
            story.append(t)
            story.append(Spacer(1, 8))

        chart_spec = sec.get("chart")
        img_path = sec.get("image_path")
        caption = str(sec.get("caption") or "").strip()
        if chart_spec:
            ch_res = create_chart(chart_spec, out_dir=CHARTS_DIR)
            img_path = ch_res["path"]
        if img_path and Path(str(img_path)).exists():
            story.append(Spacer(1, 4))
            story.append(RLImage(str(img_path), width=6.1 * inch, height=3.4 * inch))
            if caption:
                story.append(Paragraph(escape(caption), s_cap))

    refs = list(spec.get("references") or [])
    if refs:
        story.append(Paragraph("References", s_h1))
        for ri, ref in enumerate(refs, start=1):
            story.append(Paragraph(escape(f"[{ri}] {ref}"), s_bullet))

    def draw_header_footer(canvas, doc_obj):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(c_accent)
        canvas.setLineWidth(0.8)
        canvas.line(0.72 * inch, h - 0.56 * inch, w - 0.72 * inch, h - 0.56 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(c_muted)
        canvas.drawString(0.72 * inch, h - 0.48 * inch, title[:75])
        canvas.drawRightString(w - 0.72 * inch, h - 0.48 * inch, "AI Workbench Offline")
        canvas.drawCentredString(w / 2.0, 0.45 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)

    # Validation: reopen with pypdf
    from pypdf import PdfReader
    reader = PdfReader(str(out_path))
    pages = len(reader.pages)
    extracted = "".join((p.extract_text() or "") for p in reader.pages)
    validated = pages >= 1 and len(extracted.strip()) > 0
    return _result(
        "pdf",
        out_path,
        validated,
        f"Validated PDF: {pages} page(s), {len(extracted)} extracted chars.",
        {"pages": pages, "chars": len(extracted)},
    )


def create_code_file(
    code: str,
    filename: str,
    language: Optional[str] = None,
    out_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Save generated code safely inside Generated_Files\\Code (or approved subfolder)."""
    ensure_directories()
    target_dir = ensure_within_root(Path(out_dir or CODE_DIR), GENERATED_ROOT)
    ext = Path(filename).suffix
    if not ext:
        ext = LANG_EXTENSIONS.get((language or "python").lower(), ".txt")
    stem = Path(filename).stem
    if overwrite:
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = ensure_within_root(target_dir / f"{sanitize_filename(stem)}{ext}", GENERATED_ROOT)
    else:
        out_path = unique_path(target_dir, stem, ext)
    out_path.write_text(code, encoding="utf-8")
    validated = out_path.exists() and out_path.read_text(encoding="utf-8") == code
    return _result("code", out_path, validated, f"Saved {language or ext} file ({len(code.splitlines())} line(s)).")


def create_csv_file(
    headers: List[str],
    rows: List[List[Any]],
    filename: str,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Create a UTF-8 CSV file and verify row count."""
    ensure_directories()
    target_dir = ensure_within_root(Path(out_dir or CSV_DIR), GENERATED_ROOT)
    out_path = unique_path(target_dir, Path(filename).stem, ".csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if headers:
            writer.writerow(headers)
        for r in rows:
            writer.writerow(r)
    with open(out_path, "r", newline="", encoding="utf-8") as f:
        read_rows = list(csv.reader(f))
    expected = len(rows) + (1 if headers else 0)
    return _result("csv", out_path, len(read_rows) == expected, f"Validated CSV: {len(rows)} data row(s).", {"rows": len(rows)})


def create_text_file(content: str, filename: str, ext: str = ".txt", out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Create TXT, Markdown, JSON, or HTML files safely inside Generated_Files."""
    ensure_directories()
    target_dir = ensure_within_root(Path(out_dir or GENERATED_ROOT), GENERATED_ROOT)
    out_path = unique_path(target_dir, Path(filename).stem, ext)
    out_path.write_text(content, encoding="utf-8")
    if ext.lower() == ".json":
        json.loads(out_path.read_text(encoding="utf-8"))
    return _result(ext.lstrip("."), out_path, out_path.exists(), f"Saved {ext} file ({len(content)} chars).")


def create_project_folder(project_name: str, structure_spec: Optional[List[str]] = None) -> Dict[str, Any]:
    """Create a clean local project scaffold under Generated_Files\\Projects."""
    ensure_directories()
    safe_name = sanitize_filename(project_name, default="project")
    proj_dir = unique_path(PROJECTS_DIR, safe_name, "")
    # Remove trailing dot if any and create folder
    proj_dir = Path(str(proj_dir).rstrip("."))
    proj_dir = ensure_within_root(proj_dir, PROJECTS_DIR)
    proj_dir.mkdir(parents=True, exist_ok=True)
    created: List[str] = []
    for rel in (structure_spec or ["src", "data", "docs", "outputs", "README.md"]):
        rel_clean = rel.replace("\\", "/").lstrip("/")
        if ".." in rel_clean.split("/"):
            continue
        p = ensure_within_root(proj_dir / rel_clean, proj_dir)
        if p.suffix:
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.write_text(f"# {project_name}\n\nCreated locally with AI Workbench.\n" if p.name.lower() == "readme.md" else "", encoding="utf-8")
        else:
            p.mkdir(parents=True, exist_ok=True)
        created.append(str(p.relative_to(proj_dir)))
    return _result("project", proj_dir, proj_dir.exists(), f"Created project folder with {len(created)} item(s).", {"items": created})
