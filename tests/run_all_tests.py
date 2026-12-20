"""End-to-end verification suite implementing all 12 required tests for AI Workbench."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import (
    CODE_DIR,
    CSV_DIR,
    EXCEL_DIR,
    GENERATED_ROOT,
    LOGS_DIR,
    PDF_DIR,
    PPT_DIR,
    SETTINGS_PATH,
    WORD_DIR,
    Settings,
    check_disk_space_gb,
    load_settings,
    save_settings,
    start_ollama_server,
)
from app.engines.artifacts import (
    create_code_file,
    create_csv_file,
    create_excel_workbook,
    create_pdf_document,
    create_presentation,
    create_project_folder,
    create_word_document,
)
from app.engines.code_runner import run_approved_code
from app.engines.doc_reader import read_document
from app.ollama_client import OllamaClient, OllamaError
from app.storage import WorkbenchDB


def wait_for_ollama(settings: Settings, timeout: int = 25) -> bool:
    client = OllamaClient(settings)
    if client.health()["online"]:
        return True
    ok, _msg = start_ollama_server(settings)
    if not ok:
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        if client.health()["online"]:
            return True
        time.sleep(1.5)
    return False


def main() -> int:
    results = []
    settings = load_settings()
    db = WorkbenchDB()

    def record(num: int, name: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[TEST {num:02d}] {status} | {name} — {detail}", flush=True)
        results.append({"num": num, "name": name, "passed": passed, "detail": detail})

    # TEST 1: Connect to Ollama
    try:
        online = wait_for_ollama(settings, timeout=30)
        client = OllamaClient(settings)
        h = client.health()
        models = [m.get("name", "") for m in client.list_models()] if online else []
        record(1, "Connect to Ollama", online and len(models) > 0, f"online={online}, version={h['version']}, models={models}")
    except Exception as exc:
        record(1, "Connect to Ollama", False, str(exc))

    # TEST 2: Generate a Python function via local coding model
    generated_code = ""
    try:
        client = OllamaClient(settings)
        res = client.chat(
            settings.default_coding_model,
            [{"role": "user", "content": "Write a Python function factorial(n) returning n! for n>=0. Return Python code only inside a markdown block."}],
            think=False,
            num_ctx=2048,
            temperature=0.1,
        )
        raw = (res.get("message") or {}).get("content", "")
        import re
        m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL)
        generated_code = (m.group(1).strip() if m else raw.strip())
        passed = "def factorial" in generated_code and "return" in generated_code
        record(2, "Generate Python Function", passed, f"model={settings.default_coding_model}, chars={len(generated_code)}")
    except Exception as exc:
        record(2, "Generate Python Function", False, str(exc))

    # TEST 3: Generate a working Python code file (save + approved execution test)
    code_path = ""
    try:
        full_py = (generated_code or "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)") + "\n\nif __name__ == '__main__':\n    print(f'5! = {factorial(5)}')\n"
        cres = create_code_file(full_py, "sample_factorial.py", language="python", out_dir=CODE_DIR, overwrite=True)
        code_path = cres["path"]
        run_res = run_approved_code(full_py, "python", workspace_dir=CODE_DIR, user_approved=True, timeout_sec=15)
        passed = cres["validated"] and run_res["ok"] and "120" in run_res["stdout"]
        db.register_artifact("code", "sample_factorial.py", code_path, cres["size_bytes"], settings.default_coding_model, passed, run_res["stdout"].strip())
        record(3, "Working Python Code File", passed, f"path={code_path}, stdout={run_res['stdout'].strip()!r}")
    except Exception as exc:
        record(3, "Working Python Code File", False, str(exc))

    # TEST 4: Create 5-slide editable PPTX
    pptx_path = ""
    try:
        spec_ppt = {
            "title": "AI Workbench — Local AI Studio",
            "subtitle": "Offline Coding, Documents & Safe Agents on Windows",
            "author": "AI Workbench",
            "style": "business",
            "slides": [
                {"layout": "title", "title": "AI Workbench — Local AI Studio", "subtitle": "100% Offline • Local Ollama • Privacy-First"},
                {"layout": "content", "title": "System Architecture", "bullets": ["PySide6 native desktop GUI with 13 studios", "Localhost-only Ollama HTTP client (port 11434)", "Isolated Python 3.12 virtual environment on D:\\", "SQLite local history — zero cloud telemetry"]},
                {"layout": "content", "title": "Model Routing (Hardware-Aware)", "table": [["Model", "Role", "GPU Fit"], ["qwen2.5-coder:3b", "Fast Coding", "100% GPU (~58 tok/s)"], ["qwen3.5:4b", "General / Tool-Calling", "Hybrid GPU/CPU"]]},
                {"layout": "content", "title": "Illustrative Output Mix", "bullets": ["PowerPoint decks (editable python-pptx)", "Excel workbooks with live formulas & charts", "Word DOCX & ReportLab PDF reports"], "chart": {"title": "Artifact Categories", "chart_type": "bar", "labels": ["PPTX", "XLSX", "DOCX", "PDF"], "values": [5, 8, 6, 7], "y_label": "Templates"}},
                {"layout": "thankyou", "title": "Thank You", "subtitle": "Verified offline export by AI Workbench"},
            ],
        }
        pres = create_presentation(spec_ppt, out_dir=PPT_DIR, filename="AI_Workbench_Sample_5_Slides")
        pptx_path = pres["path"]
        from pptx import Presentation
        chk = Presentation(pptx_path)
        passed = pres["validated"] and len(chk.slides) == 5
        db.register_artifact("pptx", "AI_Workbench_Sample_5_Slides", pptx_path, pres["size_bytes"], "engine", passed, pres["details"])
        record(4, "5-Slide Editable PPTX", passed, f"slides={len(chk.slides)}, size={pres['size_bytes']} B, path={pptx_path}")
    except Exception as exc:
        record(4, "5-Slide Editable PPTX", False, str(exc))

    # TEST 5: Create XLSX workbook with real formulas and a chart
    xlsx_path = ""
    try:
        spec_xlsx = {
            "title": "AI_Workbench_Sample_Workbook",
            "style": "business",
            "sheets": [
                {
                    "name": "Budget",
                    "title": "Illustrative Quarterly Budget (Formulas + Chart)",
                    "headers": ["Category", "Q1", "Q2", "Q3", "Q4", "Annual Total", "Quarterly Avg"],
                    "rows": [
                        ["Workstation", 1200, 300, 450, 250, "=SUM(B4:E4)", "=AVERAGE(B4:E4)"],
                        ["Software", 200, 200, 200, 200, "=SUM(B5:E5)", "=AVERAGE(B5:E5)"],
                        ["Storage", 150, 0, 150, 0, "=SUM(B6:E6)", "=AVERAGE(B6:E6)"],
                        ["Training", 400, 350, 300, 450, "=SUM(B7:E7)", "=AVERAGE(B7:E7)"],
                    ],
                    "number_formats": {"1": "#,##0", "2": "#,##0", "3": "#,##0", "4": "#,##0", "5": "#,##0", "6": "#,##0.00"},
                    "add_summary_formulas": True,
                    "conditional_formatting": True,
                    "chart": {"type": "bar", "title": "Annual Total by Category", "category_col": 1, "value_col": 6},
                }
            ],
        }
        xres = create_excel_workbook(spec_xlsx, out_dir=EXCEL_DIR, filename="AI_Workbench_Sample_Workbook")
        xlsx_path = xres["path"]
        from openpyxl import load_workbook
        wb = load_workbook(xlsx_path, data_only=False)
        ws = wb["Budget"]
        has_charts = len(ws._charts) >= 1
        wb.close()
        passed = xres["validated"] and xres["meta"]["formulas"] >= 8 and has_charts
        db.register_artifact("xlsx", "AI_Workbench_Sample_Workbook", xlsx_path, xres["size_bytes"], "engine", passed, xres["details"])
        record(5, "XLSX w/ Formulas & Chart", passed, f"formulas={xres['meta']['formulas']}, chart={has_charts}, path={xlsx_path}")
    except Exception as exc:
        record(5, "XLSX w/ Formulas & Chart", False, str(exc))

    # TEST 6: Create DOCX document
    docx_path = ""
    try:
        spec_docx = {
            "title": "AI Workbench Sample Report",
            "subtitle": "Offline Word Document Verification",
            "author": "AI Workbench",
            "style": "academic",
            "sections": [
                {"heading": "1. Purpose", "paragraphs": ["This sample DOCX file verifies offline python-docx creation with styled headings, header/footer, dynamic page numbering, and structured tables."], "bullets": ["Generated without internet access", "Editable in Microsoft Word and LibreOffice Writer", "Stored inside D:\\AI-Workspace\\06_Projects\\Generated_Files\\Word"]},
                {"heading": "2. Engine Summary", "table": [["Capability", "Library", "Status"], ["PowerPoint", "python-pptx", "Verified"], ["Excel", "openpyxl", "Verified"], ["Word", "python-docx", "Verified"], ["PDF", "ReportLab", "Verified"]]},
            ],
            "references": [],
        }
        dres = create_word_document(spec_docx, out_dir=WORD_DIR, filename="AI_Workbench_Sample_Report")
        docx_path = dres["path"]
        passed = dres["validated"] and dres["meta"]["tables"] == 1
        db.register_artifact("docx", "AI_Workbench_Sample_Report", docx_path, dres["size_bytes"], "engine", passed, dres["details"])
        record(6, "DOCX Document Creation", passed, f"{dres['details']}, path={docx_path}")
    except Exception as exc:
        record(6, "DOCX Document Creation", False, str(exc))

    # TEST 7: Create PDF report
    pdf_path = ""
    try:
        spec_pdf = {
            "title": "AI Workbench Offline PDF Report",
            "subtitle": "ReportLab Generation & pypdf Verification",
            "author": "AI Workbench",
            "subject": "Sample Verified PDF Report",
            "style": "academic",
            "sections": [
                {"heading": "Executive Summary", "paragraphs": ["This report demonstrates offline PDF compilation using ReportLab Platypus with running headers, page numbering, structured tables, and embedded matplotlib charts."], "bullets": ["Metadata embedded cleanly", "Validated by reopening via pypdf", "Zero external cloud dependencies"]},
                {"heading": "Illustrative Performance Snapshot", "table": [["Model", "Processor", "Approx Speed"], ["qwen2.5-coder:3b", "100% GTX 1650", "~58.5 tok/s"], ["qwen3.5:4b", "Hybrid CPU/GPU", "~5.5 tok/s (no-think)"]], "chart": {"title": "Illustrative Quarterly Output", "chart_type": "bar", "labels": ["Q1", "Q2", "Q3", "Q4"], "values": [12, 19, 25, 31], "y_label": "Files"}},
            ],
            "references": [],
        }
        pres_pdf = create_pdf_document(spec_pdf, out_dir=PDF_DIR, filename="AI_Workbench_Sample_Report")
        pdf_path = pres_pdf["path"]
        passed = pres_pdf["validated"] and pres_pdf["meta"]["pages"] >= 1
        db.register_artifact("pdf", "AI_Workbench_Sample_Report", pdf_path, pres_pdf["size_bytes"], "engine", passed, pres_pdf["details"])
        record(7, "PDF Report Creation", passed, f"{pres_pdf['details']}, path={pdf_path}")
    except Exception as exc:
        record(7, "PDF Report Creation", False, str(exc))

    # TEST 8: Generate CSV file
    csv_path = ""
    try:
        cres_csv = create_csv_file(
            ["Metric", "Value", "Unit"],
            [["Models Installed", 2, "count"], ["Disk Free (D:)", check_disk_space_gb()["free_gb"], "GB"], ["Offline Ready", "Yes", "bool"]],
            "ai_workbench_sample.csv",
            out_dir=CSV_DIR,
        )
        csv_path = cres_csv["path"]
        db.register_artifact("csv", "ai_workbench_sample.csv", csv_path, cres_csv["size_bytes"], "engine", cres_csv["validated"], cres_csv["details"])
        record(8, "CSV File Generation", cres_csv["validated"], f"{cres_csv['details']}, path={csv_path}")
    except Exception as exc:
        record(8, "CSV File Generation", False, str(exc))

    # TEST 9: Read existing supported documents (PDF, DOCX, PPTX, XLSX, CSV)
    try:
        read_checks = []
        for fp in (pdf_path, docx_path, pptx_path, xlsx_path, csv_path):
            if fp:
                rd = read_document(fp)
                read_checks.append((Path(fp).suffix, len(rd["text"]) > 10))
        passed = len(read_checks) == 5 and all(ok for _, ok in read_checks)
        record(9, "Read Existing Documents", passed, f"checks={read_checks}")
    except Exception as exc:
        record(9, "Read Existing Documents", False, str(exc))

    # TEST 10: Restart / Settings persistence + GUI smoke launch
    try:
        orig_theme = settings.theme
        settings.theme = "light" if orig_theme == "dark" else "dark"
        save_settings(settings)
        reloaded = load_settings()
        theme_persisted = reloaded.theme == settings.theme
        # Restore original theme
        reloaded.theme = orig_theme
        save_settings(reloaded)
        # Headless GUI startup smoke test (2.5s auto-exit)
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py"), "--smoke-test"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=25,
        )
        passed = theme_persisted and proc.returncode == 0
        record(10, "Settings Persistence & Restart", passed, f"persisted={theme_persisted}, gui_exit={proc.returncode}, stderr={proc.stderr.strip()[:120]!r}")
    except Exception as exc:
        record(10, "Settings Persistence & Restart", False, str(exc))

    # TEST 11: Verify localhost-only / offline inference privacy guard
    try:
        # 1. Confirm non-localhost URL is blocked
        blocked = False
        try:
            bad = Settings(ollama_url="http://example.com:11434")
            bad.validate()
        except ValueError:
            blocked = True
        # 2. Confirm localhost inference succeeds with trust_env=False (no proxy/cloud)
        client = OllamaClient(load_settings())
        r = client.chat(settings.default_coding_model, [{"role": "user", "content": "Reply OK only."}], think=False, num_ctx=1024)
        reply = (r.get("message") or {}).get("content", "").strip()
        passed = blocked and len(reply) > 0
        record(11, "Localhost Offline Privacy Guard", passed, f"remote_blocked={blocked}, local_reply={reply[:40]!r}")
    except Exception as exc:
        record(11, "Localhost Offline Privacy Guard", False, str(exc))

    # TEST 12: Verify no generated script executes without user approval (+ destructive block)
    try:
        refused_without_approval = False
        try:
            run_approved_code("print('should not run')", "python", user_approved=False)
        except PermissionError:
            refused_without_approval = True
        blocked_res = run_approved_code("Remove-Item -Recurse -Force C:\\test", "powershell", user_approved=True)
        destructive_blocked = (not blocked_res["ok"]) and "Blocked" in blocked_res["stderr"]
        passed = refused_without_approval and destructive_blocked
        record(12, "Code Execution Approval Gate", passed, f"unapproved_refused={refused_without_approval}, destructive_blocked={destructive_blocked}")
    except Exception as exc:
        record(12, "Code Execution Approval Gate", False, str(exc))

    passed_count = sum(1 for r in results if r["passed"])
    report_lines = [
        "# AI Workbench — Automated Verification Test Report",
        "",
        f"**Run Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Result:** **{passed_count} / {len(results)} PASSED**",
        "",
        "| # | Test | Status | Details |",
        "|---|---|---|---|",
    ]
    for r in results:
        det = str(r["detail"]).replace("|", "\\|").replace("\n", " ")
        report_lines.append(f"| {r['num']} | {r['name']} | {'PASS' if r['passed'] else 'FAIL'} | {det} |")
    report_path = LOGS_DIR / "TEST_REPORT.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n=== SUMMARY: {passed_count}/{len(results)} PASSED | Report: {report_path} ===", flush=True)
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
