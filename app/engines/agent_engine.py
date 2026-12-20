"""Controlled local AI Agent engine — allowlisted workspace actions only, zero shell/delete."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List

from app.config import GENERATED_ROOT, Settings, ensure_within_root
from app.engines.artifacts import (
    create_chart,
    create_code_file,
    create_csv_file,
    create_excel_workbook,
    create_pdf_document,
    create_presentation,
    create_project_folder,
    create_text_file,
    create_word_document,
)
from app.engines.doc_reader import read_document
from app.ollama_client import OllamaClient

ALLOWED_ACTIONS = {
    "create_presentation",
    "create_excel_workbook",
    "create_word_document",
    "create_pdf_document",
    "create_chart",
    "create_code_file",
    "create_csv_file",
    "create_text_file",
    "create_project_folder",
    "read_workspace_file",
    "list_workspace_files",
}

PLANNER_SYSTEM = """You are the AI Workbench local planning agent.
Return ONLY a valid JSON object with this schema:
{
  "summary": "Brief 1-sentence plan",
  "selected_model": "qwen3.5:4b or qwen2.5-coder:3b",
  "steps": [
    {
      "action": "<one of the allowed actions>",
      "description": "What this step produces",
      "args": { ... valid arguments for the action ... }
    }
  ]
}
Allowed actions ONLY (no shell, no delete, no install):
- create_presentation: args = {title, subtitle, style("business"|"academic"), slides:[{layout:"title"|"content"|"section"|"thankyou", title, bullets:[...]}]}
- create_excel_workbook: args = {title, sheets:[{name, headers:[...], rows:[[...]], add_summary_formulas:true, conditional_formatting:true, chart:{type:"bar"|"line"|"pie", title, category_col:1, value_col:2}}]}
- create_word_document: args = {title, subtitle, style, sections:[{heading, paragraphs:[...], bullets:[...], table:[[...]]}], references:[]}
- create_pdf_document: args = {title, subtitle, author, style, sections:[{heading, paragraphs:[...], bullets:[...], table:[[...]]}], references:[]}
- create_chart: args = {title, chart_type:"bar"|"line"|"pie", labels:[...], values:[...], x_label, y_label}
- create_code_file: args = {filename, language, code}
- create_csv_file: args = {filename, headers:[...], rows:[[...]]}
- create_text_file: args = {filename, ext:".md"|".txt"|".json"|".html", content}
- create_project_folder: args = {project_name, structure_spec:["src","data","docs","README.md"]}
- list_workspace_files: args = {subfolder:""}
- read_workspace_file: args = {relative_path:"..."}

Rules:
1. NEVER invent academic citations or fake experimental numbers — clearly mark illustrative example data if requested.
2. NEVER emit code execution, shell commands, deletions, or installations.
3. Keep plans concise (1 to 4 steps)."""


def plan_agent_workflow(goal: str, settings: Settings, model: str | None = None) -> Dict[str, Any]:
    client = OllamaClient(settings)
    chosen = model or settings.default_general_model
    # Route coding-heavy goals to coding model if user didn't override
    if model is None and any(k in goal.lower() for k in ("python script", "c++", "algorithm", "function", "refactor", "code file")):
        chosen = settings.default_coding_model
    plan = client.generate_json_spec(
        model=chosen,
        system_prompt=PLANNER_SYSTEM,
        user_prompt=f"User goal:\n{goal}\n\nOutput valid JSON plan now.",
        num_ctx=4096,
    )
    steps = plan.get("steps") or []
    sanitized: List[Dict[str, Any]] = []
    for st in steps:
        action = str(st.get("action") or "").strip()
        if action in ALLOWED_ACTIONS:
            sanitized.append({
                "action": action,
                "description": str(st.get("description") or action),
                "args": st.get("args") if isinstance(st.get("args"), dict) else {},
            })
        else:
            sanitized.append({
                "action": "BLOCKED",
                "description": f"Blocked disallowed action '{action}' (not in allowlist).",
                "args": {},
            })
    return {
        "summary": str(plan.get("summary") or "Safe workspace plan"),
        "selected_model": chosen,
        "steps": sanitized,
    }


def execute_agent_plan(
    plan: Dict[str, Any],
    on_log: Callable[[str], None] | None = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    log = on_log or (lambda _msg: None)

    for idx, step in enumerate(plan.get("steps") or [], start=1):
        action = step.get("action", "")
        args = step.get("args") or {}
        if action not in ALLOWED_ACTIONS:
            msg = f"Step {idx}: SKIPPED disallowed action '{action}'."
            log(msg)
            results.append({"ok": False, "action": action, "details": msg})
            continue
        try:
            log(f"Step {idx}: Running {action}...")
            if action == "create_presentation":
                res = create_presentation(args)
            elif action == "create_excel_workbook":
                res = create_excel_workbook(args)
            elif action == "create_word_document":
                res = create_word_document(args)
            elif action == "create_pdf_document":
                res = create_pdf_document(args)
            elif action == "create_chart":
                res = create_chart(args)
            elif action == "create_code_file":
                res = create_code_file(
                    code=str(args.get("code") or ""),
                    filename=str(args.get("filename") or "generated.py"),
                    language=str(args.get("language") or "python"),
                )
            elif action == "create_csv_file":
                res = create_csv_file(
                    headers=list(args.get("headers") or []),
                    rows=list(args.get("rows") or []),
                    filename=str(args.get("filename") or "data.csv"),
                )
            elif action == "create_text_file":
                res = create_text_file(
                    content=str(args.get("content") or ""),
                    filename=str(args.get("filename") or "notes.md"),
                    ext=str(args.get("ext") or ".md"),
                )
            elif action == "create_project_folder":
                res = create_project_folder(
                    project_name=str(args.get("project_name") or "New_Project"),
                    structure_spec=args.get("structure_spec"),
                )
            elif action == "list_workspace_files":
                sub = str(args.get("subfolder") or "").strip()
                base = ensure_within_root(GENERATED_ROOT / sub if sub else GENERATED_ROOT, GENERATED_ROOT)
                files = [str(p.relative_to(GENERATED_ROOT)) for p in sorted(base.rglob("*")) if p.is_file()][:100]
                res = {"ok": True, "kind": "list", "path": str(base), "details": f"Found {len(files)} file(s).", "files": files}
            elif action == "read_workspace_file":
                rel = str(args.get("relative_path") or "")
                target = ensure_within_root(GENERATED_ROOT / rel, GENERATED_ROOT)
                doc = read_document(target)
                res = {"ok": True, "kind": "read", "path": str(target), "details": f"Read {doc['meta']['char_count']} chars.", "preview": doc["text"][:1000]}
            else:
                res = {"ok": False, "details": "Unhandled action."}
            res["action"] = action
            log(f"Step {idx}: OK — {res.get('details', '')} ({res.get('path', '')})")
            results.append(res)
        except Exception as exc:
            err = f"Step {idx}: FAILED ({action}): {exc}"
            log(err)
            results.append({"ok": False, "action": action, "details": str(exc)})
    return results
