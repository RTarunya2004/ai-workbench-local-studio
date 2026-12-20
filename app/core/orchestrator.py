"""Production Agent Orchestrator: UNDERSTAND -> PLAN -> SELECT -> CHECK -> EXECUTE -> OBSERVE -> VALIDATE -> REFLECT -> COMPLETE."""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Dict, List, Optional

from app.config import GENERATED_ROOT, Settings, ensure_within_root
from app.core.memory_manager import MemoryManager
from app.core.model_manager import ModelLifecycleManager
from app.core.security import ApprovalLevel, PermissionManager
from app.core.task_manager import CancellationToken
from app.core.tool_registry import ToolDef, ToolRegistry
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
from app.engines.rag_engine import LocalRAGEngine
from app.engines.skill_library import SkillLibrary
from app.ollama_client import OllamaClient
from app.storage import WorkbenchDB

SPECIALIZED_AGENTS: Dict[str, str] = {
    "General Assistant Agent": "Balanced offline assistant for planning, synthesis, and multi-step workspace workflows.",
    "Coding Agent": "Writes, refactors, reviews, and saves clean code files using the coding model.",
    "Research Agent": "Retrieves grounded passages from the local Knowledge Library and cites exact pages.",
    "Document Agent": "Produces structured Word DOCX and PDF reports.",
    "Presentation Agent": "Designs clean, editable widescreen PowerPoint decks.",
    "Spreadsheet Agent": "Builds multi-sheet Excel XLSX workbooks with real formulas and charts.",
    "Data Analysis Agent": "Summarizes CSV/XLSX data and creates high-DPI matplotlib visualizations.",
    "Learning Agent": "Turns approved reference material into structured reusable skills.",
    "File Management Agent": "Creates project folders and lists/reads approved workspace files (never deletes).",
    "Quality Assurance Agent": "Validates generated artifacts and checks completeness before marking done.",
}


def build_default_tool_registry(db: WorkbenchDB, permissions: PermissionManager, rag: LocalRAGEngine) -> ToolRegistry:
    reg = ToolRegistry(db, permissions)
    reg.register(ToolDef("list_workspace_files", "List files inside Generated_Files.", ApprovalLevel.READ_ONLY, lambda a: {
        "ok": True,
        "files": [str(p.relative_to(GENERATED_ROOT)) for p in sorted(ensure_within_root(GENERATED_ROOT / str(a.get("subfolder", "")), GENERATED_ROOT).rglob("*")) if p.is_file()][:100],
        "details": "Listed approved workspace files.",
    }, '{"subfolder":""}'))
    reg.register(ToolDef("read_workspace_file", "Read a supported file inside Generated_Files (read-only).", ApprovalLevel.READ_ONLY, lambda a: (
        lambda doc: {"ok": True, "details": f"Read {doc['meta']['char_count']} chars.", "text": doc["text"][:3000]}
    )(read_document(ensure_within_root(GENERATED_ROOT / str(a.get("relative_path", "")), GENERATED_ROOT), max_chars=8000)), '{"relative_path":"..."}'))
    reg.register(ToolDef("rag_search", "Hybrid BM25+vector search over local Knowledge Library.", ApprovalLevel.READ_ONLY, lambda a: (
        lambda hits: {"ok": True, "details": f"Found {len(hits)} cited passage(s).", "hits": hits}
    )(rag.hybrid_search(str(a.get("query", "")), top_k=int(a.get("top_k", 4)))), '{"query":"..."}'))
    reg.register(ToolDef("create_presentation", "Create editable PPTX in Generated_Files\\PowerPoint.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_presentation(a)))
    reg.register(ToolDef("create_excel_workbook", "Create XLSX w/ formulas & charts in Generated_Files\\Excel.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_excel_workbook(a)))
    reg.register(ToolDef("create_word_document", "Create editable DOCX in Generated_Files\\Word.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_word_document(a)))
    reg.register(ToolDef("create_pdf_document", "Create verified PDF in Generated_Files\\PDF.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_pdf_document(a)))
    reg.register(ToolDef("create_chart", "Create high-DPI PNG chart in Generated_Files\\Charts.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_chart(a)))
    reg.register(ToolDef("create_code_file", "Save code file in Generated_Files\\Code.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_code_file(str(a.get("code", "")), str(a.get("filename", "out.py")), str(a.get("language", "python")))))
    reg.register(ToolDef("create_csv_file", "Create UTF-8 CSV in Generated_Files\\CSV.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_csv_file(list(a.get("headers") or []), list(a.get("rows") or []), str(a.get("filename", "data.csv")))))
    reg.register(ToolDef("create_text_file", "Create TXT/MD/JSON/HTML inside Generated_Files.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_text_file(str(a.get("content", "")), str(a.get("filename", "notes.md")), str(a.get("ext", ".md")))))
    reg.register(ToolDef("create_project_folder", "Create project scaffold inside Generated_Files\\Projects.", ApprovalLevel.REVERSIBLE_WRITE, lambda a: create_project_folder(str(a.get("project_name", "New_Project")), a.get("structure_spec"))))
    return reg


class AgentOrchestrator:
    def __init__(
        self,
        settings: Settings,
        db: WorkbenchDB,
        tools: ToolRegistry,
        memory: MemoryManager,
        skills: SkillLibrary,
        models: ModelLifecycleManager,
    ) -> None:
        self.settings = settings
        self.db = db
        self.tools = tools
        self.memory = memory
        self.skills = skills
        self.models = models

    def plan_task(
        self,
        objective: str,
        agent_role: str = "General Assistant Agent",
        skill_id: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        task_id = f"task_{uuid.uuid4().hex[:10]}"
        max_steps = int(self.settings.max_agent_steps)
        chosen_model = self.models.route_model(agent_role, override=model_override)
        role_desc = SPECIALIZED_AGENTS.get(agent_role, SPECIALIZED_AGENTS["General Assistant Agent"])

        mem_ctx = self.memory.format_for_prompt(objective)
        skill_ctx = ""
        if skill_id:
            sp = self.skills.load_skill_spec(skill_id)
            if sp and sp.get("approval_status") == "approved":
                skill_ctx = f"\nApproved Skill '{sp['name']}':\nInstructions: {sp.get('instructions','')}\nWorkflow: {sp.get('workflow','')}\nValidation: {sp.get('validation_rules','')}"

        tool_list = "\n".join(f"- {t['name']} (L{t['approval_level']}): {t['description']}" for t in self.tools.list_tools())
        sys_p = (
            f"You are the '{agent_role}' in AI Workbench. Role: {role_desc}\n"
            "Return ONLY a concise JSON plan (never private chain-of-thought):\n"
            '{"summary":"...","deliverables":["..."],"steps":[{"tool":"<tool_name>","description":"...","args":{...},"validation":"..."}]}\n'
            f"Available tools ONLY:\n{tool_list}\n"
            f"Maximum steps: {min(5, max_steps)}. Never invent citations. Never emit shell/delete/install actions."
            f"{('\n' + mem_ctx) if mem_ctx else ''}{skill_ctx}"
        )

        self.db.upsert_task(task_id, agent_role, objective, "planning", max_steps=max_steps)
        self.db.add_task_event(task_id, "UNDERSTAND", f"Routed to {agent_role} using model '{chosen_model}'.")

        client = OllamaClient(self.settings)
        plan = client.generate_json_spec(
            chosen_model,
            sys_p,
            f"Objective: {objective}\nProduce valid JSON plan now.",
            num_ctx=self.models.adaptive_num_ctx(),
        )
        steps = (plan.get("steps") or [])[:max_steps]
        plan_obj = {
            "task_id": task_id,
            "agent_role": agent_role,
            "model": chosen_model,
            "skill_id": skill_id or "",
            "summary": str(plan.get("summary") or objective[:120]),
            "deliverables": list(plan.get("deliverables") or []),
            "steps": steps,
        }
        needs_approval = any(
            (self.tools.get(str(st.get("tool", ""))) is None)
            or (int(self.tools.get(str(st.get("tool", ""))).approval_level) > self.tools.permissions.max_auto_level())
            for st in steps
        )
        self.db.upsert_task(task_id, agent_role, objective, "awaiting_approval", plan=plan_obj, max_steps=max_steps, approval_required=needs_approval)
        self.db.add_task_event(task_id, "PLAN", f"Created {len(steps)}-step plan: {plan_obj['summary']}")
        return plan_obj

    def execute_plan(
        self,
        plan: Dict[str, Any],
        user_approved: bool = True,
        cancel_token: Optional[CancellationToken] = None,
        on_event: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        task_id = str(plan.get("task_id") or f"task_{uuid.uuid4().hex[:10]}")
        role = str(plan.get("agent_role") or "General Assistant Agent")
        steps = list(plan.get("steps") or [])[: int(self.settings.max_agent_steps)]
        emit = on_event or (lambda _m: None)
        outputs: List[Dict[str, Any]] = []
        retries = 0
        max_retries = 1

        self.db.upsert_task(task_id, role, plan.get("summary", ""), "running", plan=plan, max_steps=len(steps))

        for idx, st in enumerate(steps, start=1):
            if cancel_token and cancel_token.is_cancelled():
                self.db.upsert_task(task_id, role, plan.get("summary", ""), "cancelled", plan=plan, current_step=idx - 1)
                self.db.add_task_event(task_id, "CANCELLED", f"Cancelled before step {idx}.")
                emit(f"[CANCELLED] Stopped before step {idx}.")
                return {"task_id": task_id, "status": "cancelled", "outputs": outputs}

            tname = str(st.get("tool") or st.get("action") or "")
            args = st.get("args") if isinstance(st.get("args"), dict) else {}
            self.db.add_task_event(task_id, "SELECT_TOOLS", f"Step {idx}/{len(steps)}: {tname}")
            emit(f"[Step {idx}/{len(steps)}] CHECK_PERMISSIONS -> EXECUTE: {tname}")

            res = self.tools.invoke(tname, args, user_approved=user_approved, task_id=task_id)
            if not res.get("ok") and not res.get("blocked") and not res.get("needs_approval") and retries < max_retries:
                retries += 1
                emit(f"  [REFLECT] Retrying {tname} once after error: {res.get('details')}")
                self.db.add_task_event(task_id, "REFLECT", f"Retrying step {idx} ({res.get('details')})")
                res = self.tools.invoke(tname, args, user_approved=user_approved, task_id=task_id)

            validated = bool(res.get("ok") and (res.get("validated", True)))
            phase = "VALIDATE" if validated else "OBSERVE"
            summary = f"{tname}: {res.get('details', '')}" + (f" -> {res['path']}" if res.get("path") else "")
            self.db.add_task_event(task_id, phase, summary)
            emit(f"  [{phase}] {summary}")

            if res.get("ok") and res.get("path") and res.get("kind") not in {"list", "read"}:
                self.db.register_artifact(res.get("kind", "file"), str(res.get("path")).split("\\")[-1], res["path"], int(res.get("size_bytes", 0)), str(plan.get("model", "agent")), validated, str(res.get("details", "")))
            outputs.append({"step": idx, "tool": tname, "ok": bool(res.get("ok")), "result": res})
            self.db.upsert_task(task_id, role, plan.get("summary", ""), "running", plan=plan, current_step=idx, retry_count=retries)

        ok_cnt = sum(1 for o in outputs if o["ok"])
        final_status = "completed" if ok_cnt == len(outputs) and outputs else ("partial" if ok_cnt > 0 else "failed")
        summary_msg = f"{ok_cnt}/{len(outputs)} step(s) succeeded (retries={retries})."
        self.db.upsert_task(task_id, role, plan.get("summary", ""), final_status, plan=plan, current_step=len(steps), retry_count=retries, result_summary=summary_msg)
        self.db.add_task_event(task_id, "COMPLETE", summary_msg)
        emit(f"[COMPLETE] {final_status.upper()} — {summary_msg}")
        return {"task_id": task_id, "status": final_status, "summary": summary_msg, "outputs": outputs}
