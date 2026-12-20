"""Versioned SKILL.md Skill Library with all 16 categories, security scanning, and import/export."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import SKILLS_DIR, sanitize_filename
from app.core.security import detect_prompt_injection
from app.storage import WorkbenchDB

SKILL_CATEGORIES = [
    "Academic Writing",
    "Research Methodology",
    "Programming",
    "Python",
    "C and C++",
    "Data Science",
    "Machine Learning",
    "Advanced Excel",
    "PowerPoint Design",
    "PDF and Word Generation",
    "Data Visualization",
    "Statistical Analysis",
    "Literature Review",
    "Document Formatting",
    "Project Management",
    "Automation",
]


def _render_skill_md(spec: Dict[str, Any]) -> str:
    lines = [
        "---",
        f"skill_id: {spec['skill_id']}",
        f"name: {spec['name']}",
        f"category: {spec['category']}",
        f"version: {spec['version']}",
        f"approval_status: {spec['approval_status']}",
        f"created_at: {spec['created_at']}",
        "---",
        "",
        f"# {spec['name']}",
        "",
        f"**Description:** {spec.get('description', '')}",
        "",
        "## Trigger Conditions",
        spec.get("triggers", ""),
        "",
        "## Required Inputs",
        spec.get("required_inputs", ""),
        "",
        "## Instructions",
        spec.get("instructions", ""),
        "",
        "## Workflow",
        spec.get("workflow", ""),
        "",
        "## Permitted Tools",
        ", ".join(spec.get("permitted_tools") or []),
        "",
        "## Validation Rules",
        spec.get("validation_rules", ""),
        "",
        "## Example Tasks",
        spec.get("example_tasks", ""),
        "",
        "## Knowledge References",
        ", ".join(spec.get("references") or []),
        "",
    ]
    return "\n".join(lines)


class SkillLibrary:
    def __init__(self, db: WorkbenchDB) -> None:
        self.db = db
        SKILLS_DIR.mkdir(parents=True, exist_ok=True)

    def security_scan(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        blob = " ".join(str(spec.get(k, "")) for k in ("instructions", "workflow", "validation_rules", "triggers"))
        inj_hits = detect_prompt_injection(blob)
        priv_tools = [t for t in (spec.get("permitted_tools") or []) if any(bad in t.lower() for bad in ("shell", "delete", "install", "exec", "admin"))]
        return {
            "safe": len(inj_hits) == 0 and len(priv_tools) == 0,
            "injection_hits": inj_hits,
            "privileged_tools": priv_tools,
        }

    def save_skill(self, spec: Dict[str, Any], approval_status: str = "draft", notes: str = "") -> Dict[str, Any]:
        name = str(spec.get("name") or "Untitled Skill").strip()
        skill_id = str(spec.get("skill_id") or sanitize_filename(name.lower(), "skill", 40))
        category = str(spec.get("category") or "Automation")
        if category not in SKILL_CATEGORIES:
            category = "Automation"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self.db._connect() as conn:
            row = conn.execute("SELECT version, created_at FROM skills WHERE skill_id=?", (skill_id,)).fetchone()
            version = (int(row["version"]) + 1) if row else 1
            created_at = row["created_at"] if row else ts

        full_spec = {
            "skill_id": skill_id,
            "name": name,
            "category": category,
            "description": str(spec.get("description") or ""),
            "triggers": str(spec.get("triggers") or ""),
            "required_inputs": str(spec.get("required_inputs") or ""),
            "references": list(spec.get("references") or []),
            "instructions": str(spec.get("instructions") or ""),
            "workflow": str(spec.get("workflow") or ""),
            "permitted_tools": list(spec.get("permitted_tools") or ["create_text_file"]),
            "expected_output": str(spec.get("expected_output") or ""),
            "validation_rules": str(spec.get("validation_rules") or ""),
            "example_tasks": str(spec.get("example_tasks") or ""),
            "test_cases": list(spec.get("test_cases") or []),
            "version": version,
            "approval_status": approval_status,
            "created_at": created_at,
            "updated_at": ts,
        }
        scan = self.security_scan(full_spec)
        if not scan["safe"] and approval_status == "approved":
            full_spec["approval_status"] = "needs_review"

        sdir = SKILLS_DIR / skill_id
        sdir.mkdir(parents=True, exist_ok=True)
        md_path = sdir / "SKILL.md"
        json_path = sdir / f"v{version}.json"
        md_path.write_text(_render_skill_md(full_spec), encoding="utf-8")
        json_path.write_text(json.dumps(full_spec, indent=2), encoding="utf-8")

        with self.db._connect() as conn:
            conn.execute(
                """INSERT INTO skills(skill_id, name, category, description, version, approval_status, enabled, skill_path, created_at, last_tested_at)
                   VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, '')
                   ON CONFLICT(skill_id) DO UPDATE SET
                       name=excluded.name,
                       category=excluded.category,
                       description=excluded.description,
                       version=excluded.version,
                       approval_status=excluded.approval_status,
                       enabled=1,
                       skill_path=excluded.skill_path""",
                (skill_id, name, category, full_spec["description"], version, full_spec["approval_status"], str(md_path), created_at),
            )
            conn.execute(
                "INSERT INTO skill_versions(skill_id, version, spec_json, notes, created_at) VALUES (?, ?, ?, ?, ?)",
                (skill_id, version, json.dumps(full_spec), notes or f"Saved v{version}", ts),
            )
        self.db.log_audit("INFO", "skill", f"Saved skill '{skill_id}' v{version} (status={full_spec['approval_status']}).", scan)
        return {"ok": True, "skill": full_spec, "md_path": str(md_path), "security_scan": scan}

    def list_skills(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        where = "WHERE enabled=1" if enabled_only else ""
        with self.db._connect() as conn:
            rows = conn.execute(f"SELECT * FROM skills {where} ORDER BY name ASC").fetchall()
            return [dict(r) for r in rows]

    def load_skill_spec(self, skill_id: str, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
        with self.db._connect() as conn:
            if version is not None:
                row = conn.execute("SELECT spec_json FROM skill_versions WHERE skill_id=? AND version=?", (skill_id, version)).fetchone()
            else:
                row = conn.execute("SELECT spec_json FROM skill_versions WHERE skill_id=? ORDER BY version DESC LIMIT 1", (skill_id,)).fetchone()
            return json.loads(row["spec_json"]) if row else None

    def set_approval(self, skill_id: str, status: str) -> None:
        import hashlib
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.db._connect() as conn:
            conn.execute("UPDATE skills SET approval_status=? WHERE skill_id=?", (status, skill_id))
            if status == "approved":
                row = conn.execute("SELECT version, skill_path FROM skills WHERE skill_id=?", (skill_id,)).fetchone()
                if row and row["skill_path"] and Path(row["skill_path"]).exists():
                    digest = hashlib.sha256(Path(row["skill_path"]).read_bytes()).hexdigest()
                    conn.execute(
                        "INSERT OR REPLACE INTO skill_hashes(skill_id, version, sha256, approved_at) VALUES (?, ?, ?, ?)",
                        (skill_id, int(row["version"]), digest, ts),
                    )
        self.db.log_audit("INFO", "skill", f"Skill '{skill_id}' approval changed to '{status}'.")

    def verify_skill_integrity(self, skill_id: str) -> bool:
        """Verify SHA-256 hash of an approved skill's SKILL.md to detect tampering."""
        import hashlib
        with self.db._connect() as conn:
            hrow = conn.execute("SELECT sha256 FROM skill_hashes WHERE skill_id=?", (skill_id,)).fetchone()
            srow = conn.execute("SELECT skill_path FROM skills WHERE skill_id=?", (skill_id,)).fetchone()
        if not hrow or not srow or not srow["skill_path"] or not Path(srow["skill_path"]).exists():
            return False
        actual = hashlib.sha256(Path(srow["skill_path"]).read_bytes()).hexdigest()
        return actual == hrow["sha256"]

    def set_enabled(self, skill_id: str, enabled: bool) -> None:
        with self.db._connect() as conn:
            conn.execute("UPDATE skills SET enabled=? WHERE skill_id=?", (1 if enabled else 0, skill_id))

    def delete_skill(self, skill_id: str) -> None:
        import shutil
        with self.db._connect() as conn:
            conn.execute("DELETE FROM skills WHERE skill_id=?", (skill_id,))
        sdir = SKILLS_DIR / sanitize_filename(skill_id, "none")
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)
        self.db.log_audit("WARNING", "skill", f"Deleted skill '{skill_id}'.")

    def record_test(self, skill_id: str, version: int, test_name: str, passed: bool, details: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.db._connect() as conn:
            conn.execute(
                "INSERT INTO skill_tests(skill_id, version, test_name, passed, details, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (skill_id, version, test_name, 1 if passed else 0, details, ts),
            )
            conn.execute("UPDATE skills SET last_tested_at=? WHERE skill_id=?", (ts, skill_id))

    def export_skill_package(self, skill_id: str, dest_path: Path) -> str:
        spec = self.load_skill_spec(skill_id)
        if not spec:
            raise FileNotFoundError(f"Skill '{skill_id}' not found.")
        dest = Path(dest_path)
        dest.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        return str(dest)

    def import_skill_package(self, package_path: Path) -> Dict[str, Any]:
        spec = json.loads(Path(package_path).read_text(encoding="utf-8"))
        # Imported skills ALWAYS enter as draft/needs_review — never auto-approved!
        return self.save_skill(spec, approval_status="needs_review", notes=f"Imported from {Path(package_path).name}")

    def list_versions(self, skill_id: str) -> List[Dict[str, Any]]:
        with self.db._connect() as conn:
            rows = conn.execute("SELECT version, notes, created_at FROM skill_versions WHERE skill_id=? ORDER BY version DESC", (skill_id,)).fetchall()
            return [dict(r) for r in rows]
