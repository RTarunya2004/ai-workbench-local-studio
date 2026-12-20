"""Verification suite for the Context Length & RAG Optimization Patch (all 8 Section G tests)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import PDF_DIR, REPORTS_DIR, TEMP_DIR, load_settings, save_settings
from app.core.context_manager import (
    call_with_context_recovery,
    compress_passage,
    compute_context_budget,
    deduplicate_chunks,
    estimate_tokens,
    pack_chunks_to_budget,
    rerank_chunks,
)
from app.core.memory_manager import MemoryManager
from app.engines.artifacts import create_pdf_document
from app.engines.rag_engine import LocalRAGEngine
from app.engines.research_engine import _clean_html_to_text, estimate_research_context, research_urls_locally
from app.ollama_client import OllamaClient
from app.storage import WorkbenchDB


def main() -> int:
    results = []
    settings = load_settings()
    orig_online = settings.research_online_enabled
    db = WorkbenchDB()
    rag = LocalRAGEngine(db, settings)
    memory = MemoryManager(db)
    client = OllamaClient(settings)

    def rec(num: int, name: str, passed: bool, detail: str) -> None:
        status = "PASS" if passed else "FAIL"
        print(f"[PATCH {num}] {status} | {name} — {detail}", flush=True)
        results.append({"num": num, "name": name, "passed": passed, "detail": detail})

    # Detect actual model context length from Ollama /api/show
    m_ctx = client.get_model_context_length(settings.default_coding_model)
    print(f"[META] {settings.default_coding_model} model_max_ctx={m_ctx}, configured_num_ctx={settings.num_ctx}", flush=True)

    # TEST 4 (early so docs exist): Multiple webpage HTML cleaning + chunking + RAG ingestion
    try:
        html_1 = """
        <html><head><title>Solar Microgrid Study</title><meta property="article:published_time" content="2026-04-12"/></head>
        <body>
          <nav>Home | About | Contact | Privacy</nav>
          <div class="cookie-banner">Accept cookies now!</div>
          <div class="ad-slot">Buy cheap batteries!</div>
          <main>
            <p>Microgrid pilot Alpha achieved 94.2% uptime in 2026 across 120 rural homes.</p>
            <p>Microgrid pilot Alpha achieved 94.2% uptime in 2026 across 120 rural homes.</p>
            <p>Battery storage reserve was sized at 450 kWh using lithium iron phosphate cells.</p>
          </main>
          <footer>Copyright 2026</footer>
        </body></html>
        """
        html_2 = """
        <html><head><title>Wind Hybrid Benchmarks</title><meta name="date" content="2026-06-03"/></head>
        <body>
          <header>Menu Login</header>
          <div id="sidebar">Related Ads</div>
          <article>
            <p>Adding a 60 kW wind turbine reduced diesel backup fuel consumption by 63%.</p>
            <p>Maintenance intervals averaged every 180 operating days with remote telemetry.</p>
          </article>
        </body></html>
        """
        t1, d1, txt1 = _clean_html_to_text(html_1)
        t2, d2, txt2 = _clean_html_to_text(html_2)
        noise_removed = ("cookie" not in txt1.lower()) and ("buy cheap" not in txt1.lower()) and ("copyright" not in txt1.lower()) and (txt1.lower().count("94.2%") == 1)
        i1 = rag.ingest_text(t1, txt1, source_path="https://example.org/solar-pilot", source_type="web", metadata={"published_date": d1})
        i2 = rag.ingest_text(t2, txt2, source_path="https://example.org/wind-hybrid", source_type="web", metadata={"published_date": d2})
        ok = noise_removed and d1 == "2026-04-12" and d2 == "2026-06-03" and i1["ok"] and i2["ok"]
        rec(4, "Multiple webpage cleaning & ingestion", ok, f"noise_removed={noise_removed}, dates=({d1}, {d2}), docs=({i1['document_id']}, {i2['document_id']})")
    except Exception as e:
        rec(4, "Multiple webpage cleaning & ingestion", False, str(e))

    # TEST 5: Large 12-page PDF ingestion + page provenance + semantic retrieval
    large_doc_id = None
    try:
        sections = []
        for pg in range(1, 13):
            if pg == 9:
                para = "Page 9 critical finding: Cryogenic valve V-19 triggers automatic vent relief at exactly 14.7 bar pressure."
            else:
                para = (f"Section {pg} background analysis covering structural telemetry, thermal stability margins, "
                        f"routine inspection logs, and operational tolerances across subsystem unit {pg}. ") * 8
            sections.append({"heading": f"Section {pg}: Subsystem {pg}", "paragraphs": [para]})
        big_pdf = create_pdf_document({"title": "Large 12-Page Engineering Manual", "sections": sections}, out_dir=PDF_DIR, filename="V2_Large_12Page_Manual")
        t0 = time.perf_counter()
        ing_big = rag.ingest_file(big_pdf["path"], title="Large 12-Page Engineering Manual")
        ing_ms = (time.perf_counter() - t0) * 1000.0
        large_doc_id = ing_big["document_id"]
        qa_big = rag.answer_with_citations("At what pressure does valve V-19 vent?", model=settings.default_coding_model, doc_id=large_doc_id)
        ok = ing_big["pages"] >= 4 and ing_big["chunks"] >= 4 and "14.7" in qa_big["answer"] and len(qa_big["citations"]) >= 1
        rec(5, "Large PDF ingestion & budgeted RAG", ok, f"pages={ing_big['pages']}, chunks={ing_big['chunks']}, ingest={ing_ms:.0f}ms, backend={ing_big.get('embedding_backend')}, ans_ok={'14.7' in qa_big['answer']}, cited_page={qa_big['citations'][0]['page_num'] if qa_big['citations'] else None}")
    except Exception as e:
        rec(5, "Large PDF ingestion & budgeted RAG", False, str(e))

    # TEST 1: Short research prompt (8-stage pipeline, local RAG only)
    try:
        t0 = time.perf_counter()
        r1 = research_urls_locally(
            "What uptime did solar microgrid pilot Alpha achieve?",
            [],
            settings,
            rag=rag,
            model=settings.default_coding_model,
            use_existing_rag_only=True,
        )
        ok = r1["ok"] and len(r1["stages"]) >= 7 and Path(r1["run_file"]).exists()
        rec(1, "Short research prompt (8-stage)", ok, f"elapsed={r1['elapsed_ms']:.0f}ms, stages={len(r1['stages'])}, recoveries={len(r1['recovery_events'])}, run={Path(r1['run_file']).name}")
    except Exception as e:
        rec(1, "Short research prompt (8-stage)", False, str(e))

    # TEST 2: Medium research prompt (budget preview + synthesis)
    try:
        est = estimate_research_context("Compare solar microgrid uptime and wind turbine fuel savings", ["https://example.org/solar-pilot", "https://example.org/wind-hybrid"], settings, model=settings.default_coding_model)
        r2 = research_urls_locally(
            "Compare solar microgrid uptime, battery capacity, and wind turbine diesel fuel savings.",
            [],
            settings,
            rag=rag,
            model=settings.default_coding_model,
            use_existing_rag_only=True,
        )
        ok = r2["ok"] and est["effective_ctx"] >= 512 and not est["will_overflow"]
        rec(2, "Medium research prompt + budget", ok, f"est_used={est['total_input_tokens']}/{est['safe_input_budget']} tok ({est['usage_pct']}%), elapsed={r2['elapsed_ms']:.0f}ms")
    except Exception as e:
        rec(2, "Medium research prompt + budget", False, str(e))

    # TEST 3: Long research prompt (massive 20,000+ char prompt packed safely within context!)
    try:
        long_q = "Synthesize technical findings on renewable microgrid uptime, battery sizing, maintenance schedules, cryogenic valve limits, and system reliability. " * 2
        fake_big_chunks = [
            {"chunk_id": i, "document_id": 1, "doc_title": f"Doc{i}", "source_path": f"https://example.org/d{i}", "page_num": i, "section": f"S{i}", "content": (f"Document {i} reports uptime 94.2% and storage 450 kWh with telemetry detail alpha beta gamma delta. ") * 40, "rrf_score": 0.03 - i * 0.001, "dense_sim": 0.8 - i * 0.05}
            for i in range(1, 8)
        ]
        packed, used_tok, comp = pack_chunks_to_budget(fake_big_chunks, long_q, max_tokens=650, max_chars_per_doc=700, max_docs=5, compress=True)
        raw_tok = sum(estimate_tokens(c["content"]) for c in fake_big_chunks)
        r3 = rag.answer_with_citations(long_q, model=settings.default_coding_model)
        ok = comp and used_tok <= 650 and raw_tok > 3000 and len(r3["answer"]) > 20
        rec(3, "Long prompt compression (no HTTP 400)", ok, f"raw={raw_tok} tok -> packed={used_tok} tok ({len(packed)} chunks), answered={len(r3['answer'])} chars")
    except Exception as e:
        rec(3, "Long prompt compression (no HTTP 400)", False, str(e))

    # TEST 6: Context overflow recovery (simulated HTTP 400 + bounded retry + audit log + actionable error)
    try:
        calls = []
        diags = []

        def flaky(k: int, ratio: float):
            calls.append((k, round(ratio, 2)))
            if len(calls) <= 2:
                raise RuntimeError("Ollama HTTP 400: The prompt is longer than the context length currently available to the model.")
            return {"ok": True, "chunks_used": k, "ratio": round(ratio, 2)}

        rec_ok = call_with_context_recovery(flaky, initial_chunk_count=6, on_diagnostic=diags.append, max_retries=3)
        # Also test permanent failure returns actionable message (no infinite retry)
        perm_msg = ""
        try:
            call_with_context_recovery(lambda _k, _r: (_ for _ in ()).throw(RuntimeError("prompt is longer than the context length")), initial_chunk_count=4, max_retries=2)
        except RuntimeError as ex:
            perm_msg = str(ex)
        ok = rec_ok["ok"] and len(calls) == 3 and len(diags) == 2 and "Settings -> Model Performance" in perm_msg
        rec(6, "HTTP 400 context overflow recovery", ok, f"retries={len(diags)}, sequence={calls}, actionable_err={'Settings' in perm_msg}")
    except Exception as e:
        rec(6, "HTTP 400 context overflow recovery", False, str(e))

    # TEST 7: Citation preservation + conversation window compaction + dedupe
    try:
        # Check dedupe & rerank
        dups = [
            {"content": "Alpha battery storage is 450 kWh.", "rrf_score": 0.03, "source_path": "https://example.org/a", "page_num": 1},
            {"content": "Alpha battery storage is 450 kWh.", "rrf_score": 0.02, "source_path": "https://example.org/a", "page_num": 1},
            {"content": "Diesel fuel dropped by 63% with wind.", "rrf_score": 0.025, "source_path": "https://example.org/b", "page_num": 2},
        ]
        deduped = deduplicate_chunks(dups)
        ranked = rerank_chunks(deduped, "wind diesel fuel")
        # Check conversation window + older summary
        long_hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}: keep citation [1] https://example.org/ref{i}"} for i in range(14)]
        summary, recent = memory.build_context_window(long_hist, history_limit=4, max_history_tokens=600)
        ok = len(deduped) == 2 and "diesel" in ranked[0]["content"].lower() and len(recent) == 4 and "Earlier conversation summary" in summary and "ref0" in summary
        rec(7, "Citations, dedupe, rerank & memory window", ok, f"deduped={len(deduped)}/3, top_rerank_ok={'diesel' in ranked[0]['content'].lower()}, recent={len(recent)}, summary_chars={len(summary)}")
    except Exception as e:
        rec(7, "Citations, dedupe, rerank & memory window", False, str(e))

    # TEST 8: UI responsiveness smoke test (Settings -> Model Performance + Research budget bar)
    try:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, str(REPO_ROOT / "main.py"), "--smoke-test"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
        ms = (time.perf_counter() - t0) * 1000.0
        rec(8, "UI responsiveness & smoke test", p.returncode == 0 and len(p.stderr.strip()) == 0, f"exit={p.returncode}, elapsed={ms:.0f}ms, stderr={p.stderr.strip()[:120]!r}")
    except Exception as e:
        rec(8, "UI responsiveness & smoke test", False, str(e))

    # Restore original flag & report
    settings.research_online_enabled = orig_online
    save_settings(settings)

    pass_cnt = sum(1 for r in results if r["passed"])
    lines = [
        "# AI Workbench — Context Length & RAG Optimization Patch Report",
        "",
        f"**Run Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Result:** **{pass_cnt} / {len(results)} PASSED**  ",
        f"**Model Context Detected:** `{settings.default_coding_model}` max ctx = `{m_ctx}` (configured `num_ctx={settings.num_ctx}`, `max_output_tokens={settings.max_output_tokens}`, `reserved_output_space={settings.reserved_output_space}`, `rag_top_k={settings.rag_top_k}`, `rag_max_chars_per_doc={settings.rag_max_chars_per_doc}`, `history_limit={settings.conversation_history_limit}`)",
        "",
        "## Before vs After",
        "",
        "| Area | Before Patch | After Patch |",
        "|---|---|---|",
        "| Research Prompt Construction | Single prompt stuffing `[:5000]` chars/webpage (`15k-25k+` chars -> HTTP 400!) | **8-stage budgeted pipeline** storing cleaned chunks in local RAG |",
        "| Context Limit Detection | Hardcoded `num_ctx` (no `/api/show` check, no output reserve) | Dynamic `/api/show` detection + conservative token estimator + output reserve |",
        "| Web HTML Cleaning | Basic tag removal only | Strips nav/header/footer/aside/ads/cookie banners + dedupes repeated lines |",
        "| Retrieval & Packing | Raw unranked chunks | Hybrid BM25+Vector → Jaccard dedupe → local rerank → query-focused sentence compression |",
        "| Overflow Recovery | Hard fail on HTTP 400 | Bounded 3-step recovery shrinking chunks & compressing text + audit log + actionable error |",
        "| Conversation History | Raw slice `[-8:]` | Token-budgeted recent window + older-message summary + dedupe |",
        "| Pre-Generation Visibility | None | Context usage bars in **Settings → Model Performance**, **Research Studio**, and **AI Chat** |",
        "",
        "## Test Results",
        "",
        "| # | Test | Status | Details |",
        "|---|---|---|---|",
    ]
    for r in results:
        det = str(r["detail"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['num']} | {r['name']} | **{'PASS' if r['passed'] else 'FAIL'}** | {det} |")
    rep_path = REPORTS_DIR / "Context_RAG_Patch_Report.md"
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== PATCH SUMMARY: {pass_cnt}/{len(results)} PASSED | Report: {rep_path} ===", flush=True)
    return 0 if pass_cnt == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
