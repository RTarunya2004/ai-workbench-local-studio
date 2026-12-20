"""Dynamic context budgeting, Ollama model-metadata detection, extractive compression, reranking, and HTTP 400 recovery."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.config import Settings

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "you", "your", "can", "will", "into", "about", "what", "which", "when",
    "where", "who", "how", "why", "also", "more", "than", "then", "they", "their", "them", "been",
    "such", "only", "very", "used", "using", "into", "over", "each", "some", "most",
}


def estimate_tokens(text: str) -> int:
    """Conservative local token estimate (never underestimates prose, code, URLs, or JSON)."""
    s = text or ""
    if not s:
        return 0
    # Mix character ratio (~3.2 chars/token conservative) and word/punctuation count * 1.3
    by_chars = math.ceil(len(s) / 3.2)
    pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
    by_pieces = math.ceil(len(pieces) * 1.15)
    return max(by_chars, by_pieces) + 4  # +4 message framing overhead


def _tokens_for_messages(messages: List[Dict[str, Any]]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) + 6 for m in messages) + 8


@dataclass
class ContextBudget:
    model: str
    model_max_ctx: int
    configured_num_ctx: int
    effective_ctx: int
    max_output_tokens: int
    reserved_output_space: int
    safe_input_budget: int
    system_tokens: int
    user_tokens: int
    context_tokens: int
    total_input_tokens: int
    available_for_context: int
    usage_pct: float
    will_overflow: bool
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_context_budget(
    model: str,
    model_max_ctx: int,
    settings: Settings,
    system_prompt: str = "",
    user_prompt: str = "",
    context_text: str = "",
    effective_ctx_override: Optional[int] = None,
) -> ContextBudget:
    """Compute a strict, non-overflowing input-token budget for the active model."""
    cfg_ctx = int(effective_ctx_override or settings.num_ctx or 2048)
    m_max = max(512, int(model_max_ctx or 4096))
    effective_ctx = min(m_max, max(512, cfg_ctx))
    max_out = max(128, int(getattr(settings, "max_output_tokens", 512) or 512))
    reserved = max(max_out, int(getattr(settings, "reserved_output_space", 640) or 640))
    # Never let reserved space exceed 45% of effective_ctx
    reserved = min(reserved, int(effective_ctx * 0.45))

    safety_margin = max(64, int(effective_ctx * 0.06))
    safe_input = max(256, effective_ctx - reserved - safety_margin)

    sys_tok = estimate_tokens(system_prompt)
    usr_tok = estimate_tokens(user_prompt)
    ctx_tok = estimate_tokens(context_text)
    total_in = sys_tok + usr_tok + ctx_tok
    avail = max(0, safe_input - sys_tok - usr_tok)
    pct = round(min(999.0, (total_in / max(1, safe_input)) * 100.0), 1)
    overflow = total_in > safe_input

    warnings: List[str] = []
    if cfg_ctx > m_max:
        warnings.append(f"Configured num_ctx ({cfg_ctx}) exceeds model max ({m_max}); capped at {m_max}.")
    if overflow:
        warnings.append(
            f"Prompt ({total_in} est. tokens) exceeds safe input budget ({safe_input} of {effective_ctx} ctx). "
            "Context will be compressed or chunk count reduced."
        )
    elif pct >= 85.0:
        warnings.append(f"High context usage ({pct}%). Consider compressing retrieved sources.")

    return ContextBudget(
        model=model,
        model_max_ctx=m_max,
        configured_num_ctx=cfg_ctx,
        effective_ctx=effective_ctx,
        max_output_tokens=min(max_out, reserved),
        reserved_output_space=reserved,
        safe_input_budget=safe_input,
        system_tokens=sys_tok,
        user_tokens=usr_tok,
        context_tokens=ctx_tok,
        total_input_tokens=total_in,
        available_for_context=avail,
        usage_pct=pct,
        will_overflow=overflow,
        warnings=warnings,
    )


def _content_tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 2 and t not in STOPWORDS]


def deduplicate_chunks(chunks: List[Dict[str, Any]], similarity_threshold: float = 0.78) -> List[Dict[str, Any]]:
    """Remove exact and near-duplicate chunks via token Jaccard similarity while preserving highest score."""
    kept: List[Dict[str, Any]] = []
    kept_sets: List[set[str]] = []
    for ch in chunks:
        txt = str(ch.get("content") or ch.get("text") or "").strip()
        if not txt:
            continue
        toks = set(_content_tokens(txt))
        is_dup = False
        norm_prefix = re.sub(r"\s+", " ", txt[:160].lower())
        for prev_ch, prev_set in zip(kept, kept_sets):
            prev_prefix = re.sub(r"\s+", " ", str(prev_ch.get("content") or prev_ch.get("text") or "")[:160].lower())
            if norm_prefix == prev_prefix:
                is_dup = True
                break
            if toks and prev_set:
                inter = len(toks & prev_set)
                union = len(toks | prev_set)
                if union > 0 and (inter / union) >= similarity_threshold:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(ch)
            kept_sets.append(toks)
    return kept


def rerank_chunks(chunks: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    """Fast local reranker combining RRF score, query coverage, exact phrase boost, and section relevance."""
    q_low = (query or "").lower().strip()
    q_toks = _content_tokens(query)
    q_set = set(q_toks)
    reranked: List[Dict[str, Any]] = []

    for ch in chunks:
        txt = str(ch.get("content") or "")
        sec = str(ch.get("section") or "")
        t_low = txt.lower()
        t_toks = _content_tokens(txt)
        t_counts = Counter(t_toks)
        base_rrf = float(ch.get("rrf_score") or 0.0)
        dense_sim = float(ch.get("dense_sim") or 0.0)

        coverage = (len(q_set & set(t_counts.keys())) / max(1, len(q_set))) if q_set else 0.0
        tf_boost = sum(min(3, t_counts[t]) for t in q_set) / max(1, len(q_set) * 3.0)
        phrase_boost = 0.25 if (len(q_low) >= 6 and q_low in t_low) else 0.0
        sec_boost = 0.12 if any(t in sec.lower() for t in q_set) else 0.0
        # Slight penalty for ultra-short fragments or boilerplate
        len_penalty = -0.15 if len(txt) < 60 else 0.0

        score = round(base_rrf * 18.0 + dense_sim * 0.45 + coverage * 0.55 + tf_boost * 0.25 + phrase_boost + sec_boost + len_penalty, 4)
        item = dict(ch)
        item["rerank_score"] = score
        reranked.append(item)

    reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
    return reranked


def compress_passage(text: str, query: str, max_chars: int = 700) -> str:
    """Extractive query-focused sentence compression (preserves factual numbers, dates, and meaning)."""
    clean = re.sub(r"[ \t]+", " ", (text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    sents = re.split(r"(?<=[.!?])\s+|\n+", clean)
    sents = [s.strip() for s in sents if len(s.strip()) >= 20]
    if not sents:
        return clean[:max_chars].rsplit(" ", 1)[0] + "..."

    q_set = set(_content_tokens(query))
    scored: List[Tuple[float, int, str]] = []
    for idx, sent in enumerate(sents):
        s_toks = set(_content_tokens(sent))
        overlap = (len(q_set & s_toks) / max(1, len(q_set))) if q_set else 0.0
        has_fact = 0.15 if re.search(r"\b\d{1,4}(\.\d+)?%?\b", sent) else 0.0
        lead_bonus = 0.12 if idx == 0 else 0.0
        scored.append((overlap + has_fact + lead_bonus, idx, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected_idx: List[int] = []
    used = 0
    for _sc, idx, sent in scored:
        if used + len(sent) + 1 <= max_chars:
            selected_idx.append(idx)
            used += len(sent) + 1
    if not selected_idx:
        return sents[scored[0][1]][:max_chars].rsplit(" ", 1)[0] + "..."
    selected_idx.sort()
    return " ".join(sents[i] for i in selected_idx)


def pack_chunks_to_budget(
    chunks: List[Dict[str, Any]],
    query: str,
    max_tokens: int,
    max_chars_per_doc: int = 700,
    max_docs: int = 5,
    compress: bool = True,
) -> Tuple[List[Dict[str, Any]], int, bool]:
    """Select, compress, and pack chunks strictly within max_tokens while preserving citation metadata."""
    deduped = deduplicate_chunks(chunks)
    ranked = rerank_chunks(deduped, query)[: max(1, max_docs)]
    packed: List[Dict[str, Any]] = []
    used_tokens = 0
    compressed_any = False

    for ch in ranked:
        raw_txt = str(ch.get("content") or "")
        cap = max(180, int(max_chars_per_doc))
        txt = compress_passage(raw_txt, query, cap) if (compress or len(raw_txt) > cap) else raw_txt
        if len(txt) < len(raw_txt):
            compressed_any = True
        tok = estimate_tokens(txt) + 28  # citation header + untrusted wrapper overhead
        if used_tokens + tok > max_tokens:
            # Try tighter compression for remaining budget before stopping
            remain_chars = int((max_tokens - used_tokens - 36) * 2.8)
            if remain_chars >= 180:
                txt = compress_passage(raw_txt, query, remain_chars)
                tok = estimate_tokens(txt) + 28
                compressed_any = True
                if used_tokens + tok <= max_tokens:
                    item = dict(ch)
                    item["packed_text"] = txt
                    packed.append(item)
                    used_tokens += tok
            break
        item = dict(ch)
        item["packed_text"] = txt
        packed.append(item)
        used_tokens += tok

    return packed, used_tokens, compressed_any


def is_context_overflow_error(err_msg: str) -> bool:
    low = (err_msg or "").lower()
    return any(
        phrase in low
        for phrase in (
            "longer than the context length",
            "context length",
            "prompt is too long",
            "exceeds context",
            "maximum context",
            "num_ctx",
        )
    )


def summarize_older_messages(messages: List[Dict[str, Any]], max_chars: int = 900) -> str:
    """Fast deterministic local summary of older dialogue turns so user instructions & facts survive compaction."""
    if not messages:
        return ""
    lines: List[str] = []
    for m in messages:
        role = "User" if m.get("role") == "user" else "Assistant"
        txt = re.sub(r"\s+", " ", str(m.get("content") or "")).strip()
        if not txt:
            continue
        snippet = txt[:160] + ("..." if len(txt) > 160 else "")
        lines.append(f"- {role}: {snippet}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
        nl = joined.find("\n")
        if nl != -1:
            joined = joined[nl + 1 :]
    return "Earlier conversation summary (compacted):\n" + joined


def call_with_context_recovery(
    call_fn: Callable[[int, float], Dict[str, Any]],
    initial_chunk_count: int,
    on_diagnostic: Optional[Callable[[Dict[str, Any]], None]] = None,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Retry ONLY on Ollama HTTP 400 context overflow by progressively reducing chunks & compressing text.

    call_fn(chunk_count, compression_ratio) -> dict result
    """
    chunk_count = max(1, initial_chunk_count)
    ratio = 1.0
    attempts: List[Dict[str, Any]] = []

    for attempt in range(max_retries + 1):
        try:
            res = call_fn(chunk_count, ratio)
            if isinstance(res, dict):
                res.setdefault("recovery_attempts", attempts)
            return res
        except Exception as exc:
            msg = str(exc)
            if not is_context_overflow_error(msg):
                raise
            diag = {
                "attempt": attempt + 1,
                "error": msg[:260],
                "chunk_count": chunk_count,
                "compression_ratio": round(ratio, 2),
            }
            attempts.append(diag)
            if on_diagnostic:
                on_diagnostic(diag)
            if attempt >= max_retries:
                raise RuntimeError(
                    "Context length still exceeded after "
                    f"{max_retries} automatic recovery step(s) (down to {chunk_count} chunk(s), {int(ratio*100)}% size). "
                    "Fix: open Settings -> Model Performance and lower 'Retrieval doc count' or 'Max retrieved text per doc', "
                    "reduce 'Reserved output space', or carefully increase 'Context length (num_ctx)' if RAM/VRAM allows."
                ) from exc
            # Progressively shrink retrieved chunks and compress harder
            chunk_count = max(1, chunk_count - 1 if chunk_count <= 3 else math.ceil(chunk_count * 0.6))
            ratio = max(0.35, ratio * 0.65)
    raise RuntimeError("Unreachable recovery loop exit.")
