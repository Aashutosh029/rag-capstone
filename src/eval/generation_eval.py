"""
src/eval/generation_eval.py
Runs QA sets through the full answer_query() pipeline.

Two modes, auto-detected from QA pair schema:

  Base-corpus mode (eval/qa_pairs.jsonl):
    - Pairs have source_file, no session_id or negative field.
    - Scoring: RAGAS Faithfulness via Groq judge.

  Session mode (eval/session_qa_pairs.jsonl):
    - Positive pairs (negative=False): have session_id, source_paper.
      Scoring: RAGAS Faithfulness via Groq judge.
    - Negative pairs (negative=True): session_id points to the WRONG session.
      Scoring: binary refusal check — no Groq API call, preserves token budget.

Checkpointing:
  Each pair's result is appended to a partial JSONL immediately after scoring.
  On resume, already-scored pairs are skipped. Checkpoint key includes
  session_id (not just question text) to prevent cross-session collision.

Token budget:
  Eval judge must always use gpt-oss-20b. gpt-oss-120b is reserved exclusively
  for GROQ_ACTIVE_MODE=demo generation and must never be used for eval/testing —
  sharing quota between the two caused a P5 eval run to stall (see DECISIONS.md).
  Negative pairs never call the judge — binary only.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

# Ensure UTF-8 output encoding on Windows consoles (mirrors test_phase3_smoke.py).
# Without this, printing ✅/❌ emoji to a cp1252 console raises UnicodeEncodeError.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import instructor
from openai import AsyncOpenAI
from ragas.llms.base import InstructorLLM
from ragas.metrics.collections import Faithfulness

from src.generate.config import GROQ_API_KEY
from src.generate.rag_service import answer_query

QA_PAIRS_PATH   = os.getenv("QA_PAIRS_PATH",   "eval/qa_pairs.jsonl")
RESULTS_DIR     = os.getenv("EVAL_RESULTS_DIR", "eval/results")
CONDITION_LABEL = os.getenv("RERANK_ENABLED",   "true")

# Eval judge must always use gpt-oss-20b. gpt-oss-120b is reserved exclusively
# for GROQ_ACTIVE_MODE=demo generation and must never be used for eval/testing —
# sharing quota between the two caused a P5 eval run to stall (see DECISIONS.md).
JUDGE_MODEL     = os.getenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-20b")

# Refusal detection: substring match (case-insensitive), most→least specific.
# Primary marker anchored to the hardcoded string in rag_service.py.
# If that string changes, update the first entry here.
# Substring (not exact) match so minor phrasing drift doesn't silently
# produce wrong numbers — failure stays visible in the logged answer text.
REFUSAL_MARKERS: tuple[str, ...] = (
    "don't have enough information",   # rag_service.py hardcoded refusal
    "do not have enough information",  # LLM paraphrase variant
    "not have enough information",     # LLM variant
    "insufficient information",        # LLM variant
    "no relevant information",         # LLM variant
)


def is_refusal(answer: str) -> bool:
    """True if answer matches any known refusal pattern (case-insensitive substring)."""
    lower = answer.lower()
    return any(marker in lower for marker in REFUSAL_MARKERS)


def _checkpoint_key(qa: dict) -> str:
    """
    Unique checkpoint key per QA pair.
    Includes session_id so the same question used in two different session evals
    doesn't collide in the checkpoint file.
    """
    return f"{qa['question']}|{qa.get('session_id', '')}"


def _is_session_eval(qa_pairs: list[dict]) -> bool:
    """Auto-detect session eval from schema — any pair with session_id triggers it."""
    return any("session_id" in qa for qa in qa_pairs)


def load_qa_pairs(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_partial_filepath(suffix: str, session: bool = False) -> Path:
    results_dir = Path(RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = "session_partial" if session else "generation_partial"
    return results_dir / f"{prefix}_{suffix}.jsonl"


def load_checkpoint(partial_path: Path) -> dict[str, dict]:
    """
    Load already-completed rows from a partial checkpoint.
    A row is complete if it has a faithfulness score, a negative_correct result,
    or a recognised terminal skip reason.
    KeyError-safe: accesses all fields via .get() with defaults.
    """
    checkpoint: dict[str, dict] = {}
    if not partial_path.exists():
        return checkpoint
    with open(partial_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                complete = (
                    row.get("faithfulness") is not None
                    or row.get("negative_correct") is not None
                    or row.get("skipped_reason") in {
                        "empty_retrieval_refusal",
                        "api_error",
                    }
                )
                if complete:
                    key = f"{row.get('question', '')}|{row.get('session_id', '')}"
                    checkpoint[key] = row
            except json.JSONDecodeError:
                continue
    return checkpoint


def append_checkpoint(partial_path: Path, row: dict) -> None:
    """Immediately append a scored row to partial jsonl checkpoint."""
    with open(partial_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def get_judge_llm() -> InstructorLLM:
    client = AsyncOpenAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")
    mode = instructor.Mode.JSON if "20b" in JUDGE_MODEL.lower() else instructor.Mode.TOOLS
    patched = instructor.from_openai(client, mode=mode)
    return InstructorLLM(client=patched, model=JUDGE_MODEL, provider="openai", max_tokens=4096)


async def score_faithfulness(
    scorer: Faithfulness, question: str, answer: str, contexts: list[str], max_retries: int = 2
) -> float:
    """
    Score faithfulness with RAGAS claim verification.
    Includes targeted automatic retry on transient Groq json_validate_failed (400)
    errors, distinct from 429 quota exhaustion.
    """
    for attempt in range(max_retries + 1):
        try:
            result = await scorer.ascore(
                user_input=question, response=answer, retrieved_contexts=contexts
            )
            return result.value if hasattr(result, "value") else result
        except Exception as e:
            err_msg = str(e)
            is_json_err = (
                "json_validate_failed" in err_msg
                or "Failed to validate JSON" in err_msg
                or "json_schema" in err_msg
                or "JSONDecodeError" in err_msg
            )
            if is_json_err and attempt < max_retries:
                print(f"  [RETRY] json_validate_failed on judge call (attempt {attempt + 1}/{max_retries}), retrying in 2s...", flush=True)
                await asyncio.sleep(2.0)
                continue
            raise


# ── BASE-CORPUS EVAL ──────────────────────────────────────────────────────────

async def run_generation_eval(qa_pairs: list[dict], k: int = 5) -> dict:
    """
    Base-corpus eval loop. Pairs use source_file schema; no session_id.
    """
    suffix       = "on" if CONDITION_LABEL.lower() == "true" else "off"
    partial_path = get_partial_filepath(suffix, session=False)
    checkpoint   = load_checkpoint(partial_path)
    judge        = get_judge_llm()
    scorer       = Faithfulness(llm=judge)
    rows: list[dict] = []
    total = len(qa_pairs)

    for i, qa in enumerate(qa_pairs, 1):
        q   = qa["question"]
        src = qa.get("source_file", "")
        key = _checkpoint_key(qa)

        if key in checkpoint:
            cached = checkpoint[key]
            rows.append(cached)
            fv        = cached.get("faithfulness")
            score_str = f"{fv:.3f}" if fv is not None else "None"
            skip_info = f" ({cached['skipped_reason']})" if cached.get("skipped_reason") else ""
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] (CACHED) {q[:45]!r} -> faithfulness={score_str}{skip_info}", flush=True)
            continue

        result = answer_query(q, k=k)
        backend = result.get("generation_backend")

        if result["error"] is not None:
            row = {
                "question": q, "source_file": src, "session_id": None,
                "answer": None, "generation_backend": backend, "faithfulness": None, "negative_correct": None,
                "skipped_reason": f"error: {result['error']}",
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] SKIPPED (error): {q[:45]!r} -> {result['error']}", flush=True)
            continue

        answer_text = result["answer"]
        contexts    = [s["content"] for s in result["sources"]]

        if not contexts:
            row = {
                "question": q, "source_file": src, "session_id": None,
                "answer": answer_text, "generation_backend": backend, "faithfulness": None, "negative_correct": None,
                "skipped_reason": "empty_retrieval_refusal",
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] REFUSAL (no context): {q[:45]!r}", flush=True)
            continue

        try:
            score = await score_faithfulness(scorer, q, answer_text, contexts)
            row = {
                "question": q, "source_file": src, "session_id": None,
                "answer": answer_text, "generation_backend": backend, "faithfulness": float(score),
                "negative_correct": None, "skipped_reason": None,
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] {q[:45]!r} -> faithfulness={score:.3f} [{backend}]", flush=True)
        except Exception as e:
            row = {
                "question": q, "source_file": src, "session_id": None,
                "answer": answer_text, "generation_backend": backend, "faithfulness": None,
                "negative_correct": None, "skipped_reason": f"judge_error: {e}",
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] SKIPPED (judge error): {q[:45]!r} -> {e}", flush=True)

    scored     = [r["faithfulness"] for r in rows if r["faithfulness"] is not None]
    mean_faith = sum(scored) / len(scored) if scored else 0.0
    backend_counts = {}
    for r in rows:
        b = r.get("generation_backend")
        if b:
            backend_counts[b] = backend_counts.get(b, 0) + 1

    return {
        "mode": "base_corpus",
        "condition_rerank_enabled": CONDITION_LABEL,
        "judge_model": JUDGE_MODEL,
        "n_total": len(rows), "n_scored": len(scored),
        "n_skipped": len(rows) - len(scored),
        "mean_faithfulness": mean_faith,
        "backend_distribution": backend_counts,
        "rows": rows,
    }


# ── SESSION EVAL ──────────────────────────────────────────────────────────────

async def run_session_eval(qa_pairs: list[dict], k: int = 5) -> dict:
    """
    Session eval loop — handles positive and negative pairs.

    Positive pairs (negative=False):
      answer_query(q, k=k, session_id=pair["session_id"])
      Scored with RAGAS Faithfulness — uses Groq API tokens.

    Negative pairs (negative=True):
      answer_query with the wrong session (queried_against, stored as session_id).
      Scored binary: is_refusal(answer) → True = correct, False = hallucination.
      NO Groq judge call — preserves daily token budget.
    """
    suffix       = "on" if CONDITION_LABEL.lower() == "true" else "off"
    partial_path = get_partial_filepath(suffix, session=True)
    checkpoint   = load_checkpoint(partial_path)
    judge        = get_judge_llm()
    scorer       = Faithfulness(llm=judge)
    rows: list[dict] = []
    total = len(qa_pairs)

    for i, qa in enumerate(qa_pairs, 1):
        q          = qa["question"]
        src_paper  = qa.get("source_paper") or qa.get("queried_against", "")
        session_id = qa.get("session_id")
        is_neg     = bool(qa.get("negative", False))
        key        = _checkpoint_key(qa)

        if key in checkpoint:
            cached = checkpoint[key]
            rows.append(cached)
            if is_neg:
                print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] (CACHED/NEG) {q[:45]!r} -> correct={cached.get('negative_correct')}", flush=True)
            else:
                fv = cached.get("faithfulness")
                score_str = f"{fv:.3f}" if fv is not None else "None"
                print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] (CACHED) {q[:45]!r} -> faithfulness={score_str}", flush=True)
            continue

        result = answer_query(q, k=k, session_id=session_id)
        backend = result.get("generation_backend")

        if result["error"] is not None:
            row = {
                "question": q, "source_paper": src_paper, "session_id": session_id,
                "negative": is_neg, "answer": None, "generation_backend": backend, "faithfulness": None,
                "negative_correct": None, "skipped_reason": f"error: {result['error']}",
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] SKIPPED (error): {q[:45]!r} -> {result['error']}", flush=True)
            continue

        answer_text = result["answer"]
        contexts    = [s["content"] for s in result["sources"]]

        # ── NEGATIVE PAIR: binary refusal check, no judge call ────────────
        if is_neg:
            correct = is_refusal(answer_text)
            matched = [m for m in REFUSAL_MARKERS if m in answer_text.lower()]
            row = {
                "question": q, "source_paper": src_paper, "session_id": session_id,
                "negative": True, "answer": answer_text, "generation_backend": backend, "faithfulness": None,
                "negative_correct": correct,
                "refusal_markers_matched": matched,
                "skipped_reason": None,
            }
            rows.append(row); append_checkpoint(partial_path, row)
            icon = "✅" if correct else "❌"
            print(
                f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] NEG {icon} {q[:45]!r} "
                f"-> refusal={correct} [{backend}]  answer={answer_text[:80]!r}",
                flush=True,
            )
            continue

        # ── POSITIVE PAIR ─────────────────────────────────────────────────
        if not contexts:
            row = {
                "question": q, "source_paper": src_paper, "session_id": session_id,
                "negative": False, "answer": answer_text, "generation_backend": backend, "faithfulness": None,
                "negative_correct": None, "skipped_reason": "empty_retrieval_refusal",
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] REFUSAL (no context): {q[:45]!r}", flush=True)
            continue

        try:
            score = await score_faithfulness(scorer, q, answer_text, contexts)
            row = {
                "question": q, "source_paper": src_paper, "session_id": session_id,
                "negative": False, "answer": answer_text, "generation_backend": backend, "faithfulness": float(score),
                "negative_correct": None, "skipped_reason": None,
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] {q[:45]!r} -> faithfulness={score:.3f} [{backend}]", flush=True)
        except Exception as e:
            row = {
                "question": q, "source_paper": src_paper, "session_id": session_id,
                "negative": False, "answer": answer_text, "generation_backend": backend, "faithfulness": None,
                "negative_correct": None, "skipped_reason": f"judge_error: {e}",
            }
            rows.append(row); append_checkpoint(partial_path, row)
            print(f"[{CONDITION_LABEL}] [{i:02d}/{total:02d}] SKIPPED (judge error): {q[:45]!r} -> {e}", flush=True)

    pos_rows     = [r for r in rows if not r.get("negative")]
    neg_rows     = [r for r in rows if r.get("negative")]
    scored       = [r["faithfulness"] for r in pos_rows if r["faithfulness"] is not None]
    mean_faith   = sum(scored) / len(scored) if scored else 0.0
    n_correct    = sum(1 for r in neg_rows if r.get("negative_correct") is True)
    refusal_rate = n_correct / len(neg_rows) if neg_rows else None

    backend_counts = {}
    for r in rows:
        b = r.get("generation_backend")
        if b:
            backend_counts[b] = backend_counts.get(b, 0) + 1

    return {
        "mode": "session",
        "condition_rerank_enabled": CONDITION_LABEL,
        "judge_model": JUDGE_MODEL,
        "n_total":    len(rows),
        "n_positive": len(pos_rows),
        "n_negative": len(neg_rows),
        "n_scored":   len(scored),
        "n_skipped":  len(pos_rows) - len(scored),
        "mean_faithfulness": mean_faith,
        "refusal_rate":      refusal_rate,
        "n_refusal_correct": n_correct,
        "backend_distribution": backend_counts,
        "rows": rows,
    }


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

def main() -> None:
    qa_pairs     = load_qa_pairs(QA_PAIRS_PATH)
    session_mode = _is_session_eval(qa_pairs)
    suffix       = "on" if CONDITION_LABEL.lower() == "true" else "off"

    if session_mode:
        n_pos = sum(1 for q in qa_pairs if not q.get("negative"))
        n_neg = sum(1 for q in qa_pairs if q.get("negative"))
        print(
            f"Session eval mode — {len(qa_pairs)} pairs "
            f"({n_pos} positive / {n_neg} negative)  judge={JUDGE_MODEL}",
            flush=True,
        )
        results  = asyncio.run(run_session_eval(qa_pairs))
        out_path = Path(RESULTS_DIR) / f"session_metrics_rerank_{suffix}.json"
    else:
        print(f"Base-corpus eval mode — {len(qa_pairs)} pairs  judge={JUDGE_MODEL}", flush=True)
        results  = asyncio.run(run_generation_eval(qa_pairs))
        out_path = Path(RESULTS_DIR) / f"generation_metrics_rerank_{suffix}.json"

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*55}", flush=True)
    if session_mode:
        print(f"Session eval complete", flush=True)
        print(f"  Positive pairs scored : {results['n_scored']}/{results['n_positive']}", flush=True)
        print(f"  Mean faithfulness     : {results['mean_faithfulness']:.3f}", flush=True)
        if results["refusal_rate"] is not None:
            print(
                f"  Refusal rate (neg)    : {results['refusal_rate']:.1%}  "
                f"({results['n_refusal_correct']}/{results['n_negative']} correct)",
                flush=True,
            )
    else:
        print(
            f"Mean faithfulness ({results['n_scored']}/{results['n_total']} scored): "
            f"{results['mean_faithfulness']:.3f}",
            flush=True,
        )
    print(f"Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
