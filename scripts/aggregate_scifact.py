"""
scripts/aggregate_scifact.py

Reads one or more JSONL files produced by evaluate_scifact.py (or evaluate_scifact_batched.py)
and reports per-configuration metrics with bootstrap 95% confidence intervals,
plus the paired delta (rerank minus hybrid) on shared queries.

Each JSONL record represents one query evaluated under one config:
  {
    "query_id": "1",
    "config": "hybrid",
    "retrieved_ids": ["20101846", ...],
    "scores": [0.032, ...],
    "metrics": {
      "recall_at_5": 1.0,
      "recall_at_10": 1.0,
      "mrr": 1.0,
      "ndcg_at_5": 1.0,
      "ndcg_at_10": 1.0
    }
  }

Usage
-----
python scripts/aggregate_scifact.py eval_results/scifact_eval_seed42.jsonl
python scripts/aggregate_scifact.py eval_results/*.jsonl --n-boot 2000
"""

import argparse
import glob
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

METRIC_KEYS = ["recall_at_5", "recall_at_10", "mrr", "ndcg_at_5", "ndcg_at_10"]
METRIC_LABELS = {
    "recall_at_5":  "Recall@5",
    "recall_at_10": "Recall@10",
    "mrr":          "MRR",
    "ndcg_at_5":    "nDCG@5",
    "ndcg_at_10":   "nDCG@10",
}

CONFIG_ORDER = [
    ("dense",         "1. Dense-only"),
    ("sparse",        "2. Sparse-only"),
    ("hybrid",        "3. Hybrid (RRF)"),
    ("hybrid_rerank", "4. Hybrid + Reranker"),
]


def bootstrap_ci(values: list[float], n_boot: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    """Return (lower, upper) bootstrap percentile CI for the mean."""
    if len(values) < 2:
        m = values[0] if values else 0.0
        return m, m
    rng = random.Random(0)
    boot_means = []
    n = len(values)
    for _ in range(n_boot):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo = int((1 - ci) / 2 * n_boot)
    hi = int((1 + ci) / 2 * n_boot) - 1
    return boot_means[lo], boot_means[hi]


def load_jsonl_records(paths: list[Path]) -> list[dict]:
    records = []
    for p in paths:
        if not p.exists():
            print(f"[WARNING] File not found: {p}", file=sys.stderr)
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    records.append(rec)
                except json.JSONDecodeError:
                    continue
    return records


def extract_data(records: list[dict]):
    """
    Returns:
      data: {config: {metric_key: {qid: val}}}
    """
    data = {}
    for rec in records:
        qid = str(rec.get("query_id"))
        cfg = rec.get("config")
        # Format 1: flat per-line record
        metrics = rec.get("metrics")
        if metrics and isinstance(metrics, dict):
            bucket = data.setdefault(cfg, {k: {} for k in METRIC_KEYS})
            for mk in METRIC_KEYS:
                if mk in metrics and metrics[mk] is not None:
                    bucket[mk][qid] = float(metrics[mk])
            continue

        # Format 2: nested config dicts (e.g. {dense: {recall_at_5: ...}})
        for c_key in ("dense", "sparse", "hybrid", "hybrid_rerank"):
            sub = rec.get(c_key)
            if isinstance(sub, dict):
                bucket = data.setdefault(c_key, {k: {} for k in METRIC_KEYS})
                for mk in METRIC_KEYS:
                    if mk in sub and sub[mk] is not None:
                        bucket[mk][qid] = float(sub[mk])
    return data


def format_table(data: dict, n_boot: int = 1000) -> str:
    lines = [
        "=" * 105,
        f"{'Configuration':<25} {'N':>5}  {'Recall@5 [95% CI]':>22}  {'Recall@10 [95% CI]':>22}  {'MRR [95% CI]':>20}  {'nDCG@5 [95% CI]':>20}  {'nDCG@10 [95% CI]':>20}",
        "-" * 105,
    ]

    for cfg_key, cfg_label in CONFIG_ORDER:
        if cfg_key not in data:
            continue
        metrics_dict = data[cfg_key]
        n_q = len(metrics_dict["recall_at_5"])
        cells = []
        for mk in METRIC_KEYS:
            vals = list(metrics_dict[mk].values())
            if not vals:
                cells.append(f"{'N/A':>20}")
            else:
                mean_val = sum(vals) / len(vals)
                lo, hi = bootstrap_ci(vals, n_boot=n_boot)
                cells.append(f"{mean_val:6.4f} [{lo:6.4f}, {hi:6.4f}]")
        lines.append(f"{cfg_label:<25} {n_q:>5}  " + "  ".join(cells))

    lines.append("=" * 105)
    return "\n".join(lines)


def format_paired_delta(data: dict, n_boot: int = 1000) -> str:
    if "hybrid" not in data or "hybrid_rerank" not in data:
        return ""

    h_data = data["hybrid"]
    r_data = data["hybrid_rerank"]

    shared_qids = sorted(set(h_data["recall_at_5"].keys()) & set(r_data["recall_at_5"].keys()))
    if not shared_qids:
        return "\nNo shared queries between hybrid and hybrid_rerank for paired delta."

    lines = [
        "",
        f"Paired Delta: Hybrid+Reranker vs Hybrid (on {len(shared_qids)} shared queries)",
        "-" * 95,
        f"{'Metric':<12} {'Hybrid':>10} {'Rerank':>10} {'Delta':>10} {'95% Bootstrap CI':>22}  {'Improved':>9} {'Hurt':>6} {'Tied':>6}",
        "-" * 95,
    ]

    for mk in METRIC_KEYS:
        h_vals = [h_data[mk][q] for q in shared_qids]
        r_vals = [r_data[mk][q] for q in shared_qids]
        deltas = [r - h for r, h in zip(r_vals, h_vals)]
        h_mean = sum(h_vals) / len(h_vals)
        r_mean = sum(r_vals) / len(r_vals)
        d_mean = sum(deltas) / len(deltas)
        lo, hi = bootstrap_ci(deltas, n_boot=n_boot)
        sign = "+" if d_mean >= 0 else ""
        n_improved = sum(1 for d in deltas if d > 1e-6)
        n_hurt = sum(1 for d in deltas if d < -1e-6)
        n_tied = sum(1 for d in deltas if abs(d) <= 1e-6)
        lines.append(f"{METRIC_LABELS[mk]:<12} {h_mean:10.4f} {r_mean:10.4f} {sign}{d_mean:9.4f}  [{lo:7.4f}, {hi:7.4f}]  {n_improved:9d} {n_hurt:6d} {n_tied:6d}")

    lines.append("-" * 95)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate SciFact evaluation results with bootstrap CIs.")
    parser.add_argument("paths", nargs="+", help="Paths or globs of JSONL result files.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Number of bootstrap samples (default: 1000).")
    args = parser.parse_args()

    all_paths = []
    for p_str in args.paths:
        matched = [Path(p) for p in glob.glob(p_str)]
        if matched:
            all_paths.extend(matched)
        else:
            all_paths.append(Path(p_str))

    records = load_jsonl_records(all_paths)
    if not records:
        print("No evaluation records found.")
        sys.exit(1)

    data = extract_data(records)
    print(format_table(data, n_boot=args.n_boot))
    delta_str = format_paired_delta(data, n_boot=args.n_boot)
    if delta_str:
        print(delta_str)


if __name__ == "__main__":
    main()
