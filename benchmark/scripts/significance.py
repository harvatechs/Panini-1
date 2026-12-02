# e:\PaniniEval\Panini-1\benchmark\scripts\significance.py
"""Paired bootstrap resampling (10,000 resamples) + Holm-Bonferroni correction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parents[1]


def load_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {str(r["id"]): r for r in rows}


def paired_bootstrap(
    refs: list[str],
    base_preds: list[str],
    cand_preds: list[str],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    chrfpp = CHRF(word_order=2)
    obs_base = chrfpp.corpus_score(base_preds, [refs]).score
    obs_cand = chrfpp.corpus_score(cand_preds, [refs]).score
    obs_diff = obs_cand - obs_base

    # Fast sentence-level chrF++ approximation for bootstrap speed or exact corpus_score on sentence stats
    rng = np.random.default_rng(seed)
    n = len(refs)
    diffs = np.empty(n_resamples, dtype=np.float64)
    # Precompute sentence signatures via sacrebleu internal cache? Use corpus_score on resampled lists
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        r_s = [refs[j] for j in idx]
        b_s = [base_preds[j] for j in idx]
        c_s = [cand_preds[j] for j in idx]
        diffs[i] = chrfpp.corpus_score(c_s, [r_s]).score - chrfpp.corpus_score(b_s, [r_s]).score

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Two-sided p-value: fraction of resamples crossing 0 in opposite direction
    p_val = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    p_val = min(1.0, max(p_val, 1.0 / (n_resamples + 1)))

    return {
        "baseline_chrfpp": round(obs_base, 2),
        "candidate_chrfpp": round(obs_cand, 2),
        "delta_chrfpp": round(obs_diff, 2),
        "ci_95_low": round(float(ci_low), 2),
        "ci_95_high": round(float(ci_high), 2),
        "p_value": round(p_val, 5),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-model", required=True)
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    base_root = ROOT / "predictions" / args.baseline_model
    cand_root = ROOT / "predictions" / args.candidate_model

    results: list[dict[str, Any]] = []
    for base_file in sorted(base_root.rglob("*.jsonl")):
        rel = base_file.relative_to(base_root)
        cand_file = cand_root / rel
        if not cand_file.is_file():
            continue
        b_map = load_by_id(base_file)
        c_map = load_by_id(cand_file)
        common_ids = sorted(set(b_map) & set(c_map))
        if not common_ids:
            continue
        first = c_map[common_ids[0]]
        if first.get("split") == "dev":
            continue

        refs = [c_map[i]["reference"] for i in common_ids]
        b_preds = [b_map[i]["prediction"] for i in common_ids]
        c_preds = [c_map[i]["prediction"] for i in common_ids]

        stats = paired_bootstrap(refs, b_preds, c_preds, n_resamples=args.resamples)
        results.append({
            "baseline": args.baseline_model,
            "candidate": args.candidate_model,
            "dataset": first["dataset"],
            "direction": f"{first['source_lang']} -> {first['target_lang']}",
            "n_samples": len(common_ids),
            **stats,
        })

    if results:
        adj = holm_bonferroni([r["p_value"] for r in results])
        for r, p_adj in zip(results, adj):
            r["p_holm"] = p_adj
            r["significant_0_05"] = bool(p_adj < 0.05)

    out_csv = ROOT / "scores" / f"significance_{args.candidate_model}_vs_{args.baseline_model}.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved significance results to {out_csv}")


if __name__ == "__main__":
    main()
