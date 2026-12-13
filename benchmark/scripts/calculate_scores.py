# e:\PaniniEval\Panini-1\benchmark\scripts\calculate_scores.py
"""Score all prediction JSONLs using SacreBLEU (chrF++, chrF, BLEU, TER) + script/number fidelity."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF, TER

ROOT = Path(__file__).resolve().parents[1]

SCRIPT_RANGES = {
    "eng_Latn": (0x0041, 0x007A),
    "hin_Deva": (0x0900, 0x097F),
    "kan_Knda": (0x0C80, 0x0CFF),
    "tam_Taml": (0x0B80, 0x0BFF),
    "ben_Beng": (0x0980, 0x09FF),
    "tel_Telu": (0x0C00, 0x0C7F),
    "mar_Deva": (0x0900, 0x097F),
    "guj_Gujr": (0x0A80, 0x0AFF),
    "urd_Arab": (0x0600, 0x06FF),
    "pan_Guru": (0x0A00, 0x0A7F),
    "mal_Mlym": (0x0D00, 0x0D7F),
    "ory_Orya": (0x0B00, 0x0B7F),
}


def has_target_script(text: str, tgt_lang: str) -> bool:
    if not text.strip():
        return False
    rng = SCRIPT_RANGES.get(tgt_lang)
    if not rng:
        return True
    lo, hi = rng
    return any(lo <= ord(ch) <= hi for ch in text)


def number_preserved(src: str, pred: str) -> bool | None:
    nums = re.findall(r"\d+(?:[.,]\d+)*", src)
    if not nums:
        return None
    return all(n in pred for n in nums)


def main() -> None:
    chrfpp = CHRF(word_order=2)
    chrf = CHRF(word_order=0)
    bleu = BLEU(tokenize="13a")
    ter = TER()

    rows_summary: list[dict[str, Any]] = []
    for pred_file in sorted((ROOT / "predictions").rglob("*.jsonl")):
        records = [
            json.loads(line)
            for line in pred_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records:
            continue
        first = records[0]
        if first.get("split") == "dev":
            continue

        preds = [r.get("prediction", "") for r in records]
        refs = [r["reference"] for r in records]
        srcs = [r["source"] for r in records]
        tgt = first["target_lang"]

        empty_count = sum(1 for p in preds if not p.strip())
        script_ok = sum(1 for p in preds if has_target_script(p, tgt))
        num_checks = [number_preserved(s, p) for s, p in zip(srcs, preds)]
        num_applicable = [x for x in num_checks if x is not None]
        num_rate = (sum(num_applicable) / len(num_applicable) * 100.0) if num_applicable else None

        latencies = [r["latency_ms"] for r in records if isinstance(r.get("latency_ms"), (int, float))]
        avg_lat = sum(latencies) / len(latencies) if latencies else None

        s_chrfpp = chrfpp.corpus_score(preds, [refs])
        s_chrf = chrf.corpus_score(preds, [refs])
        s_bleu = bleu.corpus_score(preds, [refs])
        s_ter = ter.corpus_score(preds, [refs])

        rows_summary.append({
            "model": first["model"],
            "model_id": first["model_id"],
            "dataset": first["dataset"],
            "split": first["split"],
            "source_lang": first["source_lang"],
            "target_lang": tgt,
            "direction": f"{first['source_lang']} -> {tgt}",
            "n_samples": len(records),
            "chrfpp": round(s_chrfpp.score, 2),
            "chrf": round(s_chrf.score, 2),
            "bleu": round(s_bleu.score, 2),
            "ter": round(s_ter.score, 2),
            "script_accuracy_pct": round(script_ok / len(records) * 100.0, 2),
            "number_preservation_pct": round(num_rate, 2) if num_rate is not None else None,
            "empty_rate_pct": round(empty_count / len(records) * 100.0, 2),
            "avg_latency_ms": round(avg_lat, 2) if avg_lat is not None else None,
            "chrfpp_sig": str(chrfpp.get_signature()),
            "bleu_sig": str(bleu.get_signature()),
        })

    out_csv = ROOT / "scores" / "translation_scores.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows_summary)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"Saved {len(df)} score rows to {out_csv}")
    if not df.empty:
        print(df.groupby(["dataset", "model"])[["chrfpp", "bleu", "ter"]].mean().round(2))


if __name__ == "__main__":
    main()
