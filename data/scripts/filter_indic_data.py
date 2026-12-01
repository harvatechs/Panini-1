#!/usr/bin/env python3
"""Filter TransRubric FLORES-200 datasets to Indian languages + English and build SFT splits.

Only retains pairs where both source and target belong to {Indian languages, English}
and at least one side is an Indian language.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# Chinese names as stored in TransRubric FLORES-200 files -> (ISO code, English name)
INDIC_LANGUAGES_ZH: dict[str, tuple[str, str]] = {
    "印地语": ("hi", "Hindi"),
    "孟加拉语": ("bn", "Bengali"),
    "泰米尔语": ("ta", "Tamil"),
    "泰卢固语": ("te", "Telugu"),
    "马拉地语": ("mr", "Marathi"),
    "古吉拉特语": ("gu", "Gujarati"),
    "乌尔都语": ("ur", "Urdu"),
    "旁遮普语": ("pa", "Punjabi"),
    "卡纳达语": ("kn", "Kannada"),
    "马拉雅拉姆语": ("ml", "Malayalam"),
    "奥里亚语": ("or", "Odia"),
    "阿萨姆语": ("as", "Assamese"),
    "信德语": ("sd", "Sindhi"),
    "梵语": ("sa", "Sanskrit"),
}

ENGLISH_ZH = "英语"
ALLOWED_ZH = set(INDIC_LANGUAGES_ZH.keys()) | {ENGLISH_ZH}


def zh_to_en_name(zh_name: str) -> str:
    if zh_name == ENGLISH_ZH:
        return "English"
    return INDIC_LANGUAGES_ZH[zh_name][1]


def is_indic_pair(src: str, tgt: str) -> bool:
    if src not in ALLOWED_ZH or tgt not in ALLOWED_ZH:
        return False
    if src == tgt:
        return False
    # At least one side must be an Indian language
    return (src in INDIC_LANGUAGES_ZH) or (tgt in INDIC_LANGUAGES_ZH)


def filter_file(src_path: Path, out_eval_path: Path, sft_records: list[dict]) -> tuple[int, int]:
    kept = 0
    total = 0
    with src_path.open("r", encoding="utf-8") as fin, out_eval_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            rec = json.loads(line)
            src_lang = rec.get("source_language", "")
            tgt_lang = rec.get("target_language", "")
            if not is_indic_pair(src_lang, tgt_lang):
                continue

            kept += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ref = rec.get("reference")
            src_text = rec.get("source_text")
            if isinstance(ref, str) and ref.strip() and isinstance(src_text, str) and src_text.strip():
                tgt_en = zh_to_en_name(tgt_lang)
                prompt = (
                    f"Translate the following text into {tgt_en}. "
                    "Note that you should only output the translated result without any additional explanation:\n\n"
                    f"{src_text.strip()}"
                )
                sft_records.append(
                    {
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": ref.strip()},
                        ]
                    }
                )
    return total, kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Panini-1 TransRubric datasets to Indian languages.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(r"C:\Users\zoltr\.gemini\antigravity\brain\5046e8f6-08b2-4a7e-97a7-5a789a69053c\scratch\Panini-1\TransRubric\testsets"),
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    eval_dir = args.project_dir / "data" / "eval"
    train_dir = args.project_dir / "data" / "train"
    eval_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    sft_records: list[dict] = []

    targets = [
        ("flores200_33langs_rubric.jsonl", "indic_flores_33langs_rubric.jsonl"),
        ("flores200_low_resource_rubric.jsonl", "indic_flores_low_resource_rubric.jsonl"),
    ]

    for src_name, out_name in targets:
        src_path = args.source_dir / src_name
        if not src_path.exists():
            print(f"[SKIP] {src_path} not found")
            continue
        out_path = eval_dir / out_name
        total, kept = filter_file(src_path, out_path, sft_records)
        print(f"{src_name}: kept {kept:,} / {total:,} Indic records -> {out_path.name}")

    rng = random.Random(args.seed)
    rng.shuffle(sft_records)
    val_size = max(1, int(len(sft_records) * args.val_ratio)) if sft_records else 0
    val_split = sft_records[:val_size]
    train_split = sft_records[val_size:]

    train_path = train_dir / "indic_sft_train.jsonl"
    val_path = train_dir / "indic_sft_val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_split:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for row in val_split:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"SFT train: {len(train_split):,} -> {train_path}")
    print(f"SFT val:   {len(val_split):,} -> {val_path}")


if __name__ == "__main__":
    main()
