# e:\PaniniEval\Panini-1\benchmark\scripts\prepare_data.py
"""Download and freeze canonical FLORES+, IN22-Gen, and IN22-Conv datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import get_dataset_config_names, load_dataset
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MANIFESTS_DIR = ROOT / "manifests"

FLORES_LANGS = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "kn": "kan_Knda",
    "ta": "tam_Taml",
    "bn": "ben_Beng",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "ur": "urd_Arab",
    "pa": "pan_Guru",
    "ml": "mal_Mlym",
    "or": "ory_Orya",
    "as": "asm_Beng",
    "sd": "snd_Arab",
    "sa": "san_Deva",
}

DEFAULT_CORE_INDIC = ["hin_Deva", "kan_Knda", "tam_Taml"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return sha256_file(path)


def prepare_flores_plus(
    api: HfApi,
    indic_langs: list[str],
    splits: list[str],
    limit: int | None,
) -> dict[str, Any]:
    repo_id = "openlanguagedata/flores_plus"
    rev = api.dataset_info(repo_id).sha
    manifest: dict[str, Any] = {"dataset": repo_id, "revision": rev, "files": {}}

    for split in splits:
        en_ds = load_dataset(repo_id, "eng_Latn", split=split, revision=rev)
        en_by_id = {str(r["id"]): r for r in en_ds}
        if len(en_by_id) != len(en_ds):
            raise ValueError(f"Duplicate IDs in eng_Latn {split}")

        for tgt in indic_langs:
            tgt_ds = load_dataset(repo_id, tgt, split=split, revision=rev)
            tgt_by_id = {str(r["id"]): r for r in tgt_ds}
            if len(tgt_by_id) != len(tgt_ds):
                raise ValueError(f"Duplicate IDs in {tgt} {split}")

            common_ids = sorted(set(en_by_id) & set(tgt_by_id), key=lambda x: int(x) if x.isdigit() else x)
            if limit:
                common_ids = common_ids[:limit]

            en_to_indic = []
            indic_to_en = []
            for sid in common_ids:
                en_text = en_by_id[sid]["text"]
                tgt_text = tgt_by_id[sid]["text"]
                meta = {
                    "domain": en_by_id[sid].get("domain"),
                    "topic": en_by_id[sid].get("topic"),
                }
                en_to_indic.append({
                    "id": sid,
                    "dataset": "flores_plus",
                    "dataset_revision": rev,
                    "split": split,
                    "source_lang": "eng_Latn",
                    "target_lang": tgt,
                    "source": en_text,
                    "reference": tgt_text,
                    **meta,
                })
                indic_to_en.append({
                    "id": sid,
                    "dataset": "flores_plus",
                    "dataset_revision": rev,
                    "split": split,
                    "source_lang": tgt,
                    "target_lang": "eng_Latn",
                    "source": tgt_text,
                    "reference": en_text,
                    **meta,
                })

            p1 = DATA_DIR / "flores_plus" / split / f"eng_Latn__{tgt}.jsonl"
            p2 = DATA_DIR / "flores_plus" / split / f"{tgt}__eng_Latn.jsonl"
            manifest["files"][str(p1.relative_to(ROOT))] = {"count": len(en_to_indic), "sha256": write_jsonl(p1, en_to_indic)}
            manifest["files"][str(p2.relative_to(ROOT))] = {"count": len(indic_to_en), "sha256": write_jsonl(p2, indic_to_en)}
            print(f"[flores_plus/{split}] eng_Latn <-> {tgt}: {len(en_to_indic)} pairs")

    return manifest


def prepare_in22(
    api: HfApi,
    repo_id: str,
    dataset_key: str,
    indic_langs: list[str],
    limit: int | None,
) -> dict[str, Any]:
    rev = api.dataset_info(repo_id).sha
    configs = get_dataset_config_names(repo_id)
    print(f"[{dataset_key}] revision={rev[:12]} configs={configs}")

    # IN22-Gen / IN22-Conv typically expose 'default' or per-pair configs with columns per language
    cfg = "default" if "default" in configs else configs[0]
    ds_dict = load_dataset(repo_id, cfg, revision=rev)
    split_name = "test" if "test" in ds_dict else list(ds_dict.keys())[0]
    ds = ds_dict[split_name]
    cols = set(ds.column_names)

    manifest: dict[str, Any] = {
        "dataset": repo_id,
        "revision": rev,
        "split": split_name,
        "columns": sorted(cols),
        "files": {},
    }

    if "eng_Latn" not in cols:
        raise RuntimeError(f"Expected 'eng_Latn' column in {repo_id}, found {sorted(cols)}")

    for tgt in indic_langs:
        if tgt not in cols:
            print(f"[{dataset_key}] skipping {tgt} (not in columns)")
            continue
        en_to_indic = []
        indic_to_en = []
        rows = ds if limit is None else ds.select(range(min(limit, len(ds))))
        for idx, row in enumerate(rows):
            sid = str(row.get("id", idx))
            en_text = row["eng_Latn"]
            tgt_text = row[tgt]
            if not en_text or not tgt_text:
                continue
            domain = row.get("domain", None)
            en_to_indic.append({
                "id": sid,
                "dataset": dataset_key,
                "dataset_revision": rev,
                "split": split_name,
                "source_lang": "eng_Latn",
                "target_lang": tgt,
                "source": en_text,
                "reference": tgt_text,
                "domain": domain,
            })
            indic_to_en.append({
                "id": sid,
                "dataset": dataset_key,
                "dataset_revision": rev,
                "split": split_name,
                "source_lang": tgt,
                "target_lang": "eng_Latn",
                "source": tgt_text,
                "reference": en_text,
                "domain": domain,
            })

        p1 = DATA_DIR / dataset_key / split_name / f"eng_Latn__{tgt}.jsonl"
        p2 = DATA_DIR / dataset_key / split_name / f"{tgt}__eng_Latn.jsonl"
        manifest["files"][str(p1.relative_to(ROOT))] = {"count": len(en_to_indic), "sha256": write_jsonl(p1, en_to_indic)}
        manifest["files"][str(p2.relative_to(ROOT))] = {"count": len(indic_to_en), "sha256": write_jsonl(p2, indic_to_en)}
        print(f"[{dataset_key}/{split_name}] eng_Latn <-> {tgt}: {len(en_to_indic)} pairs")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", nargs="+", default=DEFAULT_CORE_INDIC, help="FLORES codes (e.g., hin_Deva kan_Knda tam_Taml)")
    parser.add_argument("--flores-limit", type=int, default=100, help="Max samples per direction for FLORES+ (None for all)")
    parser.add_argument("--in22-limit", type=int, default=100, help="Max samples per direction for IN22-Gen/Conv")
    parser.add_argument("--all-flores", action="store_true", help="Do not limit FLORES+ devtest")
    args = parser.parse_args()

    api = HfApi()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)

    flores_limit = None if args.all_flores else args.flores_limit
    manifests = {
        "flores_plus": prepare_flores_plus(api, args.langs, ["dev", "devtest"], flores_limit),
        "in22_gen": prepare_in22(api, "ai4bharat/IN22-Gen", "in22_gen", args.langs, args.in22_limit),
        "in22_conv": prepare_in22(api, "ai4bharat/IN22-Conv", "in22_conv", args.langs, args.in22_limit),
    }

    out_manifest = MANIFESTS_DIR / "dataset_revisions.json"
    out_manifest.write_text(json.dumps(manifests, indent=2), encoding="utf-8")
    print(f"Saved dataset manifest to {out_manifest}")


if __name__ == "__main__":
    main()
