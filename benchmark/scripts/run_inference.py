# e:\PaniniEval\Panini-1\benchmark\scripts\run_inference.py
"""Universal inference runner: loads a model once and evaluates multiple dataset files."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def build_adapter(
    adapter_name: str,
    model_id: str,
    revision: str | None,
    deterministic: bool,
    beams: int,
    device: str | None,
    system_prompt: str | None = None,
) -> Any:
    if adapter_name == "panini":
        from adapters.panini import PaniniAdapter
        return PaniniAdapter(deterministic=deterministic, system_prompt=system_prompt)
    if adapter_name == "nllb":
        from adapters.nllb import NLLBAdapter
        return NLLBAdapter(model_id=model_id, revision=revision, beams=beams, device=device)
    if adapter_name == "indictrans2":
        from adapters.indictrans2 import IndicTrans2Adapter
        return IndicTrans2Adapter(model_id=model_id, revision=revision, beams=beams, device=device)
    raise ValueError(f"Unknown adapter: {adapter_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, choices=["panini", "nllb", "indictrans2"])
    parser.add_argument("--name", required=True, help="Run name (used in predictions/<name>/)")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--files", nargs="+", required=True, help="Input JSONL files")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--device", default=None, choices=["cuda", "cpu"])
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--production-sampling", action="store_true", help="Panini-1 production sampling track")
    args = parser.parse_args()

    deterministic = not args.production_sampling
    adapter = build_adapter(args.adapter, args.model_id, args.revision, deterministic, args.beams, args.device, args.system_prompt)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total_segments = 0
    total_failures = 0
    t_start = time.perf_counter()

    for file_str in args.files:
        data_path = Path(file_str)
        rows = [
            json.loads(line)
            for line in data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit:
            rows = rows[: args.limit]
        if not rows:
            continue

        dataset = rows[0]["dataset"]
        split = rows[0]["split"]
        src = rows[0]["source_lang"]
        tgt = rows[0]["target_lang"]

        out_dir = ROOT / "predictions" / args.name / dataset / split
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / data_path.name

        preds_out: list[dict[str, Any]] = []
        bs = max(1, args.batch_size)
        for i in tqdm(range(0, len(rows), bs), desc=f"{args.name} {dataset} {src}->{tgt}"):
            batch_rows = rows[i : i + bs]
            texts = [r["source"] for r in batch_rows]
            try:
                outputs = adapter.translate(texts, src, tgt)
                status = "success"
            except Exception as exc:
                outputs = [{"prediction": "", "latency_ms": None, "error": str(exc)} for _ in batch_rows]
                status = "error"
                total_failures += len(batch_rows)

            for r, o in zip(batch_rows, outputs):
                preds_out.append({
                    "id": r["id"],
                    "model": args.name,
                    "model_id": args.model_id,
                    "model_revision": args.revision,
                    "dataset": dataset,
                    "dataset_revision": r.get("dataset_revision"),
                    "split": split,
                    "source_lang": src,
                    "target_lang": tgt,
                    "source": r["source"],
                    "reference": r["reference"],
                    "prediction": o.get("prediction", ""),
                    "latency_ms": o.get("latency_ms"),
                    "status": status if o.get("prediction", "") else ("empty" if status == "success" else "error"),
                })
            total_segments += len(batch_rows)

        with out_file.open("w", encoding="utf-8", newline="\n") as f:
            for item in preds_out:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    elapsed_s = time.perf_counter() - t_start
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    manifest = {
        "run_name": args.name,
        "adapter": args.adapter,
        "model_id": args.model_id,
        "model_revision": args.revision,
        "deterministic": deterministic,
        "beams": args.beams,
        "batch_size": args.batch_size,
        "total_segments": total_segments,
        "total_failures": total_failures,
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_gb": peak_vram_gb,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "platform": platform.platform(),
    }
    manifest_path = ROOT / "manifests" / f"run_{args.name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed {args.name}: {total_segments} segments in {elapsed_s:.1f}s (peak VRAM {peak_vram_gb} GB)")


if __name__ == "__main__":
    main()
