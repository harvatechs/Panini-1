# e:\PaniniEval\Panini-1\benchmark\scripts\benchmark_efficiency.py
"""Measure latency (P50/P95/P99), throughput (source chars/s), peak VRAM, and RAM."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.indictrans2 import IndicTrans2Adapter  # noqa: E402
from adapters.nllb import NLLBAdapter  # noqa: E402
from adapters.panini import PaniniAdapter  # noqa: E402

SAMPLE_PROMPTS = [
    "Digital public infrastructure in India has transformed instant payments.",
    "The Indian government announced a new education policy for higher secondary schools.",
    "Heavy monsoon rains across coastal Karnataka caused minor delays in railway services yesterday.",
    "Researchers at the institute published a reproducible evaluation suite covering fourteen Indian languages.",
    "Please ensure that all financial records for the fiscal year are submitted before 31 March.",
]


def measure_model(name: str, precision: str, loader_fn: Any, n_warmup: int = 3, n_runs: int = 20) -> dict[str, Any]:
    proc = psutil.Process()
    ram_before = proc.memory_info().rss / (1024**3)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    adapter = loader_fn()
    cold_start_s = time.perf_counter() - t_load0

    for i in range(n_warmup):
        adapter.translate([SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)]], "eng_Latn", "hin_Deva")

    latencies_ms: list[float] = []
    total_chars = 0
    t0 = time.perf_counter()
    for i in range(n_runs):
        txt = SAMPLE_PROMPTS[i % len(SAMPLE_PROMPTS)]
        total_chars += len(txt)
        t_req = time.perf_counter()
        adapter.translate([txt], "eng_Latn", "hin_Deva")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t_req) * 1000.0)
    elapsed_s = time.perf_counter() - t0

    ram_after = proc.memory_info().rss / (1024**3)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    arr = np.array(latencies_ms)
    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": name,
        "precision": precision,
        "cold_start_s": round(cold_start_s, 2),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 1),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 1),
        "p99_latency_ms": round(float(np.percentile(arr, 99)), 1),
        "throughput_chars_per_s": round(total_chars / elapsed_s, 1),
        "throughput_reqs_per_s": round(n_runs / elapsed_s, 2),
        "peak_torch_vram_gb": peak_vram_gb,
        "process_ram_delta_gb": round(max(0.0, ram_after - ram_before), 2),
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


def main() -> None:
    rows = [
        measure_model("Panini-1 (1.8B Q4_K_M, Greedy)", "GGUF Q4_K_M (CPU)", lambda: PaniniAdapter(deterministic=True), n_warmup=2, n_runs=10),
        measure_model("NLLB-200 Distilled (600M)", "FP32 (CPU)", lambda: NLLBAdapter("facebook/nllb-200-distilled-600M", beams=1, device="cpu"), n_warmup=2, n_runs=10),
    ]
    out_csv = ROOT / "scores" / "efficiency_benchmark.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
