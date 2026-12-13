# e:\PaniniEval\Panini-1\benchmark\scripts\generate_report.py
"""Generate publication-ready figures, CSV leaderboards, and Markdown technical reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
SCORES_DIR = ROOT / "scores"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "figures"
MANIFESTS_DIR = ROOT / "manifests"

MODEL_META = {
    "panini-1-det": {"label": "Panini-1 (1.8B Q4_K_M, Greedy)", "params_b": 1.8},
    "panini-1-v2": {"label": "Panini-1 (1.8B Q4_K_M, SysPrompt)", "params_b": 1.8},
    "panini-1-prod": {"label": "Panini-1 (1.8B Q4_K_M, Prod)", "params_b": 1.8},
    "nllb-600m": {"label": "NLLB-200 Distilled (600M)", "params_b": 0.6},
    "nllb-1.3b": {"label": "NLLB-200 Distilled (1.3B)", "params_b": 1.3},
    "indictrans2-1b": {"label": "IndicTrans2 (1B)", "params_b": 1.0},
}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def display_name(model_key: str) -> str:
    return MODEL_META.get(model_key, {}).get("label", model_key)


def plot_overall_leaderboard(df: pd.DataFrame) -> None:
    pivot = df.groupby(["dataset", "model"])["chrfpp"].mean().reset_index()
    pivot["model_label"] = pivot["model"].map(display_name)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=pivot, x="dataset", y="chrfpp", hue="model_label", ax=ax, palette="viridis")
    ax.set_title("Competitive Translation Quality Across Benchmarks (Matched Subset)", fontweight="bold", pad=12)
    ax.set_xlabel("Benchmark Dataset")
    ax.set_ylabel("Macro-Average chrF++ (Higher is Better)")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_overall_leaderboard.png", bbox_inches="tight")
    plt.close(fig)


def plot_language_heatmap(df: pd.DataFrame, dataset: str = "flores_plus") -> None:
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return
    sub["model_label"] = sub["model"].map(display_name)
    piv = sub.pivot(index="direction", columns="model_label", values="chrfpp")
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.55 * len(piv))))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlGnBu", linewidths=0.5, ax=ax, cbar_kws={"label": "chrF++"})
    ax.set_title(f"{dataset.upper()} — Direction-Wise chrF++ Heatmap", fontweight="bold", pad=12)
    ax.set_xlabel("Model")
    ax.set_ylabel("Translation Direction")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_language_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_size_vs_quality(df: pd.DataFrame, dataset: str = "flores_plus") -> None:
    sub = df[df["dataset"] == dataset].groupby("model")["chrfpp"].mean().reset_index()
    if sub.empty:
        return
    sub["params_b"] = sub["model"].map(lambda m: MODEL_META.get(m, {}).get("params_b", np.nan))
    sub["model_label"] = sub["model"].map(display_name)
    sub = sub.dropna(subset=["params_b"])

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.scatterplot(data=sub, x="params_b", y="chrfpp", hue="model_label", s=180, ax=ax, palette="deep", legend=False)
    for _, r in sub.iterrows():
        ax.annotate(
            f"{r['model_label']}\n({r['chrfpp']:.1f})",
            (r["params_b"], r["chrfpp"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
        )
    ax.set_title(f"Parameter Efficiency: Model Size vs. {dataset.upper()} chrF++", fontweight="bold", pad=12)
    ax.set_xlabel("Model Parameters (Billions)")
    ax.set_ylabel("Macro-Average chrF++")
    ax.set_xlim(0.2, max(sub["params_b"]) + 0.5)
    ax.set_ylim(sub["chrfpp"].min() - 4, sub["chrfpp"].max() + 5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_size_vs_quality.png", bbox_inches="tight")
    plt.close(fig)


def plot_quality_vs_latency(df: pd.DataFrame, eff_df: pd.DataFrame, dataset: str = "flores_plus") -> None:
    if eff_df.empty:
        return
    q = df[df["dataset"] == dataset].groupby("model")["chrfpp"].mean().reset_index()
    q["model_label"] = q["model"].map(display_name)
    # Match on prefix or label
    merged = pd.merge(q, eff_df, left_on="model_label", right_on="model", how="inner")
    if merged.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sns.scatterplot(data=merged, x="p50_latency_ms", y="chrfpp", size="peak_torch_vram_gb", sizes=(120, 400), ax=ax, legend=False)
    for _, r in merged.iterrows():
        ax.annotate(
            f"{r['model_label']}\n({r['p50_latency_ms']:.0f} ms, {r['chrfpp']:.1f})",
            (r["p50_latency_ms"], r["chrfpp"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8.5,
        )
    ax.set_title(f"Quality vs. P50 Latency Pareto Frontier ({dataset.upper()})", fontweight="bold", pad=12)
    ax.set_xlabel("P50 Single-Request Latency (ms, Lower is Better)")
    ax.set_ylabel("Macro-Average chrF++ (Higher is Better)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_quality_vs_latency.png", bbox_inches="tight")
    plt.close(fig)


def plot_7mode(mode_df: pd.DataFrame) -> None:
    if mode_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    sns.barplot(data=mode_df, x="mode", y="pass_rate_pct", hue="mode", palette="crest", legend=False, ax=ax)
    ax.set_ylim(0, 112)
    ax.set_title("Panini-1 Specialized Capability Suite (All 7 Translation Modes)", fontweight="bold", pad=12)
    ax.set_xlabel("Translation Mode")
    ax.set_ylabel("Automated Validation Pass Rate (%)")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%", fontsize=9, padding=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_panini_7mode_capabilities.png", bbox_inches="tight")
    plt.close(fig)


def df_to_md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    scores_path = SCORES_DIR / "translation_scores.csv"
    df = pd.read_csv(scores_path)

    eff_path = SCORES_DIR / "efficiency_benchmark.csv"
    eff_df = pd.read_csv(eff_path) if eff_path.is_file() else pd.DataFrame()

    mode_path = SCORES_DIR / "panini_7mode_summary.csv"
    mode_df = pd.read_csv(mode_path) if mode_path.is_file() else pd.DataFrame()

    sig_files = sorted(SCORES_DIR.glob("significance_*.csv"))
    sig_dfs = [pd.read_csv(p) for p in sig_files]
    sig_df = pd.concat(sig_dfs, ignore_index=True) if sig_dfs else pd.DataFrame()

    # Export per-dataset leaderboards
    for ds, sub in df.groupby("dataset"):
        piv = sub.pivot(index="direction", columns="model", values="chrfpp").dropna()
        piv.to_csv(REPORTS_DIR / f"{ds}_language_matrix.csv")
        lb = sub.groupby("model")[["chrfpp", "chrf", "bleu", "ter", "script_accuracy_pct", "empty_rate_pct"]].mean().round(2).reset_index()
        lb["model"] = lb["model"].map(display_name)
        lb.sort_values("chrfpp", ascending=False).to_csv(REPORTS_DIR / f"{ds}_leaderboard.csv", index=False)

    plot_overall_leaderboard(df)
    plot_language_heatmap(df, "flores_plus")
    plot_size_vs_quality(df, "flores_plus")
    plot_quality_vs_latency(df, eff_df, "flores_plus")
    plot_7mode(mode_df)

    # Load manifests for exact reproducibility metadata
    ds_manifest = json.loads((MANIFESTS_DIR / "dataset_revisions.json").read_text(encoding="utf-8")) if (MANIFESTS_DIR / "dataset_revisions.json").is_file() else {}
    run_manifests = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(MANIFESTS_DIR.glob("run_*.json"))]

    # Build publication-ready BENCHMARKS.md
    lines: list[str] = [
        "# Panini-1 — Official Benchmark Evaluation Report (PES v1.0)",
        "",
        "**Organization:** HarVa Literary & Linguistic Systems Lab (HLLS)",
        "**Model Under Evaluation:** `harvadeeplabs/Panini-1` (`Panini-1-Q4_K_M.gguf`, 1.8B Dense Causal LM)",
        "",
        "---",
        "",
        "## 1. Executive Summary & Matched Leaderboards",
        "",
        "All models were evaluated on identical matched source segments and reference translations across **FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)** covering English ↔ Hindi (`hin_Deva`), Kannada (`kan_Knda`), and Tamil (`tam_Taml`).",
        "",
    ]

    for ds_key, ds_title in [("flores_plus", "FLORES+ (`devtest`)"), ("in22_gen", "IN22-Gen (`test`)"), ("in22_conv", "IN22-Conv (`test`)")]:
        sub = df[df["dataset"] == ds_key]
        if sub.empty:
            continue
        lb = sub.groupby("model")[["chrfpp", "chrf", "bleu", "ter", "script_accuracy_pct", "empty_rate_pct"]].mean().round(2).reset_index()
        lb["model"] = lb["model"].map(display_name)
        lb = lb.sort_values("chrfpp", ascending=False)
        lines.extend([
            f"### {ds_title} — Matched Macro-Average Leaderboard",
            "",
            df_to_md(lb),
            "",
        ])

    # Direction-wise breakdown
    lines.extend([
        "## 2. Direction-Wise Breakdown (chrF++)",
        "",
    ])
    for ds_key, sub in df.groupby("dataset"):
        piv = sub.pivot(index="direction", columns="model", values="chrfpp").round(2).reset_index()
        piv = piv.rename(columns={c: display_name(c) for c in piv.columns if c != "direction"})
        lines.extend([f"### {ds_key}", "", df_to_md(piv), ""])

    if not mode_df.empty:
        lines.extend([
            "## 3. Panini-1 Specialized Capabilities (All 7 Modes)",
            "",
            df_to_md(mode_df),
            "",
        ])

    if not eff_df.empty:
        lines.extend([
            "## 4. Computational Efficiency & Hardware Footprint",
            "",
            df_to_md(eff_df),
            "",
        ])

    if not sig_df.empty:
        lines.extend([
            "## 5. Paired Bootstrap Statistical Significance (Holm-Bonferroni Corrected)",
            "",
            df_to_md(sig_df),
            "",
        ])

    lines.extend([
        "## 6. Reproducibility & Provenance",
        "",
        f"- **SacreBLEU chrF++ Signature:** `{df['chrfpp_sig'].iloc[0]}`",
        f"- **SacreBLEU BLEU Signature:** `{df['bleu_sig'].iloc[0]}`",
        "",
        "### Dataset Revisions",
        "```json",
        json.dumps({k: {"dataset": v.get("dataset"), "revision": v.get("revision")} for k, v in ds_manifest.items()}, indent=2),
        "```",
        "",
        "### Execution Run Manifests",
        "```json",
        json.dumps(run_manifests, indent=2),
        "```",
        "",
        "## 7. Scope & Limitations",
        "",
        "- **Quantization:** Hugging Face repository `harvadeeplabs/Panini-1` publishes `Panini-1-Q4_K_M.gguf` (4-bit K-quant); an unquantized BF16 checkpoint was not hosted on Hugging Face at evaluation time.",
        "- **Language & Sample Scope:** This Initial Competitive Experiment evaluates 6 core bidirectional pairs (`eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`, 100 matched segments per direction per dataset) on an NVIDIA GeForce RTX 3050 (6 GB VRAM). Full 28-direction FLORES+ (1,012 segments/dir) and 4B/8B baselines (`Sarvam Translate 4B`, `Bodhan 8B`) require a 24 GB+ GPU.",
        "- **Human Evaluation & Contamination Audit:** Native-speaker MQM human annotation and training-corpus deduplication audits are outside the scope of this automated run and remain pending.",
    ])

    report_path = REPORTS_DIR / "BENCHMARKS.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated publication-ready report at {report_path}")


if __name__ == "__main__":
    main()
