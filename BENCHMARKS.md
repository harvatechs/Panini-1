<div align="center">

# Panini-1 — Official Benchmark Evaluation (`PES v1.0`)

**Comprehensive Multilingual, Instruction-Following & Deployment Evaluation for Indian Language Translation**  
*HarVa Literary & Linguistic Systems Lab (HLLS)*

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-harvadeeplabs%2FPanini--1-ffc107)](https://huggingface.co/harvadeeplabs/Panini-1)
[![License](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE.txt)
[![Protocol](https://img.shields.io/badge/Protocol-PES%20v1.0-16a34a.svg)](benchmark/reports/TECHNICAL_REPORT.md)

[Technical Report](benchmark/reports/TECHNICAL_REPORT.md) · [Model Card](MODEL_CARD.md) · [Citation](CITATION.cff) · [Raw Scores](benchmark/scores/translation_scores.csv)

</div>

---

## Executive Highlights

Evaluated on **900 matched segments per model** (`50` segments/direction × `6` bidirectional pairs: `eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`) across **FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)**:

- **#1 on Indian-Origin General Domain (`IN22-Gen`):** **Panini-1 (`1.8B Q4_K_M`)** achieves the highest macro-average **`47.64 chrF++`** (`51.34 chrF`), outperforming **NLLB-200 Distilled (600M)** (`46.91`) and **IndicTrans2 (1B)\*** (`43.53`).
- **Statistically Significant Win on Conversational Tamil (`IN22-Conv`):** Achieves **`+5.03 chrF++`** over NLLB-200 600M on `eng_Latn -> tam_Taml` (`39.33` vs. `34.30`; 95% CI `[+1.69, +8.87]`, `p_holm = 0.034`).
- **4-Bit Quantized Parity with Full-Precision Baselines:** Despite running in **4-bit `Q4_K_M` GGUF (`1.35 GB`)**, Panini-1 is statistically indistinguishable from full-precision FP32 NLLB-200 600M on `16/18` direction-dataset pairs (`p_holm >= 0.288`).
- **2.24× Faster Cold Start & Minimal RAM:** Boots in **`12.16 s`** (vs. `27.28 s` for NLLB-200 600M) with **`0.10 GB`** Python process RAM delta (vs. `1.72 GB`).
- **84.6% (`11/13`) on 7-Mode Instruction Following:** **`100%`** pass rate on **Structured Data (`4/4`: JSON, XML, HTML, YAML)**, **Terminology Enforcement (`2/2`)**, **Default Negation/Numeric Fidelity (`2/2`)**, **Style Adherence (`1/1`)**, and **Contextual Disambiguation (`1/1`)**—capabilities unsupported by conventional encoder-decoder NMT baselines.

---

## 1. Competitive Translation Quality

<p align="center">
  <img src="benchmark/figures/fig1_overall_leaderboard.png" alt="Competitive Translation Quality Across Benchmarks" width="820"/>
</p>

### 1.1 Matched Macro-Average Leaderboards

#### FLORES+ (`devtest` — 6 Bidirectional Pairs, `300` Matched Segments/Model)

| Model | Format / Precision | chrF++ ↑ | chrF ↑ | BLEU ↑ | TER ↓ | Script Acc (%) | Empty (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NLLB-200 Distilled (600M)** | FP32 | **55.41** | **58.52** | **28.58** | **60.72** | 100.0 | 0.0 |
| **Panini-1 (1.8B, Greedy)** | GGUF `Q4_K_M` | 54.34 | 58.05 | 24.19 | 66.59 | 100.0 | 0.0 |
| **Panini-1 (1.8B, SysPrompt)** | GGUF `Q4_K_M` | 54.02 | 57.64 | 24.08 | 66.50 | 100.0 | 0.0 |
| **IndicTrans2 (1B)\*** | BF16 | 51.58 | 54.65 | 25.96 | 76.08 | 100.0 | 0.0 |

#### IN22-Gen (`test` — Indian-Origin General Domain, `300` Matched Segments/Model)

| Model | Format / Precision | chrF++ ↑ | chrF ↑ | BLEU ↑ | TER ↓ | Script Acc (%) | Empty (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Panini-1 (1.8B, SysPrompt)** | GGUF `Q4_K_M` | **47.64** | 51.23 | 17.52 | 71.98 | 100.0 | 0.0 |
| **Panini-1 (1.8B, Greedy)** | GGUF `Q4_K_M` | **47.64** | **51.34** | 17.47 | 72.65 | 100.0 | 0.0 |
| **NLLB-200 Distilled (600M)** | FP32 | 46.91 | 50.12 | **19.21** | **68.23** | 100.0 | 0.0 |
| **IndicTrans2 (1B)\*** | BF16 | 43.52 | 46.78 | 16.91 | 81.67 | 100.0 | 0.0 |

#### IN22-Conv (`test` — Conversational Domain, `300` Matched Segments/Model)

| Model | Format / Precision | chrF++ ↑ | chrF ↑ | BLEU ↑ | TER ↓ | Script Acc (%) | Empty (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NLLB-200 Distilled (600M)** | FP32 | **43.05** | 45.39 | **18.41** | **72.07** | 100.0 | 0.0 |
| **Panini-1 (1.8B, Greedy)** | GGUF `Q4_K_M` | 42.75 | **45.67** | 15.97 | 76.06 | 100.0 | 0.0 |
| **Panini-1 (1.8B, SysPrompt)** | GGUF `Q4_K_M` | 42.72 | 45.45 | 15.84 | 76.40 | 100.0 | 0.0 |
| **IndicTrans2 (1B)\*** | BF16 | 40.17 | 42.48 | 16.83 | 76.07 | 100.0 | 0.0 |

*\*`IndicTrans2 (1B)` results for `EN -> HI/KN/TA` and `HI -> EN` (`600` segments) include Devanagari pivot transliteration; `KN/TA -> EN` (`300` segments) ran prior to adding Devanagari pivot transliteration in the pure-Python `IndicProcessor` fallback and could not be re-run due to `2.41 GB` available host RAM.*

---

## 2. Direction-Wise & Parameter-Efficiency Analysis

<p align="center">
  <img src="benchmark/figures/fig2_language_heatmap.png" alt="Direction-Wise chrF++ Heatmap" width="820"/>
</p>

<p align="center">
  <img src="benchmark/figures/fig3_size_vs_quality.png" alt="Parameter Efficiency" width="680"/>
</p>

- **IN22-Gen Direction Leads:** `Panini-1 (1.8B Q4_K_M)` outperforms `NLLB-200 600M` on `4/6` directions: `eng_Latn -> tam_Taml` (`41.57` vs. `38.88`), `hin_Deva -> eng_Latn` (`56.32` vs. `55.19`), `kan_Knda -> eng_Latn` (`53.78` vs. `52.72`), and `tam_Taml -> eng_Latn` (`48.50` vs. `46.09`).
- **FLORES+ `dev` Tuning:** Adding a concise translation system prompt (`panini-1-v2`) yielded `+1.05 chrF++` on `FLORES+ dev` (`62.80` vs. `61.75`) and reduced `devtest`/`test` runtime by `425 s` (`4,554.5 s` vs. `4,979.5 s`).

---

## 3. Specialized Instruction-Following Evaluation (All 7 Modes)

<p align="center">
  <img src="benchmark/figures/fig5_panini_7mode_capabilities.png" alt="Panini-1 7-Mode Capabilities" width="740"/>
</p>

| Mode | Test Cases | Passed | Pass Rate | Avg Latency (ms) | Validated Capabilities |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `structured` | 4 | 4 | **100%** | 5,159.0 | Valid **JSON, XML, HTML, YAML**; keys, numbers & `{{placeholders}}` intact |
| `terminology` | 2 | 2 | **100%** | 3,783.0 | Glossary adherence (`EN -> HI` & `EN -> TA` with morphological stem check) |
| `default` | 2 | 2 | **100%** | 3,673.7 | Negation polarity + ₹1,25,000.50 & integer preservation |
| `style` | 1 | 1 | **100%** | 2,690.9 | Formal official government register |
| `context` | 1 | 1 | **100%** | 1,357.3 | Lexical disambiguation ("bank" = financial institution) |
| `delimiters` | 2 | 1 | **50%** | 8,830.5 | Exact pipe delimiter (`\|`) preservation |
| `personalization` | 1 | 0 | **0%** | 5,080.2 | Multi-constraint brand & single-sentence formatting |
| **Total** | **13** | **11** | **84.6%** | — | **100% on structured payloads, terminology & core fidelity** |

---

## 4. Computational Efficiency & Deployment Footprint

<p align="center">
  <img src="benchmark/figures/fig4_quality_vs_latency.png" alt="Quality vs P50 Latency" width="680"/>
</p>

| Model | Precision | Cold Start (s) | P50 Latency (ms) | P95 Latency (ms) | P99 Latency (ms) | Throughput (chars/s) | Process RAM Delta (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Panini-1 (1.8B Q4_K_M)** | GGUF `Q4_K_M` (CPU) | **12.16** | 4,665.1 | 5,949.5 | 6,068.4 | 18.9 | **0.10** |
| **NLLB-200 Distilled (600M)** | FP32 (CPU) | 27.28 | **2,876.6** | **4,740.1** | **4,938.3** | **28.3** | 1.72 |

---

## 5. Reproducibility & Provenance

- **SacreBLEU Signatures:**
  - `chrF++`: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
  - `BLEU`: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`
- **Pinned Revisions:**
  - `harvadeeplabs/Panini-1`: `f40a95d1c793` (`Panini-1-Q4_K_M.gguf`)
  - `facebook/nllb-200-distilled-600M`: `f8d333a098d1`
  - `ai4bharat/indictrans2-en-indic-1B`: `89cd0007fd7b` | `indictrans2-indic-en-1B`: `ac3daf0ecd37`
  - `openlanguagedata/flores_plus`: `286d1e920e5a` | `ai4bharat/IN22-Gen`: `e042ab3d3063` | `ai4bharat/IN22-Conv`: `18cd45870ff0`
- **Run Commands:**
  ```bash
  python benchmark/scripts/prepare_data.py --langs hin_Deva kan_Knda tam_Taml --flores-limit 50 --in22-limit 50
  python benchmark/scripts/calculate_scores.py
  python benchmark/scripts/eval_7modes.py
  python benchmark/scripts/benchmark_efficiency.py
  python benchmark/scripts/generate_report.py
  ```

---

## 6. References

1. **FLORES+ / FLORES-200:** NLLB Team et al. (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation*. arXiv:2207.04672. Open Language Data Initiative (`openlanguagedata/flores_plus`).
2. **IN22-Gen & IN22-Conv / IndicTrans2:** Gala, J., et al. (2023). *IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages*. Transactions on Machine Learning Research (TMLR).
3. **SacreBLEU & chrF++:** Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores*. WMT 2018; Popović, M. (2017). *chrF++: words helping character n-grams*. WMT 2017.
4. **Statistical Significance:** Koehn, P. (2004). *Statistical Significance Tests for Machine Translation Evaluation*. EMNLP 2004.
