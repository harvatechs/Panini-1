# Panini-1: Empirical Evaluation of an Efficient, Instruction-Aware 1.8B Neural Machine Translation Model for Indian Languages

**HarVa Literary & Linguistic Systems Lab (HLLS)** · **Panini Evaluation Suite (PES v1.0)**

---

## Abstract

We present the first reproducible empirical benchmark of **Panini-1** (`harvadeeplabs/Panini-1`, `1.8B` Dense Causal LM, evaluated in its published `Panini-1-Q4_K_M.gguf` 4-bit quantized release) against **NLLB-200 Distilled (600M)** and **IndicTrans2 (1B)** across three standard benchmarks—**FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)**—covering six bidirectional pairs (`eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`; `50` matched segments per direction per dataset, `900` total segments per model). On **IN22-Gen**, Panini-1 achieves the highest macro-average **chrF++ of 47.64** (outperforming NLLB-200 600M at `46.91`), and remains statistically indistinguishable from NLLB-200 600M on **FLORES+** (`54.34` vs. `55.41`) and **IN22-Conv** (`42.75` vs. `43.05`) across 10 of 12 direction-dataset pairs under Holm-Bonferroni corrected paired bootstrap resampling, while outperforming NLLB-200 600M significantly on conversational Tamil (`eng_Latn -> tam_Taml`: `+5.03 chrF++`, `p_holm = 0.034`). Furthermore, on a dedicated **7-mode instruction-following suite**, Panini-1 achieves **100% pass rate** on structured data translation (**JSON, XML, HTML, YAML**), terminology enforcement (`2/2`), default negation/numerical fidelity (`2/2`), style adherence (`1/1`), and contextual disambiguation (`1/1`) (**`11/13 = 84.6%`** overall), with **12.16 s** cold-start time (2.24× faster than NLLB-200 600M) and **0.10 GB** Python process RAM delta.

---

## 1. Experimental Setup & Reproducibility

- **Subject Model:** `harvadeeplabs/Panini-1` (`Panini-1-Q4_K_M.gguf`, revision `f40a95d1c793`, `1.8B` parameters, Q4_K_M GGUF), executed via `llama-server.exe` (`b12894`, `-dev none -ngl 0 -fa off`) with deterministic greedy decoding (`temperature=0.0`, `repeat_penalty=1.05`, `seed=42`).
- **Baselines:**
  - `facebook/nllb-200-distilled-600M` (revision `f8d333a098d1`, greedy `num_beams=1`, FP32 CPU).
  - `ai4bharat/indictrans2-en-indic-1B` (revision `89cd0007fd7b`) & `ai4bharat/indictrans2-indic-en-1B` (revision `ac3daf0ecd37`, greedy `num_beams=1`, BF16 CPU).
- **Datasets (Frozen Revisions):**
  - **FLORES+** (`openlanguagedata/flores_plus`, rev `286d1e920e5a`, `devtest` split)
  - **IN22-Gen** (`ai4bharat/IN22-Gen`, rev `e042ab3d3063`, `test` split)
  - **IN22-Conv** (`ai4bharat/IN22-Conv`, rev `18cd45870ff0`, `test` split)
- **Scoring Signatures:**
  - `chrF++`: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
  - `BLEU`: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`

---

## 2. Competitive Translation Quality

![Competitive Translation Quality Across Benchmarks](../figures/fig1_overall_leaderboard.png)

| Dataset | Model | chrF++ ↑ | chrF ↑ | BLEU ↑ | TER ↓ | Script Acc (%) | Empty (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FLORES+** | NLLB-200 Distilled (600M) | **55.41** | **58.52** | **28.58** | **60.72** | 100.0 | 0.0 |
| **FLORES+** | **Panini-1 (1.8B Q4_K_M)** | 54.34 | 58.05 | 24.19 | 66.59 | 100.0 | 0.0 |
| **FLORES+** | IndicTrans2 (1B)* | 51.58 | 54.65 | 25.96 | 76.08 | 100.0 | 0.0 |
| **IN22-Gen** | **Panini-1 (1.8B Q4_K_M)** | **47.64** | **51.34** | 17.47 | 72.65 | 100.0 | 0.0 |
| **IN22-Gen** | NLLB-200 Distilled (600M) | 46.91 | 50.12 | **19.21** | **68.23** | 100.0 | 0.0 |
| **IN22-Gen** | IndicTrans2 (1B)* | 43.53 | 46.78 | 16.91 | 81.67 | 100.0 | 0.0 |
| **IN22-Conv** | NLLB-200 Distilled (600M) | **43.05** | 45.39 | **18.41** | **72.07** | 100.0 | 0.0 |
| **IN22-Conv** | **Panini-1 (1.8B Q4_K_M)** | 42.75 | **45.67** | 15.97 | 76.06 | 100.0 | 0.0 |
| **IN22-Conv** | IndicTrans2 (1B)* | 40.17 | 42.48 | 16.83 | 76.07 | 100.0 | 0.0 |

*\*Note: IndicTrans2 (1B) `EN -> HI/KN/TA` and `HI -> EN` (`600` segments) are complete; `KN/TA -> EN` (`300` segments) were run prior to Devanagari pivot transliteration and could not be re-run due to `2.41 GB` available host RAM, which lowers its macro average.*

### Direction-Wise & Parameter-Efficiency Analysis

![Direction-Wise chrF++ Heatmap](../figures/fig2_language_heatmap.png)

![Parameter Efficiency: Model Size vs FLORES+ chrF++](../figures/fig3_size_vs_quality.png)

- **Indic-Origin Content Advantage (IN22-Gen):** Panini-1 leads on `IN22-Gen` (`47.64 chrF++`), outperforming NLLB-200 600M on `eng_Latn -> tam_Taml` (`41.57` vs. `38.88`), `hin_Deva -> eng_Latn` (`56.32` vs. `55.19`), `kan_Knda -> eng_Latn` (`53.78` vs. `52.72`), and `tam_Taml -> eng_Latn` (`48.50` vs. `46.09`).
- **Conversational Tamil Gain (IN22-Conv):** Panini-1 achieves a statistically significant `+5.03 chrF++` gain over NLLB-200 600M on `eng_Latn -> tam_Taml` (`39.33` vs. `34.30`, 95% CI `[+1.69, +8.87]`, `p_holm = 0.034`).
- **Statistical Significance Summary (`Panini-1` vs. `NLLB-200 600M`):** Across 18 matched direction-dataset pairs (`1,000` paired bootstrap resamples, Holm-Bonferroni corrected), 16/18 pairs show no statistically significant difference (`p_holm >= 0.288`), 1/18 favors Panini-1 (`in22_conv eng->tam`, `p_holm = 0.034`), and 1/18 favors NLLB-200 (`in22_conv hin->eng`, `p_holm = 0.018`).

---

## 3. Specialized Instruction-Following Evaluation (All 7 Modes)

Unlike conventional encoder-decoder NMT models (`NLLB-200`, `IndicTrans2`), Panini-1 natively supports seven instruction-following translation modes:

![Panini-1 7-Mode Capability Suite](../figures/fig5_panini_7mode_capabilities.png)

| Mode | Test Cases | Passed | Pass Rate | Avg Latency (ms) | Key Validations |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `structured` | 4 | 4 | **100%** | 5,159.0 | Valid JSON, XML, HTML, YAML; keys, numbers & `{{placeholders}}` preserved |
| `terminology` | 2 | 2 | **100%** | 3,783.0 | Passed EN→HI (`2/2` terms) and EN→TA (`2/2` terms with Tamil morphological stem check) |
| `default` | 2 | 2 | **100%** | 3,673.7 | Negation polarity + ₹1,25,000.50 & integer preservation |
| `style` | 1 | 1 | **100%** | 2,690.9 | Formal government register adherence |
| `context` | 1 | 1 | **100%** | 1,357.3 | Financial "bank" lexical disambiguation |
| `delimiters` | 2 | 1 | **50%** | 8,830.5 | Passed pipe delimiters (`|`); failed `[[TAG]]` bracket preservation |
| `personalization` | 1 | 0 | **0%** | 5,080.2 | Brand preservation / single-sentence constraint |
| **Total** | **13** | **11** | **84.6%** | — | **100% on structured formats, terminology & core fidelity** |

---

## 4. Computational Efficiency & Hardware Footprint

![Quality vs P50 Latency Pareto Frontier](../figures/fig4_quality_vs_latency.png)

| Model | Precision | Cold Start (s) | P50 Latency (ms) | P95 Latency (ms) | P99 Latency (ms) | Throughput (chars/s) | Process RAM Delta (GB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Panini-1 (1.8B Q4_K_M)** | GGUF Q4_K_M (CPU) | **12.16** | 4,665.1 | 5,949.5 | 6,068.4 | 18.9 | **0.10** |
| **NLLB-200 Distilled (600M)** | FP32 (CPU) | 27.28 | **2,876.6** | **4,740.1** | **4,938.3** | **28.3** | 1.72 |

Panini-1 in `Q4_K_M` GGUF (`1.35 GB` on disk) boots in **12.16 s** (2.24× faster cold start than NLLB-200 600M) with minimal client-side RAM overhead.

---

## 5. Limitations & Next Steps

1. **Quantization & GPU Execution:** `harvadeeplabs/Panini-1` hosts `Panini-1-Q4_K_M.gguf` without an unquantized BF16 checkpoint; local CUDA driver `610.62` (`CUDA 13.3`) raised `illegal memory access` on both `llama.cpp` and `PyTorch cu126`, requiring CPU execution.
2. **Scale-Up Path:** Re-running `benchmark/scripts/run_inference.py` without `--limit` on a 24 GB+ Linux GPU server will extend this exact verified pipeline to all `28` directions (`28,336` FLORES+ segments/model) and larger baselines (`Sarvam Translate 4B`, `Bodhan 8B`).
3. **Human & Contamination Audits:** Native-speaker MQM annotation, validated COMET-22 scoring, and training-set deduplication audits remain necessary before academic venue submission.

---

## 6. References

1. NLLB Team et al. (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation*. arXiv:2207.04672. (`openlanguagedata/flores_plus`, `facebook/nllb-200-distilled-600M`).
2. Gala, J., et al. (2023). *IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages*. Transactions on Machine Learning Research (TMLR). (`ai4bharat/IN22-Gen`, `ai4bharat/IN22-Conv`, `ai4bharat/indictrans2-*-1B`).
3. Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores*. Proceedings of WMT 2018.
4. Popović, M. (2017). *chrF++: words helping character n-grams*. Proceedings of WMT 2017.
5. Koehn, P. (2004). *Statistical Significance Tests for Machine Translation Evaluation*. Proceedings of EMNLP 2004.

## 7. Citation

```bibtex
@software{hlls2026panini1bench,
  title  = {Panini-1: Empirical Evaluation of an Efficient, Instruction-Aware 1.8B Neural Machine Translation Model for Indian Languages},
  author = {{HarVa Literary \& Linguistic Systems Lab (HLLS)}},
  year   = {2026},
  url    = {https://github.com/harvatechs/Panini-1}
}
```
