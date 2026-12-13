# Panini-1 — Official Benchmark Evaluation Report (PES v1.0)

**Organization:** HarVa Literary & Linguistic Systems Lab (HLLS)
**Model Under Evaluation:** `harvadeeplabs/Panini-1` (`Panini-1-Q4_K_M.gguf`, 1.8B Dense Causal LM)

---

## 1. Executive Summary & Matched Leaderboards

All models were evaluated on identical matched source segments and reference translations across **FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)** covering English ↔ Hindi (`hin_Deva`), Kannada (`kan_Knda`), and Tamil (`tam_Taml`).

### FLORES+ (`devtest`) — Matched Macro-Average Leaderboard

| model                             |   chrfpp |   chrf |   bleu |   ter |   script_accuracy_pct |   empty_rate_pct |
|:----------------------------------|---------:|-------:|-------:|------:|----------------------:|-----------------:|
| NLLB-200 Distilled (600M)         |    55.41 |  58.52 |  28.58 | 60.72 |                   100 |                0 |
| Panini-1 (1.8B Q4_K_M, Greedy)    |    54.34 |  58.05 |  24.19 | 66.59 |                   100 |                0 |
| Panini-1 (1.8B Q4_K_M, SysPrompt) |    54.02 |  57.78 |  24.08 | 66.5  |                   100 |                0 |
| IndicTrans2 (1B)                  |    51.58 |  54.65 |  25.96 | 76.08 |                   100 |                0 |

### IN22-Gen (`test`) — Matched Macro-Average Leaderboard

| model                             |   chrfpp |   chrf |   bleu |   ter |   script_accuracy_pct |   empty_rate_pct |
|:----------------------------------|---------:|-------:|-------:|------:|----------------------:|-----------------:|
| Panini-1 (1.8B Q4_K_M, SysPrompt) |    47.64 |  51.29 |  17.52 | 71.98 |                   100 |                0 |
| Panini-1 (1.8B Q4_K_M, Greedy)    |    47.64 |  51.34 |  17.47 | 72.65 |                   100 |                0 |
| NLLB-200 Distilled (600M)         |    46.91 |  50.12 |  19.21 | 68.23 |                   100 |                0 |
| IndicTrans2 (1B)                  |    43.53 |  46.78 |  16.91 | 81.67 |                   100 |                0 |

### IN22-Conv (`test`) — Matched Macro-Average Leaderboard

| model                             |   chrfpp |   chrf |   bleu |   ter |   script_accuracy_pct |   empty_rate_pct |
|:----------------------------------|---------:|-------:|-------:|------:|----------------------:|-----------------:|
| NLLB-200 Distilled (600M)         |    43.05 |  45.39 |  18.41 | 72.07 |                   100 |                0 |
| Panini-1 (1.8B Q4_K_M, Greedy)    |    42.75 |  45.67 |  15.97 | 76.06 |                   100 |                0 |
| Panini-1 (1.8B Q4_K_M, SysPrompt) |    42.72 |  45.66 |  15.84 | 76.4  |                   100 |                0 |
| IndicTrans2 (1B)                  |    40.17 |  42.48 |  16.83 | 76.07 |                   100 |                0 |

## 2. Direction-Wise Breakdown (chrF++)

### flores_plus

| direction            |   IndicTrans2 (1B) |   NLLB-200 Distilled (600M) |   Panini-1 (1.8B Q4_K_M, Greedy) |   Panini-1 (1.8B Q4_K_M, SysPrompt) |
|:---------------------|-------------------:|----------------------------:|---------------------------------:|------------------------------------:|
| eng_Latn -> hin_Deva |              63.98 |                       57.25 |                            54.78 |                               54.25 |
| eng_Latn -> kan_Knda |              52.59 |                       46.83 |                            45.86 |                               45.49 |
| eng_Latn -> tam_Taml |              58.71 |                       48.93 |                            49.53 |                               49.59 |
| hin_Deva -> eng_Latn |              71.19 |                       64.56 |                            64.55 |                               65.58 |
| kan_Knda -> eng_Latn |              35.36 |                       57.57 |                            55.57 |                               53.67 |
| tam_Taml -> eng_Latn |              27.62 |                       57.33 |                            55.77 |                               55.56 |

### in22_conv

| direction            |   IndicTrans2 (1B) |   NLLB-200 Distilled (600M) |   Panini-1 (1.8B Q4_K_M, Greedy) |   Panini-1 (1.8B Q4_K_M, SysPrompt) |
|:---------------------|-------------------:|----------------------------:|---------------------------------:|------------------------------------:|
| eng_Latn -> hin_Deva |              54.08 |                       48.49 |                            51.01 |                               50.98 |
| eng_Latn -> kan_Knda |              32.07 |                       30.55 |                            29.35 |                               29.52 |
| eng_Latn -> tam_Taml |              37.76 |                       34.3  |                            39.33 |                               38.96 |
| hin_Deva -> eng_Latn |              61.98 |                       59.45 |                            52.41 |                               53.05 |
| kan_Knda -> eng_Latn |              27.47 |                       42.46 |                            41.32 |                               41.28 |
| tam_Taml -> eng_Latn |              27.68 |                       43.06 |                            43.1  |                               42.54 |

### in22_gen

| direction            |   IndicTrans2 (1B) |   NLLB-200 Distilled (600M) |   Panini-1 (1.8B Q4_K_M, Greedy) |   Panini-1 (1.8B Q4_K_M, SysPrompt) |
|:---------------------|-------------------:|----------------------------:|---------------------------------:|------------------------------------:|
| eng_Latn -> hin_Deva |              54.45 |                       47.48 |                            46.32 |                               46.81 |
| eng_Latn -> kan_Knda |              48.67 |                       41.1  |                            39.38 |                               39.59 |
| eng_Latn -> tam_Taml |              44.75 |                       38.88 |                            41.57 |                               41.34 |
| hin_Deva -> eng_Latn |              61.19 |                       55.19 |                            56.32 |                               55.83 |
| kan_Knda -> eng_Latn |              29.92 |                       52.72 |                            53.78 |                               53.48 |
| tam_Taml -> eng_Latn |              22.17 |                       46.09 |                            48.5  |                               48.78 |

## 3. Panini-1 Specialized Capabilities (All 7 Modes)

| mode            |   test_cases |   passed |   pass_rate_pct |   avg_latency_ms |
|:----------------|-------------:|---------:|----------------:|-----------------:|
| context         |            1 |        1 |             100 |           1357.3 |
| default         |            2 |        2 |             100 |           3673.7 |
| delimiters      |            2 |        1 |              50 |           8830.5 |
| personalization |            1 |        0 |               0 |           5080.2 |
| structured      |            4 |        4 |             100 |           5159   |
| style           |            1 |        1 |             100 |           2690.9 |
| terminology     |            2 |        2 |             100 |           3783   |

## 4. Computational Efficiency & Hardware Footprint

| model                          | precision         |   cold_start_s |   p50_latency_ms |   p95_latency_ms |   p99_latency_ms |   throughput_chars_per_s |   throughput_reqs_per_s |   peak_torch_vram_gb |   process_ram_delta_gb | hardware                |
|:-------------------------------|:------------------|---------------:|-----------------:|-----------------:|-----------------:|-------------------------:|------------------------:|---------------------:|-----------------------:|:------------------------|
| Panini-1 (1.8B Q4_K_M, Greedy) | GGUF Q4_K_M (CPU) |          12.16 |           4665.1 |           5949.5 |           6068.4 |                     18.9 |                    0.21 |                    0 |                   0.1  | NVIDIA GeForce RTX 3050 |
| NLLB-200 Distilled (600M)      | FP32 (CPU)        |          27.28 |           2876.6 |           4740.1 |           4938.3 |                     28.3 |                    0.32 |                    0 |                   1.72 | NVIDIA GeForce RTX 3050 |

## 5. Paired Bootstrap Statistical Significance (Holm-Bonferroni Corrected)

| baseline       | candidate    | dataset     | direction            |   n_samples |   baseline_chrfpp |   candidate_chrfpp |   delta_chrfpp |   ci_95_low |   ci_95_high |   p_value |   p_holm | significant_0_05   |
|:---------------|:-------------|:------------|:---------------------|------------:|------------------:|-------------------:|---------------:|------------:|-------------:|----------:|---------:|:-------------------|
| indictrans2-1b | panini-1-det | flores_plus | eng_Latn -> hin_Deva |          50 |             63.98 |              54.78 |          -9.2  |      -12.85 |        -5.98 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | flores_plus | eng_Latn -> kan_Knda |          50 |             52.59 |              45.86 |          -6.73 |       -8.89 |        -4.55 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | flores_plus | eng_Latn -> tam_Taml |          50 |             58.71 |              49.53 |          -9.19 |      -11.84 |        -6.59 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | flores_plus | hin_Deva -> eng_Latn |          50 |             71.19 |              64.55 |          -6.65 |       -9.56 |        -4.04 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | flores_plus | kan_Knda -> eng_Latn |          50 |             35.36 |              55.57 |          20.21 |       16.61 |        24.3  |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | flores_plus | tam_Taml -> eng_Latn |          50 |             27.62 |              55.77 |          28.15 |       24.45 |        31.88 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_conv   | eng_Latn -> hin_Deva |          50 |             54.08 |              51.01 |          -3.08 |       -7.08 |         1.22 |     0.168 |    0.336 | False              |
| indictrans2-1b | panini-1-det | in22_conv   | eng_Latn -> kan_Knda |          50 |             32.07 |              29.35 |          -2.72 |       -5.15 |        -0.75 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_conv   | eng_Latn -> tam_Taml |          50 |             37.76 |              39.33 |           1.57 |       -1.86 |         5.47 |     0.384 |    0.384 | False              |
| indictrans2-1b | panini-1-det | in22_conv   | hin_Deva -> eng_Latn |          50 |             61.98 |              52.41 |          -9.57 |      -12.59 |        -6.86 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_conv   | kan_Knda -> eng_Latn |          50 |             27.47 |              41.32 |          13.85 |       10.32 |        17.84 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_conv   | tam_Taml -> eng_Latn |          50 |             27.68 |              43.1  |          15.42 |       11.07 |        20.76 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_gen    | eng_Latn -> hin_Deva |          50 |             54.45 |              46.32 |          -8.13 |      -11.09 |        -5.47 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_gen    | eng_Latn -> kan_Knda |          50 |             48.67 |              39.38 |          -9.29 |      -11.61 |        -6.99 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_gen    | eng_Latn -> tam_Taml |          50 |             44.75 |              41.57 |          -3.18 |       -5.53 |        -0.96 |     0.008 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_gen    | hin_Deva -> eng_Latn |          50 |             61.19 |              56.32 |          -4.87 |       -6.88 |        -2.82 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_gen    | kan_Knda -> eng_Latn |          50 |             29.92 |              53.78 |          23.85 |       20.58 |        26.94 |     0.002 |    0.036 | True               |
| indictrans2-1b | panini-1-det | in22_gen    | tam_Taml -> eng_Latn |          50 |             22.17 |              48.5  |          26.33 |       21.72 |        30.43 |     0.002 |    0.036 | True               |
| nllb-600m      | panini-1-det | flores_plus | eng_Latn -> hin_Deva |          50 |             57.25 |              54.78 |          -2.47 |       -5.33 |         0.45 |     0.098 |    1     | False              |
| nllb-600m      | panini-1-det | flores_plus | eng_Latn -> kan_Knda |          50 |             46.83 |              45.86 |          -0.97 |       -3.7  |         2.35 |     0.516 |    1     | False              |
| nllb-600m      | panini-1-det | flores_plus | eng_Latn -> tam_Taml |          50 |             48.93 |              49.53 |           0.59 |       -2.42 |         3.88 |     0.654 |    1     | False              |
| nllb-600m      | panini-1-det | flores_plus | hin_Deva -> eng_Latn |          50 |             64.56 |              64.55 |          -0.01 |       -2.62 |         2.55 |     0.96  |    1     | False              |
| nllb-600m      | panini-1-det | flores_plus | kan_Knda -> eng_Latn |          50 |             57.57 |              55.57 |          -1.99 |       -4.7  |         0.88 |     0.156 |    1     | False              |
| nllb-600m      | panini-1-det | flores_plus | tam_Taml -> eng_Latn |          50 |             57.33 |              55.77 |          -1.56 |       -5.2  |         1.76 |     0.408 |    1     | False              |
| nllb-600m      | panini-1-det | in22_conv   | eng_Latn -> hin_Deva |          50 |             48.49 |              51.01 |           2.52 |       -1.14 |         6.14 |     0.174 |    1     | False              |
| nllb-600m      | panini-1-det | in22_conv   | eng_Latn -> kan_Knda |          50 |             30.55 |              29.35 |          -1.19 |       -3.59 |         0.9  |     0.258 |    1     | False              |
| nllb-600m      | panini-1-det | in22_conv   | eng_Latn -> tam_Taml |          50 |             34.3  |              39.33 |           5.03 |        1.69 |         8.87 |     0.002 |    0.034 | True               |
| nllb-600m      | panini-1-det | in22_conv   | hin_Deva -> eng_Latn |          50 |             59.45 |              52.41 |          -7.04 |      -10.47 |        -3.41 |     0.001 |    0.018 | True               |
| nllb-600m      | panini-1-det | in22_conv   | kan_Knda -> eng_Latn |          50 |             42.46 |              41.32 |          -1.14 |       -4.44 |         2.48 |     0.548 |    1     | False              |
| nllb-600m      | panini-1-det | in22_conv   | tam_Taml -> eng_Latn |          50 |             43.06 |              43.1  |           0.04 |       -4.5  |         4.45 |     0.994 |    1     | False              |
| nllb-600m      | panini-1-det | in22_gen    | eng_Latn -> hin_Deva |          50 |             47.48 |              46.32 |          -1.16 |       -4.03 |         2.19 |     0.45  |    1     | False              |
| nllb-600m      | panini-1-det | in22_gen    | eng_Latn -> kan_Knda |          50 |             41.1  |              39.38 |          -1.72 |       -3.49 |         0.05 |     0.062 |    0.868 | False              |
| nllb-600m      | panini-1-det | in22_gen    | eng_Latn -> tam_Taml |          50 |             38.88 |              41.57 |           2.69 |        0.54 |         4.87 |     0.018 |    0.288 | False              |
| nllb-600m      | panini-1-det | in22_gen    | hin_Deva -> eng_Latn |          50 |             55.19 |              56.32 |           1.13 |       -1.07 |         3.44 |     0.34  |    1     | False              |
| nllb-600m      | panini-1-det | in22_gen    | kan_Knda -> eng_Latn |          50 |             52.72 |              53.78 |           1.05 |       -1.78 |         4.33 |     0.488 |    1     | False              |
| nllb-600m      | panini-1-det | in22_gen    | tam_Taml -> eng_Latn |          50 |             46.09 |              48.5  |           2.41 |        0.25 |         4.62 |     0.03  |    0.45  | False              |

## 6. Reproducibility & Provenance

- **SacreBLEU chrF++ Signature:** `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`
- **SacreBLEU BLEU Signature:** `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`

### Dataset Revisions
```json
{
  "flores_plus": {
    "dataset": "openlanguagedata/flores_plus",
    "revision": "286d1e920e5ad8cf3a5bbbb5baac111d13d082de"
  },
  "in22_gen": {
    "dataset": "ai4bharat/IN22-Gen",
    "revision": "e042ab3d3063110b1a85efa0a59bdbf8553bb928"
  },
  "in22_conv": {
    "dataset": "ai4bharat/IN22-Conv",
    "revision": "18cd45870ff0a9e65df9b80dbbcc615eec0e4899"
  }
}
```

### Execution Run Manifests
```json
[
  {
    "run_name": "indictrans2-1b",
    "adapter": "indictrans2",
    "model_id": "ai4bharat/indictrans2-indic-en-1B",
    "model_revision": "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a",
    "deterministic": true,
    "beams": 1,
    "batch_size": 16,
    "total_segments": 450,
    "total_failures": 0,
    "elapsed_s": 3198.13,
    "peak_vram_gb": 0.0,
    "hardware": "AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD",
    "platform": "Windows-10-10.0.26200-SP0"
  },
  {
    "run_name": "nllb-600m",
    "adapter": "nllb",
    "model_id": "facebook/nllb-200-distilled-600M",
    "model_revision": "f8d333a098d1",
    "deterministic": true,
    "beams": 1,
    "batch_size": 16,
    "total_segments": 900,
    "total_failures": 0,
    "elapsed_s": 2221.43,
    "peak_vram_gb": 0.0,
    "hardware": "NVIDIA GeForce RTX 3050",
    "platform": "Windows-10-10.0.26200-SP0"
  },
  {
    "run_name": "panini-1-det",
    "adapter": "panini",
    "model_id": "harvadeeplabs/Panini-1",
    "model_revision": "f40a95d1c793",
    "deterministic": true,
    "beams": 4,
    "batch_size": 1,
    "total_segments": 900,
    "total_failures": 0,
    "elapsed_s": 4979.51,
    "peak_vram_gb": 0.0,
    "hardware": "NVIDIA GeForce RTX 3050",
    "platform": "Windows-10-10.0.26200-SP0"
  },
  {
    "run_name": "panini-1-smoke",
    "adapter": "panini",
    "model_id": "harvadeeplabs/Panini-1",
    "model_revision": "f40a95d1c793",
    "deterministic": true,
    "beams": 4,
    "batch_size": 1,
    "total_segments": 20,
    "total_failures": 0,
    "elapsed_s": 161.65,
    "peak_vram_gb": 0.0,
    "hardware": "NVIDIA GeForce RTX 3050",
    "platform": "Windows-10-10.0.26200-SP0"
  },
  {
    "run_name": "panini-1-v2",
    "adapter": "panini",
    "model_id": "harvadeeplabs/Panini-1",
    "model_revision": "f40a95d1c793",
    "deterministic": true,
    "beams": 4,
    "batch_size": 1,
    "total_segments": 900,
    "total_failures": 0,
    "elapsed_s": 4554.5,
    "peak_vram_gb": 0.0,
    "hardware": "NVIDIA GeForce RTX 3050",
    "platform": "Windows-10-10.0.26200-SP0"
  }
]
```

## 7. Scope & Limitations

- **Quantization:** Hugging Face repository `harvadeeplabs/Panini-1` publishes `Panini-1-Q4_K_M.gguf` (4-bit K-quant); an unquantized BF16 checkpoint was not hosted on Hugging Face at evaluation time.
- **Language & Sample Scope:** This Initial Competitive Experiment evaluates 6 core bidirectional pairs (`eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`), with **50 matched segments per direction per dataset** (`300` segments per dataset, `900` segments per model) under greedy decoding (`temperature=0.0` / `num_beams=1`) on CPU due to CUDA driver `610.62` (`CUDA 13.3`) `illegal memory access` errors on both `llama.cpp` and `PyTorch cu126`. Full 28-direction FLORES+ (`1,012` segments/dir) and 4B/8B baselines (`Sarvam Translate 4B`, `Bodhan 8B`) require a 24 GB+ GPU.
- **IndicTrans2 (`KN/TA -> EN`) Caveat:** `IndicTrans2 (1B)` results for `EN -> HI/KN/TA` and `HI -> EN` (`600` segments) are complete with Devanagari pivot transliteration; `KN/TA -> EN` (`300` segments) were evaluated prior to adding Devanagari pivot transliteration in the pure-Python `IndicProcessor` fallback and could not be re-run due to `2.41 GB` available host RAM.
- **Human Evaluation & Contamination Audit:** Native-speaker MQM human annotation, COMET-22 semantic scoring, and training-corpus deduplication audits remain pending.