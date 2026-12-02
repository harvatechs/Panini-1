---
language:
- en
- hi
- bn
- ta
- te
- mr
- gu
- ur
- pa
- kn
- ml
- or
- as
- sd
- sa
license: apache-2.0
library_name: gguf
pipeline_tag: translation
tags:
- translation
- indic
- indian-languages
- multilingual
- panini
- panini-1
- hlls
- gguf
- llama-cpp
---

# Panini-1 (`1.8B`)

**Panini-1** is India's first **Recursive Self-Development & Improvement (RSI)** model and an open-source `1.8B`-parameter multilingual neural machine translation model built and managed by **HarVa Literary & Linguistic Systems Lab (HLLS)**, specialized for **14 Indian languages paired with English**.

* **GitHub Platform & Studio:** [harvatechs/Panini-1](https://github.com/harvatechs/Panini-1)
* **License:** Apache-2.0

### Experimental Origin: SDS / SHM

This is an experimental model built using **Self-Development System (SDS)** / **Synthetic Heritage Modeling (SHM)**—a research paradigm exploring how one model can autonomously develop and reproduce its next-generation successor and heritage. It was constructed as a **clean-room build from scratch** via an internal fine-tuned DeepSeek-based harness system orchestrating a fine-tuned Gemma-based system on consumer hardware:

- **Hardware:** Single **NVIDIA GeForce RTX 3050 (6 GB VRAM)** · **AMD Ryzen 5 5500** (6 Cores, 12 Threads @ 3.60 GHz) · **16.0 GB RAM** @ 3200 MT/s
- **Build Time:** **~5 hours** total (including **~1.5 hours** of manual model architecture and specification documentation; excluding benchmark evaluation)

---

## Model Specifications

| Attribute | Value |
|---|---|
| **Model Name** | `Panini-1` |
| **Organization** | HarVa Literary & Linguistic Systems Lab (HLLS) |
| **Architecture** | Dense Causal LM (`1.8B` parameters, QK-Norm) |
| **Hidden / Intermediate Size** | `2048` / `6144` |
| **Layers / Attention Heads** | `32` layers · `16` Q heads / `4` KV heads (GQA) |
| **Context Window** | `8192` tokens (`max_tokens: 4096`) |
| **Quantization Provided** | `Panini-1-Q4_K_M.gguf` (`4-bit` K-quant medium, ~1.1 GB) |

---

## Supported Languages (15)

| Code | Language | Native Name | Script | Direction |
|---|---|---|---|---|
| `en` | English | English | Latin | LTR |
| `hi` | Hindi | हिन्दी | Devanagari | LTR |
| `bn` | Bengali | বাংলা | Bengali | LTR |
| `ta` | Tamil | தமிழ் | Tamil | LTR |
| `te` | Telugu | తెలుగు | Telugu | LTR |
| `mr` | Marathi | मराठी | Devanagari | LTR |
| `gu` | Gujarati | ગુજરાતી | Gujarati | LTR |
| `ur` | Urdu | اردو | Arabic | RTL |
| `pa` | Punjabi | ਪੰਜਾਬੀ | Gurmukhi | LTR |
| `kn` | Kannada | ಕನ್ನಡ | Kannada | LTR |
| `ml` | Malayalam | മലയാളം | Malayalam | LTR |
| `or` | Odia | ଓଡ଼ିଆ | Odia | LTR |
| `as` | Assamese | অসমীয়া | Bengali-Assamese | LTR |
| `sd` | Sindhi | سنڌي | Arabic | RTL |
| `sa` | Sanskrit | संस्कृतम् | Devanagari | LTR |

---

## Recommended Inference Parameters

```json
{
  "temperature": 0.7,
  "top_p": 0.6,
  "top_k": 20,
  "repetition_penalty": 1.05,
  "max_tokens": 4096
}
```

---

## Benchmark Evaluation (`PES v1.0`)

Evaluated on `900` matched segments per model (`50` segments/direction × `6` bidirectional pairs: `eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`) across **FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)** using SacreBLEU `chrF++` (`nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`):

| Dataset | Panini-1 (`1.8B Q4_K_M`) | NLLB-200 Distilled (`600M`) | IndicTrans2 (`1B`)* |
| :--- | ---: | ---: | ---: |
| **IN22-Gen (`test`)** | **47.64** | 46.91 | 43.52 |
| **FLORES+ (`devtest`)** | 54.34 | **55.41** | 51.58 |
| **IN22-Conv (`test`)** | 42.75 | **43.05** | 40.17 |

- **7-Mode Instruction Following:** `84.6%` (`11/13`) overall; **100%** on **Structured Data (`4/4`: JSON, XML, HTML, YAML)**, **Terminology (`2/2`)**, **Default Negation/Numeric Fidelity (`2/2`)**, **Style (`1/1`)**, and **Context (`1/1`)**.
- **Efficiency (CPU):** `12.16 s` cold start (2.24× faster than NLLB-200 600M's `27.28 s`), `4,665.1 ms` P50 latency, `0.10 GB` Python process RAM delta.
- **Statistical Significance (`Panini-1` vs. `NLLB-200 600M`):** Statistically indistinguishable on `16/18` pairs (`p_holm >= 0.288`); significant `+5.03 chrF++` gain on conversational Tamil (`IN22-Conv eng_Latn -> tam_Taml`, `p_holm = 0.034`).

*\*Note: `IndicTrans2 (1B)` `EN -> HI/KN/TA` and `HI -> EN` (`600` segments) include Devanagari pivot transliteration; `KN/TA -> EN` (`300` segments) ran prior to Devanagari pivot transliteration and could not be re-run due to `2.41 GB` available host RAM. Full report: [BENCHMARKS.md](BENCHMARKS.md).*

---

## Quick Usage

### 1. `llama.cpp` OpenAI-Compatible Server
```bash
llama-server -m Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080
```

### 2. Prompt Template (Standard Translation)
```text
Translate the following text into Hindi. Note that you should only output the translated result without any additional explanation:

Digital public infrastructure in India has transformed instant payments.
```

### 3. Full-Stack Studio (FastAPI + Streamlit)
```bash
git clone https://github.com/harvatechs/Panini-1.git
cd Panini-1
pip install -r backend/requirements.txt
# Place Panini-1-Q4_K_M.gguf in models/ and run:
.\start.ps1
```

---

## Citation

```bibtex
@software{hlls2026panini1,
  title  = {Panini-1: Production Neural Machine Translation for Indian Languages},
  author = {{HarVa Literary \& Linguistic Systems Lab (HLLS)}},
  year   = {2026},
  url    = {https://github.com/harvatechs/Panini-1}
}
```
