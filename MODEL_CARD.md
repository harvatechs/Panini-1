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
- laplace-1
- hlls
- gguf
- llama-cpp
---

![Panini-1](assets/panini-1-banner.png)

# Panini-1 (`1.8B`)

**Panini-1** is an open-source, `1.8B`-parameter multilingual neural machine translation model developed by **HarVa Literary & Linguistic Systems Lab (HLLS)** (Made in India) for **14 Indian languages paired with English**.

* **Platform & Source Code:** [github.com/harvatechs/Panini-1](https://github.com/harvatechs/Panini-1)
* **License:** Apache-2.0

---

## Architecture Note (`Laplace-1` & `hunyuan-dense`)

> This release packages weights under the `hunyuan-dense` GGUF architecture key because `llama-server` currently encounters weight-loading issues with our custom causal decoder-only architecture (**Laplace-1**). Native **Laplace-1** weights will be released over the next few months.

---

## Self-Development System

**Panini-1** is built using an internal **Self-Development System**:
1. **Skill-Based Instruction Manual:** Build procedures, data curation rules, training parameters, and verification gates are structured as explicit operational documentation so the fine-tuned model can execute the model-building workflow.
2. **Negative Feedback Loop (Custom Logging):** A custom logging mechanism captures build deviations and metric deltas, automatically updating the documentation and iterating on the build until exact target metrics are verified.

---

## Model Specifications

| Attribute | Value |
|---|---|
| **Model Name** | `Panini-1` |
| **Organization** | HarVa Literary & Linguistic Systems Lab (HLLS) |
| **Target Architecture** | **Laplace-1** (custom causal decoder-only; `hunyuan-dense` GGUF key for `llama-server` compatibility) |
| **Exact Parameters** | `1,791,080,448` (`~1.79B` across `354` tensors) |
| **Hidden / Intermediate Size** | `2048` / `6144` |
| **Layers / Attention Heads** | `32` layers · `16` Q heads / `4` KV heads (GQA) |
| **Context Window** | `8192` tokens (`max_tokens: 4096`) |
| **Quantization** | `Panini-1-Q4_K_M.gguf` (`4-bit` K-quant medium, `1.35 GB`) |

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

## Benchmark Data

*Benchmark results across FLORES-200 (14 Indian languages + English) and Panini QA rubrics are coming soon.*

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

## Quick Usage

### `llama.cpp` OpenAI-Compatible Server
```bash
llama-server -m Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080
```

### Standard Translation Prompt
```text
Translate the following text into Hindi. Note that you should only output the translated result without any additional explanation:

Digital public infrastructure in India has transformed instant payments.
```

### Full-Stack Platform (FastAPI + Streamlit)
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
  title  = {Panini-1: Neural Machine Translation for Indian Languages},
  author = {{HarVa Literary \& Linguistic Systems Lab (HLLS)}},
  year   = {2026},
  url    = {https://huggingface.co/harvadeeplabs/Panini-1}
}
```
