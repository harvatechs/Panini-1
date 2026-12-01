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

**Panini-1** is an open-source `1.8B`-parameter multilingual neural machine translation model built and managed by **HarVa Literary & Linguistic Systems Lab (HLLS)**, specialized for **14 Indian languages paired with English**.

* **GitHub Platform & Studio:** [harvatechs/Panini-1](https://github.com/harvatechs/Panini-1)
* **License:** Apache-2.0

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
