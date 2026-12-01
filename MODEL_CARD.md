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
library_name: transformers
pipeline_tag: translation
tags:
- translation
- indic
- multilingual
- panini
- panini-1
- hlls
- gguf
---

# Panini-1 (`hlls/Panini-1`)

**Panini-1** is an open-source `1.8B`-parameter multilingual neural machine translation model developed by **HarVa Literary & Linguistic Systems Lab (HLLS)**, specialized for **14 Indian languages + English**.

## Supported Languages (15)
English (`en`), Hindi (`hi`), Bengali (`bn`), Tamil (`ta`), Telugu (`te`), Marathi (`mr`), Gujarati (`gu`), Urdu (`ur`), Punjabi (`pa`), Kannada (`kn`), Malayalam (`ml`), Odia (`or`), Assamese (`as`), Sindhi (`sd`), Sanskrit (`sa`).

## Key Features
- **7 Structured Prompt Modes:** Standard translation, Glossary/Terminology enforcement, Tone & Style control, Personalization rules, Delimiter preservation, Structured Data (JSON/YAML/XML/HTML), and Context-Aware translation.
- **Efficient Deployment:** Available in `BF16` (`transformers`), `FP8`, and `GGUF` (`Panini-1-Q4_K_M.gguf` for `llama.cpp`).
- **Context Window:** `8192` tokens (`max_tokens: 4096`).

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

## Quick Usage (`llama.cpp` / OpenAI-Compatible)
```bash
llama-server -m Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080
```

## License
Apache-2.0 — Copyright (C) 2026 HarVa Literary & Linguistic Systems Lab (HLLS).
