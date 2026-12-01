# Panini — Indian Language Translation Studio (Panini-1)

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE.txt)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF)](.github/workflows/ci.yml)
[![Model](https://img.shields.io/badge/Model-Panini--1%20(1.8B)-f97316)](MODEL_CARD.md)

**Panini** is a 100% Python, open-source, production-ready neural machine translation platform built and managed by **HarVa Literary & Linguistic Systems Lab (HLLS)**, powered by the **Panini-1** (`1.8B`) multilingual model.

Both the codebase and **Panini-1** model weights are licensed under **Apache-2.0**.

## Supported Languages (15)
| Code | Language | Native Name | Script |
|---|---|---|---|
| `en` | English | English | Latin |
| `hi` | Hindi | हिन्दी | Devanagari |
| `bn` | Bengali | বাংলা | Bengali |
| `ta` | Tamil | தமிழ் | Tamil |
| `te` | Telugu | తెలుగు | Telugu |
| `mr` | Marathi | मराठी | Devanagari |
| `gu` | Gujarati | ગુજરાતી | Gujarati |
| `ur` | Urdu | اردو | Arabic (RTL) |
| `pa` | Punjabi | ਪੰਜਾਬੀ | Gurmukhi |
| `kn` | Kannada | ಕನ್ನಡ | Kannada |
| `ml` | Malayalam | മലയാളം | Malayalam |
| `or` | Odia | ଓଡ଼ିଆ | Odia |
| `as` | Assamese | অসমীয়া | Bengali-Assamese |
| `sd` | Sindhi | سنڌي | Arabic (RTL) |
| `sa` | Sanskrit | संस्कृतम् | Devanagari |

## Architecture (Pure Python Stack)
- **Lightweight Streamlit UI (`ui/app.py`):** Zero-build Python web studio with 4 tabs (*Translation Studio*, *Batch Document `.txt`*, *History*, *Panini QA*), all 7 prompt modes, native script labels, and translation export.
- **Production FastAPI Backend (`backend/`):** GZip compression, sliding-window per-IP rate limiting (`RATE_LIMIT_RPM=120`), `X-Request-ID` tracing, and persistent SQLite WAL cache & history (`data/panini.db`).
- **Pluggable Inference (`MODEL_BACKEND`):**
  - `auto` (default): Probes `MODEL_API_URL` (`openai_compat` via `llama-server`, vLLM, or SGLang), or falls back to local `.gguf` via `llama-cpp-python` (`llamacpp`).
  - `transformers`: Loads `hlls/Panini-1` directly via Hugging Face `transformers`.

## Prerequisites & Fresh Setup
1. **Python 3.11+**
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```
2. **Model Weights:** Place `Panini-1-Q4_K_M.gguf` in `models/` (see [MODEL_CARD.md](MODEL_CARD.md)) or point `MODEL_API_URL` to a running `llama-server` / vLLM endpoint.

## Quick Start
- **Windows (all-in-one):**
  ```powershell
  .\start.ps1
  ```
  Starts `llama-server` (`8080`), FastAPI (`8000`), and Streamlit UI (**http://127.0.0.1:8501**).
- **Linux / macOS:**
  ```bash
  llama-server -m models/Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080 &
  uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 &
  streamlit run ui/app.py --server.port 8501
  ```
- **Docker Compose:**
  Place `Panini-1-Q4_K_M.gguf` in `./models/` and run:
  ```bash
  docker compose up --build -d
  ```
  UI: `http://127.0.0.1:8501` · API: `http://127.0.0.1:8000`

## Fine-Tuning (`Panini-1` 1.8B on 24GB+ GPU)
See [training/README.md](training/README.md) for full details:
```bash
# DeepSpeed ZeRO-2 LoRA
bash training/deepspeed_support/train_panini_1_lora.sh

# LLaMA-Factory LoRA (single GPU)
cd training/llama_factory_support
HOST_GPU_NUM=1 YAML_FILE=panini_1_lora_sft.yaml bash train_lf_dense.sh
```

## Community & Security
- [Contributing Guide](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Model Card](MODEL_CARD.md)
- [Apache-2.0 License](LICENSE.txt)
