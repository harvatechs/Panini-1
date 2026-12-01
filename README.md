<div align="center">

# Panini (`Panini-1`)

**Production-Grade Neural Machine Translation Platform for Indian Languages**  
*Built and Managed by **HarVa Literary & Linguistic Systems Lab (HLLS)***

[![License](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE.txt)
[![CI](https://github.com/harvatechs/Panini-1/actions/workflows/ci.yml/badge.svg)](https://github.com/harvatechs/Panini-1/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-ff4b4b.svg)](https://streamlit.io/)
[![Model](https://img.shields.io/badge/Model-Panini--1%20(1.8B)-f97316.svg)](MODEL_CARD.md)

[Model Card](MODEL_CARD.md) · [Training Guide](training/README.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

</div>

---

## Overview

**Panini** is a 100% Python, zero-maintenance, open-source neural machine translation stack engineered specifically for **14 Indian languages paired with English**. Powered by the **Panini-1** (`1.8B` dense transformer) model, the platform combines:

1. **FastAPI Inference Gateway (`backend/`):** Async REST API with sliding-window per-IP rate limiting, GZip compression, request tracing (`X-Request-ID`, `X-Process-Time-Ms`), bounded concurrency batching, and persistent SQLite WAL caching & history.
2. **Lightweight Streamlit Studio (`ui/app.py`):** Zero-build Python web interface supporting all 7 structured prompt modes, `.txt` batch document translation, SQLite history management, and rubric-based quality inspection.
3. **Pluggable Inference Engine (`backend/app/engine.py`):** Seamless routing across `llama-server` / vLLM / SGLang (`openai_compat`), in-process GGUF (`llama-cpp-python`), or Hugging Face `transformers`, with non-blocking `asyncio.to_thread` execution.
4. **Fine-Tuning & Evaluation Suite (`training/`, `data/`, `eval/`):** Complete DeepSpeed ZeRO-2/ZeRO-3 and LLaMA-Factory LoRA pipelines alongside `7,070` curated Indian-language rubric evaluation records and `6,717` / `353` SFT train/val splits.

---

## System Architecture

```mermaid
flowchart LR
    UI["Streamlit Studio (:8501)\nui/app.py"] -->|REST JSON| API["FastAPI Gateway (:8000)\nRate Limiter · GZip · Tracing"]
    API <-->|SHA-256 LRU Cache & History| DB[("SQLite WAL\ndata/panini.db")]
    API --> Router["TranslationEngine\nbackend/app/engine.py"]
    Router -->|openai_compat| LlamaSrv["llama-server / vLLM (:8080)\nPanini-1-Q4_K_M.gguf"]
    Router -->|llamacpp| LlamaPy["llama-cpp-python\n(in-process GGUF)"]
    Router -->|transformers| HF["Hugging Face Transformers\n(BF16 / PyTorch)"]
```

---

## Model Specifications (`Panini-1`)

| Attribute | Specification |
|---|---|
| **Model Identifier** | `hlls/Panini-1` (`Panini-1-Q4_K_M.gguf` for quantized inference) |
| **Architecture** | Dense Causal LM (`1.8B` parameters, QK-Norm enabled) |
| **Hidden / Intermediate Size** | `2048` / `6144` |
| **Attention Heads (Q / KV)** | `16` query heads / `4` key-value heads (GQA) |
| **Transformer Layers** | `32` |
| **Context Window** | `8192` tokens (`max_tokens`: `4096`) |
| **Default Sampling** | `temperature=0.7`, `top_p=0.6`, `top_k=20`, `repetition_penalty=1.05` |
| **License** | Apache-2.0 (Code & Weights) |

---

## Supported Languages (15)

Strict allowlist validation is enforced at both the API schema layer (`backend/app/languages.py`) and UI layer. Any unsupported language code returns HTTP `422 Unprocessable Entity`.

| Code | Language | Native Name | Script | Direction |
|---|---|---|---|---|
| `en` | English | English | Latin | LTR |
| `hi` | Hindi | हिन्दी | Devanagari | LTR |
| `bn` | Bengali | বাংলা | Bengali | LTR |
| `ta` | Tamil | தமிழ் | Tamil | LTR |
| `te` | Telugu | తెలుగు | Telugu | LTR |
| `mr` | Marathi | मराठी | Devanagari | LTR |
| `gu` | Gujarati | ગુજરાતી | Gujarati | LTR |
| `ur` | Urdu | اردو | Arabic | **RTL** |
| `pa` | Punjabi | ਪੰਜਾਬੀ | Gurmukhi | LTR |
| `kn` | Kannada | ಕನ್ನಡ | Kannada | LTR |
| `ml` | Malayalam | മലയാളം | Malayalam | LTR |
| `or` | Odia | ଓଡ଼ିଆ | Odia | LTR |
| `as` | Assamese | অসমীয়া | Bengali-Assamese | LTR |
| `sd` | Sindhi | سنڌي | Arabic | **RTL** |
| `sa` | Sanskrit | संस्कृतम् | Devanagari | LTR |

---

## Translation Prompt Modes (7)

Implemented in `backend/app/prompts.py`:

| Mode | Purpose | Required / Optional Fields |
|---|---|---|
| `default` | Direct translation with zero extra commentary | `source_text`, `source_lang`, `target_lang` |
| `terminology` | Enforces exact domain glossary mappings | `glossary`: `[{"source": "...", "target": "..."}]` |
| `style` | Enforces register or tone (e.g. formal newsroom) | `target_style`: `"Formal newsroom register"` |
| `personalization` | Applies ordered user-defined translation rules | `preferences`: `["Rule 1", "Rule 2"]` |
| `delimiters` | Preserves exact delimiter counts and positions | `source_text` containing delimiters |
| `structured` | Translates user-facing strings inside structured payloads while locking keys, tags, and placeholders (`{{var}}`, `%s`, `${var}`) | `format_type`: `"JSON" \| "YAML" \| "XML" \| "HTML"` |
| `context` | Conditions translation on domain/speaker background | `background_text`: `"..."` |

---

## Repository Structure

```text
panini/
├── .github/workflows/ci.yml        # GitHub Actions CI (pytest + ui py_compile)
├── .streamlit/config.toml          # Streamlit dark theme & server config
├── backend/
│   ├── app/
│   │   ├── engine.py               # Async inference router (openai_compat / llamacpp / transformers)
│   │   ├── languages.py            # Canonical 15-language allowlist & script metadata
│   │   ├── main.py                 # FastAPI app, endpoints, CORS, GZip
│   │   ├── middleware.py           # Sliding-window rate limiter & X-Request-ID tracing
│   │   ├── prompts.py              # 7 structured prompt builders
│   │   └── storage.py              # Persistent SQLite WAL cache, history, & telemetry
│   ├── tests/test_api.py           # Automated API & validation test suite
│   └── requirements.txt            # Unified Python runtime & test dependencies
├── data/
│   ├── eval/                       # 7,070 Indic FLORES-200 rubric evaluation records
│   ├── scripts/filter_indic_data.py# Dataset curation & SFT split generator
│   └── train/                      # 6,717 train / 353 val Indic SFT JSONL splits
├── eval/
│   └── transrubric_prompts.py      # Rubric drafting & pointwise translation judge prompts
├── training/
│   ├── deepspeed_support/          # DeepSpeed ZeRO-2 / ZeRO-3 & LoRA scripts + merge tools
│   ├── llama_factory_support/      # LLaMA-Factory configs, templates, & ZeRO-3 patches
│   ├── tools/                      # Checkpoint conversion & verification utilities
│   ├── requirements.txt            # Training stack dependencies
│   └── README.md                   # Complete fine-tuning guide
├── ui/app.py                       # Lightweight Streamlit Studio UI
├── Dockerfile                      # Single-stage Python 3.11-slim production container
├── docker-compose.yml              # Multi-service stack (llama-server + panini)
├── start.ps1                       # Windows all-in-one launcher (llama-server + API + UI)
├── MODEL_CARD.md                   # Hugging Face Model Card
├── CONTRIBUTING.md                 # Developer setup & PR workflow
├── SECURITY.md                     # Vulnerability disclosure policy
└── LICENSE.txt                     # Apache-2.0 License
```

---

## Quick Start

### 1. Prerequisites
* **Python 3.11+**
* Model weights: place `Panini-1-Q4_K_M.gguf` inside `models/` (or run an OpenAI-compatible server such as `llama-server`, vLLM, or SGLang).

```bash
git clone https://github.com/harvatechs/Panini-1.git
cd Panini-1

python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 2. Launch Locally
* **Windows (all-in-one):**
  ```powershell
  .\start.ps1
  ```
* **Linux / macOS:**
  ```bash
  llama-server -m models/Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080 &
  uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 &
  streamlit run ui/app.py --server.port 8501
  ```
* **Access:**
  * **Streamlit UI:** `http://127.0.0.1:8501`
  * **FastAPI Docs (Swagger):** `http://127.0.0.1:8000/docs`

### 3. Docker Compose
Place `Panini-1-Q4_K_M.gguf` in `./models/` and start both `llama-server` and `panini`:
```bash
docker compose up --build -d
```

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Readiness probe (`200` when backend ready, `503` when degraded) |
| `GET` | `/api/metrics` | Engine status + SQLite cache hit rate, char count, and avg latency |
| `GET` | `/api/languages` | Returns the 15 supported languages with script & RTL flags |
| `POST` | `/api/translate` | Single translation with mode, glossary, style, and cache options |
| `POST` | `/api/translate/batch` | Concurrent batch translation (up to 50 items, `Semaphore(4)`) |
| `GET` / `DELETE` | `/api/history` | Retrieve or clear recent translations from SQLite |
| `POST` | `/api/evaluate` | Pointwise 0–100 rubric-based translation evaluation |
| `GET` | `/api/eval-samples` | Fetch curated Indic FLORES evaluation samples (`limit=1..50`) |

### Example Request
```bash
curl -X POST http://127.0.0.1:8000/api/translate \
  -H "Content-Type: application/json" \
  -d '{
    "source_text": "Digital public infrastructure in India has transformed instant payments.",
    "source_lang": "en",
    "target_lang": "hi",
    "mode": "terminology",
    "glossary": [{"source": "Digital public infrastructure", "target": "डिजिटल पब्लिक इंफ्रास्ट्रक्चर"}]
  }'
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `MODEL_BACKEND` | `auto` | `auto` \| `openai_compat` \| `llamacpp` \| `transformers` |
| `MODEL_NAME` | `hlls/Panini-1` | Hugging Face model ID or display name |
| `GGUF_FILENAME` | `Panini-1-Q4_K_M.gguf` | Target `.gguf` file inside `MODEL_DIR` |
| `MODEL_DIR` | `./models` | Directory containing local GGUF weights |
| `MODEL_API_URL` | `http://127.0.0.1:8080/v1/chat/completions` | OpenAI-compatible inference endpoint |
| `MODEL_API_KEY` | *(empty)* | Optional Bearer token for remote `openai_compat` servers |
| `PANINI_API_URL` | `http://127.0.0.1:8000` | FastAPI base URL used by Streamlit UI |
| `DB_PATH` | `./data/panini.db` | SQLite WAL database path |
| `RATE_LIMIT_RPM` | `120` | Per-IP sliding-window requests per minute on `/api/*` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:8000` | Comma-separated allowed CORS origins |

---

## Fine-Tuning & Dataset Curation

Pre-filtered Indian-language datasets are included in `data/train/` (`6,717` train / `353` val) and `data/eval/` (`7,070` rubric records). See [training/README.md](training/README.md) for hardware requirements and multi-node setup.

```bash
# DeepSpeed ZeRO-2 LoRA (1x 24GB+ GPU)
bash training/deepspeed_support/train_panini_1_lora.sh

# LLaMA-Factory LoRA (single GPU)
cd training/llama_factory_support
HOST_GPU_NUM=1 YAML_FILE=panini_1_lora_sft.yaml bash train_lf_dense.sh
```

---

## Testing & Verification

```bash
python -m pytest backend/tests -v
python -m py_compile ui/app.py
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

## License

Licensed under the **Apache-2.0 License**. See [LICENSE.txt](LICENSE.txt) for full terms.
