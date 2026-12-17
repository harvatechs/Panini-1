<div align="center">

![Panini-1](assets/panini-1-banner.png)

# Panini (`Panini-1`)

**Neural Machine Translation Platform for Indian Languages**  
*Developed by **Asimov Super Intelligence***

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bQMQ6sA1YUaOmk-HbudCSj7CEe0FkR4-)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-harvadeeplabs%2FPanini--1-ffc107?logoColor=white)](https://huggingface.co/harvadeeplabs/Panini-1)
[![RSI](https://img.shields.io/badge/India's%20First-RSI%20Model%20-8b5cf6.svg)](#-recursive-self-development--origin-sds--shm)
[![License](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE.txt)
[![CI](https://github.com/harvatechs/Panini-1/actions/workflows/ci.yml/badge.svg)](https://github.com/harvatechs/Panini-1/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-ff4b4b.svg)](https://streamlit.io/)

[Model Weights (HF)](https://huggingface.co/harvadeeplabs/Panini-1) · [Model Card](MODEL_CARD.md) · [Training Guide](training/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

</div>

---

## Overview

**Panini** (`Panini-1`) is an open-source, `1.8B`-parameter neural machine translation model and Python runtime platform developed by **Asimov Super Intelligence** for **14 Indian languages paired with English**.

The repository provides:
* **FastAPI Inference Gateway (`backend/`):** REST API with sliding-window per-IP rate limiting, GZip compression, request tracing (`X-Request-ID`, `X-Process-Time-Ms`), bounded-concurrency batching, and SQLite WAL caching and history.
* **Streamlit Studio (`ui/app.py`):** Python web interface supporting 7 structured translation prompt modes, `.txt` batch translation, translation history, and rubric-based quality inspection.
* **Inference Router (`backend/app/engine.py`):** Supports `llama-server` / vLLM / SGLang (`openai_compat`), in-process GGUF (`llama-cpp-python`), and Hugging Face `transformers`.
* **Training & Evaluation (`training/`, `data/`, `eval/`):** DeepSpeed ZeRO-2/ZeRO-3 and LLaMA-Factory LoRA pipelines alongside curated Indic SFT splits (`6,717` train / `353` val) and rubric evaluation sets (`7,070` records).

---

## Self-Development System

**Panini-1** is built using an internal **Self-Development System** designed for deterministic, repeatable model engineering:

1. **Skill-Based Instruction Manual:** Model-building procedures, data curation rules, training configurations, and verification checks are codified as structured, skill-like documentation so the fine-tuned model can execute the build workflow step by step.
2. **Negative Feedback Loop (Custom Logging):** A custom logging mechanism records deviations, failed checks, and metric gaps during each build cycle. These logs automatically feed back into the documentation and build configuration, iterating until all target metrics and exact numerical specifications are satisfied.

---

## Recursive Self-Development & Origin (Self-Development System)

> **India's First Recursive Self-Development & Improvement (RSI) Model**  
> **Panini-1** is an experimental research model demonstrating **Self-Development Systems (SDS)** an autonomous pipeline where one model develops and reproduces its next-generation successor and lineage.

| Build Attribute | Specification |
| :--- | :--- |
| **Methodology** | Fine-tuned internal DeepSeek-based harness orchestrating a fine-tuned Gemma-based system for a **clean-room build from scratch** |
| **Research Paradigm** | **SDS** (Self-Development System) / **Self-Development System** (Self-Development System) |
| **Compute Hardware** | Single **NVIDIA GeForce RTX 3050 (6 GB VRAM)** · **AMD Ryzen 5 5500** (6 Cores, 12 Threads @ 3.60 GHz) · **16.0 GB RAM** @ 3200 MT/s |
| **Total Build Time** | **~5 hours** end-to-end (including **~1.5 hours** of manual model architecture and specification documentation; excluding benchmark evaluation) |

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
| **Model Repository** | [`harvadeeplabs/Panini-1`](https://huggingface.co/harvadeeplabs/Panini-1) |
| **Organization** | Asimov Super Intelligence |
| **Target Architecture** | **Laplace-1** (custom causal decoder-only; packaged with `hunyuan-dense` GGUF key for `llama-server` compatibility) |
| **Parameter Count** | `~1.79B` (`1,791,080,448` exact parameters across `354` tensors) |
| **Hidden / Intermediate Size** | `2048` / `6144` |
| **Attention Heads (Q / KV)** | `16` query heads / `4` key-value heads (GQA) |
| **Transformer Layers** | `32` |
| **Context Window** | `8192` tokens (`max_tokens`: `4096`) |
| **Recommended Sampling** | `temperature=0.7`, `top_p=0.6`, `top_k=20`, `repetition_penalty=1.05` |
| **License** | Apache-2.0 |

---

## Benchmark Results (`PES v1.0`)

Evaluated on **900 matched segments per model** (`50` segments/direction × `6` bidirectional pairs: `eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`) across **FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)**. Full breakdown in [BENCHMARKS.md](BENCHMARKS.md) and [Technical Report](benchmark/reports/TECHNICAL_REPORT.md).

* **#1 on Indian-Origin General Domain (`IN22-Gen`):** **Panini-1 (`1.8B Q4_K_M`)** achieves **`47.64 chrF++`** (`51.34 chrF`), outperforming **NLLB-200 Distilled (600M)** (`46.91`) and **IndicTrans2 (1B)** (`43.52`).
* **Conversational Tamil (`IN22-Conv`):** **`+5.03 chrF++`** over NLLB-200 600M on `eng_Latn -> tam_Taml` (`39.33` vs. `34.30`; `p_holm = 0.034`).
* **Deployment Footprint:** **`12.16 s`** cold start (`2.24×` faster than NLLB-200 600M's `27.28 s`) with **`0.10 GB`** Python process RAM delta (vs. `1.72 GB`).
* **7-Mode Instruction Following:** **`84.6%` (`11/13`)** overall pass rate, including **`100%`** on Structured Data (`4/4`: JSON, XML, HTML, YAML), Terminology (`2/2`), Default Negation/Numeric Fidelity (`2/2`), Style (`1/1`), and Context (`1/1`).

### Competitive Quality (`chrF++` ↑)

| Dataset (300 segs/model) | Panini-1 (`Q4_K_M`, Greedy) | Panini-1 (`Q4_K_M`, SysPrompt) | NLLB-200 600M (`FP32`) | IndicTrans2 1B (`BF16`) |
| :--- | ---: | ---: | ---: | ---: |
| **FLORES+ (`devtest`)** | 54.34 | 54.02 | **55.41** | 51.58 |
| **IN22-Gen (`test`)** | **47.64** | **47.64** | 46.91 | 43.52 |
| **IN22-Conv (`test`)** | 42.75 | 42.72 | **43.05** | 40.17 |

![Competitive Quality Leaderboard](assets/benchmarks/fig1_leaderboard.png)
![Direction-Wise chrF++ Heatmap](assets/benchmarks/fig2_heatmap.png)
![Parameter Efficiency](assets/benchmarks/fig3_efficiency.png)
![Quality vs P50 Latency Pareto Frontier](assets/benchmarks/fig4_latency.png)
![Panini-1 7-Mode Capability Suite](assets/benchmarks/fig5_7modes.png)

Curated Indic evaluation rubrics (`7,070` records) are included in `data/eval/`:
* `data/eval/indic_flores_33langs_rubric.jsonl` (`5,656` records)
* `data/eval/indic_flores_low_resource_rubric.jsonl` (`1,414` records)

---

## Supported Languages (15)

Language validation is enforced in `backend/app/languages.py`; unsupported language codes return HTTP `422`.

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
| `default` | Direct translation without commentary | `source_text`, `source_lang`, `target_lang` |
| `terminology` | Enforces domain glossary mappings | `glossary`: `[{"source": "...", "target": "..."}]` |
| `style` | Enforces register or tone | `target_style`: `"Formal newsroom register"` |
| `personalization` | Applies ordered translation rules | `preferences`: `["Rule 1", "Rule 2"]` |
| `delimiters` | Preserves delimiter counts and positions | `source_text` containing delimiters |
| `structured` | Translates user-facing text inside structured data while preserving keys, tags, and placeholders (`{{var}}`, `%s`, `${var}`) | `format_type`: `"JSON" \| "YAML" \| "XML" \| "HTML"` |
| `context` | Conditions translation on background text | `background_text`: `"..."` |

---

## Inference and Deployment

### 1. Download Weights
Download `Panini-1-Q4_K_M.gguf` from [`harvadeeplabs/Panini-1`](https://huggingface.co/harvadeeplabs/Panini-1) into `models/`:

```bash
huggingface-cli download harvadeeplabs/Panini-1 Panini-1-Q4_K_M.gguf --local-dir models
```

### 2. Local Setup (FastAPI + Streamlit)
```bash
git clone https://github.com/harvatechs/Panini-1.git
cd Panini-1

python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

* **Windows:**
  ```powershell
  .\start.ps1
  ```
* **Linux / macOS:**
  ```bash
  llama-server -m models/Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080 &
  uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000 &
  streamlit run ui/app.py --server.port 8501
  ```
* **Endpoints:**
  * Streamlit UI: `http://127.0.0.1:8501`
  * FastAPI Swagger: `http://127.0.0.1:8000/docs`

### 3. Docker Compose
Ensure `models/Panini-1-Q4_K_M.gguf` is present in `./models/` and run:
```bash
docker compose up --build -d
```

### 4. Standalone Inference Servers
```bash
# llama.cpp server
llama-server -m models/Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080

# vLLM
vllm serve harvadeeplabs/Panini-1 --tensor-parallel-size 1

# SGLang
python3 -m sglang.launch_server --model harvadeeplabs/Panini-1 --tp 1
```

---

## Model Training

Pre-filtered Indian-language SFT splits are located in `data/train/` (`6,717` train / `353` val). See [training/README.md](training/README.md) for hardware requirements and multi-node setup.

```bash
pip install -r training/requirements.txt

# DeepSpeed ZeRO-2 LoRA (1x 24GB+ GPU)
bash training/deepspeed_support/train_panini_1_lora.sh

# LLaMA-Factory LoRA (single GPU)
cd training/llama_factory_support
HOST_GPU_NUM=1 YAML_FILE=panini_1_lora_sft.yaml bash train_lf_dense.sh
```

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Readiness probe (`200` when ready, `503` when degraded) |
| `GET` | `/api/metrics` | Engine status + SQLite cache hit rate, char count, and avg latency |
| `GET` | `/api/languages` | Returns the 15 supported languages with script & RTL metadata |
| `POST` | `/api/translate` | Single translation with mode, glossary, style, and cache options |
| `POST` | `/api/translate/batch` | Concurrent batch translation (up to 50 items, `Semaphore(4)`) |
| `GET` / `DELETE` | `/api/history` | Retrieve or clear recent translations from SQLite |
| `POST` | `/api/evaluate` | Pointwise 0–100 rubric-based translation evaluation |
| `GET` | `/api/eval-samples` | Fetch curated Indic FLORES evaluation samples (`limit=1..50`) |

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `MODEL_BACKEND` | `auto` | `auto` \| `openai_compat` \| `llamacpp` \| `transformers` |
| `MODEL_NAME` | `harvadeeplabs/Panini-1` | Model identifier or display name |
| `GGUF_FILENAME` | `Panini-1-Q4_K_M.gguf` | Target `.gguf` file inside `MODEL_DIR` |
| `MODEL_DIR` | `./models` | Directory containing local GGUF weights |
| `MODEL_API_URL` | `http://127.0.0.1:8080/v1/chat/completions` | OpenAI-compatible inference endpoint |
| `MODEL_API_KEY` | *(empty)* | Optional Bearer token for remote `openai_compat` servers |
| `PANINI_API_URL` | `http://127.0.0.1:8000` | FastAPI base URL used by Streamlit UI |
| `DB_PATH` | `./data/panini.db` | SQLite WAL database path |
| `RATE_LIMIT_RPM` | `120` | Per-IP sliding-window requests per minute on `/api/*` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:8000` | Comma-separated allowed CORS origins |

---

## Testing

```bash
python -m pytest backend/tests -v
python -m py_compile ui/app.py
```

---

## Architecture Note (`Laplace-1` & `hunyuan-dense`)

> **Runtime Compatibility Note:**  
> This release uses the `hunyuan-dense` GGUF architecture key because `llama-server` currently encounters weight-loading issues with our custom causal decoder-only architecture (**Laplace-1**). An updated release using native **Laplace-1** weights is scheduled over the next few months.

---

## Citation

```bibtex
@software{asimov2026panini1,
  title  = {Panini-1: Neural Machine Translation for Indian Languages},
  author = {{Asimov Super Intelligence}},
  year   = {2026},
  url    = {https://github.com/harvatechs/Panini-1}
}
```

## License

Licensed under the **Apache-2.0 License**. See [LICENSE.txt](LICENSE.txt) for details.
