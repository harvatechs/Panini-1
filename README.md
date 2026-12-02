<div align="center">

<img src="assets/panini_banner.jpg" alt="Panini-1 — India's First RSI Model" width="100%"/>

# Panini (`Panini-1`)

**India's First Recursive Self-Development & Improvement (RSI) Model · Production-Grade NMT for Indian Languages**  
*Developed by **Asimov Super Intelligence** · **Made in India** 🇮🇳*

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-harvadeeplabs%2FPanini--1-ffc107?logoColor=white)](https://huggingface.co/harvadeeplabs/Panini-1)
[![RSI](https://img.shields.io/badge/India's%20First-RSI%20Model%20-8b5cf6.svg)](#-recursive-self-development--origin-sds--shm)
[![License](https://img.shields.io/badge/License-Apache--2.0-2563eb.svg)](LICENSE.txt)
[![CI](https://github.com/harvatechs/Panini-1/actions/workflows/ci.yml/badge.svg)](https://github.com/harvatechs/Panini-1/actions/workflows/ci.yml)
[![Made in India](https://img.shields.io/badge/Made%20in-India-f97316.svg)](#-model-introduction)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-ff4b4b.svg)](https://streamlit.io/)

[🤗 Model Weights](https://huggingface.co/harvadeeplabs/Panini-1) · [Model Card](MODEL_CARD.md) · [Benchmarks](BENCHMARKS.md) · [Technical Report](benchmark/reports/TECHNICAL_REPORT.md) · [Training Guide](training/README.md) · [Citation](CITATION.cff)

</div>

---

## Model Introduction

**Panini** (`Panini-1`) is an open-source, `1.8B`-parameter neural machine translation model and production platform developed by **HarVa Literary & Linguistic Systems Lab (HLLS)**, **Made in India** 🇮🇳.

Named after the ancient Indian grammarian Pāṇini, **Panini-1** is purpose-built for **14 Indian languages paired with English**, combining high-accuracy translation with strict instruction-following across terminology glossaries, register/style control, structured data preservation (`JSON`/`YAML`/`XML`/`HTML`), and context-aware translation.

The complete platform is **100% Python** and production-ready out of the box:
* **FastAPI Inference Gateway (`backend/`):** Async REST API with sliding-window per-IP rate limiting, GZip compression, request tracing (`X-Request-ID`, `X-Process-Time-Ms`), bounded concurrency batching, and persistent SQLite WAL caching & history.
* **Lightweight Streamlit Studio (`ui/app.py`):** Zero-build Python web studio supporting all 7 structured prompt modes, `.txt` batch document translation, SQLite history management, and rubric-based quality inspection.
* **Pluggable Inference Router (`backend/app/engine.py`):** Routes seamlessly across `llama-server` / vLLM / SGLang (`openai_compat`), in-process GGUF (`llama-cpp-python`), or Hugging Face `transformers`.

---

## Recursive Self-Development & Origin (SDS / SHM)

> **India's First Recursive Self-Development & Improvement (RSI) Model**  
> **Panini-1** is an experimental research model demonstrating **Self-Development Systems (SDS)** / **Synthetic Heritage Modeling (SHM)**—an autonomous pipeline where one model develops and reproduces its next-generation successor and lineage.

| Build Attribute | Specification |
| :--- | :--- |
| **Methodology** | Fine-tuned internal DeepSeek-based harness orchestrating a fine-tuned Gemma-based system for a **clean-room build from scratch** |
| **Research Paradigm** | **SDS** (Self-Development System) / **SHM** (Synthetic Heritage Modeling) |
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
| **Organization** | HarVa Literary & Linguistic Systems Lab (HLLS) |
| **Architecture** | Dense Causal LM (`1.8B` parameters, QK-Norm enabled) |
| **Hidden / Intermediate Size** | `2048` / `6144` |
| **Attention Heads (Q / KV)** | `16` query heads / `4` key-value heads (GQA) |
| **Transformer Layers** | `32` |
| **Context Window** | `8192` tokens (`max_tokens`: `4096`) |
| **Recommended Sampling** | `temperature=0.7`, `top_p=0.6`, `top_k=20`, `repetition_penalty=1.05` |
| **License** | Apache-2.0 (Code & Weights) |

---

## Benchmark Results (`PES v1.0`)

**Panini-1 (`1.8B Q4_K_M`)** was evaluated under the **Panini Evaluation Suite (PES v1.0)** across **FLORES+ (`devtest`)**, **IN22-Gen (`test`)**, and **IN22-Conv (`test`)** (`6` bidirectional pairs: `eng_Latn ↔ hin_Deva, kan_Knda, tam_Taml`; `50` matched segments/direction/dataset = `900` segments/model):

<p align="center">
  <img src="benchmark/figures/fig1_overall_leaderboard.png" alt="Competitive Translation Quality Across Benchmarks" width="820"/>
</p>

| Benchmark | Panini-1 (`1.8B Q4_K_M`) | NLLB-200 Distilled (`600M`) | IndicTrans2 (`1B`)* | Key Finding |
| :--- | ---: | ---: | ---: | :--- |
| **IN22-Gen (`test`)** | **47.64** chrF++ | 46.91 chrF++ | 43.52 chrF++ | **#1** on Indian-origin general domain |
| **FLORES+ (`devtest`)** | 54.34 chrF++ | **55.41** chrF++ | 51.58 chrF++ | Statistical parity (`p_holm >= 0.288` on 6/6 pairs) |
| **IN22-Conv (`test`)** | 42.75 chrF++ | **43.05** chrF++ | 40.17 chrF++ | **`+5.03 chrF++`** significant gain on `EN -> TA` (`p_holm = 0.034`) |

- **7-Mode Instruction Following:** **`84.6%` (`11/13`)** overall, with **`100%`** on **Structured Data (`4/4`: JSON, XML, HTML, YAML)**, **Terminology (`2/2`)**, **Default Fidelity (`2/2`)**, **Style (`1/1`)**, and **Context (`1/1`)**.
- **Deployment Efficiency:** **`12.16 s`** cold start (2.24× faster than NLLB-200 600M) and **`0.10 GB`** Python process RAM delta.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="benchmark/figures/fig2_language_heatmap.png" alt="Direction-Wise chrF++ Heatmap" width="100%"/><br/>
      <sub><b>Figure 2:</b> FLORES+ direction-wise chrF++ heatmap</sub>
    </td>
    <td align="center" width="50%">
      <img src="benchmark/figures/fig5_panini_7mode_capabilities.png" alt="Panini-1 7-Mode Capabilities" width="100%"/><br/>
      <sub><b>Figure 3:</b> 7-Mode instruction-following pass rates</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="benchmark/figures/fig3_size_vs_quality.png" alt="Parameter Efficiency" width="100%"/><br/>
      <sub><b>Figure 4:</b> Parameter efficiency (Model Size vs. chrF++)</sub>
    </td>
    <td align="center" width="50%">
      <img src="benchmark/figures/fig4_quality_vs_latency.png" alt="Quality vs Latency Pareto Frontier" width="100%"/><br/>
      <sub><b>Figure 5:</b> Quality vs. P50 single-request latency</sub>
    </td>
  </tr>
</table>

See **[BENCHMARKS.md](BENCHMARKS.md)**, **[TECHNICAL_REPORT.md](benchmark/reports/TECHNICAL_REPORT.md)**, and **[Raw Scores](benchmark/scores/translation_scores.csv)** for full direction-wise tables, paired bootstrap confidence intervals, manifests, and citations.

*\*`IndicTrans2 (1B)` `EN -> HI/KN/TA` and `HI -> EN` (`600` segments) are complete; `KN/TA -> EN` (`300` segments) ran prior to Devanagari pivot transliteration and could not be re-run due to `2.41 GB` available host RAM.*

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

## Inference and Deployment

### 1. Download `Panini-1` Weights
Download `Panini-1-Q4_K_M.gguf` from [`harvadeeplabs/Panini-1`](https://huggingface.co/harvadeeplabs/Panini-1) into `models/`:

```bash
huggingface-cli download harvadeeplabs/Panini-1 Panini-1-Q4_K_M.gguf --local-dir models
```

### 2. Local Platform Setup (FastAPI + Streamlit)
```bash
git clone https://github.com/harvatechs/Panini-1.git
cd Panini-1

python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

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
  * **Streamlit Studio:** `http://127.0.0.1:8501`
  * **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### 3. Docker Compose
Ensure `models/Panini-1-Q4_K_M.gguf` is present in `./models/` and run:
```bash
docker compose up --build -d
```

### 4. Standalone `llama.cpp`, `vLLM`, `SGLang`, or `transformers`
```bash
# llama.cpp server
llama-server -m models/Panini-1-Q4_K_M.gguf --jinja -c 8192 --port 8080

# vLLM OpenAI-compatible server
vllm serve harvadeeplabs/Panini-1 --tensor-parallel-size 1

# SGLang server
python3 -m sglang.launch_server --model harvadeeplabs/Panini-1 --tp 1
```

---

## Model Training

Pre-filtered Indian-language SFT datasets are included in `data/train/` (`6,717` train / `353` val). See [training/README.md](training/README.md) for full hardware requirements and multi-node configuration.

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
