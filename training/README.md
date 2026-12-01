# Panini-1 Model Training Guide

This directory contains the complete fine-tuning pipeline for **Panini-1** (`1.8B` Dense) by **HarVa Literary & Linguistic Systems Lab (HLLS)**, supporting both **DeepSpeed Native Training** (`training/deepspeed_support`) and **LLaMA-Factory** (`training/llama_factory_support`).

## Training Data Format

Training data uses JSONL with a `messages` list (system prompt is empty by default):

```json
{"messages": [{"role": "user", "content": "Translate the following text into Hindi. Note that you should only output the translated result without any additional explanation:\n\nThe experimental results demonstrate the correctness of the hypothesis."}, {"role": "assistant", "content": "प्रयोगात्मक परिणाम परिकल्पना की सत्यता को सिद्ध करते हैं।"}]}
```

Pre-filtered Indian-language SFT splits are located at:
- `data/train/indic_sft_train.jsonl` (6,717 samples)
- `data/train/indic_sft_val.jsonl` (353 samples)

## Quick Start

Install training dependencies from the repository root:

```bash
pip install -r training/requirements.txt
```

### Option A: DeepSpeed ZeRO-2 LoRA (1x 24GB+ GPU, `cutoff_len=4096`)

```bash
bash training/deepspeed_support/train_panini_1_lora.sh
```

### Option B: LLaMA-Factory LoRA (1x 24GB+ GPU)

Run from `training/llama_factory_support/` using `train_lf_dense.sh` (do **not** invoke `llamafactory-cli` directly, as `train_hy_dense.py` registers the required chat templates):

```bash
cd training/llama_factory_support
HOST_GPU_NUM=1 YAML_FILE=panini_1_lora_sft.yaml bash train_lf_dense.sh
```

## Hardware Requirements (`Panini-1` 1.8B)

| Training Method | DeepSpeed Strategy | Minimum GPU Requirement (`max_seq_length=4096`) |
|---|---|---|
| LoRA Fine-tuning | ZeRO-2 (no offload) | 1 GPU (24GB+) |
| Full Fine-tuning | ZeRO-2 (no offload) | 1 GPU (24GB+) |

## Merging LoRA Weights

ZeRO-3 partitions weights across ranks, so LoRA adapters are saved separately. Merge them offline with:

```bash
bash training/deepspeed_support/merge_lora_weight.sh \
  --base_model_path hlls/Panini-1 \
  --adapter_model_path training/outputs/panini_1_lora \
  --output_path training/outputs/panini_1_merged \
  --save_dtype bf16
```
