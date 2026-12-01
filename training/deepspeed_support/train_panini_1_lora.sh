#!/bin/bash
# Panini-1 (1.8B) Indian-Languages LoRA Fine-tuning (DeepSpeed ZeRO-2, 1x 24GB+ GPU)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MODEL_PATH=${MODEL_PATH:-"hlls/Panini-1"}
TOKENIZER_PATH=${TOKENIZER_PATH:-"${MODEL_PATH}"}
TRAIN_DATA_FILE=${TRAIN_DATA_FILE:-"${PROJECT_DIR}/data/train/indic_sft_train.jsonl"}
OUTPUT_PATH=${OUTPUT_PATH:-"${PROJECT_DIR}/training/outputs/panini_1_lora"}
DS_CONFIG=${DS_CONFIG:-"${SCRIPT_DIR}/ds_zero2_no_offload.json"}

mkdir -p "${OUTPUT_PATH}"
LOG_FILE="${OUTPUT_PATH}/train_$(date '+%Y.%m.%d-%H.%M.%S').log"

deepspeed "${SCRIPT_DIR}/train_dense.py" \
    --do_train \
    --model_size 1.8B \
    --model_name_or_path "${MODEL_PATH}" \
    --tokenizer_name_or_path "${TOKENIZER_PATH}" \
    --train_data_file "${TRAIN_DATA_FILE}" \
    --deepspeed "${DS_CONFIG}" \
    --output_dir "${OUTPUT_PATH}" \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing \
    --lr_scheduler_type cosine_with_min_lr \
    --logging_steps 10 \
    --max_steps 1200 \
    --save_steps 200 \
    --learning_rate 2e-4 \
    --min_lr 2e-5 \
    --warmup_ratio 0.05 \
    --save_strategy steps \
    --bf16 \
    --hidden_size 2048 \
    --intermediate_size 6144 \
    --num_attention_heads 16 \
    --num_key_value_heads 4 \
    --num_layers 32 \
    --model_max_length 4096 \
    --max_seq_length 4096 \
    --use_qk_norm \
    --use_lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --lora_dropout 0.05 | tee "${LOG_FILE}"
