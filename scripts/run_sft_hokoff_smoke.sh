#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false

python training/train_sft_lora.py \
  --model /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --train_file data_tig/norm_medium_hokoff_all_train_v2_non_none/sft_train.jsonl \
  --output_dir outputs/sft/qwen25_14b_hokoff_non_none_smoke \
  --max_samples 256 \
  --max_length 2048 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 \
  --logging_steps 1 \
  --save_steps 100 \
  --bf16 \
  --gradient_checkpointing
