#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM=false

NUM_GPUS=$(python - <<'PY'
import os
print(len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")))
PY
)

torchrun --nproc_per_node="${NUM_GPUS}" training/train_sft_lora.py \
  --model /j02054/workspace/yangyi/ckpts/Qwen2.5-14B-Instruct \
  --train_file data_tig/norm_medium_hokoff_all_train_v2_non_none/sft_train.jsonl \
  --output_dir outputs/sft/qwen25_14b_hokoff_non_none_lora \
  --max_length 8192 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 2e-4 \
  --logging_steps 10 \
  --save_steps 1000 \
  --save_total_limit 3 \
  --bf16 \
  --gradient_checkpointing
