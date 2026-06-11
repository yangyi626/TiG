#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python training/train_macro_bc.py \
  --data_dir data_tig/macro_bc_norm_medium_hokoff_v2_non_none \
  --output_dir outputs/macro_bc/norm_medium_hokoff_v2_non_none_mlp \
  --batch_size 512 \
  --epochs 1 \
  --lr 3e-4 \
  --weight_decay 1e-4 \
  --hidden_dim 512 \
  --macro_dim 32 \
  --num_workers 8 \
  --log_steps 20 \
  --save_steps 500
