#!/usr/bin/env bash
set -euo pipefail

cd /j02054/workspace/yangyi/TiG

LOG_DIR=logs
mkdir -p "${LOG_DIR}"

WATCH_LOG="${LOG_DIR}/watch_qwen_sft.log"
SFT_LOG="${LOG_DIR}/qwen25_14b_hokoff_sft.log"
PID_FILE="${LOG_DIR}/watch_qwen_sft.pid"

GPU_UTIL_MAX="${GPU_UTIL_MAX:-10}"
GPU_FREE_MIN_MB="${GPU_FREE_MIN_MB:-60000}"
IDLE_CHECKS_REQUIRED="${IDLE_CHECKS_REQUIRED:-3}"
SLEEP_SECONDS="${SLEEP_SECONDS:-300}"

echo $$ > "${PID_FILE}"
echo "[$(date '+%F %T')] watcher started" | tee -a "${WATCH_LOG}"
echo "[$(date '+%F %T')] util<=${GPU_UTIL_MAX}, free>=${GPU_FREE_MIN_MB}MB, consecutive=${IDLE_CHECKS_REQUIRED}" | tee -a "${WATCH_LOG}"

idle_checks=0
while true; do
  if ps -eo pid=,cmd= | grep "training/train_sft_lora.py" | grep -v grep >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] SFT process already running; watcher exits" | tee -a "${WATCH_LOG}"
    exit 0
  fi

  gpu_status=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
  echo "[$(date '+%F %T')] gpu_status: ${gpu_status//$'\n'/; }" >> "${WATCH_LOG}"

  if GPU_STATUS="${gpu_status}" python - "$GPU_UTIL_MAX" "$GPU_FREE_MIN_MB" <<'PY'
import os
import sys

util_max = int(sys.argv[1])
free_min = int(sys.argv[2])
ok = True
for line in os.environ["GPU_STATUS"].splitlines():
    if not line.strip():
        continue
    idx, free_mb, util = [x.strip() for x in line.split(",")]
    if int(free_mb) < free_min or int(util) > util_max:
        ok = False
        break
sys.exit(0 if ok else 1)
PY
  then
    idle_checks=$((idle_checks + 1))
    echo "[$(date '+%F %T')] idle check ${idle_checks}/${IDLE_CHECKS_REQUIRED}" | tee -a "${WATCH_LOG}"
  else
    idle_checks=0
    echo "[$(date '+%F %T')] GPUs busy; waiting ${SLEEP_SECONDS}s" | tee -a "${WATCH_LOG}"
  fi

  if [ "${idle_checks}" -ge "${IDLE_CHECKS_REQUIRED}" ]; then
    echo "[$(date '+%F %T')] GPUs idle; launching Qwen SFT" | tee -a "${WATCH_LOG}"
    nohup bash scripts/run_sft_hokoff_all_train.sh > "${SFT_LOG}" 2>&1 &
    echo $! > "${LOG_DIR}/qwen_sft.pid"
    echo "[$(date '+%F %T')] SFT pid $(cat "${LOG_DIR}/qwen_sft.pid"), log ${SFT_LOG}" | tee -a "${WATCH_LOG}"
    exit 0
  fi

  sleep "${SLEEP_SECONDS}"
done
