#!/usr/bin/env bash
# Unified launcher for Ascend 910C training jobs on Course Compute.
# Usage: bash run_npu_job.sh <group> <tag> "<ENV_VARS>"
set -euo pipefail

GROUP="${1:?group required}"
TAG="${2:?tag required}"
EXTRA_ENV="${3:-}"

BASE=/mnt/model/NN_Training/260010018
SHARE=/mnt/model/NN_Training/share
PROJ="$BASE/nanogpt_npu"
RUN_DIR="$PROJ/runs/$GROUP/$TAG"

if [ -f "$RUN_DIR/DONE" ]; then
  echo "[skip] $GROUP/$TAG already DONE"
  exit 0
fi

mkdir -p "$RUN_DIR"
source "$BASE/miniconda3/etc/profile.d/conda.sh"
conda activate "$BASE/miniconda3/envs/nanogpt_npu"
set +u
source "$SHARE/Ascend-8.5.0/cann-8.5.0/set_env.sh"
set -u

export PYTHONUNBUFFERED=1
export DATA_PATH="$PROJ"
export RESUME_DIR="$RUN_DIR"

NPROC="${NPROC:-8}"
cd "$PROJ"
echo "=== [launch] $(date '+%F %T') host=$(hostname) visible=${ASCEND_RT_VISIBLE_DEVICES:-unset} group=$GROUP tag=$TAG nproc=$NPROC env=($EXTRA_ENV) ===" | tee -a "$RUN_DIR/stdout.txt"
env $EXTRA_ENV torchrun --standalone --nproc_per_node="$NPROC" "$PROJ/train_gpt2_npu.py" 2>&1 | tee -a "$RUN_DIR/stdout.txt"
