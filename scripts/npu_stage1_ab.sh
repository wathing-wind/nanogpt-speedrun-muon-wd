#!/usr/bin/env bash
# Stage 1 & Softcap A/B timing sweep on dedicated 4x Ascend 910C (8 dies).
# Each variant runs 90 steps (10 untimed warmup + 80 timed steps, synced via torch.npu.synchronize).
# Outputs synced_step_avg and peak_mem_mib into runs/npu_ab/<tag>/log.txt and summary.txt.
set -euo pipefail

BASE=/mnt/model/NN_Training/260010018
SHARE=/mnt/model/NN_Training/share
PROJ="$BASE/nanogpt_npu"
OUT_ROOT="$PROJ/runs/npu_ab"
mkdir -p "$OUT_ROOT"

source "$BASE/miniconda3/etc/profile.d/conda.sh"
conda activate "$BASE/miniconda3/envs/nanogpt_npu"
set +u
source "$SHARE/Ascend-8.5.0/cann-8.5.0/set_env.sh"
set -u

export PYTHONUNBUFFERED=1
export DATA_PATH="$PROJ"
cd "$PROJ"
echo "=== [node] $(date '+%F %T') host=$(hostname) visible=${ASCEND_RT_VISIBLE_DEVICES:-unset} ===" | tee -a "$OUT_ROOT/summary.txt"

run_case() {
  local tag="$1"
  local env_str="$2"
  local dir="$OUT_ROOT/$tag"
  if [ -f "$dir/TIMED_DONE" ]; then
    echo "[skip] $tag already done"
    return 0
  fi
  mkdir -p "$dir"
  echo "=== [npu_ab] $(date '+%F %T') $tag :: $env_str ===" | tee -a "$OUT_ROOT/summary.txt"
  if env $env_str RESUME_DIR="$dir" NUM_ITERS=70 STOP_AFTER=70 VAL_EVERY=0 \
    torchrun --standalone --nproc_per_node=8 "$PROJ/train_gpt2_npu.py" > "$dir/stdout.txt" 2>&1; then
    grep -E "^\[timing\]|^\[exp\]" "$dir/stdout.txt" | tee -a "$OUT_ROOT/summary.txt"
  else
    echo "[FAILED] $tag :: $(grep -m1 -E 'RuntimeError|out of memory|Error:' "$dir/stdout.txt" || echo 'non-zero exit')" | tee -a "$OUT_ROOT/summary.txt"
  fi
  touch "$dir/TIMED_DONE"
}

H="TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1"
M="$H MUON_IMPL=dist FOREACH_MOM=1 LOG_EVERY=50"
NPU="$M NPU_ATTN=1 NPU_NORM=2 NPU_ROPE=1 NPU_RELU2=1 FUSE_QKV=1 NPU_CE=1"

# 1. Incremental Stage 1 breakdown
run_case "01_base_ctrl"      "DEVICE_BS=32 MUON_IMPL=orig LOG_EVERY=1"
run_case "02_host_env"       "$H DEVICE_BS=32 MUON_IMPL=orig LOG_EVERY=1"
run_case "03_muon_dist"      "$M DEVICE_BS=32"
run_case "04_base_bs64"      "$M DEVICE_BS=64 SKIP_DIV1=1"
run_case "05_npu_attn"       "$M DEVICE_BS=32 NPU_ATTN=1"
run_case "06_npu_rope_norm"  "$M DEVICE_BS=32 NPU_ATTN=1 NPU_ROPE=1 NPU_NORM=2"
run_case "07_npu_relu2_qkv"  "$M DEVICE_BS=32 NPU_ATTN=1 NPU_ROPE=1 NPU_NORM=2 NPU_RELU2=1 FUSE_QKV=1"
run_case "08_npu_ce"         "$NPU DEVICE_BS=32"
run_case "09_npu_all_bs64"   "$NPU DEVICE_BS=64 SKIP_DIV1=1"

# 2. HCCL DDP bucket size sweep (with GAV + static_graph)
run_case "10_ddp_b25"        "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=25"
run_case "11_ddp_b50"        "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=50"
run_case "12_ddp_b100"       "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=100"
run_case "13_ddp_b200"       "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=200"
run_case "14_ddp_b400"       "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=400"

# 3. Also test BS=64 with best DDP switches, and Stage 2 softcap fp32 vs compiled bf16
run_case "15_ddp_b100_bs64"  "$NPU DEVICE_BS=64 SKIP_DIV1=1 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=100"
run_case "16_s2_cap_fp32"    "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=100 SOFTCAP=15 CAP_BF16=0 UNET=1"
run_case "17_s2_cap_bf16"    "$NPU DEVICE_BS=32 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=100 SOFTCAP=15 CAP_BF16=1 CAP_COMPILE=1 UNET=1"
run_case "18_s2_cap_bf16_b64" "$NPU DEVICE_BS=64 SKIP_DIV1=1 DDP_GAV=1 DDP_STATIC=1 DDP_BUCKET_MB=100 SOFTCAP=15 CAP_BF16=1 CAP_COMPILE=1 UNET=1"

echo "=== ALL NPU_AB DONE ===" | tee -a "$OUT_ROOT/summary.txt"
