#!/usr/bin/env bash
# Job 3/4: Unmodified record_005_modern_arch baseline (5100 steps) on 4x Ascend 910C (8 dies).
# Pass run tags as args, e.g. "r1" (~82 min) or "r2 r3" (~164 min).
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
BASE_ENV="DEVICE_BS=32 MUON_IMPL=orig LOG_EVERY=1 DDP_GAV=0 DDP_BUCKET_MB=25 DDP_STATIC=0 NUM_ITERS=5100 WARMDOWN_ITERS=1450 CKPT_EVERY=1000"

for tag in "${@:-r1}"; do
  bash "$PROJ/run_npu_job.sh" npu_baseline5 "$tag" "$BASE_ENV"
done
echo "=== SUITE npu_baseline5 ($*) COMPLETE ==="
