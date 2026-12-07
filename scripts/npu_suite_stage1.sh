#!/usr/bin/env bash
# Job 5: Stage 1 only (identical math to record #5, 5100 steps) x 3 runs (~44 min x 3 = ~132 min).
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"

for tag in r1 r2 r3; do
  bash "$PROJ/run_npu_job.sh" npu_stage1 "$tag" "$S1_ENV NUM_ITERS=5100 WARMDOWN_ITERS=1450"
done
echo "=== SUITE npu_stage1 COMPLETE ==="
