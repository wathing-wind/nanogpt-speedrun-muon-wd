#!/usr/bin/env bash
# Job 7: 3600-step frontier x 3 + standalone WD r2/r3 on 4x Ascend 910C (8 dies).
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"

for tag in r1 r2 r3; do
  bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3600 "$tag" "$S1_ENV $S2_COMMON NUM_ITERS=3600 MUON_WD=0.8"
done
for tag in r2 r3; do
  bash "$PROJ/run_npu_job.sh" npu_s1_wd08_n4800 "$tag" "$S1_ENV NUM_ITERS=4800 WARMDOWN_ITERS=1450 MUON_WD=0.8"
done
echo "=== SUITE npu_s2_3600_and_s1wd COMPLETE ==="
