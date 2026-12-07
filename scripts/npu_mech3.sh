#!/usr/bin/env bash
# Job 10 (~3.8 h on 4x Ascend 910C, 8 dies): two more runs of each Muon decay window from Job 9,
# final recipe at 3700 steps (warm-down 2000..3700), NORM_LOG=1.
set -uo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"
C="$S1_ENV $S2_COMMON NUM_ITERS=3700 NORM_LOG=1"

run() {
  bash "$PROJ/run_npu_job.sh" "$1" "$2" "$C $3" || echo "[FAILED] $1/$2"
  rm -f "$PROJ/runs/$1/$2/ckpt.pt"
}

for r in r2 r3; do
  run npu_s5_timing_rep wd_from2000_$r  "MUON_WD=0.8 MUON_WD_START=2000"
  run npu_s5_timing_rep wd_from1000_$r  "MUON_WD=0.8 MUON_WD_START=1000"
  run npu_s5_timing_rep wd_until2000_$r "MUON_WD=0.8 MUON_WD_END=2000"
done
echo "=== SUITE npu_mech3 COMPLETE $(date '+%F %T') ==="
