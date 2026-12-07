#!/usr/bin/env bash
# Job 9 (~4.5 h on 4x Ascend 910C, 8 dies): second mechanism suite, final recipe at 3700 steps
# (warm-down = steps 2000..3700), NORM_LOG=1 SPEC_LOG=1 (MLP singular values + gradient norms).
#   1) When does Muon weight decay need to act?  decay only before warm-down / only in warm-down / from step 1000
#   2) Reference runs with spectral logging: decay on all matrices / no decay
#   3) Muon momentum beta 0.90 and 0.98 (default 0.95)
set -uo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"
C="$S1_ENV $S2_COMMON NUM_ITERS=3700 NORM_LOG=1 SPEC_LOG=1"

run() {
  bash "$PROJ/run_npu_job.sh" "$1" "$2" "$C $3" || echo "[FAILED] $1/$2"
  rm -f "$PROJ/runs/$1/$2/ckpt.pt"
}

run npu_s4_timing wd_until2000 "MUON_WD=0.8 MUON_WD_END=2000"
run npu_s4_timing wd_from2000  "MUON_WD=0.8 MUON_WD_START=2000"
run npu_s4_timing wd_from1000  "MUON_WD=0.8 MUON_WD_START=1000"
run npu_s4_spec   all          "MUON_WD=0.8"
run npu_s4_spec   nowd         "MUON_WD=0"
run npu_s4_mom    b090         "MUON_WD=0.8 MUON_MOMENTUM=0.90"
run npu_s4_mom    b098         "MUON_WD=0.8 MUON_MOMENTUM=0.98"
echo "=== SUITE npu_mech2 COMPLETE $(date '+%F %T') ==="
