#!/usr/bin/env bash
# Job 2: Full Stage 1 + Stage 2 + Muon WD 0.8 at 3700 steps (3 runs; r1 records weight norms).
# Est. ~36 min x 3 = ~108 min on 4x Ascend 910C (8 dies).
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"

bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3700 r1 "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0.8 NORM_LOG=1"
bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3700 r2 "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0.8"
bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3700 r3 "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0.8"
echo "=== SUITE npu_s2_wd08_n3700 COMPLETE ==="
