#!/usr/bin/env bash
# Job 7 (~2.5 h on 4x Ascend 910C 8 dies):
#   1) Causal intervention separating static higher MLP LR vs dynamic weight-decay norm equilibrium:
#      - npu_s3_causal/mlplr14_nowd (MUON_WD=0, MUON_LR_MLP_MULT=1.4, NORM_LOG=1 @ 3700)
#      - npu_s3_causal/mlplr18_nowd (MUON_WD=0, MUON_LR_MLP_MULT=1.8, NORM_LOG=1 @ 3700)
#   2) Seeds r4 & r5 of final recipe @ 3600 steps (5/5 runs -> p < 0.001 statistical significance)
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"

bash "$PROJ/run_npu_job.sh" npu_s3_causal mlplr14_nowd "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0 MUON_LR_MLP_MULT=1.4 NORM_LOG=1"
bash "$PROJ/run_npu_job.sh" npu_s3_causal mlplr18_nowd "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0 MUON_LR_MLP_MULT=1.8 NORM_LOG=1"
bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3600 r4 "$S1_ENV $S2_COMMON NUM_ITERS=3600 MUON_WD=0.8"
bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3600 r5 "$S1_ENV $S2_COMMON NUM_ITERS=3600 MUON_WD=0.8"
echo "=== SUITE npu_causal_5x COMPLETE ==="
