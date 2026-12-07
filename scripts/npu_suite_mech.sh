#!/usr/bin/env bash
# Job 6: Mechanism & standalone WD verification on 4x Ascend 910C (8 dies):
#   - s3_norm_910c/nowd     : Final config WITHOUT Muon WD @ 3700 (NORM_LOG=1)
#   - s3_norm_910c/mlponly  : Final config with MLP-only WD 0.8 @ 3700 (NORM_LOG=1)
#   - s3_norm_910c/attnonly : Final config with Attention-only WD 0.8 @ 3700 (NORM_LOG=1)
#   - npu_s1_wd08_n4800/r1  : Stage 1 (record #5 math) + Muon WD 0.8 ONLY @ 4800
# Est. ~36 min x 3 + 42 min = ~150 min.
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"

bash "$PROJ/run_npu_job.sh" npu_s3_norm nowd     "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0 NORM_LOG=1"
bash "$PROJ/run_npu_job.sh" npu_s3_norm mlponly  "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD_ATTN=0 MUON_WD_MLP=0.8 NORM_LOG=1"
bash "$PROJ/run_npu_job.sh" npu_s3_norm attnonly "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD_ATTN=0.8 MUON_WD_MLP=0 NORM_LOG=1"
bash "$PROJ/run_npu_job.sh" npu_s1_wd08_n4800 r1 "$S1_ENV NUM_ITERS=4800 WARMDOWN_ITERS=1450 MUON_WD=0.8"
echo "=== SUITE npu_mech COMPLETE ==="
