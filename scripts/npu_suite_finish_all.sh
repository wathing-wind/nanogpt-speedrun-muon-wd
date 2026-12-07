#!/usr/bin/env bash
# Job 8 (~4.2 h on 4x Ascend 910C 8 dies):
#   1) Seeds r4 & r5 of final recipe @ 3700 steps (5/5 runs -> p < 0.001)
#   2) Baseline r2 & r3 (3/3 unmodified record_005_modern_arch baseline)
set -euo pipefail
PROJ=/mnt/model/NN_Training/260010018/nanogpt_npu
source "$PROJ/npu_s1_best.env"
BASE_ENV="DEVICE_BS=32 MUON_IMPL=orig LOG_EVERY=1 DDP_GAV=0 DDP_BUCKET_MB=25 DDP_STATIC=0 NUM_ITERS=5100 WARMDOWN_ITERS=1450 CKPT_EVERY=1000"

bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3700 r4 "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0.8"
bash "$PROJ/run_npu_job.sh" npu_s2_wd08_n3700 r5 "$S1_ENV $S2_COMMON NUM_ITERS=3700 MUON_WD=0.8"
bash "$PROJ/run_npu_job.sh" npu_baseline5 r2 "$BASE_ENV"
bash "$PROJ/run_npu_job.sh" npu_baseline5 r3 "$BASE_ENV"
echo "=== SUITE npu_finish_all COMPLETE ==="
