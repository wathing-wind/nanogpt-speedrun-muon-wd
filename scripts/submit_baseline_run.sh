#!/usr/bin/env bash
# Submit ONE baseline run (record #5, unchanged) as its own 4xH100 ACP job.
# Usage: bash scripts/submit_baseline_run.sh <run_tag>     e.g. r1, r2, r3, r1b
# Output on AFS: /zzl/260010018/nanogpt/runs/baseline5_4xh100/<run_tag>.{stdout,log}
set -euo pipefail
TAG=${1:?run tag}
export PATH="$HOME/.sco/bin:$PATH"
CMD="R=/zzl/260010018/nanogpt; OUT=\$R/runs/baseline5_4xh100; mkdir -p \$OUT; cd \$R/modded-nanogpt; \
nvidia-smi --query-gpu=name --format=csv,noheader | head -1 > \$OUT/$TAG.gpu; \
torchrun --standalone --nproc_per_node=4 records/track_1_short/2024-10-14_ModernArch/train_gpt2.py 2>&1 | tee \$OUT/$TAG.stdout; \
cp \$(ls -t logs/*.txt | head -1) \$OUT/$TAG.log; grep val_loss \$OUT/$TAG.log | tail -1 | sed 's/^/$TAG final: /' | tee -a \$OUT/summary.txt; \
echo RUN_DONE; sleep 900"
sco acp jobs create --wait --workspace-name=share-space --aec2-name=share-cluster \
  --job-name="nanogpt-260010018-b5-$TAG" \
  --container-image-url='registry.cn-sh-01g.sensecore.cn/lepton-trainingjob/ngc-pytorch:25.06-cu12.9-py3.12-ubuntu24.04' \
  --training-framework=pytorch --worker-spec='n6ls.iu.i40.4' --worker-nodes=1 \
  --priority=NORMAL --quota-type=reserved \
  --storage-mount='01a04263-91e5-7603-bc01-c67e503da6b5:/zzl' \
  --command="$CMD"
