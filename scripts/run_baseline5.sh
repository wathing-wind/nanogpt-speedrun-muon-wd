#!/usr/bin/env bash
# Baseline: modded-nanogpt record #5 (2024-10-14_ModernArch), unchanged code,
# 4x H100 (global batch 512 kept via 2-step gradient accumulation).
# Runs NRUNS back-to-back and keeps every log on AFS.
set -u
R=/zzl/260010018/nanogpt
REPO=$R/modded-nanogpt
NRUNS=${NRUNS:-3}
OUT=$R/runs/baseline5_4xh100
mkdir -p "$OUT"
cd "$REPO"

{
  echo "== env =="; date; hostname
  python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
  nvidia-smi topo -m
} 2>&1 | tee "$OUT/env.txt"

for i in $(seq 1 "$NRUNS"); do
  echo "== run $i start $(date) =="
  torchrun --standalone --nproc_per_node=4 \
    records/track_1_short/2024-10-14_ModernArch/train_gpt2.py 2>&1 | tee "$OUT/run$i.stdout"
  # the script writes logs/<uuid>.txt; copy the newest one next to the stdout
  latest=$(ls -t logs/*.txt | head -1)
  cp "$latest" "$OUT/run$i.log"
  grep "val_loss" "$OUT/run$i.log" | tail -1 | sed "s/^/run$i final: /" | tee -a "$OUT/summary.txt"
done
echo "== all done $(date) ==" | tee -a "$OUT/summary.txt"
