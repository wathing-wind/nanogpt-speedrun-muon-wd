#!/usr/bin/env bash
# Submit (or re-submit after a suspension) ONE resumable 4xH100 run.
# Usage: [SCRIPT=src/x.py] bash scripts/submit_resumable_run.sh <group> <tag> [extra env, e.g. "FOO=1 BAR=2"]
#   group: output folder under /zzl/260010018/nanogpt/runs/  (e.g. baseline5_4xh100)
#   tag:   run name (e.g. r1). Re-submitting the same group/tag continues from ckpt.pt.
# Output: /zzl/260010018/nanogpt/runs/<group>/<tag>/{log.txt,ckpt.pt,DONE,stdout*}
set -euo pipefail
GROUP=${1:?group}; TAG=${2:?tag}; EXTRA=${3:-}
SCRIPT=${SCRIPT:-src/train_gpt2_resumable.py}   # which training script to run
export PATH="$HOME/.sco/bin:$PATH"
cd "$(dirname "$0")/.."
B64=$(tar czf - "$SCRIPT" | base64 -w0)
CMD="R=/zzl/260010018/nanogpt; cd \$R; echo $B64 | base64 -d | tar xzf - --no-same-owner; \
D=\$R/runs/$GROUP/$TAG; mkdir -p \$D; cd \$R/modded-nanogpt; \
if [ -f \$D/DONE ]; then echo already done; else \
nvidia-smi --query-gpu=name --format=csv,noheader | head -1 >> \$D/gpu.txt; \
env RESUME_DIR=\$D CKPT_EVERY=500 $EXTRA torchrun --standalone --nproc_per_node=4 \$R/$SCRIPT 2>&1 | tee -a \$D/stdout.txt; fi; \
[ -f \$D/DONE ] && { grep val_loss \$D/log.txt | tail -1; echo RUN_DONE; }; sleep 900"
sco acp jobs create --wait --workspace-name=share-space --aec2-name=share-cluster \
  --job-name="ng-260010018-$GROUP-$TAG" \
  --container-image-url='registry.cn-sh-01g.sensecore.cn/lepton-trainingjob/ngc-pytorch:25.06-cu12.9-py3.12-ubuntu24.04' \
  --training-framework=pytorch --worker-spec='n6ls.iu.i40.4' --worker-nodes=1 \
  --priority=NORMAL --quota-type=reserved \
  --enable-fault-tolerance=true --retry-times=10 \
  --storage-mount='01a04263-91e5-7603-bc01-c67e503da6b5:/zzl' \
  --command="$CMD"
