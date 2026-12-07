#!/usr/bin/env bash
# Verify checkpoint/resume: 600-step run killed after step 320 and resumed (from ckpt @250),
# vs. the same 600 steps uninterrupted. Compare val loss and train_time.
set -euo pipefail
export PATH="$HOME/.sco/bin:$PATH"
cd "$(dirname "$0")/.."
B64=$(tar czf - src/train_gpt2_resumable.py | base64 -w0)
CMD="R=/zzl/260010018/nanogpt; cd \$R; echo $B64 | base64 -d | tar xzf - --no-same-owner; cd \$R/modded-nanogpt; \
T=\$R/runs/resume_test; rm -rf \$T; mkdir -p \$T/A \$T/B; \
RUN='torchrun --standalone --nproc_per_node=4 '\$R/src/train_gpt2_resumable.py; \
{ echo '== A part1'; RESUME_DIR=\$T/A NUM_ITERS=600 CKPT_EVERY=250 STOP_AFTER=320 \$RUN; \
  echo '== A part2 (resume)'; RESUME_DIR=\$T/A NUM_ITERS=600 CKPT_EVERY=250 \$RUN; \
  echo '== B uninterrupted'; RESUME_DIR=\$T/B NUM_ITERS=600 CKPT_EVERY=250 \$RUN; \
  echo '== compare'; for k in A B; do echo \$k; grep -e val_loss -e resume -e ckpt \$T/\$k/log.txt; done; echo TEST_DONE; } 2>&1 | tee \$T/job.log; sleep 900"
sco acp jobs create --wait --workspace-name=share-space --aec2-name=share-cluster \
  --job-name="nanogpt-260010018-resumetest" \
  --container-image-url='registry.cn-sh-01g.sensecore.cn/lepton-trainingjob/ngc-pytorch:25.06-cu12.9-py3.12-ubuntu24.04' \
  --training-framework=pytorch --worker-spec='n6ls.iu.i40.4' --worker-nodes=1 \
  --priority=NORMAL --quota-type=reserved \
  --storage-mount='01a04263-91e5-7603-bc01-c67e503da6b5:/zzl' \
  --command="$CMD"
