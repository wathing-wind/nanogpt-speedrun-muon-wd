#!/bin/bash
# Second A/B: DDP bucket-size sweep + repeats. Output: runs/hostopt2/*.txt
# Each variant's [timing] line goes to runs/hostopt/<name>.txt; finished variants are skipped on resubmit.
R=/zzl/260010018/nanogpt; O=$R/runs/hostopt2; mkdir -p $O; cd $R/modded-nanogpt
BASE="MUON_IMPL=dist DEVICE_BS=128 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CKPT_EVERY=0 STOP_AFTER=400"
ALL="FAST_LOADER=1 LOG_EVERY=50 DDP_GAV=1 FOREACH_MOM=1 SKIP_DIV1=1"
run() { n=$1; shift; [ -s $O/$n.txt ] && return
  env $BASE "$@" torchrun --standalone --nproc_per_node=4 $R/src/train_gpt2_exp.py > $O/$n.log 2>&1
  grep -h -e "^\[exp\]" -e "^\[timing\]" $O/$n.log > $O/$n.tmp && grep -q timing $O/$n.tmp && mv $O/$n.tmp $O/$n.txt; }
NOLOAD="LOG_EVERY=50 DDP_GAV=1 FOREACH_MOM=1 SKIP_DIV1=1"
run G_b100_r2 $ALL DDP_BUCKET_MB=100
run J_b200 $ALL DDP_BUCKET_MB=200
run K_b400 $ALL DDP_BUCKET_MB=400
run I_b50 $ALL DDP_BUCKET_MB=50
run H_b100_noloader $NOLOAD DDP_BUCKET_MB=100
run B_loader_r2 FAST_LOADER=1
run A_ctrl3
run G_b100_r3 $ALL DDP_BUCKET_MB=100
echo HOSTOPT_DONE > $O/DONE
