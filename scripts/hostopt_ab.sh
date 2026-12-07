#!/bin/bash
# Short 4-GPU A/B of host-overhead switches (step time only; 400 steps, full LR schedule unchanged).
# Each variant's [timing] line goes to runs/hostopt/<name>.txt; finished variants are skipped on resubmit.
R=/zzl/260010018/nanogpt; O=$R/runs/hostopt; mkdir -p $O; cd $R/modded-nanogpt
BASE="MUON_IMPL=dist DEVICE_BS=128 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CKPT_EVERY=0 STOP_AFTER=400"
ALL="FAST_LOADER=1 LOG_EVERY=50 DDP_GAV=1 FOREACH_MOM=1 SKIP_DIV1=1"
run() { n=$1; shift; [ -s $O/$n.txt ] && return
  env $BASE "$@" torchrun --standalone --nproc_per_node=4 $R/src/train_gpt2_exp.py > $O/$n.log 2>&1
  grep -h -e "^\[exp\]" -e "^\[timing\]" $O/$n.log > $O/$n.tmp && grep -q timing $O/$n.tmp && mv $O/$n.tmp $O/$n.txt; }
run A_ctrl
run B_loader FAST_LOADER=1
run C_log50 LOG_EVERY=50
run D_gav DDP_GAV=1
run E_foreach FOREACH_MOM=1 SKIP_DIV1=1
run F_all $ALL
run G_all_b100 $ALL DDP_BUCKET_MB=100
run A_ctrl2
run F_all2 $ALL
echo HOSTOPT_DONE > $O/DONE
