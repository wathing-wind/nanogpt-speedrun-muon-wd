# NanoGPT speedrun with Muon weight decay, on 4× H100 and 4× Ascend 910C

Final project for ME2605 Training Neural Networks (Fall 2026), Zilong Zhou.

Starting from record #5 of the [modded NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt),
the goal is to reach a FineWeb validation loss of 3.28 faster on four accelerators, and to understand why the
changes that help actually work.

| platform | baseline | final recipe | runs reaching 3.28 |
|---|---|---|---|
| 4× H100 80GB | 1535 s | 1006 s (−34.5%) | 6 / 6 |
| 4× Ascend 910C (8 dies) | 4872 s | 2143 s (−56.0%) | 5 / 5 |

Most of the analysis is about decoupled weight decay on the Muon matrices: it helps through the MLP matrices,
it keeps their weight norm at a plateau so the fixed-size Muon step stays a larger fraction of the weight, and it
has to act while the learning rate is high. The full write-up is in [`report/report.pdf`](report/report.pdf).

## Layout

- `src/train_gpt2_exp.py`: H100 training script derived from record #5. Every change is an environment
  variable (batched/distributed Muon, soft-cap, U-net skips, Muon weight decay, decay windows, norm logging, ...).
- `src/train_gpt2_resumable.py`: the unchanged record #5 with checkpoint/resume, used for the baseline.
- `src/train_gpt2_npu.py`: the Ascend 910C counterpart, built on the course port
  [modded-nanogpt-npu](https://gitcode.com/SLAI/modded-nanogpt-npu).
- `scripts/`: job scripts for the H100 cluster and the course NPU cluster.
- `experiments/`: micro-benchmarks, the two-layer toy model (`toy_muon_wd.py`), lab notes
  (`NOTES.md`, `NOTES_NPU.md`, `DESIGN_LOG.md`) and `EXPERIMENT_INDEX.md`, which lists every run with its
  settings and the exact commands of the final configurations. `npu_logs/` holds the logs and weight-norm
  traces of the NPU mechanism runs.
- `report/`, `proposal/`, `poster/`: LaTeX source and PDFs; the poster is built by `poster/render.sh`.

## Running

The data are the GPT-2 tokenised FineWeb shards of the speedrun (`data/cached_fineweb10B.py` in the upstream
repository). On four H100s the final configuration is

```bash
MUON_IMPL=dist DEVICE_BS=128 LOG_EVERY=50 DDP_GAV=1 FOREACH_MOM=1 DDP_BUCKET_MB=200 \
WARMDOWN_ITERS=1700 MUON_WD=0.8 SOFTCAP=15 UNET=1 MOM_WARMUP=300 ADAM_LR_MULT=1.5 MUON_LR_MULT=1.2 \
NUM_ITERS=3700 torchrun --standalone --nproc_per_node=4 src/train_gpt2_exp.py
```

See `experiments/EXPERIMENT_INDEX.md` for the NPU commands and all other settings.
