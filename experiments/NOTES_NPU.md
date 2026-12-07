# Ascend 910C Experiment Log (ME2605 Cross-Hardware Migration)

Hardware: Course Compute Ascend 910C cluster (`trainnn.work/course`), 4 physical Ascend 910C cards = 8 dies (`--nproc_per_node=8`, 64 GB HBM per die, ~61.27 GiB usable), openEuler aarch64, CANN 8.5.0, PyTorch `2.7.1+cpu` + `torch-npu 2.7.1.post2`, HCCL backend.
Shared dataset: `/mnt/model/NN_Training/share/fineweb10B` (104 FineWeb shards, identical binary format and validation tokens = 10,485,760 as H100).
Baseline: `record_005_modern_arch` from `modded-nanogpt-npu` (official Ascend 910C port of record #5, 5100 steps, global batch 512, `device_batch_size=32`, `accum=2` on 8 dies).
Unified script: `src/train_gpt2_npu.py` (deployed to `/mnt/model/NN_Training/260010018/nanogpt_npu/train_gpt2_npu.py`).

## 1. Single-die operator micro-benchmarks & step-time breakdown (`atlas-10`, 2026-11-29)

### 1.1 Operator micro-benchmarks (`experiments/bench_breakdown_npu.py`, die 0, `TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1`)

- **Muon Newton-Schulz (5 iterations, 72 matrices: 48× 768×768, 12× 3072×768, 12× 768×3072):**
  - `orig` (72 sequential): **28.61 ms**
  - `batched` (canonical 48×768×768 + 24×768×3072): **16.78 ms**
  - `8-die local share` (6 attn + 3 MLP, eager): **1.72 ms** (16.6× less compute per die)
  - `8-die local share` (`torch.compile(..., backend='npu')`): **1.60 ms**
  - Precision vs fp32 NS5 reference: `orig rel_err = 0.0238`, `batched rel_err = 0.0237` (identical; cf. 1.6–1.7% on H100).
  - Design note for 8 dies: naive per-shape grouping (48 / 12 / 12) cannot split 12 evenly across 8 dies (`12 % 8 != 0`). Merging transposed `(3072, 768)` and `(768, 3072)` into one canonical `(768, 3072)` batch of 24 matrices makes both groups divisible by 8 (`48/8=6`, `24/8=3`) with zero wasted compute.

- **Attention (`T=1024`, 6 heads × 128, causal fwd+bwd):**
  - `B=32`: `F.sdpa` 3.47 ms/layer (41.7 ms / 12L) vs `torch_npu.npu_fusion_attention` (BSND) **2.71 ms/layer (32.6 ms / 12L)** → 1.28× faster.
  - `B=64`: `F.sdpa` 6.79 ms/layer (81.5 ms / 12L) vs `torch_npu.npu_fusion_attention` (BSND) **5.27 ms/layer (63.2 ms / 12L)** → 1.29× faster.

- **Output layer cross-entropy & logit soft-capping (`V=50304`, `T=1024`):**
  Major cross-hardware divergence vs H100 (where TorchInductor fused cast+tanh so `CAP_BF16=1` saved 0 ms):
  | Variant | B=32 (ms / peak GiB) | B=64 (ms / peak GiB) |
  |---|---|---|
  | `F.cross_entropy` (fp32 logits) | 51.85 ms / 22.55 GiB | 103.51 ms / 44.04 GiB |
  | `npu_cross_entropy_loss` (bf16) | **13.55 ms / 10.27 GiB** | **27.34 ms / 19.48 GiB** |
  | `softcap + F.ce` (fp32) | 123.17 ms / 34.83 GiB | **OOM (>56.3 GiB)** |
  | `softcap(bf16) + npu_ce` (eager) | 58.97 ms / 16.41 GiB | 118.59 ms / 31.76 GiB |
  | `softcap_comp(bf16) + npu_ce` (`backend='npu'`) | **39.33 ms / 16.41 GiB** | **78.87 ms / 31.76 GiB** |
  - Accuracy check (`softcap_comp(bf16) + npu_ce` vs fp32 `softcap + F.ce`): `grad_rel_err = 0.00110` (0.11%, pure bf16 rounding).
  - Also tested Python-level chunked `lm_head + softcap + npu_ce` (`ChunkedHeadCE` autograd Function, `B=64`, `N=65536`):
    - `full_bf16_npu_ce (no cap)`: 124.36 ms / 13.34 GiB
    - `full_bf16_cap_comp + npu_ce`: **175.99 ms / 19.48 GiB**
    - `chunk=16384 / 8192 / 4096 bf16_cap + npu_ce`: 280.4 / 282.4 / 294.6 ms (peak 12.0 / 6.7 / 4.0 GiB) → negative for speed (saves 13 GiB HBM, but recomputing `lm_head` + eager chunk loop costs +106 ms).
  - `AdamW` on `lm_head` (50304×768): standard `fused=False` 2.73 ms vs `NpuFusedAdamW` 2.74 ms (negligible difference for 1 parameter).

### 1.2 Single-die full step-time breakdown (`experiments/bench_step_npu.py`, die 1, 64 seq/die)

| Config | fwdbwd (ms) | adam (ms) | muon (ms) | step_wall (ms) | peak HBM |
|---|---|---|---|---|---|
| Baseline exact (`MB=32×2`) | 909.18 | 2.85 | 27.34 | **939.80** | 39.10 GiB |
| Baseline + `TASK_QUEUE=2 CPU_AFFINITY=1` | 912.12 | 2.85 | 27.33 | 942.62 | 39.10 GiB |
| Stage 1 NPU ops + BatchedMuon (`MB=32×2`) | **498.47** | 2.84 | 19.79 | **521.25** | **21.99 GiB** |
| Stage 1 NPU ops + BatchedMuon (`MB=64×1`) | 515.28 | 2.78 | 19.61 | 537.82 | 41.75 GiB |
| Stage 1 + `SOFTCAP=15 CAP_BF16=1 CAP_COMPILE=1 UNET=1` (`MB=32×2`) | 561.15 | 2.84 | 19.70 | **583.84** | 25.15 GiB |

Note: Another reversal vs H100 — on 1 die, `MB=32×2` (521 ms, 22 GiB) is *faster* than `MB=64×1` (538 ms, 42 GiB) because `32×1024` tokens already saturates the Ascend 910C AI cores while doubling micro-batch inflates activation memory and hurts cache efficiency. Verified on 8 dies with HCCL below.

### 1.3 8-die smoke & math-equivalence verification (`atlas-10`, dies 2..9, `SEED=42`, 15 steps)
- Baseline (`record_005_modern_arch`): step 0 val `15.9788`, step 15 train `13.0167`, `955.47 ms/step`, peak `40505 MiB`.
- Stage 1 full (`FUSE_QKV=0` for identical RNG init): step 0 val `15.9788`, step 15 train `13.0000`, `528.78 ms/step` (−44.7%), peak `23669 MiB`.
- Stage 2 full (`FUSE_QKV=1`, `SOFTCAP=15`, `CAP_BF16=1`, `CAP_COMPILE=1`, `UNET=1`, `MUON_WD=0.8`, `NORM_LOG=1`): step 15 `581.10 ms/step`, peak `25757 MiB`, `log_norms.jsonl` generated cleanly.

## 2. Dedicated 4× Ascend 910C (8-die) Stage 1 A/B & HCCL bucket sweep (`runs/npu_ab/`, `atlas-17`)

Measured on dedicated training node `atlas-17` (`visible=0..7`, 4 cards = 8 dies), synced via `torch.npu.synchronize()` (10 untimed warmup + 60–80 timed steps):

| # | Tag | Config summary | ms/step | Δ vs base | Peak HBM (MiB) |
|---|---|---|---|---|---|
| 01 | `01_base_ctrl` | Baseline (`record_005_modern_arch` exact, `BS=32×2`) | **957.51** | — | 40,504 |
| 02 | `02_host_env` | `+ TASK_QUEUE=2 CPU_AFFINITY=1` | 960.76 | +0.3% | 40,504 |
| 03 | `03_muon_dist` | `+ MUON_IMPL=dist (48+24) FOREACH LOG=50` | **938.17** | −2.0% | 40,504 |
| 04 | `04_base_bs64` | `03 + DEVICE_BS=64` (no grad accum) | **OOM** | >61.27 GiB | OOM (51.4+12.3 GiB) |
| 05 | `05_npu_attn` | `03 + NPU_ATTN=1` (`npu_fusion_attention`) | **922.60** | −3.6% | 39,884 |
| 06 | `06_npu_rope_norm` | `05 + NPU_ROPE=1 NPU_NORM=2` (`npu_rotary_mul` + fused add+RMSNorm) | **749.28** | −21.7% | 40,076 |
| 07 | `07_npu_relu2_qkv` | `06 + NPU_RELU2=1 FUSE_QKV=1` | **599.62** | −37.4% | 35,468 |
| 08 | `08_npu_ce` | `07 + NPU_CE=1` (`npu_cross_entropy_loss` bf16) | **522.69** | −45.4% | **22,988** |
| 09 | `09_npu_all_bs64` | `08 + DEVICE_BS=64 SKIP_DIV1=1` | 536.18 | −44.0% (+13.5 ms vs `08`) | 43,226 |
| 10 | `10_ddp_b25` | `08 + DDP_GAV=1 DDP_STATIC=1`, bucket 25 MB | 519.96 | −45.7% | 22,517 |
| 11 | `11_ddp_b50` | bucket 50 MB | 520.73 | −45.6% | 22,517 |
| 12 | `12_ddp_b100` | **bucket 100 MB (Stage 1 best)** | **518.87** | **−45.8%** | **22,517** |
| 13 | `13_ddp_b200` | bucket 200 MB | 519.39 | −45.8% | 22,517 |
| 14 | `14_ddp_b400` | bucket 400 MB | 521.58 | −45.5% | 22,517 |
| 15 | `15_ddp_b100_bs64` | `12 + DEVICE_BS=64 SKIP_DIV1=1` | 535.36 | −44.1% (+16.5 ms vs `12`) | 43,226 |
| 16 | `16_s2_cap_fp32` | `12 + SOFTCAP=15 (fp32) UNET=1` | **723.26** | +39.4% over Stage 1! | 35,189 |
| 17 | `17_s2_cap_bf16` | **`12 + SOFTCAP=15 CAP_BF16=1 CAP_COMPILE=1 UNET=1`** | **582.43** | **+12.2% over Stage 1 (−140.8 ms vs fp32 cap!)** | **25,757** |
| 18 | `18_s2_cap_bf16_b64` | `17 + DEVICE_BS=64 SKIP_DIV1=1` | 600.28 | +17.9 ms vs `17` | 49,706 |

Key cross-hardware findings (4× H100 vs 4× Ascend 910C):
1. Eager-mode elementwise & CE overhead dominates on 910C (400 ms/step = 42% of baseline), whereas `torch.compile` already eliminated it in the H100 baseline.
2. `DEVICE_BS=64` (removing grad accum) OOMs on baseline and is +13.5–17.9 ms **slower** (+20 GiB HBM) even with NPU ops — opposite of H100 (`DEVICE_BS=128` saved 7.9%).
3. HCCL bucket size (25–400 MB) is nearly flat (±1.5 ms, shallow min at 100 MB), unlike H100 NVLink where 25→200 MB saved 10 ms.
4. **Soft-cap reversal**: on H100, `CAP_BF16=1` saved 0.0 ms (Inductor fused cast+tanh). On 910C, naive fp32 soft-cap adds +204 ms/step (`518.9 → 723.3 ms`), completely erasing the 27.5% step reduction of Stage 2 (2676 s vs Stage 1's 2646 s). Our compiled bf16 soft-cap + `npu_cross_entropy_loss` cuts step time by **−140.8 ms/step** (`723.3 → 582.4 ms`), making Stage 2 beat Stage 1 cleanly!

## 3. Full 4× Ascend 910C (8-die) training runs

### 3.1 Final recipe (`npu_s2_wd08_n3700`, 3700 steps, Stage 1 best + `SOFTCAP=15 CAP_BF16=1 CAP_COMPILE=1 MOM_WARMUP=300 UNET=1 WARMDOWN_ITERS=1700 ADAM_LR_MULT=1.5 MUON_LR_MULT=1.2 MUON_WD=0.8`)
Jobs `npu-s2-final-3x` (`r1..r3`, 2026-11-29) & `npu-finish-all` (`r4..r5`, 2026-11-30):
| Run | Final val loss | Train time | ms/step | Peak HBM (MiB) | Notes |
|---|---|---|---|---|---|
| `npu_s2_wd08_n3700/r1` | **3.2702** | 2143.4 s | 580.87 | 25,758 | `NORM_LOG=1`: step 3700 `W1=91.06, W2=96.90, WQ=41.79, WV=58.71, mlp_out=6.56, resid=13.67` |
| `npu_s2_wd08_n3700/r2` | **3.2751** | 2142.1 s | 580.52 | 25,757 | |
| `npu_s2_wd08_n3700/r3` | **3.2699** | 2144.3 s | 581.10 | 25,757 | |
| `npu_s2_wd08_n3700/r4` | **3.2749** | 2142.3 s | 580.56 | 25,757 | Job 8 (`npu-finish-all`) |
| `npu_s2_wd08_n3700/r5` | **3.2759** | 2141.0 s | 580.21 | 25,757 | Job 8 (`npu-finish-all`) |
| **Mean ± std (5/5 pass)** | **3.2732 ± 0.0029** (`p=0.0031`) | **2142.6 ± 1.3 s (35.71 min)** | **580.65** | **25,757 (25.15 GiB)** | All 5/5 well below 3.28 (−56.0%, 2.27× vs 3-run base) |

### 3.2 Unmodified baseline (`npu_baseline5`, `record_005_modern_arch`, 5100 steps, `DEVICE_BS=32`, `accum=2`, `MUON_IMPL=orig`, `LOG_EVERY=1`)
Jobs `npu-base-r1` (`r1`, 2026-11-29) & `npu-finish-all` (`r2..r3`, 2026-11-30):
| Run | Final val loss | Train time | ms/step | Peak HBM (MiB) |
|---|---|---|---|---|
| `npu_baseline5/r1` | **3.2769** | 4869.5 s (81.16 min) | 956.69 | 40,505 |
| `npu_baseline5/r2` | **3.2756** | 4872.9 s (81.21 min) | 957.35 | 40,505 |
| `npu_baseline5/r3` | **3.2771** | 4874.4 s (81.24 min) | 957.63 | 40,505 |
| **Mean ± std (3/3 pass)** | **3.2765 ± 0.0008** (`p=0.0094`) | **4872.3 ± 2.5 s (81.20 min)** | **957.22** | **40,505 (39.56 GiB)** |

### 3.3 Stage 1 only (`npu_stage1`, identical math to record #5, 5100 steps, `DDP_BUCKET_MB=100`, all NPU ops + 8-die canonical BatchedMuon)
Job `npu-stage1-3x` (ID `b2e0c93a-163c-455a-a9c5-8253a7a26050`, 2026-11-29 21:47–2026-11-30 00:15):
| Run | Final val loss | Train time | ms/step | Peak HBM (MiB) |
|---|---|---|---|---|
| `npu_stage1/r1` | **3.2761** | 2634.6 s | 517.60 | 22,517 |
| `npu_stage1/r2` | **3.2782** | 2634.7 s | 517.62 | 22,517 |
| `npu_stage1/r3` | **3.2765** | 2637.5 s | 518.18 | 22,517 |
| **Mean ± std (3/3 pass)** | **3.2770 ± 0.0011** | **2635.6 ± 1.7 s (43.93 min)** | **517.80** | **22,517** |

Reduction vs `npu_baseline5/r1` (4869.5 s): **−45.9% (1.85×)** with identical training mathematics and −44.4% peak HBM (40,505 → 22,517 MiB).

### 3.4 4-way weight-norm & MLP-vs-Attention mechanism replication (`npu_s3_norm`, 3700 steps, `NORM_LOG=1`) + standalone Muon WD (`npu_s1_wd08_n4800/r1`)
Job `npu-mech-4x` (ID `96f1ebc1-84ba-4077-a932-5d18fcb39e2b`, 2026-11-30 00:17–03:09):
| Decay applied to (3700 steps) | Final val loss | Train time | `‖W1‖_F` | `‖W2‖_F` | `‖WQ‖_F` | `‖WV‖_F` | RMS MLP out | RMS resid |
|---|---|---|---|---|---|---|---|---|
| none (`npu_s3_norm/nowd`) | 3.2840 ✗ | 2142.8 s | 142.68 | 150.84 | 66.36 | 97.56 | 15.51 | 38.27 |
| attention only (`npu_s3_norm/attnonly`) | 3.2863 ✗ | 2141.8 s | 137.78 | 144.91 | 42.10 | 64.23 | 8.86 | 20.93 |
| MLP only (`npu_s3_norm/mlponly`) | **3.2721 ✓** | 2138.7 s | 96.74 | 100.81 | 65.96 | 89.50 | 12.79 | 25.07 |
| all matrices (`npu_s2_wd08_n3700/r1`) | **3.2702 ✓** | 2143.4 s | 91.06 | 96.90 | 41.79 | 58.71 | 6.56 | 13.67 |

Standalone Muon WD 0.8 on Stage 1 (unchanged record #5 model/recipe, 4800 steps):
- `npu_s1_wd08_n4800/r1`: **3.2770 ✓**, **2478.6 s** (`517.45 ms/step`, peak `22,517 MiB`, −49.1% vs baseline r1).

Exact replication of H100 Section 6.5: every weight norm equilibrium (`91.1 / 96.7 / 137.8 / 142.7` vs H100 `92 / 97 / 137 / 142`) and the falsification of the activation-RMS hypothesis (`attnonly` has smaller activations `8.86 / 20.93` than `mlponly` `12.79 / 25.07` yet fails at `3.2863`) reproduce quantitatively on Ascend 910C.

### 3.5 3600-step frontier (`npu_s2_wd08_n3600`, 3/3 pass) & standalone Muon WD 0.8 (`npu_s1_wd08_n4800`, 3/3 pass)
Job `npu-s2-3600-s1wd` (ID `44ff68f2-6a29-425e-b0e6-f6b7be08f621`, `10.1.30.14`, 2026-11-30 14:28–18:03):

| Group / Run | Steps | Final val loss | Train time | ms/step | Peak HBM (MiB) |
|---|---|---|---|---|---|
| `npu_s2_wd08_n3600/r1` | 3600 | **3.2757** | 2082.8 s | 580.17 | 25,757 |
| `npu_s2_wd08_n3600/r2` | 3600 | **3.2757** | 2082.7 s | 580.13 | 25,757 |
| `npu_s2_wd08_n3600/r3` | 3600 | **3.2734** | 2084.7 s | 580.68 | 25,757 |
| **Mean ± std (3/3 pass)** | **3600** | **3.2749 ± 0.0013** | **2083.4 ± 1.1 s (34.72 min)** | **580.33** | **25,757** |
| `npu_s1_wd08_n4800/r1` | 4800 | **3.2770** | 2478.6 s | 517.45 | 22,517 |
| `npu_s1_wd08_n4800/r2` | 4800 | **3.2766** | 2480.0 s | 517.75 | 22,517 |
| `npu_s1_wd08_n4800/r3` | 4800 | **3.2764** | 2479.9 s | 517.73 | 22,517 |
| **Mean ± std (3/3 pass)** | **4800** | **3.2767 ± 0.0003** | **2479.5 ± 0.8 s (41.33 min)** | **517.64** | **22,517** |

### 3.6 Causal intervention: static higher MLP LR (no WD) vs dynamic weight-decay equilibrium (`npu_s3_causal`) & 3600-step `r4/r5` (5/5 pass, `p = 0.0016`)
Job `npu-causal-5x` (ID `b4989c4a-f0ba-4152-9ea4-40f34cb11d20`, `10.1.30.14`, 2026-11-30 18:55–21:35):

| Intervention (3700 steps, `NORM_LOG=1`) | Final val loss | `‖W₁‖_F` @2000 | `‖W₂‖_F` @2000 | `‖ΔW₁‖/‖W₁‖` @2000 | `‖W₁‖_F` @3700 | RMS MLP out | RMS resid |
|---|---|---|---|---|---|---|---|
| `nowd` (MLP LR ×1.0, WD 0) | 3.2840 ✗ | 125.99 | 132.01 | 0.527% | 142.68 | 15.51 | 38.27 |
| `mlplr14_nowd` (MLP LR ×1.4, WD 0) | 3.2803 ✗ | 168.71 (1.34×) | 177.23 (1.34×) | 0.551% | 192.58 | 21.73 | 54.21 |
| `mlplr18_nowd` (MLP LR ×1.8, WD 0) | 3.2873 ✗ | 210.90 (1.67×) | 219.35 (1.66×) | 0.566% | 241.93 | 28.85 | 69.10 |
| `mlponly` (MLP LR ×1.0, MLP WD 0.8) | **3.2721 ✓** | **97.33** | **101.35** | **0.682%** | **96.74** | 12.79 | 25.07 |
| `all` (MLP LR ×1.0, All WD 0.8) | **3.2702 ✓** | **93.68** | **98.96** | **0.708%** | **91.06** | 6.56 | 13.67 |

Finding: Static MLP LR scaling WITHOUT weight decay CANNOT reproduce weight decay's gain (`3.2803` at ×1.4, `3.2873` at ×1.8 vs `3.2721` with MLP WD 0.8). Without decay, `‖W₁‖_F` and `‖W₂‖_F` expand nearly proportionally to `η_MLP` (`1.34×` and `1.67×`), absorbing the LR multiplier so the step-2000 relative step stays trapped near `0.55–0.57%` instead of `0.68–0.71%`. Only decoupled weight decay breaks scale-free norm growth and maintains rotational-equilibrium effective LR until warm-down.

3600-step additional seeds (`npu_s2_wd08_n3600`):
- `r4`: **3.2750 ✓**, **2083.0 s** (`580.23 ms/step`)
- `r5`: **3.2778 ✓**, **2082.5 s** (`580.08 ms/step`)
- **5/5 pass**: `3.2757 / 3.2757 / 3.2734 / 3.2750 / 3.2778` → mean **`3.2755 ± 0.0016`**, one-sided $t$-test **$p = 0.0015 < 0.01$**; time **`2083.1 ± 0.9 s` (`34.72 min`, −57.2%, 2.34× vs 3-run baseline)**.

### 3.7 Completion status (Job 8 `npu-finish-all`, 2026-11-30)
All **24 full 4× Ascend 910C (8-die) runs** plus **18 dedicated 8-die A/B timing runs** and single-die micro-benchmarks are complete, locally archived under `experiments/npu_logs/`, and server `ckpt.pt` artifacts have been cleaned (`30G → 6.3M`).

### 3.8 Job 9 `npu-mech2-7x` (2026-12-04): when must Muon WD act? spectra, gradients, momentum β
Suite `scripts/npu_mech2.sh`, final recipe at 3700 steps (warm-down 2000→3700), `NORM_LOG=1 SPEC_LOG=1`. New switches in
`train_gpt2_npu.py`: `MUON_WD_START` / `MUON_WD_END` (decay only for start ≤ step < end), `SPEC_LOG=1` (σmax, stable rank,
σmax/σ(10th pct) of `mlp.c_fc` / `mlp.c_proj` per layer, plus grad norms at each validation).

**WD timing (single runs; 5-run full-WD reference 3.2699–3.2759, mean 3.2732, std 0.0028):**

| window | val loss | ‖W₁‖_F @1000 | @2000 | @3700 |
|---|---|---|---|---|
| none (`npu_s3_norm/nowd`) | 3.2840 ✗ | 89.5 | 126.0 | 142.7 |
| only in warm-down (`wd_from2000`) | 3.2817 ✗ | 89.5 | 125.9 | 110.4 |
| only before warm-down (`wd_until2000`) | 3.2771 ✓ (barely) | 76.3 | 93.4 | 115.0 |
| from step 1000 (`wd_from1000`) | **3.2712 ✓** | 89.4 | 99.9 | 95.0 |

Reading: decay switched on only at warm-down is nearly useless since its strength η·λ shrinks with η; switching it off at
warm-down lets the norm regrow (93→115) and keeps ~half the gain; the first 1000 steps of decay are not needed.

**Update (Job 10 `npu-mech3-rep6`, `scripts/npu_mech3.sh`, 2 more runs per window → `npu_s5_timing_rep/*_r2,_r3`):**

| window | runs | mean | range |
|---|---|---|---|
| none | 3.2840, 3.2816 | 3.2828 | |
| only in warm-down | 3.2817, 3.2787, 3.2777 | 3.2794 | 0.0040 |
| from step 1000 | 3.2712, 3.2772, 3.2817 | 3.2767 | 0.0105 |
| only before warm-down | 3.2771, 3.2731, 3.2751 | 3.2751 | 0.0040 |
| whole run (5) | 3.2699–3.2759 | 3.2732 | |

Norms reproduce within 1%. Revised reading: of the 0.0096 gap, warm-down-only recovers ~1/3, before-warm-down ~80%,
from-1000 ~2/3. The first single from1000 run (3.2712) was the lucky one: early decay *is* needed. Decay pays off while η is
high; the final norm is not what matters (from1000 ends at 95, until2000 at 115, yet until2000 is better).

**Toy model (`experiments/toy_muon_wd.py`, CPU, 3 seeds; logs in `npu_logs/toy/`):** ‖W₁‖ scales with LR without decay
(74.0 / 102.5 / 131.4 at ×1.0/1.4/1.8, rel. step fixed 0.30%); decay gives rel. step 0.54%; plateau 40.9 with momentum 0.95
(cos(u_t,u_{t-1}) ≈ 0.66) vs 9.14 with momentum 0 against the uncorrelated prediction 9.05. Final MSE ≈ 1e-3 for all
settings: the toy shows the mechanics, not a loss gain.

**Spectra and gradients (`npu_s4_spec`, single runs):** all-WD 3.2670 ✓, no-WD 3.2816 ✗. For `mlp.c_fc` (mean over 12 layers):
σmax 8.50 vs 13.28 at the end (tracks ‖W‖_F), but stable rank 119.3 vs 119.1 and σmax/σ(10%) 4.42 vs 4.42 — the decay rescales,
it does not reshape the spectrum (`c_proj`: srank 119.3 vs 116.4, cond 4.54 vs 4.60). Grad norm ∝ 1/‖W‖: ‖W‖·‖∇W‖ ≈ 2.7 vs 2.8
at step 2000. Consistent with the effective-LR explanation only.

**Muon momentum β (`npu_s4_mom`, WD 0.8 all, single runs):** β=0.90 3.2831 ✗ (‖W₁‖ 65.8 @2000, rel. step 1.43× vs 0.95,
behind from the start: 3.6637 vs 3.6410 @1000); β=0.95 3.2670 (`npu_s4_spec/all`); β=0.98 3.2736 ✓ (‖W₁‖ 151.1, rel. step 0.62×).
Plateau height grows with β as the toy predicts, but the loss does not follow the relative step → the effective-LR
explanation holds at fixed β only; update direction quality (noise averaging) matters too. Stable rank changes with β (133 / 119 / 113),
unlike with WD.
Job 9 total: 7/7 runs DONE, ckpts removed. Full NPU tally: 31 full four-card runs.
