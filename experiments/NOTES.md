# Experiment log (baseline: modded-nanogpt record #5, 4×H100)

All numbers below were measured by us on SenseCore H100 80GB (torch 2.8). Training jobs use the
NGC 25.06 image (torch 2.8.0a0); the single-GPU bench uses pip torch 2.8.0+cu128 on test-1.

## 1. Where does a training step spend its time? (2026-11-15)

Script: `experiments/bench_breakdown.py` (loads model + Muon verbatim from the record script).
One H100 doing the per-GPU work of the 4-GPU run (micro-batch 64 × 2 accumulation = 128 seq):

| part            | ms/step |
|-----------------|---------|
| forward+backward| ~280    |
| Muon step       | ~19–36 (varies run to run) |
| AdamW (lm_head) | 0.5     |
| total           | ~300    |

The real 4-GPU run measures ~299 ms/step, i.e. inter-GPU communication is almost fully hidden,
so single-GPU measurements are a good proxy for per-step time.

Observation: Muon calls Newton-Schulz once per matrix (72 matrices × 5 iterations → thousands of small
kernels). Every GPU repeats the same work. This looks launch-bound rather than FLOP-bound.

## 2. Idea A — batched Newton-Schulz (same math)

Group the parameters by shape (768×768 ×48, 3072×768 ×12, 768×3072 ×12) and run the identical
quintic Newton-Schulz iteration on each group with one batched matmul (`torch.bmm` via `@`).
Each matrix is still normalized by its own Frobenius norm; scale factor unchanged.

- Isolated optimizer step: 28.3 ms → 7.9 ms (`experiments/bench_muon.py`).
- Numerical check (`experiments/check_ns_precision.py`): error vs. an fp32 run of the same iteration is
  1.6–1.7% for the original bf16 code and 1.5–1.7% for the batched code → the difference between them
  is bf16 rounding noise, not a change of algorithm.
- Variant `dist`: each of the 4 GPUs orthogonalizes 1/4 of every shape group, then `all_gather`.

## 3. Idea B — micro-batch 128 instead of 64×2 accumulation (same math)

Global batch stays 512 sequences; on 4 GPUs this removes gradient accumulation.
Peak memory 59 GiB (fits in 80 GB). Forward+backward 280 → 258 ms.
Alone it does not help, because the original Muon step gets slower/noisier (32–47 ms).

## 4. Combined (3 repeats × 60 steps each, `exp/bench_repeat.log`)

| config                    | fwd+bwd | Muon | step (ms)   |
|---------------------------|---------|------|-------------|
| orig Muon, MB 64×2        | 282–291 | 22–36| 305–329     |
| orig Muon, MB 128         | 257–259 | 32–47| 291–307     |
| batched Muon, MB 64×2     | 293–303 | 8    | 302–312     |
| **batched Muon, MB 128**  | 260–262 | 8    | **268–270** |

→ ~10–12% less time per step with identical training math. To be confirmed:
- `runs/exp_batched128_1gpu/r1` — full 5100-step run on 1 GPU (quality check: final val loss ≈ 3.28?)
- `runs/exp_dist128/r1` — full 4-GPU run (wall-clock time-to-3.28 vs. baseline)

Code: `src/train_gpt2_exp.py` (switches `MUON_IMPL=orig|batched|dist`, `DEVICE_BS`, `SDPA`).

## 5. Kernel profile of forward+backward (`experiments/profile_step.py`, torch.profiler)

Measured while test-1 was shared with another run → absolute ms inflated, proportions still useful:
matmul 54%, attention 23% (PyTorch picked FlashAttention-2), fused Triton elementwise/norm/CE 23%.

## 6. Idea C — cuDNN attention backend (exact attention, same math)

`experiments/bench_sdpa.py`, causal attention fwd+bwd at our shapes (6 heads × 128, T=1024):

| backend            | fwd+bwd | rel. diff vs flash (out / dq) |
|--------------------|---------|-------------------------------|
| FlashAttention-2   | 2.55 ms | —                             |
| **cuDNN (sm90)**   | 1.56 ms | 1.6e-3 / 3.2e-3               |
| mem-efficient      | 4.47 ms | 1.6e-3 / 3.7e-3               |

The cuDNN difference is the same size as the mem-efficient one, i.e. bf16 rounding.

Pitfall found (`experiments/check_sdpa_compile.py`): the global switches
`torch.backends.cuda.enable_flash_sdp(False)` etc. did **not** give cuDNN — the call fell back to the slow
math kernel (in eager and under torch.compile). Wrapping the call in
`torch.nn.attention.sdpa_kernel([SDPBackend.CUDNN_ATTENTION])` does select the cuDNN kernels under compile
(verified by kernel names `cudnn_generated_fort_native_sdpa_sm90_flash_*`). Attention time in the profile:
16.2 → 10.0 ms.

## 7. Results so far (2026-11-15 ~02:30)

Baseline (4×H100, record #5 unchanged):

| run | final val loss | train time | ms/step |
|-----|----------------|------------|---------|
| r1  | 3.2797 | 1526.6 s (25.4 min) | 299.9 |
| r3  | 3.2811 | 1537.5 s (25.6 min) | 302.1 |
| r2  | 3.2777 | 1542.3 s (25.7 min) | 303.0 |
| **mean ± std** | **3.2795** | **1535.5 ± 8.1 s (25.6 min)** | 301.7 |

(vs. this baseline, exp_full 1389.7 s = −9.5%.)

Quality check, batched Muon + MB128, 1 GPU (accumulation), full 5100 steps:
val loss 3.2808 @5000, **3.2772 @5100** → reaches the 3.28 target like the baseline (same math).

4-GPU `exp_dist128/r1` (dist Muon + MB128): final val **3.2782**, train time **1388.5 s** (272.8 ms/step)
→ **−9.6%** vs baseline mean. Slightly
less than the 1-GPU estimate (10–12%) → cuDNN attention needed to clear 10% with margin.

### Update ~04:30

- `exp_full/r1` (4-GPU, dist + MB128 + SDPA=cudnn): val **3.2761** @5100, train time **1389.7 s**,
  273.0 ms/step → only 9.3% faster than baseline mean (1532 s). Same ms/step as exp_dist128 (272.9) →
  **cuDNN had no effect in the NGC 25.06 image**, although the log confirms SDPA=cudnn was set.
- Whole-step A/B on unshared test-1 GPU (pip torch 2.8.0, batched Muon, MB128, 3 pairs × 60 steps):
  default 269.6 / 273.8 / 269.5 ms vs cuDNN 261.4 / 258.3 / 262.1 ms → **−3.8%** (smaller than the
  attention micro-benchmark suggested: attention is only ~1/4 of fwd+bwd).
- Diagnosing NGC image: job `diag-ngc-sdpa` → `exp/diag_ngc.log`. Plan B: run jobs with pip torch 2.8.0.
- test-1 was pre-empted at 03:47; venv now rebuilt on AFS (`/zzl/260010018/nanogpt/venv28`).

### Update ~05:00 — why cuDNN did nothing on 4 GPUs (`exp/diag_ngc.log`)

NGC 25.06 PyTorch (2.8.0a0+nv25.06, cuDNN 9.10) **already picks cuDNN attention by default** (profile with
SDPA=default shows only `cudnn_generated_fort_native_sdpa_sm90_*` kernels; even eager + default flags →
cuDNN). So the baseline already had it; Idea C gives nothing in this environment. The 3.8% above is
relative to pip torch's FlashAttention-2 default — keep it as a finding about defaults, not a gain.
Attention in NGC is only 12% of fwd+bwd (vs 23% with flash).

Corollary: NGC 1-GPU fwd+bwd ≈ cuDNN number (~260 ms/step at MB128) but 4-GPU step = 273 ms →
~13 ms (~5%) of per-step overhead on 4 GPUs (communication / host syncs).

## 8. Idea D — host overhead / communication switches (same math), `scripts/hostopt_ab.sh`

Candidate overheads seen in the training loop:
- `train_loss.item()` every step on rank 0 (CPU waits for the GPU every step) → `LOG_EVERY=N`
- `x.cuda()` from pageable memory is synchronous → CPU cannot queue backward while forward runs → `FAST_LOADER=1`
- DDP gradient copy into buckets → `DDP_GAV=1`; bucket size → `DDP_BUCKET_MB`
- Muon momentum: 3 tiny ops × 72 matrices → `FOREACH_MOM=1`; `p.grad /= 1` loop → `SKIP_DIV1=1`

4-GPU A/B, 400 steps each (steps 10–400 timed, synchronized), `runs/hostopt/*.txt`:

| variant | ms/step |
|---------|---------|
| A control (dist + MB128) | 275.7, 275.2 |
| B FAST_LOADER only | 304.9 (?? outlier, repeat queued) |
| C LOG_EVERY=50 | 272.2 |
| D DDP_GAV | 273.8 |
| E FOREACH_MOM + SKIP_DIV1 | 272.9 |
| F all, bucket 25 MB | 270.0, 272.2 |
| **G all, bucket 100 MB** | **265.5** |

Each small switch ≈ −1%; bigger DDP buckets look like the main lever (fewer, larger all-reduces).
Sweep + repeats, `runs/hostopt2/` (`scripts/hostopt_ab2.sh`):

| variant (all = LOG_EVERY=50 DDP_GAV FOREACH_MOM SKIP_DIV1 FAST_LOADER) | ms/step |
|---|---|
| control (3rd repeat) | 275.1 → control mean of 3 = **275.3** |
| FAST_LOADER only (repeat) | 275.4 → no effect; the 304.9 was an outlier |
| all, 50 MB | 268.0 |
| all, 100 MB (×3 total) | 265.5, 265.5, 268.5 |
| all but FAST_LOADER, 100 MB | 266.0 |
| **all, 200 MB** | **264.6** |
| all, 400 MB | 264.1 |

→ ≈ −4% from fewer/larger DDP all-reduces + removing per-step syncs. Chosen: all but FAST_LOADER, 200 MB.
Full 5100-step run `runs/exp_hostopt/r1` (one pre-emption + resume): val **3.2770**, train time
**1346.95 s** (264.6 ms/step) → **−12.3%** vs baseline mean. ✅ Stage-1 fallback reached.
(Env: MUON_IMPL=dist DEVICE_BS=128 LOG_EVERY=50 DDP_GAV=1 FOREACH_MOM=1 SKIP_DIV1=1 DDP_BUCKET_MB=200)

Stage-2 result: `s2_1gpu/n4800_wd1800` → val 3.2856 @4750, **3.2846 @4800** ✗ (misses 3.28).
Cutting 300 steps costs ~0.008 loss; warmdown 1800 did not make up for it.

`s2_1gpu/n5100_wd1800` (5100 steps, warmdown 1800): 3.2786 @5000, **3.2757 @5100**
(vs wd1450 on 1 GPU: 3.2808 @5000, 3.2772 @5100) → longer warmdown helps slightly (~0.002, near noise).
`s2_1gpu/n5100_wd2400`: 3.2804 @5000, 3.2783 @5100 → worse than 1800; no monotone trend (noise-level).

Stage-1 repeats (4-GPU, best config): r1 3.2770 / 1347.0 s, r2 3.2747 / 1362.5 s, r3 3.2749 / 1354.0 s
→ **1354.5 ± 7.8 s, val 3.2755, −11.8%** (slowest run −11.3%). 4-GPU repeats exp_hostopt r2/r3 resubmitted 12:22
(lost 6 h: the supervisor only resubmits suspended jobs and never made the first submission).

## 9. Stage 2 — shorter schedule (1-GPU quality test on test-1)

`runs/s2_1gpu/n4800_wd1800`: 4800 steps (−5.9%) with warmdown 1800 instead of 1450 (pending, ~90 min).
Our full runs end at 3.276–3.278, i.e. only ~0.003 below the target, so plain step-cutting is risky.

Pending (old): precise A/B of whole step on an unshared GPU (`exp/bench_cudnn.log`), and
`runs/exp_full/r1` (4-GPU, MUON_IMPL=dist + DEVICE_BS=128 + SDPA=cudnn).

## 10. Stage 2 — learning rate / batch size to cut steps (started 2026-11-15 19:00)

New switches in `src/train_gpt2_exp.py`: `GLOBAL_BS`, `ADAM_LR_MULT`, `MUON_LR_MULT`, `MUON_MOMENTUM`
(plus `NUM_ITERS`, `WARMDOWN_ITERS`). All runs on top of the Stage-1 best config.

4-GPU grid `runs/s2_n4700/` — 4700 steps (−7.8% steps ≈ −7.8% time):

| tag | change | final val | time |
|---|---|---|---|
| ctrl | 4700 steps only (cost of cutting) | 3.2884 ✗ | 1237 s |
| mlr13 | Muon LR ×1.3 | 3.2853 ✗ | 1237 s |
| lr13 | Muon + Adam LR ×1.3 | 3.2870 ✗ | 1226 s |
| mlr13_wd1800 | Muon LR ×1.3, warmdown 1800 | 3.2867 ✗ | 1227 s |

1-GPU (test-1) `runs/s2_1gpu/bs256_n8000`: global batch 256 (half), 8000 steps (0.78× tokens),
warmdown 2275 (same fraction). Question: are smaller batches more token-efficient here?
**Result: 3.2991 ✗** (far from 3.28; smaller batch is not more token-efficient enough here).
On 4 GPUs one step at batch 256 should take a bit over half the time → ~0.8× wall-clock if loss reaches 3.28.

Supervisor `supervise3.sh` (fixes: it now makes the first submission; "No jobs found" output; long job lists).

Interim reading (20:05): at 4700 steps a ×1.3 Muon LR still misses by ~0.005; a longer warmdown does not help.
Gap is too large for 4700 steps → next try a milder cut: test-1 `runs/s2_1gpu/mlr13_n4900`
(4900 steps, Muon LR ×1.3, batch 512; −3.9% steps → would give ≈ −15% total if ≤ 3.28).

4700-step grid complete: cutting steps costs +0.009 (3.2755 → 3.2884); Muon LR ×1.3 recovers only 0.003;
raising Adam LR too does not help. Next 4-GPU grid `runs/s2_n4900/`: mlr13 (4900), mlr15 (4900), mlr13_n5000.

21:40 — **s2_n4900/mlr15 (4900 steps, Muon LR ×1.5): 3.2781 ✓, 1297 s = −15.5% vs baseline 1535 s.**
Margin only 0.002 → repeats queued (`runs/s2_rep/mlr15_r2`, `mlr15_r3`) plus a probe at Muon LR ×1.8.
test-1 `s2_1gpu/mlr13_n4900` (Muon LR ×1.3, 4900 steps, 1 GPU): 3.2820 ✗ → ×1.3 not enough at 4900; ×1.5 needed.
Now test-1 `s2_1gpu/mlr15_n4900` as an extra repeat of the ×1.5 config.

23:35 — repeats of Muon LR ×1.5 @4900 (4 GPU): 3.2781, 3.2822, 3.2803 → **mean 3.2802, not reliably ≤ 3.28.**
The first 3.2781 was a lucky draw. mlr13_n5000 (5000 steps, ×1.3): 3.2823 ✗ — worse than default LR at 5100 (3.2755),
so higher Muon LR does not clearly buy steps; noise (±0.002) is as large as the effect.
Linear fit of default-LR runs (4700 → 3.2884, 5100 → 3.2755) suggests 5000 steps ≈ 3.279 → queued `runs/s2_n5000/base_r{1,2}`.

### 10b. Model-level stage-2 switches (added 23:40)
`SOFTCAP=<c>`: logits ← c·tanh(logits/c) (Gemma-2; used in later modded-nanogpt records).
`UNTIE=1`: separate input embedding (AdamW, `EMB_LR`, default 0.3) and zero-initialised lm_head (later records).
Grid `runs/s2_n5000/`: sc30_n4700, untie_n4700, base_r1/base_r2 (5000 steps, default LR).
(Note: a syntax error in the script was live for ~2 min at 23:37; the two jobs submitted then were stopped and resubmitted.)
23:47 — s2_rep/mlr18 (4900 steps, Muon LR ×1.8): 3.2837 ✗. LR sweep at 4900: ×1.3 3.2820 (1 GPU), ×1.5 mean 3.2802, ×1.8 3.2837 → optimum ≈ ×1.5, still not enough.
00:21 — early signal: sc30_n4700 val at step 1500 = 3.5694 vs ctrl 3.5827 (−0.013, promising); cost ≈ +5 ms/step (268 vs 263).
00:25 — test-1 s2_1gpu/mlr15_n4900: 3.2827 ✗ (4 runs of ×1.5@4900: 3.2781/3.2822/3.2803/3.2827, mean 3.2808 → rejected).
test-1 now: s2_1gpu/sc30_untie_n4700 (softcap 30 + untied embedding, 4700 steps; script v4).
00:28 — s2_n5000/base_r1 (5000 steps, default LR): **3.2789 ✓, 1315 s = −14.3%** (1 of 3 needed). base_r2 running.
UNTIE confirmed working on test-1 (sc30_untie_n4700 training, val 3.8029 @625, ~1097 ms/step on 1 GPU).
00:58 — s2_n5000/base_r2: 3.2805 ✗ → 5000 steps default LR (3.2789, 3.2805) not reliable either.
01:19 — sc30_n4700 val at 4250: 3.3128 vs ctrl 3.3210 (−0.008, holding); sc30+untie (1 GPU) @2125 3.4977 vs sc30 3.4962 → untie adds ~nothing so far.
Queued `runs/s2_sc/n4900_r{1,2,3}` (softcap 30, 4900 steps, expected ≈ 1318 s = −14%).
01:22 — s2_n5000/sc30_n4700: **3.2808** (ctrl 3.2884 → softcap gains −0.0076 at equal steps), 1262 s; cost +2% per step. Softcap 4900 repeats running.
02:02 — **s2_sc/n4900_r1 (softcap 30, 4900 steps): 3.2765 ✓, 1311 s = −14.6%** (1/3).
02:10 — test-1 sc30_untie_n4700: 3.2855 (vs sc30 alone 3.2808 on 4 GPU) → untied embedding (EMB_LR 0.3) does not help; dropped.
test-1 now: s2_1gpu/sc15_n4700 (softcap 15).
02:12 — stopped 4-GPU untie_n4700 (untie shown unhelpful on test-1) to free the queue for softcap repeats.
02:29 — s2_sc/n4900_r2: **3.2753 ✓, 1317 s** (2/3; r1 3.2765). Margin ~0.004 → also queued `runs/s2_sc48/n4800_r{1,2}`.
test-1 sc15_n4700 @1000: 3.6645 (sc30 4-GPU 3.6727) — slightly ahead early.
02:57 — s2_sc/n4900_r3: 3.2771 ✓. **Softcap 30 @4900: 3.2765/3.2753/3.2771 (mean 3.2763), 1311/1317/1314 s (mean 1314 ± 3) = −14.4%. ACCEPTED, added to proposal.**
03:29 — s2_sc48/n4800_r2 (softcap 30, 4800): 3.2798 (just ✓, too marginal). test-1 sc15 @3750: 3.3592 vs sc30 3.3644 (−0.005).
Queued `runs/s2_sc15/n4800_r{1,2,3}` (softcap 15, 4800 steps).
03:55 — test-1 sc15_n4700: **3.2781 ✓** (sc30 at 4700: 3.2808) → cap 15 better. test-1 now: sc10_n4700 (cap 10).
03:58 — s2_sc48/n4800_r1 (cap 30, 4800): 3.2824 ✗ → cap 30 @4800 rejected (3.2798/3.2824).
04:29 — s2_sc15/n4800_r1 (cap 15, 4800): **3.2743 ✓** but 1314 s: step time drifted 268 → ~285 ms late in the run (no resume) — likely node slowdown; check timing in r2/r3.
04:58 — s2_sc15/n4800_r2: **3.2753 ✓**, 1313 s (r1 3.2743). Cap-15 runs are consistently ~5 ms/step slower than cap-30 runs
(272–274 vs 268 ms; gap grows in warmdown) — cause unclear (node variance vs. kernel); so 4800×cap15 ≈ 4900×cap30 in time.
Margin 0.005 → queued `runs/s2_sc15b/n4600_r{1,2,3}` (cap 15, 4600 steps ≈ 1250 s if step time holds).
test-1 sc10 @2875: 3.4375 vs sc15 3.4358 → cap 10 ≈ cap 15.
05:29 — s2_sc15/n4800_r3: 3.2751 ✓ → **cap 15 @4800: 3.2743/3.2753/3.2751 (mean 3.2749), 1314/1313/1307 s (mean 1311) = −14.6%** —
equal in time to cap 30 @4900 (1314 s) because of the higher step time, with a bigger loss margin. 4600-step runs next.
05:40 — test-1 sc10_n4700: 3.2805 (sc15 3.2781, sc30 3.2808) → **cap 15 is the best cap.**
New switch `MOM_WARMUP=<n>`: Muon momentum ramps 0.85 → 0.95 over n steps (later records). test-1: sc15_mw300_n4700 (script v5).
05:58 — s2_sc15b/n4600_r2 (cap 15, 4600): 3.2794 ✓ (marginal), 1259 s = −18.0%. r1/r3 pending.
06:04 — test-1 sc15_mw300 @1000: 3.6491 vs sc15 3.6645 (−0.015 early; watch whether it lasts).
06:28 — s2_sc15b/n4600_r1: 3.2798 ✓ (marginal), 1253 s. (r2 3.2794.) r3 pending.
06:35 — test-1 sc15_mw300 @2500: 3.4519 vs sc15 3.4601 (−0.008, holding). Queued `runs/s2_mw/n4600_r{1,2,3}` (cap 15 + momentum warmup 300, 4600 steps).
06:58 — s2_sc15b/n4600_r3: 3.2813 ✗ → cap 15 @4600 rejected (3.2798/3.2794/3.2813).
07:15 — test-1 sc15_mw300_n4700: **3.2716** (sc15 alone 3.2781) → momentum warmup gains −0.0065. test-1 now: sc15_mw300_n4400.
07:27 — **s2_mw/n4600_r2 (cap 15 + mom warmup 300, 4600): 3.2717 ✓, 1253 s = −18.4%** (margin 0.008). r1/r3 running.
Queued `runs/s2_mw44/n4400_r{1,2,3}` (same, 4400 steps ≈ 1200 s ≈ −22%).
07:58 — s2_mw/n4600_r1: 3.2724 ✓, 1249 s (2/3: 3.2717, 3.2724). r3 suspended twice, resubmitted.
08:27 — s2_mw44/n4400_r1 (cap15+mw300, 4400): 3.2787 ✓ (margin 0.001), 1220 s (278 ms/step!) = −20.5%. Marginal.
08:55 — test-1 sc15_mw300_n4400: 3.2804 ✗ → 4400 is at the edge. Queued `runs/s2_mw45/n4500_r{1,2,3}`.
test-1 now: sc15_mw300_alr15_n4400 (lm_head Adam LR ×1.5 — re-tune head LR after soft-capping).
08:57 — s2_mw44/n4400_r3: 3.2795 ✓, 1202 s. r2 at 4375: 3.2782 (final pending). 4400 on 4 GPU looks 3/3 but margins ≤ 0.002, and the 1-GPU 4400 run missed (3.2804).
09:27 — s2_mw44/n4400_r2: 3.2778 ✓ → **cap15 + mw300 @4400 (4 GPU): 3.2787/3.2778/3.2795 (mean 3.2787), 1220/1207/1202 s (mean 1210 ± 9) = −21.2%. Meets the 3/3 rule; margin ≤ 0.002, 1-GPU equivalent 3.2804 ✗.** Added to proposal with caveat.
09:58 — s2_mw45/n4500_r2 (cap15+mw300, 4500): 3.2758 ✓, 1230 s = −19.9% (margin 0.004). r1/r3 resubmitted after suspension.
10:23 — test-1 alr15 (head LR ×1.5) @4125: 3.2946 vs 3.2964 without → maybe −0.002 (noise-level).
10:30 — test-1 sc15_mw300_alr15_n4400: 3.2782 (vs 3.2804 without head-LR ×1.5) → −0.002. test-1 now: ADAM_LR_MULT=2.
10:29 — s2_mw/n4600_r3: 3.2729 ✓ → **cap15+mw300 @4600: 3.2724/3.2717/3.2729 (mean 3.2723, margin 0.007), 1249/1253/1241 s (mean 1248) = −18.7%. ACCEPTED (comfortable margin).**
10:57 — s2_mw45/n4500_r1: 3.2761 ✓, 1229 s (2/3 at 4500). Queued `runs/s2_alr/n4400_r{1,2,3}` (cap15+mw300+head LR ×1.5, 4400).
11:28 — **s2_alr/n4400_r1 (cap15+mw300+head LR ×1.5, 4400): 3.2760 ✓, 1178 s = −23.3%** (margin 0.004; 268 ms/step this time).
test-1 alr2 @2875: 3.4337 vs alr15 3.4300 / none 3.4298 → ×2 no better.
11:35 — test-1 alr2_n4400: 3.2793 (alr15 3.2782) → keep ×1.5. test-1 now: alr15 at 4200 steps (probe).
11:59 — s2_mw45/n4500_r3: 3.2769 ✓ → cap15+mw300 @4500: 3.2761/3.2758/3.2769, mean 1232 s = −19.7% (accepted).
12:26 — s2_alr/n4400_r2: 3.2757 ✓, 1206 s (2/3 with head LR ×1.5). r3 resubmitted. Queued `runs/s2_alr43/n4300_r{1,2,3}`.
12:59 — s2_alr/n4400_r3: 3.2758 ✓ → **cap15 + mw300 + head LR ×1.5 @4400: 3.2760/3.2757/3.2758 (margin 0.004), 1178/1206/1199 s (mean 1194 ± 14) = −22.2%. ACCEPTED, in proposal.**
13:30 — s2_alr43/n4300_r1: 3.2801 ✗ → 4300 rejected; stopped r2/r3. Probes at 4300 (`runs/s2_p43/`): warmdown 1800, Muon LR ×1.2.
13:40 — test-1 alr15_n4200: 3.2825 ✗. test-1 now: momentum warmup 600 (vs 300) at 4400 (compare 1-GPU 3.2782).
14:38 — 4300 probes (cap15+mw300+headLR1.5): warmdown 1800 → 3.2803 ✗; Muon LR ×1.2 → 3.2792 ✓ (1181 s). Queued 2 repeats of the ×1.2 variant (`runs/s2_m12/`).
test-1 mw600 @3000: 3.4212 = mw300 3.4211 → no difference so far.
14:55 — test-1 mw600 @4400: 3.2771 (mw300 3.2782) → ≈ same.
New switch `UNET=1`: U-net skips (2nd-half block i adds learnable w·output of mirror block; Adam lr 0.04), from later records.
test-1 now: best config + UNET at 4400 (script v6).
15:27 — s2_m12/n4300_r3 (best + Muon LR ×1.2, 4300): 3.2778 ✓, 1170 s (2/3 with probe 3.2792). r2 running.
15:29 — test-1 UNET runs fine (+1% step time); val @625 3.7801 vs 3.7848 without.
15:53 — s2_m12/n4300_r2: 3.2795 ✓ → **best + Muon LR ×1.2 @4300: 3.2792/3.2778/3.2795 (mean 3.2788, margin ≤ 0.002), 1181/1170/1163 s (mean 1171 ± 9) = −23.7%.** In proposal, marked thin margin.
Queued 4-GPU U-net probes (`runs/s2_un/`): unet_n4300, unet_n4100 (on top of best + Muon ×1.2).
16:50 — **test-1 best + UNET @4400: 3.2672** (same config without U-net, 1 GPU: 3.2782) → U-net skips −0.011, step +1%.
New own-idea switches (v7): WARMDOWN_SHAPE, ZLOSS, EMA_BETA/EMA_START — smoke test passed (60 steps, 1 GPU).
test-1 now: best_1sqrt_n4400 (1-sqrt warmdown). 4-GPU queued `runs/s2_new/`: zloss (1e-4), ema (β 0.995 from step 3000), all on best config @4400.
16:57 — **s2_un/unet_n4100 (best + Muon ×1.2 + U-net, 4 GPU): 3.2699 ✓ (margin 0.010), 1123 s = −26.8%.** Stopped unet_n4300 (less informative);
queued `runs/s2_un41/`: n4100_r2, n3900 (probe), n4100_r3.
17:40 — s2_new/zloss (best @4400 + z-loss 1e-4, 4 GPU): 3.2775 (best config mean 3.2758, range 3.2757–3.2760) → no gain, and step 283 ms (+4%: extra logsumexp over 50k vocab). Negative.
17:58 — s2_new/ema (best @4400 + weight EMA β 0.995 from step 3000, 4 GPU): 3.2752 (no-EMA runs 3.2757–3.2760) → −0.0006, within noise; no visible step-time cost (270.8 ms).
18:30 — test-1 best + 1-sqrt warmdown @4400: 3.2788 (linear 3.2782) → no gain (mid-run lead −0.011 at step 3000 disappears by the end).
test-1 now: z-loss INSTEAD of softcap (SOFTCAP=0, ZLOSS=1e-4, mw300, head LR ×1.5, 4400) — mechanism check: can z-loss replace softcap?
18:29 — s2_un41/n4100_r2: 3.2736 ✓, 1125 s (2/3 at 4100: 3.2699, 3.2736).
18:54 — **s2_un41/n3900 (best + Muon ×1.2 + U-net, 3900): 3.2757 ✓, 1070 s = −30.3%** (margin 0.004). Queued `runs/s2_un39/`: n3900_r2, n3900_r3, n3700 probe.
19:25 — test-1 z-loss instead of softcap @1375: 3.5986 vs softcap 3.5724 (+0.026 early) → z-loss does not replace softcap so far.
19:30 — s2_un41/n4100_r3: 3.2691 ✓ → **best + Muon ×1.2 + U-net @4100: 3.2699/3.2736/3.2691 (mean 3.2709, margin ≥ 0.006), 1123/1125/1140 s (mean 1129 ± 9) = −26.4%. ACCEPTED (proposal_draft.md).**
19:56 — s2_un39/n3900_r2: 3.2787 ✓ (marginal), 1066 s (2/3 at 3900: 3.2757, 3.2787). r3 + n3700 queued.
test-1 z-only @3000: 3.4383 vs softcap 3.4211 (+0.017).
20:05 — test-1 z-loss INSTEAD of softcap @4400: 3.2898 (softcap 15: 3.2782) → z-loss cannot replace softcap. test-1 now: no-softcap/no-z-loss control (same otherwise) to complete the ablation.
20:24 — s2_un39/n3700: 3.2876 ✗ → 3700 too few. n3900_r3 at 3750: 3.2858 (finishing).
Queued `runs/s2_wd39/`: warmdown 1700 / 1200 at 3900 (U-net config; warmdown fraction now 37%, re-tune).
test-1 no-cap control @1375: 3.5991 (softcap 3.5724, z-only 3.5986).
20:57 — s2_un39/n3900_r3: 3.2782 ✓ → **U-net config @3900: 3.2757/3.2787/3.2782 (mean 3.2775, margin ≤ 0.004), 1070/1066/1074 s (mean 1070 ± 4) = −30.3%. Meets rule, thin margin.**
21:25 — s2_wd39/wd1200 @3900: 3.2782 (same as warmdown 1450) → warmdown length 1200–1450 does not matter here.
21:27 — test-1 no-cap control @3000: 3.4384 = z-only 3.4383 → z-loss alone gives ~nothing; softcap −0.017.
21:55 — **s2_wd39/wd1700 (U-net config @3900, warmdown 1700): 3.2735 ✓, 1062 s** (warmdown 1450: mean 3.2775; 1200: 3.2782) → longer warmdown helps at short runs (~44% of steps).
Queued `runs/s2_wd17/`: n3900_r2/r3 with warmdown 1700, and n3700 with warmdown 1900 (probe).
22:10 — test-1 no-cap control @4400 (mw300, head LR ×1.5): 3.2886. **Ablation: no cap 3.2886 / z-loss only 3.2898 / softcap 15 3.2782** → softcap −0.010, z-loss ≈ 0.
22:30 — softcap step cost (1 GPU, 160 steps, synced): no cap 1077.5 ms, cap 15 1102.8 ms (+2.3%). Own idea CAP_BF16=1 (cap before fp32 cast): 1102.5 ms → no saving (inductor already fuses the cast; cost is elsewhere, likely tanh backward). Negative.
test-1 now: 1-GPU cross-check of U-net + Muon ×1.2 + warmdown 1700 @3900.
22:22 — s2_wd17/n3700_wd1900: 3.2855 ✗ (3700 fails with either warmdown).
22:53 — s2_wd17/n3900_r3 (wd1700): 3.2782 ✓ → wd1700 @3900 so far 3.2735/3.2782; r2 running. Gain over wd1450 (3.2775 mean) is within noise.
Queued probe n3800 (wd1700).
23:25 — s2_n38/n3800_wd1700: 3.2810 ✗ → 3900 is the step frontier for this config.
New switch NS_STEPS (Muon Newton–Schulz iterations, default 5). Queued 4-GPU probe ns4 @3900/wd1700 (own idea: cheaper optimizer step).
23:35 — test-1 1-GPU cross-check of U-net + Muon ×1.2 + wd1700 @3900: 3.2763 ✓ (4-GPU runs 3.2735/3.2782) → consistent across 1 vs 4 GPUs.
test-1 now: same + NS_STEPS=4 (script v9).
23:55 — s2_ns/ns4 (U-net config @3900, wd1700, NS 4 steps, 4 GPU): 3.2818 ✗ (NS 5: 3.2735/3.2782), step 272.1 vs 273.1 ms → saves only 1 ms, costs ~0.006 loss. Negative.
Queued ns6_n3800 (NS 6 steps at 3800, where NS 5 gave 3.2810) — does more accurate orthogonalisation buy steps?
00:26 — s2_wd17/n3900_r2: 3.2732 ✓ → **U-net config @3900 with warmdown 1700: 3.2735/3.2782/3.2732 (mean 3.2750), 1062/1063/1068 s (mean 1064 ± 3) = −30.7%. ACCEPTED (proposal_draft.md).**
00:57 — s2_ns6/ns6_n3800: 3.2822 (NS 5 at 3800: 3.2810) → more NS steps do not help. test-1 NS4 @3900 (1 GPU): 3.2869 vs NS5 3.2763 → NS4 clearly worse. **NS = 5 is the sweet spot.**
Now: 4-GPU 2 more seeds of the best (s2_wd17b r4/r5) for 5-run statistics; test-1 final-config ablation without softcap (abl_nocap_n3900).
01:55 — s2_wd17b/n3900_r5: 3.2771 ✓, 1066 s (4/4 so far: 3.2735/3.2782/3.2732/3.2771). r4 at 3750, resubmitted.
02:45 — test-1 final-config ablation (1 GPU, 3900, wd1700): full 3.2763; **without softcap 3.2924 (+0.016)**. Next: without U-net.
02:26 — s2_wd17b/n3900_r4: 3.2786 ✓ → **final config @3900 wd1700, 5 runs: 3.2735/3.2782/3.2732/3.2771/3.2786 (mean 3.2761 ± 0.0025, all ≤ 3.28), 1062/1063/1068/1066/1069 s (mean 1066 ± 3) = −30.6%.** proposal_draft updated to 5-run stats.
(4-GPU sat idle 02:26–04:17 — my mistake, queue wasn't refilled.) Queued 4-GPU ablations `runs/s2_abl/`: no_mw, no_headlr, no_muon12 (each removes one component from the final config).
04:54 — 4-GPU ablation no_headlr: 3.2791 (full mean 3.2761 ± 0.0025) → +0.003.
05:00 — 1-GPU ablation no U-net: 3.2924 (full 3.2763) → +0.016. test-1 now: no momentum warmup (1 GPU).
05:5x — 4-GPU ablations: no_mw 3.2897 (+0.014); no_muon12 3.2745 (−0.002, i.e. Muon LR ×1.2 is not needed once U-net is in). Queued 4-GPU no_cap / no_unet (`runs/s2_abl2/`).
06:20 — 1-GPU ablation no momentum warmup: 3.2901 (+0.014, matches 4-GPU 3.2897). test-1 now: simplified config (no Muon ×1.2) at 3800.
07:02/07:10 — 4-GPU ablations: no_unet 3.2902 (+0.014), no_cap 3.2922 (+0.016; step 267 vs 274 ms → softcap costs ~7 ms/step but saves far more steps).
(4-GPU idle 07:10–08:44 again.) Queued 6 jobs `runs/s2_simp/`: simplified config (final minus Muon ×1.2) at 3800 and 3900, 3 seeds each.
09:10 — test-1 simplified (no Muon ×1.2) @3800: 3.2914 ✗; at step 2000 already +0.010 vs full config (1-GPU) — conflicts with 4-GPU no_muon12 (3.2745). Single runs disagree → the 4-GPU simp seeds (runs/s2_simp) will decide whether Muon ×1.2 matters.
09:15 — test-1 now: full config @3800 (1 GPU) to pair with simp_n3800.
10:25 — **simplified config (no Muon ×1.2) @3900, 4 GPU: 3.2820 ✗ / 3.2755 / 3.2854 ✗ → Muon ×1.2 DOES matter** (the single 3.2745 was lucky). Matches 1-GPU: at step 2000 full 3.4744 vs simplified 3.4867. Stopped the 3800 simplified runs.
Queued `runs/s2_m14/`: Muon LR ×1.4 @3800, ×1.4 @3900, ×1.6 @3800 — does more Muon LR buy the 3800-step target?
(11:xx) test-1 full config @3800 (1 GPU): 3.2761 ✓ (4-GPU full @3800 earlier: 3.2810 ✗) → 3800 is borderline.
2026-11-17 18:30 — local PC rebooted: scratchpad (supervisor scripts, known_hosts copy) lost and all background supervisors died. Scripts recreated in the new scratchpad
(known_hosts entry taken from ~/.ssh/known_hosts, fingerprint SHA256:v6w/4Go5... matches the one used before). All s2_m14 jobs were SUSPENDED; supervisor restarted.
19:17 — Muon LR probes (U-net config, 4 GPU): ×1.4 @3800 3.2811 ✗, ×1.4 @3900 3.2795, ×1.6 @3800 3.2809 ✗ → higher Muon LR does not help; ×1.2 stays.
19:55 — new own idea BS_WARMUP=<n>: first n steps use half of each micro-batch (global batch 256), half the cost per step. Smoke test OK (1 GPU: 589 vs ~1110 ms/step).
Queued `runs/s2_bsw/`: bsw1000 @3900, bsw2000 @3900, bsw1000 @4000.
20:23 — s2_bsw/bsw1000_n3900 (4 GPU): 3.2941 ✗ but only 942 s (242 ms/step avg). At step 1000: 3.7853 vs 3.6318 without warm-up → half-batch steps learn much less per step; the time saved (−124 s) cannot cover the loss gap (≈0.018). Stopped bsw2000; queued bsw1000 @4000 (catch-up check), bsw300 @3900, bsw500 @4000.
20:58 — s2_bsw/bsw1000_n4000 (4 GPU): 3.2854 ✗, 981 s. test-1 bsw1000_n3900 (1 GPU): 3.2914 ✗. → half-batch warm-up of 1000 steps costs ≈0.015–0.018 loss; the extra steps needed eat the saved time. bsw300/bsw500 still queued.
21:10 — new own idea MUON_WD=<wd>: decoupled weight decay p ← (1 − lr·wd)·p on Muon matrices (script v11; smoke test OK). test-1: final config + MUON_WD=0.1 @3900 (first launch accidentally used v10 without the switch — killed and relaunched).
21:24 — s2_bsw/bsw300_n3900 (4 GPU): 3.2778 ✓, 1044 s (final config without warm-up: 1066 s mean) → −22 s if it holds. Queued 2 repeats (`runs/s2_bsw3/`). bsw500 @4000 resubmitted.
21:42 — test-1 MUON_WD=0.1 (v11 confirmed running) @1000: 3.6326 vs 3.6361 without (−0.0035 early).
22:41 — **test-1 final config + MUON_WD=0.1 @3900 (1 GPU): 3.2701** (same without WD: 3.2763) → −0.006. Queued 4-GPU `runs/s2_wd/`: wd01 at 3800 / 3900 / 3700. test-1 next: MUON_WD=0.2 @3900.
22:27/22:39 — bsw300 r2 @3900: 3.2795, 1060 s; bsw500 @4000: 3.2795, 1060 s → batch warm-up saves at most ~1–2% time and pushes loss toward the limit; ≈ neutral. r3 pending.
23:24 — s2_wd/wd01_n3800 (4 GPU): 3.2808 ✗ (no-WD @3800: 3.2810) → at 3800 no visible gain on 4 GPUs; 3900 run pending, 3700 running.
23:54 — s2_wd/wd01_n3700 (4 GPU): 3.2836 ✗ (no-WD @3700: 3.2876) → −0.004. test-1 wd0.2 @3750: 3.2767 (finishing).
00:20 — test-1 wd0.2 @3900 (1 GPU): 3.2696 (wd0.1: 3.2701; no WD: 3.2763). test-1 next: wd0.2 @3800 (no-WD 1-GPU @3800: 3.2761).
00:26 — **s2_wd/wd01_n3900 (4 GPU): 3.2708 ✓** (no-WD mean 3.2761) → −0.005; 1088 s (step 279.8 ms on this node vs ~274 typical).
00:44 — s2_bsw3/bsw300_r3: 3.2812 ✗ → batch warm-up 300 @3900: 3.2778/3.2795/3.2812 (1 fail) → rejected; time gain ≤2%.
Queued `runs/s2_wd2/`: wd0.1 @3900 r2/r3, wd0.2 @3800, wd0.2 @3900.
01:24 — **s2_wd2/wd02_n3800 (MUON_WD=0.2, 4 GPU): 3.2762 ✓, 1036 s = −32.5%**; test-1 same @3800 (1 GPU): 3.2755 ✓. (Without WD, 3800 failed on 4 GPU: 3.2810.)
Queued `runs/s2_wd38/`: wd0.2 @3800 r2/r3, wd0.2 @3700 probe. test-1 next: wd0.2 @3700.
02:27 — s2_wd2/wd01_r3 (wd0.1 @3900): 3.2733 ✓, 1077 s (wd0.1 @3900 so far 3.2708/3.2733; r2 resubmitted).
03:00 — test-1 wd0.2 @3700 (1 GPU): 3.2810 ✗ → 3800 is the frontier with WD. test-1 next: wd0.4 @3800 (wd0.2 @3800 1-GPU 3.2755).
03:21 — s2_wd2/wd01_r2: 3.2786 ✓ → wd0.1 @3900 (4 GPU) 3/3: 3.2708/3.2733/3.2786 (mean 3.2742 vs 3.2761 without WD), 1088/1077/1083 s (slightly slower nodes) → small loss gain, no time gain at 3900. wd0.2 @3800 repeats still queued (s2_wd38).
03:55 — s2_wd38/n3800_r3 (wd0.2 @3800): 3.2788 ✓, 1044 s → wd0.2 @3800 so far 3.2762/3.2788 (2/2, thin margin); r2 resubmitted.
04:10 — s2_wd2/wd02_n3900: 3.2740, 1122 s (slow node, 288 ms/step). Queued wd0.2 @3800 r4/r5 (runs/s2_wd38b) for 5-run stats.
04:35 — test-1 wd0.4 @3800 (1 GPU; resumed once after test-1 suspension): 3.2740 (wd0.2: 3.2755; no WD: 3.2761). Queued 4-GPU wd0.4 @3800/@3700 (runs/s2_wd4). test-1 next: wd0.4 @3700.
04:53 — s2_wd38/n3700 (wd0.2 @3700, 4 GPU): 3.2769 ✓, 1022 s (−33.4%) — but 1-GPU wd0.2 @3700 gave 3.2810 ✗ → borderline; needs repeats after the 3800 seeds.
05:26 — s2_wd38b/n3800_r5 (wd0.2 @3800): 3.2829 ✗ → wd0.2 @3800 = 3.2762/3.2788/3.2829: fails the 3/3 rule. Stopped the remaining wd0.2 @3800 seeds; wd0.4 runs continue (s2_wd4).
06:00 — **test-1 wd0.4 @3700 (1 GPU): 3.2735 ✓** (wd0.2 @3700: 3.2810 ✗) → stronger WD helps. test-1 next: wd0.8 @3700.
06:2x — **s2_wd4 (MUON_WD=0.4, 4 GPU): @3800 3.2707 (1058 s), @3700 3.2729 ✓ 1004 s = −34.6%** (margin 0.007). Queued `runs/s2_wd4b/`: @3700 r2/r3, @3600, @3500.
06:53 — s2_wd4b/n3700_r2 (wd0.4 @3700): 3.2809 ✗ → wd0.4 @3700 not robust (3.2729/3.2809). Stopped 3600/3500/3700_r3. Queued wd0.4 @3800 r2/r3/r4 (runs/s2_wd4c) — r1 was 3.2707.
07:15 — test-1 wd0.8 @3700 (1 GPU): 3.2708 (wd0.4: 3.2735, wd0.2: 3.2810) → more WD still better. Queued 4-GPU wd0.8 @3700 ×2 (runs/s2_wd8). test-1 next: wd1.6 @3700.
07:4x — s2_wd4c/n3800_r2 (wd0.4 @3800): 3.2696 ✓, 1032 s → wd0.4 @3800 so far 3.2707/3.2696 (margin ~0.01). r3/r4 running.
07:54 — s2_wd4c/n3800_r4: 3.2744 ✓ → **wd0.4 @3800 (4 GPU) 3/3: 3.2707/3.2696/3.2744 (mean 3.2716), 1058/1032/1046 s (mean 1045 ± 13) = −31.9%. ACCEPTED → proposal_draft, DESIGN_LOG 3.7.**
08:25 — s2_wd8/n3700_r2 (wd0.8 @3700, 4 GPU): 3.2725 ✓, 1005 s (−34.5%). test-1 wd1.6 @3625: 3.2750 (finishing). Queued runs/s2_wd8b: wd0.8 @3700 r3, wd1.6 @3700, wd0.8 @3600.
09:00 — test-1 wd1.6 @3700 (1 GPU): 3.2707 (wd0.8: 3.2708) → WD benefit saturates at ~0.8. test-1 next: wd0.8 @3600.
08:55 — s2_wd4c/n3800_r3: 3.2725 ✓, 1031 s → wd0.4 @3800 4/4: 3.2707/3.2696/3.2744/3.2725 (mean 3.2718), mean 1042 ± 12 s = −32.1% (proposal_draft updated).
09:23 — s2_wd8b: wd0.8 @3700 r3 3.2728 ✓ 1003 s (wd0.8 @3700 so far 3.2725/3.2728, r1 pending); wd0.8 @3600 3.2788 ✓ 987 s (−35.7%, marginal).
10:00 — test-1 wd0.8 @3600 (1 GPU): 3.2762 ✓ (4 GPU: 3.2788). Queued 4-GPU wd0.8 @3600 r2/r3 (runs/s2_wd8c). test-1 next: wd0.8 @3500.
10:24 — s2_wd8b/wd16_n3700 (wd1.6 @3700, 4 GPU): 3.2734 ✓, 1010 s. wd0.8 @3700 r1 suspended 4× (resubmitted); wd0.8 @3600 r2 running.
11:0x — s2_wd8c/n3600_r2 (wd0.8 @3600): 3.2723 ✓, 1003 s (slow node 279 ms/step) → wd0.8 @3600 so far 3.2788/3.2723; r3 pending. wd0.8 @3700 r1 at 1500 steps.
11:20 — test-1 wd0.8 @3500 (1 GPU): 3.2763 ✓. Queued 4-GPU wd0.8 @3500 ×2 (runs/s2_wd8d). test-1 next: wd0.8 @3400.
11:24/11:54 — **wd0.8 @3700 (4 GPU) 3/3: 3.2725/3.2728/3.2738 (mean 3.2730), mean 1004 s = −34.6%. ACCEPTED → proposal_draft, DESIGN_LOG.** wd0.8 @3500 4-GPU: 3.2809 ✗ → stopped its repeat. wd0.8 @3600 r3 still running.
12:23 — s2_wd8c/n3600_r3: 3.2713 ✓ → **wd0.8 @3600 (4 GPU) 3/3: 3.2788/3.2723/3.2713 (mean 3.2741), 987/1003/987 s (mean 992) = −35.4%** (added to proposal_draft, noting one run at 3.2788). Queued runs/s2_wd8e: @3600 r4/r5 and @3700 r4/r5 for 5-run statistics.
12:35 — test-1 wd0.8 @3400 (1 GPU): 3.2940 ✗ (@3500 3.2763) → step frontier with WD ≈ 3500–3600. test-1 next: wd0.8 @3600 with warmdown 1400 (warmdown fraction 39% instead of 47%).
13:25 — s2_wd8e: wd0.8 @3600 r5 3.2790 ✓ 980 s (4/4 so far: 3.2788/3.2723/3.2713/3.2790 — two runs within 0.0012 of the target); wd0.8 @3700 r4 3.2701 ✓ 1002 s (4/4: 3.2725/3.2728/3.2738/3.2701). r4@3600 and r5@3700 pending.
13:53 — s2_wd8e/n3600_r4: 3.2764 ✓ → **wd0.8 @3600 5/5: 3.2788/3.2723/3.2713/3.2790/3.2764 (mean 3.2756), 987/1003/987/980/974 s (mean 986 ± 11) = −35.8%** (proposal_draft updated; margins thin).
14:23 — s2_wd8e/n3700_r5: 3.2746 ✓ → **wd0.8 @3700 5/5: 3.2725/3.2728/3.2738/3.2701/3.2746 (mean 3.2728), mean 1003 ± 1 s = −34.7%** (proposal_draft updated).
test-1 wd0.8 @3600 with warmdown 1400: 3.2887 at step 3500 (vs 3.2763-ish with 1700) → shorter warmdown is worse.
Queued runs/s2_ablwd: final config WITHOUT WD @3700 ×2 (clean WD ablation); stage-1-only config (record #5 + systems) at 4800 steps with and without WD 0.8 (does WD help the plain baseline too?).
14:50 — test-1 wd0.8 @3600 warmdown 1400 (1 GPU): 3.2825 ✗ (warmdown 1700: 3.2762) → shorter warmdown clearly worse. test-1 next: warmdown 2000 @3600.
15:13 — s2_ablwd/nowd_n3700_r1 (final config WITHOUT WD @3700): 3.2842 ✗ (with WD 0.8: mean 3.2728) → WD contributes ≈ −0.011.
16:00 — test-1 wd0.8 @3600 warmdown 2000 (1 GPU): 3.2830 ✗ (1700: 3.2762; 1400: 3.2825) → warmdown 1700 is the best of the three. test-1 next: repeat of wd0.8 @3600 warmdown 1700 (1-GPU seed noise).
15:53 — s2_ablwd/nowd_n3700_r2: 3.2874 → final config without WD @3700: 3.2842/3.2874 (mean 3.2858) vs with WD 0.8 mean 3.2728 → WD −0.013.
16:16 — **s2_ablwd/s1_wd08_n4800 (stage-1 config = record #5 + systems speedups, plus WD 0.8, 4800 steps): 3.2763 ✓, 1256 s (−18.2%)** — WD alone on the plain recipe saves ≥300 of 5100 steps (earlier stage-1 @4800 without WD: 3.2846 ✗; control rerun s1_n4800 in progress).
16:56 — s2_ablwd/s1_n4800 (stage-1 config, no WD, control): 3.2838 ✗ vs with WD 0.8: 3.2763 ✓ → clean pair. Queued runs/s2_s1wd: stage-1 + WD 0.8 @4800 r2/r3, @4600.
17:10 — test-1 wd0.8 @3600 repeat (1 GPU): 3.2769 (first: 3.2762) → 1-GPU seed noise ≈ 0.001, so the warmdown differences (±0.006) are real. test-1 next: wd0.8 + Muon LR ×1.5 @3600 (does WD allow a larger Muon LR?).
17:32 — s2_s1wd/n4800_r2 (stage-1 + WD 0.8 @4800): 3.2763 ✓, 1260 s (2/2: 3.2763/3.2763).
18:34 — **stage-1 + WD 0.8 @4800 (4 GPU) 3/3: 3.2763/3.2763/3.2748 (mean 3.2758), 1256/1260/1265 s (mean 1260) = −17.9%** vs stage-1 alone −11.8% → the own idea alone adds 6 points on the plain recipe (added to proposal_draft). @4600: 3.2803 ✗.
Queued runs/s2_ablfin: leave-one-out ablation of the FINAL config (wd0.8 @3700): no_cap, no_unet, no_mw, no_headlr, no_muon12.
19:30 — test-1 wd0.8 + Muon ×1.5 @3600 (1 GPU): 3.2783 (×1.2: 3.2762/3.2769) → higher Muon LR does not help with WD. test-1 next: wd0.8 with Muon ×1.0 @3600 (1-GPU counterpart of the no_muon12 ablation).
19:23/19:58 — final-config (wd0.8 @3700) ablation: no softcap 3.2887 (+0.016), no momentum warm-up 3.2786 (+0.006; smaller than without WD, +0.014 → WD partly substitutes for momentum warm-up). no_unet/no_headlr/no_muon12 pending.
20:22 — final-config ablation: no head-LR ×1.5 → 3.2744 (+0.002, within noise). no_unet / no_muon12 running.
20:45 — test-1 wd0.8 + Muon ×1.0 @3600 (1 GPU): 3.2756 (×1.2: 3.2762/3.2769) → with WD the Muon LR boost is unnecessary. test-1 next: simplified config (U-net + softcap + mw300 + WD0.8, no LR tweaks) @3600.
20:53 — final-config ablation: no U-net → 3.2905 (+0.018, the largest). no_muon12 at 3375 steps.
21:23 — final-config ablation: no Muon×1.2 → 3.2815 (+0.009, single run, fails the target). 21:45 queued s2_simp: nomu_r2/r3 (no Muon×1.2) and simp_r1/r2 (no LR tweaks at all) @3700 to confirm.
22:05 — test-1 simplified config (no LR tweaks) @3600 → 3.2830 ✗ (full config 3.2762/3.2769). The two LR tweaks together are worth ≈0.007. 22:08 — test-1 launched headwd005_n3600: own idea, AdamW decay 0.05 on the tied embedding/head (v12 script, env HEAD_WD).
22:24 — s2_simp/nomu_r3 (no Muon×1.2) @3700 → 3.2768 ✓ (first run 3.2815 ✗). The Muon×1.2 effect is within noise; waiting for r2.
22:55 — s2_simp/simp_r2 (no LR tweaks) @3700 → 3.2784 ✓ (small margin). 22:50 test-1 was suspended, then resumed from checkpoint.
23:15 — s2_simp/nomu_r2 → 3.2746 ✓. No Muon×1.2 over 3 runs: 3.2815/3.2768/3.2746, mean 3.2776 (+0.005 vs full; 1 of 3 fails). 23:30 — test-1 HEAD_WD=0.05 @3600 → 3.2722 (full config 3.2762/3.2769) = −0.004, positive. 23:34 queued 4-GPU s2_hwd: HEAD_WD 0.05 @3500 ×3, @3600 ×1; test-1 HEAD_WD=0.2 @3600.
23:46 — s2_simp/simp_r1 → 3.2770 ✓. Simplified recipe @3700 on 4 GPU: 3.2784/3.2770, 2/2 pass; queued simp_r3 (s2_simp2).
00:25 — s2_hwd/n3500_r2 (HEAD_WD 0.05, full config, wd0.8) @3500 → 3.2799 ✓ (just passes), 979 s (step_avg 280 ms, slightly slower node?). Without HEAD_WD, @3500 was 3.2809 ✗.
00:52 — s2_hwd/n3500_r3 → 3.2828 ✗, so HEAD_WD does not make 3500 steps reliable. 00:50 — test-1 HEAD_WD=0.2 @3600 → 3.2858 (worse than 0.05 → 3.2722 and none → 3.2762): too strong. 01:07 queued 4-GPU HEAD_WD 0.05 @3600 r2/r3 (s2_hwd2; compare wd0.8 @3600 mean 3.2756); test-1 HEAD_WD=0.02 @3600.
01:25 — s2_simp2/simp_r3 → 3.2756 ✓. Simplified recipe @3700 on 4 GPU passes 3/3: mean 3.2770, 1013 s, −34.0% (added to proposal_draft and DESIGN_LOG §4b). 01:38 queued simplified @3600 ×2 (s2_simp3).
01:47 — s2_hwd/n3500_r1 → 3.2835 ✗. HEAD_WD 0.05 @3500 on 4 GPU: 3.2799/3.2828/3.2835, 1/3 pass, mean 3.2821 (no HEAD_WD @3500 single run 3.2809) → no measurable gain at 3500 steps.
02:20 — test-1 HEAD_WD=0.02 @3600 → 3.2770 (= no HEAD_WD). 02:30 — s2_hwd2/n3600_r3 (HEAD_WD 0.05) → 3.2745 ✓. 02:41 — new own idea: split Muon WD between attention (square) and MLP (rectangular) matrices, env MUON_WD_ATTN / MUON_WD_MLP (v13). 4-GPU s2_wdsplit: attn_only, mlp_only @3700 (compare full WD 3.2728 / no WD 3.2858); test-1 wdattn_n3600.
03:28 — s2_hwd/n3600_r1 (HEAD_WD 0.05) → 3.2753 ✓. HEAD_WD @3600 so far 3.2753/3.2745 vs no-HEAD_WD mean 3.2756 → neutral. 03:18 test-1 suspended, resumed.
03:53 — s2_simp3/n3600_r1 (simplified @3600) → 3.2773 ✓. 04:15 — s2_hwd2/n3600_r2 (HEAD_WD) → 3.2785 ✓; HEAD_WD @3600 3 runs mean 3.2761 = neutral. 04:30 — test-1 attention-only Muon WD @3600 → 3.2892 (all-WD 3.2762/3.2769): attention-only keeps almost none of the gain. 04:35 test-1 MLP-only WD @3600 launched.
04:55 — s2_wdsplit/mlp_only (4 GPU, @3700) → 3.2800 (all-WD 3.2728, no-WD 3.2858): MLP-only keeps ~55% of the gain in a single run. The attention part may matter in combination; waiting for attn_only on 4 GPU and MLP-only on 1 GPU.
05:22 — s2_wdsplit/attn_only (4 GPU @3700) → 3.2870 (≈ no-WD 3.2858). 05:52 — s2_simp3/n3600_r2 (simplified @3600) → 3.2794 ✓ (2/2). 06:05 — test-1 MLP-only @3600 → 3.2760 (= all-WD 3.2762/3.2769). Conclusion: Muon WD gain comes from the MLP matrices; attention-only WD gives nothing. 06:00 queued s2_wd5: simplified @3600 r3; MLP WD 1.6 + attn 0.8 @3600 ×2; MLP-only @3700 r2; test-1 MLP WD 1.6 + attn 0.8 @3600.
06:24 — s2_wd5/mlp16_n3600_r1 (MLP WD 1.6, attention 0.8, @3600) → 3.2780 (wd0.8 @3600 mean 3.2756): no gain in a single run.
06:55 — s2_wd5/mlp16_n3600_r2 → 3.2706. MLP WD 1.6 (attention 0.8) @3600 on 4 GPU: 3.2780/3.2706, mean 3.2743 (all 0.8: 3.2756). 07:10 test-1 MLP 1.6 @3600 → 3.2748 (all 0.8: 3.2762/3.2769). Small but consistent gain (≈−0.0015). 07:20 queued s2_mlp16: @3600 r3, @3500 ×3; test-1 MLP 1.6 @3500.
07:23 — s2_wd5/simp3600_r3 → 3.2786 ✓. Simplified @3600: 3/3, mean 3.2784, 985 s, −35.8% (draft updated). 07:53 — s2_mlp16/n3600_r3 → 3.2711 ✓. MLP 1.6 @3600: 3/3, mean 3.2732 (all-0.8 mean 3.2756), 997 s. 07:48 test-1 suspended, resumed.
08:24 — s2_mlp16/n3500_r2 (MLP WD 1.6, attention 0.8, @3500) → 3.2697 ✓, 965 s (wd0.8 everywhere @3500 was 3.2809 ✗). Promising; r1/r3 pending.
08:53 — s2_wd5/mlponly_n3700_r2 → 3.2731; MLP-only @3700 on 4 GPU: 3.2800/3.2731, mean 3.2766 (all 3.2728, none 3.2858) → MLP-only keeps ~70% of the gain. 08:50 — test-1 MLP 1.6 @3500 → 3.2800 (1-GPU all-0.8 @3500: 3.2763) — contradicts the 4-GPU 3.2697; noise is larger than thought. 09:12 queued s2_mlp16b: MLP1.6 @3500 r4/r5, MLP 2.4 @3600; test-1 MLP 2.4 @3600.
09:22 — s2_mlp16/n3500_r3 → 3.2721 ✓, 958 s. MLP1.6 @3500 on 4 GPU: 3.2697/3.2721 (2/2); r1, r4, r5 pending.
09:52 — s2_mlp16b/n3500_r4 → 3.2700 ✓. MLP1.6 @3500 on 4 GPU: 3.2697/3.2721/3.2700, 3/3, mean 3.2706, 964 ± 4 s, −37.2% → NEW HEADLINE (draft updated; r1, r5 still running). 10:24 — MLP 2.4 @3600 4-GPU → 3.2704; 10:25 test-1 MLP 2.4 @3600 → 3.2735 (1.6: 3.2748; 0.8: 3.2762/3.2769). 10:35 queued s2_mlp24: MLP 2.4 @3400 ×3, MLP 1.6 @3400 ×1; test-1 MLP 3.2 @3600.
10:52 — s2_mlp16b/n3500_r5 → 3.2705 ✓. MLP1.6 @3500: 4/4 (3.2697/3.2721/3.2700/3.2705), mean 3.2706, 965 ± 5 s, −37.1% (draft updated). r1 suspended 5 times, still pending.
11:24/11:53 — s2_mlp24: MLP 2.4 @3400 → 3.2746 ✓ / 3.2840 ✗ → 3400 not reliable (r2 pending). 11:50 — test-1 MLP 3.2 @3600 → 3.2715 (scan 0.8/1.6/2.4/3.2: 3.2762/3.2748/3.2735/3.2715, still improving). 11:56 queued s2_mlp32: MLP 3.2 @3400 ×2, MLP 2.4 @3500 ×2; test-1 MLP 4.8 @3600.
12:16 — s2_mlp16/n3500_r1 → 3.2822 ✗ (this run was suspended/resumed 5 times). MLP1.6 @3500: 4/5, mean 3.2729 → does NOT meet the all-runs rule; draft row corrected. Best accepted remains wd0.8 @3600 5/5 −35.8% (also MLP1.6 @3600 3/3, simplified @3600 3/3).
12:40 queued s2_mlp32b: MLP 3.2 @3500 ×3 (try to make 3500 robust).
13:20 — MLP2.4 @3400 r2 → 3.2707; MLP2.4 @3400 on 4 GPU: 3.2746/3.2840/3.2707 = 2/3 ✗. 13:23 — MLP3.2 @3400 r1 → 3.2808 ✗. 13:53 — MLP2.4 @3500 r1 → 3.2756 ✓. 3400 steps not reliable at any strength so far. test-1 back RUNNING ~13:40, MLP 4.8 relaunched from checkpoint.
14:22 — MLP1.6 @3400 → 3.2769 ✓ (single). ~14:45 — test-1 MLP 4.8 @3600 → 3.2814 (worse than 3.2 → 3.2715: past the optimum). 14:50 — user asked to pause: all supervisors killed, all 4-GPU jobs stopped, test-1 idle (app still running, no training).
- 11:00 s3_norm/wd08 (final config + NORM_LOG, 4 GPU, wd0.8 @3700): 3.2711 ✓, 1016 s
- 11:25 s3_norm/nowd (final config + NORM_LOG, no Muon WD @3700): 3.2877 ✗, 1027 s (no-WD @3700 now 3.2842/3.2874/3.2877)
- 12:22 s3_norm/mlponly (MUON_WD_ATTN=0, MLP 0.8, @3700, NORM_LOG): 3.2723 ✓, 1042 s (MLP-only @3700 now 3.2800/3.2731/3.2723)
- 12:26 s3_norm/attnonly (attention 0.8, MLP 0, @3700, NORM_LOG): 3.2855 ✗, 1036 s (attn-only @3700 now 3.2870/3.2855 ≈ no WD)
