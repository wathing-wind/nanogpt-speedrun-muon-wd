# 实验索引：报告中每个结论对应的实验与数据位置

本文件把 `report/report.pdf` 中的每个结论、表格和图，对应到具体的训练运行和服务器上的数据文件。

## 0. 数据在哪里

| 内容 | 位置 |
|---|---|
| 所有训练运行（每个运行一个文件夹） | 服务器 AFS：`/zzl/260010018/nanogpt/runs/<组>/<运行名>/` |
| 每个运行内的文件 | `log.txt`：每 125 步的 val loss 与训练时间（报告里所有 loss/时间都取自最后一行）；`stdout.txt`：完整输出，含 `[exp]` 开头的配置行；`gpu.txt`：GPU 型号（只有 4 卡任务有）；`DONE`：跑完的标记；`ckpt.pt`：断点；`log_norms.jsonl`：权重范数记录（只有 `s3_norm` 组有） |
| 第一阶段通信/同步开关的 400 步计时 | `/zzl/260010018/nanogpt/runs/hostopt/*.txt`、`/zzl/260010018/nanogpt/runs/hostopt2/*.txt`（最后一行 `synced_step_avg`） |
| 基准测试与诊断日志 | `/zzl/260010018/nanogpt/exp/bench_repeat.log`（批量 Muon × micro-batch 组合计时）、`exp/bench_cudnn.log`（cuDNN 注意力整步 A/B）、`exp/diag_ngc.log`（NGC 镜像默认使用 cuDNN 的诊断） |
| 训练脚本 | 本地 `src/train_gpt2_exp.py`（当前版本，含 `NORM_LOG`）；服务器 `/zzl/260010018/nanogpt/src/train_gpt2_exp.py` 及历史版本 `train_gpt2_exp_v2.py … v13.py`；基线 `src/train_gpt2_resumable.py` |
| 本地基准脚本 | `experiments/bench_breakdown.py`、`bench_muon.py`、`check_ns_precision.py`、`bench_sdpa.py`、`check_sdpa_compile.py`、`profile_step.py` |
| 提交脚本 | `scripts/submit_resumable_run.sh`（4 卡任务，`<组> <运行名> "<环境变量>"`），`scripts/hostopt_ab.sh`、`scripts/hostopt_ab2.sh` |
| 按时间顺序的实验记录 / 设计动机 | `experiments/NOTES.md`、`experiments/DESIGN_LOG.md` |
| 本索引用到的原始汇总 | `experiments/run_table_raw.txt`（每个运行 `log.txt` 的最后一行，2026-11-20 从服务器导出） |
| 报告图中的曲线坐标 | 由各运行 `log.txt` 生成；范数图由 `experiments/norm_curves.py` 从 `s3_norm/*/log_norms.jsonl` 生成 |

说明：
- 「GPU」一列为 4 的是 SenseCore ACP 上的 4×H100 任务；为 1 的是 test-1 单卡 H100（梯度累积到同样的全局 batch）。
- 训练时间是 `log.txt` 最后一行的 `train_time`，不含验证和前 10 步，被挂起后续跑的运行已恢复计时。
- 所有 4 卡运行的配置都在其 `stdout.txt` 的 `[exp]` 行中，可以逐一核对。
- 共 217 个完成的运行（`DONE`），其中 4 卡 160 个、单卡 57 个（含 2 个断点续训测试）。

## 1. 基线（报告第 2 节）

结论：record #5 在 4×H100 上平均 1535 ± 8 s，val 3.2795。

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `baseline5_4xh100/r1` | 4 | 5100 | 3.2797 | 1527 s |
| `baseline5_4xh100/r2` | 4 | 5100 | 3.2777 | 1542 s |
| `baseline5_4xh100/r3` | 4 | 5100 | 3.2811 | 1538 s |

断点续训测试（第 2 节「中断后恢复的 val loss 与中断前一致」）：`resume_test/A`、`resume_test/B`（单卡短运行，比较第 250 步的 val loss）。

## 2. 单步耗时剖析（第 3 节）

| 结论 | 数据来源 |
|---|---|
| 前向+反向 ≈280 ms，Muon 19–36 ms，Adam 0.5 ms | 本地 `experiments/bench_breakdown.py`，结果记录在 `NOTES.md` §1 |
| matmul 54%、融合算子 32%、注意力 12% | `experiments/profile_step.py`；NGC 镜像中注意力占比见 `/zzl/260010018/nanogpt/exp/diag_ngc.log`，汇总在 `NOTES.md` §5、§7 |

## 3. 第一阶段：系统优化（第 4 节，图 1）

| 结论 | 数据来源 |
|---|---|
| 批量 Newton–Schulz：优化器 28.3 → 7.9 ms | `experiments/bench_muon.py`（`NOTES.md` §2） |
| 数值误差 1.6–1.7% vs 1.5–1.7% | `experiments/check_ns_precision.py`（`NOTES.md` §2） |
| micro-batch 128：前向+反向 280 → 258 ms，峰值 59 GB；组合后单卡步时 268–270 ms | `/zzl/260010018/nanogpt/exp/bench_repeat.log`（`NOTES.md` §3–4） |
| cuDNN 注意力：微基准快 1.6 倍，pip torch 整步快 3.8%，NGC 中无收益 | `experiments/bench_sdpa.py`、`check_sdpa_compile.py`；`exp/bench_cudnn.log`、`exp/diag_ngc.log`；4 卡运行 `exp_full/r1` |

批量 Muon + micro-batch 128 的完整 4 卡运行（−9.6%）与单卡质量检查：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `exp_dist128/r1` | 4 | 5100 | 3.2782 | 1388 s |
| `exp_batched128_1gpu/r1` | 1 | 5100 | 3.2772 | 5686 s |
| `exp_full/r1` | 4 | 5100 | 3.2761 | 1390 s |

通信/同步开关（400 步计时，图 1 的 bucket 扫描）：

| 文件（`/zzl/260010018/nanogpt/runs/`） | 含义 | 每步 ms |
|---|---|---|
| `hostopt/A_ctrl.txt` | 对照 | 275.68 |
| `hostopt/A_ctrl2.txt` | 对照 | 275.16 |
| `hostopt2/A_ctrl3.txt` | 对照 | 275.10 |
| `hostopt/B_loader.txt` | 只开 pinned loader（离群值） | 304.90 |
| `hostopt2/B_loader_r2.txt` | 只开 pinned loader（重复） | 275.39 |
| `hostopt/C_log50.txt` | LOG_EVERY=50 | 272.16 |
| `hostopt/D_gav.txt` | DDP_GAV | 273.79 |
| `hostopt/E_foreach.txt` | FOREACH_MOM + SKIP_DIV1 | 272.93 |
| `hostopt/F_all.txt` | 全部开关，bucket 25MB | 270.02 |
| `hostopt/F_all2.txt` | 全部开关，bucket 25MB | 272.15 |
| `hostopt2/I_b50.txt` | 全部开关，50MB | 267.97 |
| `hostopt/G_all_b100.txt` | 全部开关，100MB | 265.50 |
| `hostopt2/G_b100_r2.txt` | 全部开关，100MB | 265.51 |
| `hostopt2/G_b100_r3.txt` | 全部开关，100MB | 268.45 |
| `hostopt2/H_b100_noloader.txt` | 除 loader 外全部，100MB | 265.98 |
| `hostopt2/J_b200.txt` | 全部开关，200MB | 264.64 |
| `hostopt2/K_b400.txt` | 全部开关，400MB | 264.14 |

第一阶段最终结果（−11.8%，表 1 第 2 行，图 6 的蓝色曲线取 r1）：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `exp_hostopt/r1` | 4 | 5100 | 3.2770 | 1347 s |
| `exp_hostopt/r2` | 4 | 5100 | 3.2747 | 1362 s |
| `exp_hostopt/r3` | 4 | 5100 | 3.2749 | 1354 s |
## 4. 第二阶段（第 5 节）

### 4.1 直接减步数和调高学习率

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_n4700/ctrl` | 4 | 4700 | 3.2884 | 1237 s |
| `s2_n4700/mlr13` | 4 | 4700 | 3.2853 | 1237 s |
| `s2_n4700/lr13` | 4 | 4700 | 3.2870 | 1226 s |
| `s2_n4700/mlr13_wd1800` | 4 | 4700 | 3.2867 | 1227 s |
| `s2_1gpu/mlr13_n4900` | 1 | 4900 | 3.2820 | 5259 s |
| `s2_n4900/mlr15` | 4 | 4900 | 3.2781 | 1297 s |
| `s2_rep/mlr15_r2` | 4 | 4900 | 3.2822 | 1284 s |
| `s2_rep/mlr15_r3` | 4 | 4900 | 3.2803 | 1288 s |
| `s2_1gpu/mlr15_n4900` | 1 | 4900 | 3.2827 | 5248 s |
| `s2_rep/mlr18` | 4 | 4900 | 3.2837 | 1289 s |
| `s2_n5000/base_r1` | 4 | 5000 | 3.2789 | 1315 s |
| `s2_n5000/base_r2` | 4 | 5000 | 3.2805 | 1317 s |
| `s2_1gpu/bs256_n8000` | 1 | 8000 | 3.2991 | 4328 s |

注：×1.5 的四次中 `s2_1gpu/mlr15_n4900` 是单卡运行。`s2_n4900/mlr13`（4 卡 ×1.3）中途停止，报告中 ×1.3 的 3.2820 来自单卡。

### 4.2 Logit soft-cap（含 cap 扫描、z-loss 对照，图 2 左）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_n5000/sc30_n4700` | 4 | 4700 | 3.2808 | 1262 s |
| `s2_sc/n4900_r1` | 4 | 4900 | 3.2765 | 1311 s |
| `s2_sc/n4900_r2` | 4 | 4900 | 3.2753 | 1317 s |
| `s2_sc/n4900_r3` | 4 | 4900 | 3.2771 | 1314 s |
| `s2_1gpu/sc10_n4700` | 1 | 4700 | 3.2805 | 5121 s |
| `s2_1gpu/sc15_n4700` | 1 | 4700 | 3.2781 | 5191 s |
| `s2_sc15/n4800_r1` | 4 | 4800 | 3.2743 | 1314 s |
| `s2_sc15/n4800_r2` | 4 | 4800 | 3.2753 | 1313 s |
| `s2_sc15/n4800_r3` | 4 | 4800 | 3.2751 | 1307 s |

z-loss 机理对照（单卡 4400 步，均含 momentum warm-up 与输出层 LR ×1.5；图 2 左的差值曲线以 `sc15_mw300_alr15_n4400` 为参照）：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/nocap_mw300_alr15_n4400` | 1 | 4400 | 3.2886 | 4706 s |
| `s2_1gpu/zonly_mw300_alr15_n4400` | 1 | 4400 | 3.2898 | 4767 s |
| `s2_1gpu/sc15_mw300_alr15_n4400` | 1 | 4400 | 3.2782 | 4816 s |
| `s2_new/zloss` | 4 | 4400 | 3.2775 | 1241 s |

z-loss 叠加 softcap（`s2_new/zloss`）的对照是 4.4 节的 `s2_alr/n4400_r1..r3`（3.2757–3.2760）。softcap 每步多 2.3%（1077.5 vs 1102.8 ms）和 CAP_BF16（1102.5 ms）是在 test-1 上的 160 步同步计时，没有单独存为运行，数字记录在 `NOTES.md` 第 10 节 22:30 条。

### 4.3 Muon momentum warm-up

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/sc15_mw300_n4700` | 1 | 4700 | 3.2716 | 5111 s |
| `s2_mw/n4600_r1` | 4 | 4600 | 3.2724 | 1249 s |
| `s2_mw/n4600_r2` | 4 | 4600 | 3.2717 | 1253 s |
| `s2_mw/n4600_r3` | 4 | 4600 | 3.2729 | 1241 s |
| `s2_1gpu/sc15_mw600_alr15_n4400` | 1 | 4400 | 3.2771 | 4789 s |

对照：`s2_1gpu/sc15_n4700`（3.2781，见 4.2 节）。

### 4.4 学习率重新调整

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/sc15_mw300_n4400` | 1 | 4400 | 3.2804 | 4792 s |
| `s2_1gpu/sc15_mw300_alr15_n4400` | 1 | 4400 | 3.2782 | 4816 s |
| `s2_1gpu/sc15_mw300_alr2_n4400` | 1 | 4400 | 3.2793 | 4801 s |
| `s2_alr/n4400_r1` | 4 | 4400 | 3.2760 | 1178 s |
| `s2_alr/n4400_r2` | 4 | 4400 | 3.2757 | 1206 s |
| `s2_alr/n4400_r3` | 4 | 4400 | 3.2758 | 1199 s |
| `s2_p43/mlr12` | 4 | 4300 | 3.2792 | 1181 s |
| `s2_m12/n4300_r2` | 4 | 4300 | 3.2795 | 1163 s |
| `s2_m12/n4300_r3` | 4 | 4300 | 3.2778 | 1170 s |
| `s2_m14/m14_n3800` | 4 | 3800 | 3.2811 | 1042 s |
| `s2_m14/m14_n3900` | 4 | 3900 | 3.2795 | 1067 s |
| `s2_m14/m16_n3800` | 4 | 3800 | 3.2809 | 1032 s |

### 4.5 U-net skip（单卡对照为同一配置去掉 U-net：`s2_1gpu/sc15_mw300_alr15_n4400`，3.2782）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/best_unet_n4400` | 1 | 4400 | 3.2672 | 4863 s |
| `s2_un/unet_n4100` | 4 | 4100 | 3.2699 | 1123 s |
| `s2_un41/n4100_r2` | 4 | 4100 | 3.2736 | 1125 s |
| `s2_un41/n4100_r3` | 4 | 4100 | 3.2691 | 1140 s |

### 4.6 warm-down 长度

3900 步：warm-down 1450（`s2_un41/n3900`、`s2_un39/n3900_r2`、`r3`），1200（`s2_wd39/wd1200`），1700（五次见下）。

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_un41/n3900` | 4 | 3900 | 3.2757 | 1070 s |
| `s2_un39/n3900_r2` | 4 | 3900 | 3.2787 | 1066 s |
| `s2_un39/n3900_r3` | 4 | 3900 | 3.2782 | 1074 s |
| `s2_wd39/wd1200` | 4 | 3900 | 3.2782 | 1073 s |
| `s2_wd39/wd1700` | 4 | 3900 | 3.2735 | 1062 s |
| `s2_wd17/n3900_r2` | 4 | 3900 | 3.2732 | 1068 s |
| `s2_wd17/n3900_r3` | 4 | 3900 | 3.2782 | 1063 s |
| `s2_wd17b/n3900_r4` | 4 | 3900 | 3.2786 | 1069 s |
| `s2_wd17b/n3900_r5` | 4 | 3900 | 3.2771 | 1066 s |

含权重衰减、3600 步的单卡 warm-down 复查（1400 / 1700 / 2000，以及 1700 的重复）：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/wd08_wd1400_n3600` | 1 | 3600 | 3.2825 | 3990 s |
| `s2_1gpu/wd08_n3600` | 1 | 3600 | 3.2762 | 4009 s |
| `s2_1gpu/wd08_n3600_r2` | 1 | 3600 | 3.2769 | 3991 s |
| `s2_1gpu/wd08_wd2000_n3600` | 1 | 3600 | 3.2830 | 3993 s |

## 5. Muon 权重衰减（第 6 节）

### 5.1 强度扫描（图 4 左，单卡 3700 步）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/wd02_n3700` | 1 | 3700 | 3.2810 | 4125 s |
| `s2_1gpu/wd04_n3700` | 1 | 3700 | 3.2735 | 4118 s |
| `s2_1gpu/wd08_n3700` | 1 | 3700 | 3.2708 | 4123 s |
| `s2_1gpu/wd16_n3700` | 1 | 3700 | 3.2707 | 4124 s |

### 5.2 4 卡步数表（第 6.2 节的表）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_n38/n3800_wd1700` | 4 | 3800 | 3.2810 | 1036 s |
| `s2_wd/wd01_n3900` | 4 | 3900 | 3.2708 | 1088 s |
| `s2_wd2/wd01_r2` | 4 | 3900 | 3.2786 | 1083 s |
| `s2_wd2/wd01_r3` | 4 | 3900 | 3.2733 | 1077 s |
| `s2_wd2/wd02_n3800` | 4 | 3800 | 3.2762 | 1036 s |
| `s2_wd38/n3800_r3` | 4 | 3800 | 3.2788 | 1044 s |
| `s2_wd38b/n3800_r5` | 4 | 3800 | 3.2829 | 1048 s |
| `s2_wd4/wd04_n3800` | 4 | 3800 | 3.2707 | 1058 s |
| `s2_wd4c/n3800_r2` | 4 | 3800 | 3.2696 | 1032 s |
| `s2_wd4c/n3800_r3` | 4 | 3800 | 3.2725 | 1031 s |
| `s2_wd4c/n3800_r4` | 4 | 3800 | 3.2744 | 1046 s |
| `s2_wd4/wd04_n3700` | 4 | 3700 | 3.2729 | 1004 s |
| `s2_wd4b/n3700_r2` | 4 | 3700 | 3.2809 | 1012 s |
| `s2_wd8/n3700_r1` | 4 | 3700 | 3.2738 | 1004 s |
| `s2_wd8/n3700_r2` | 4 | 3700 | 3.2725 | 1005 s |
| `s2_wd8b/wd08_n3700_r3` | 4 | 3700 | 3.2728 | 1003 s |
| `s2_wd8e/n3700_r4` | 4 | 3700 | 3.2701 | 1002 s |
| `s2_wd8e/n3700_r5` | 4 | 3700 | 3.2746 | 1002 s |
| `s3_norm/wd08` | 4 | 3700 | 3.2711 | 1016 s |
| `s2_wd8b/wd08_n3600` | 4 | 3600 | 3.2788 | 987 s |
| `s2_wd8c/n3600_r2` | 4 | 3600 | 3.2723 | 1003 s |
| `s2_wd8c/n3600_r3` | 4 | 3600 | 3.2713 | 987 s |
| `s2_wd8e/n3600_r4` | 4 | 3600 | 3.2764 | 974 s |
| `s2_wd8e/n3600_r5` | 4 | 3600 | 3.2790 | 980 s |
| `s2_wd8d/n3500_r1` | 4 | 3500 | 3.2809 | 970 s |
| `s2_wd8b/wd16_n3700` | 4 | 3700 | 3.2734 | 1010 s |

「无衰减 3900 步」一行即 4.6 节 warm-down 1700 的五次运行。

### 5.3 同一最终配置加/不加衰减（3700 步；图 3 的差值曲线用 `s2_wd8e/n3700_r4` 与两个 `nowd` 运行）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_ablwd/nowd_n3700_r1` | 4 | 3700 | 3.2842 | 1012 s |
| `s2_ablwd/nowd_n3700_r2` | 4 | 3700 | 3.2874 | 1019 s |
| `s3_norm/nowd` | 4 | 3700 | 3.2877 | 1027 s |

### 5.4 在原始配方（第一阶段，训练数学同 record #5）上加衰减

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_ablwd/s1_wd08_n4800` | 4 | 4800 | 3.2763 | 1256 s |
| `s2_s1wd/n4800_r2` | 4 | 4800 | 3.2763 | 1260 s |
| `s2_s1wd/n4800_r3` | 4 | 4800 | 3.2748 | 1265 s |
| `s2_ablwd/s1_n4800` | 4 | 4800 | 3.2838 | 1258 s |
| `s2_1gpu/n4800_wd1800` | 1 | 4800 | 3.2846 | 5082 s |
| `s2_s1wd/n4600` | 4 | 4600 | 3.2803 | 1227 s |

### 5.5 注意力 / MLP 分开衰减（第 6.4 节的表）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/wdmlp_n3600` | 1 | 3600 | 3.2760 | 4000 s |
| `s2_1gpu/wdattn_n3600` | 1 | 3600 | 3.2892 | 3992 s |
| `s2_wdsplit/mlp_only` | 4 | 3700 | 3.2800 | 1019 s |
| `s2_wd5/mlponly_n3700_r2` | 4 | 3700 | 3.2731 | 1042 s |
| `s3_norm/mlponly` | 4 | 3700 | 3.2723 | 1042 s |
| `s2_wdsplit/attn_only` | 4 | 3700 | 3.2870 | 1010 s |
| `s3_norm/attnonly` | 4 | 3700 | 3.2855 | 1036 s |

### 5.6 MLP 衰减强度扫描（图 4 右；注意力固定 0.8）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/mlp16_n3600` | 1 | 3600 | 3.2748 | 3990 s |
| `s2_1gpu/mlp24_n3600` | 1 | 3600 | 3.2735 | 3985 s |
| `s2_1gpu/mlp32_n3600` | 1 | 3600 | 3.2715 | 4015 s |
| `s2_1gpu/mlp48_n3600` | 1 | 3600 | 3.2814 | 4015 s |
| `s2_wd5/mlp16_n3600_r1` | 4 | 3600 | 3.2780 | 1001 s |
| `s2_wd5/mlp16_n3600_r2` | 4 | 3600 | 3.2706 | 1008 s |
| `s2_mlp16/n3600_r3` | 4 | 3600 | 3.2711 | 982 s |
| `s2_mlp16b/mlp24_n3600` | 4 | 3600 | 3.2704 | 988 s |

MLP 0.8 的单卡点即 `s2_1gpu/wd08_n3600` 与 `_r2`（4.6 节）。

### 5.7 3500 / 3400 步的尝试（未通过）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_mlp16/n3500_r1` | 4 | 3500 | 3.2822 | 964 s |
| `s2_mlp16/n3500_r2` | 4 | 3500 | 3.2697 | 965 s |
| `s2_mlp16/n3500_r3` | 4 | 3500 | 3.2721 | 958 s |
| `s2_mlp16b/n3500_r4` | 4 | 3500 | 3.2700 | 967 s |
| `s2_mlp16b/n3500_r5` | 4 | 3500 | 3.2705 | 970 s |
| `s2_1gpu/mlp16_n3500` | 1 | 3500 | 3.2800 | 3884 s |
| `s2_mlp24/n3400_r1` | 4 | 3400 | 3.2746 | 936 s |
| `s2_mlp24/n3400_r2` | 4 | 3400 | 3.2707 | 940 s |
| `s2_mlp24/n3400_r3` | 4 | 3400 | 3.2840 | 927 s |
| `s2_mlp32/m32_n3400_r1` | 4 | 3400 | 3.2808 | 927 s |
| `s2_mlp24/m16_n3400` | 4 | 3400 | 3.2769 | 928 s |
| `s2_mlp32/m24_n3500_r1` | 4 | 3500 | 3.2756 | 961 s |

`s2_mlp32/m24_n3500_r1`（MLP 2.4，3500 步，3.2756）是暂停前最后一次结果，报告正文未使用。`s2_mlp32`、`s2_mlp32b` 中其余运行在暂停时被停止，没有完成。

### 5.8 权重范数实测（第 6.5 节，图 5 及表）

数据：`/zzl/260010018/nanogpt/runs/s3_norm/{wd08,nowd,mlponly,attnonly}/log_norms.jsonl`，每次验证（每 125 步）记录一行 JSON：各层 `attn.c_q/c_k/c_v/c_proj`、`mlp.c_fc/c_proj` 的 Frobenius 范数，各层 `attn_out`、`mlp_out`、`resid` 的 RMS（16 条验证序列）。由环境变量 `NORM_LOG=1` 打开，在计时暂停时计算，不影响训练时间。图与表用 `python3 experiments/norm_curves.py <目录>` 生成（取 12 层平均）。

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s3_norm/wd08` | 4 | 3700 | 3.2711 | 1016 s |
| `s3_norm/nowd` | 4 | 3700 | 3.2877 | 1027 s |
| `s3_norm/mlponly` | 4 | 3700 | 3.2723 | 1042 s |
| `s3_norm/attnonly` | 4 | 3700 | 3.2855 | 1036 s |

### 5.9 输出层权重衰减（HEAD_WD，第 6.6 节，中性结果）

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_1gpu/headwd005_n3600` | 1 | 3600 | 3.2722 | 3997 s |
| `s2_1gpu/headwd002_n3600` | 1 | 3600 | 3.2770 | 3992 s |
| `s2_1gpu/headwd02_n3600` | 1 | 3600 | 3.2858 | 3992 s |
| `s2_hwd/n3500_r1` | 4 | 3500 | 3.2835 | 958 s |
| `s2_hwd/n3500_r2` | 4 | 3500 | 3.2799 | 979 s |
| `s2_hwd/n3500_r3` | 4 | 3500 | 3.2828 | 961 s |
| `s2_hwd/n3600_r1` | 4 | 3600 | 3.2753 | 984 s |
| `s2_hwd2/n3600_r2` | 4 | 3600 | 3.2785 | 986 s |
| `s2_hwd2/n3600_r3` | 4 | 3600 | 3.2745 | 996 s |

## 6. 无效的方法（第 7 节）

| 方法 | 运行 | 对照 |
|---|---|---|
| 1-sqrt warm-down（图 2 右） | `s2_1gpu/best_1sqrt_n4400` 3.2788 | `s2_1gpu/sc15_mw300_alr15_n4400` |
| 权重 EMA | `s2_new/ema` 3.2752 | `s2_alr/n4400_r1..r3` |
| Newton–Schulz 4 次 | `s2_ns/ns4` 3.2818；`s2_1gpu/unet_ns4_n3900` 3.2869 | `s2_wd39/wd1700`, `s2_wd17/n3900_r3`；单卡 `s2_1gpu/unet_m12_wd1700_n3900` |
| Newton–Schulz 6 次 | `s2_ns6/ns6_n3800` 3.2822 | `s2_n38/n3800_wd1700` |
| batch size 预热 | `s2_bsw/bsw1000_n3900` 3.2941；`s2_bsw/bsw1000_n4000` 3.2854；`s2_1gpu/bsw1000_n3900` 3.2914；`s2_bsw/bsw300_n3900` 3.2778；`s2_bsw3/bsw300_r2` 3.2795；`s2_bsw3/bsw300_r3` 3.2812；`s2_bsw/bsw500_n4000` 3.2795 | 4.6 节 warm-down 1700 的五次 |
| untied embedding | `s2_1gpu/sc30_untie_n4700` 3.2855 | `s2_n5000/sc30_n4700` |

单卡对照 `s2_1gpu/unet_m12_wd1700_n3900` = 3.2763。

## 7. 最终结果与消融（第 8 节）

| 报告中的内容 | 对应运行 |
|---|---|
| 表 1 与图 5（时间柱状图）每一行 | 依次为第 1 节、第 3 节、5.4 节、4.2 节（`s2_sc`）、4.3 节（`s2_mw`）、4.4 节（`s2_alr`、`s2_p43/mlr12`+`s2_m12`）、4.5 节、4.6 节（wd1700 五次）、5.2 节（λ=0.4 @3800、λ=0.8 @3700 六次、@3600 五次）、5.6 节（MLP 1.6 @3600 三次）、下方简化配方 |
| 图 6（loss–时间曲线） | `baseline5_4xh100/r1`、`exp_hostopt/r1`、`s2_wd8e/n3600_r4` 的 `log.txt` |
| 图 7（每次运行的散点）与 t 检验 | 基线三次；5.2 节 λ=0.8 @3700 六次与 @3600 五次；5.6 节 MLP 1.6 @3600 三次；5.7 节 MLP 1.6 @3500 五次 |

最终配置逐项消融（图 8，3700 步，参照为 λ=0.8 @3700 的六次平均 3.2725）：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_ablfin/no_cap` | 4 | 3700 | 3.2887 | 983 s |
| `s2_ablfin/no_unet` | 4 | 3700 | 3.2905 | 1009 s |
| `s2_ablfin/no_mw` | 4 | 3700 | 3.2786 | 1024 s |
| `s2_ablfin/no_headlr` | 4 | 3700 | 3.2744 | 1014 s |
| `s2_ablfin/no_muon12` | 4 | 3700 | 3.2815 | 1009 s |
| `s2_simp/nomu_r2` | 4 | 3700 | 3.2746 | 1012 s |
| `s2_simp/nomu_r3` | 4 | 3700 | 3.2768 | 1009 s |
| `s2_simp/simp_r1` | 4 | 3700 | 3.2770 | 1014 s |
| `s2_simp/simp_r2` | 4 | 3700 | 3.2784 | 1022 s |
| `s2_simp2/simp_r3` | 4 | 3700 | 3.2756 | 1004 s |

「去掉权重衰减」用 5.3 节的三次。`s2_simp/simp_*` 与 `s2_simp2/simp_r3` 同时是「简化配方 @3700」（表 1）。

简化配方 @3600（表 1 最后一行）：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_simp3/n3600_r1` | 4 | 3600 | 3.2773 | 983 s |
| `s2_simp3/n3600_r2` | 4 | 3600 | 3.2794 | 986 s |
| `s2_wd5/simp3600_r3` | 4 | 3600 | 3.2786 | 986 s |

不含权重衰减时的旧消融（3900 步，第 8.3 节提到 momentum warm-up 在无衰减时 +0.014）：

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_abl/no_mw` | 4 | 3900 | 3.2897 | 1071 s |
| `s2_abl/no_headlr` | 4 | 3900 | 3.2791 | 1072 s |
| `s2_abl/no_muon12` | 4 | 3900 | 3.2745 | 1075 s |
| `s2_abl2/no_cap` | 4 | 3900 | 3.2922 | 1040 s |
| `s2_abl2/no_unet` | 4 | 3900 | 3.2902 | 1063 s |
| `s2_1gpu/abl_nocap_n3900` | 1 | 3900 | 3.2924 | 4190 s |
| `s2_1gpu/abl_nounet_n3900` | 1 | 3900 | 3.2924 | 4225 s |
| `s2_1gpu/abl_nomw_n3900` | 1 | 3900 | 3.2901 | 4285 s |

## 8. 讨论部分（第 9 节）提到的噪声例子

| 例子 | 运行 |
|---|---|
| Muon LR ×1.5 @4900 首次 3.2781 看似 −15.5%，重复后不达标 | 4.1 节 `s2_n4900/mlr15`、`s2_rep/mlr15_r2`、`s2_rep/mlr15_r3` |
| 去掉 Muon LR 倍数首次 3.2745，三次重复中两次不达标 | `s2_abl/no_muon12`（见第 7 节）及下表 |
| 输出层衰减首次 −0.004，之后未复现 | 5.9 节 |
| 单卡与 4 卡不一致（3.2800 vs 3.2706） | 5.7 节 `s2_1gpu/mlp16_n3500` 与 4 卡 3500 步运行 |

| 运行（相对 `/zzl/260010018/nanogpt/runs/`） | GPU | 步数 | 最终 val loss | 训练时间 |
|---|---|---|---|---|
| `s2_simp/n3900_r1` | 4 | 3900 | 3.2820 | 1060 s |
| `s2_simp/n3900_r2` | 4 | 3900 | 3.2755 | 1060 s |
| `s2_simp/n3900_r3` | 4 | 3900 | 3.2854 | 1055 s |

## 9. 报告未使用的运行

以下运行只出现在 `NOTES.md` 中（边界探测或中途停止），报告正文没有引用： `s2_1gpu/full_n3800`（3.2761）、`s2_1gpu/m14_n3800`（未完成）、`s2_1gpu/n5100_wd1800`（3.2757）、`s2_1gpu/n5100_wd2400`（3.2783）、`s2_1gpu/sc15_mw300_alr15_n4200`（3.2825）、`s2_1gpu/simp_n3800`（3.2914）、`s2_1gpu/simp_wd08_n3600`（3.2830）、`s2_1gpu/wd01_n3900`（3.2701）、`s2_1gpu/wd02_n3800`（3.2755）、`s2_1gpu/wd02_n3900`（3.2696）、`s2_1gpu/wd04_n3800`（3.2740）、`s2_1gpu/wd08_m10_n3600`（3.2756）、`s2_1gpu/wd08_m15_n3600`（3.2783）、`s2_1gpu/wd08_n3400`（3.2940）、`s2_1gpu/wd08_n3500`（3.2763）、`s2_alr43/n4300_r1`（3.2801）、`s2_alr43/n4300_r2`（未完成）、`s2_mlp32/m24_n3500_r2`（未完成）、`s2_mlp32/m32_n3400_r2`（未完成）、`s2_mlp32b/m32_n3500_r1`（未完成）、`s2_mlp32b/m32_n3500_r2`（未完成）、`s2_mw44/n4400_r1`（3.2787）、`s2_mw44/n4400_r2`（3.2778）、`s2_mw44/n4400_r3`（3.2795）、`s2_mw45/n4500_r1`（3.2761）、`s2_mw45/n4500_r2`（3.2758）、`s2_mw45/n4500_r3`（3.2769）、`s2_n4900/mlr13_n5000`（3.2823）、`s2_n5000/untie_n4700`（未完成）、`s2_p43/wd1800`（3.2803）、`s2_sc15b/n4600_r1`（3.2798）、`s2_sc15b/n4600_r2`（3.2794）、`s2_sc15b/n4600_r3`（3.2813）、`s2_sc48/n4800_r1`（3.2824）、`s2_sc48/n4800_r2`（3.2798）、`s2_simp/n3800_r1`（未完成）、`s2_simp/n3800_r2`（未完成）、`s2_simp/n3800_r3`（未完成）、`s2_un/unet_n4300`（未完成）、`s2_un39/n3700`（3.2876）、`s2_wd/wd01_n3700`（3.2836）、`s2_wd/wd01_n3800`（3.2808）、`s2_wd17/n3700_wd1900`（3.2855）、`s2_wd2/wd02_n3900`（3.2740）、`s2_wd38/n3700`（3.2769）、`s2_wd38/n3800_r2`（未完成）、`s2_wd38b/n3800_r4`（未完成）、`s2_wd4b/n3600`（未完成）、`s2_wd8d/n3500_r2`（未完成）。

---

## 10. Ascend 910C 跨硬件迁移实验（报告第 9 节，2026-11-29 至 2026-11-30）

### 10.0 数据与脚本位置

| 内容 | 位置 |
|---|---|
| 课程算力平台（`trainnn.work/course`）共享目录 | `/mnt/model/NN_Training/260010018/nanogpt_npu/runs/<组>/<运行名>/` |
| 本地完整日志归档 | `experiments/npu_logs/<组>/<运行名>/`（含 `log.txt`、`metrics.json`、`log_norms.jsonl`） |
| 统一训练脚本与微基准脚本 | 本地 `src/train_gpt2_npu.py`、`experiments/bench_breakdown_npu.py`、`experiments/bench_step_npu.py`、`experiments/parse_npu_results.py` |
| 提交与批量运行脚本 | `scripts/run_npu_job.sh`、`scripts/npu_s1_best.env`、`scripts/npu_stage1_ab.sh`、`scripts/npu_suite_*.sh` |
| 详细记录 | `experiments/NOTES_NPU.md` |

硬件与软件环境：4 张物理 Huawei Ascend 910C（8 个 die，`--nproc_per_node=8`，每 die 64 GB HBM / 61.27 GiB 可用），openEuler aarch64，CANN 8.5.0，PyTorch 2.7.1 + `torch_npu 2.7.1.post2`，HCCL；共完成 **24 次完整长程 8-die 运行**、18 组专用节点 Stage 1 / Soft-cap 计时 A/B 运行，以及单 die 算子与整步微基准。

### 10.1 单 die 剖析与 18 组 8-die 消融计时（图 10 左，`runs/npu_ab/summary.txt`，节点 `atlas-17`）

| 编号 / 目录（相对 `runs/npu_ab/`） | 配置含义 | synced ms/step | Peak HBM (MiB) |
|---|---|---|---|
| `01_base_ctrl` | 基线（`record_005_modern_arch` 原样，`BS=32×2`） | 957.51 | 40,504 |
| `02_host_env` | `+ TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1` | 960.76 | 40,504 |
| `03_muon_dist` | `+ MUON_IMPL=dist (48+24 规范形状) FOREACH LOG_EVERY=50` | 938.17 | 40,504 |
| `04_base_bs64` | 基线直接 `DEVICE_BS=64`（去梯度累积） | OOM | >61.27 GiB |
| `05_npu_attn` | `03 + NPU_ATTN=1`（`npu_fusion_attention` BSND） | 922.60 | 39,884 |
| `06_npu_rope_norm` | `05 + NPU_ROPE=1 NPU_NORM=2` | 749.28 | 40,076 |
| `07_npu_relu2_qkv` | `06 + NPU_RELU2=1 FUSE_QKV=1` | 599.62 | 35,468 |
| `08_npu_ce` | `07 + NPU_CE=1`（`npu_cross_entropy_loss` bf16） | 522.69 | 22,988 |
| `09_npu_all_bs64` | `08 + DEVICE_BS=64 SKIP_DIV1=1` | 536.18 | 43,226 |
| `10_ddp_b25` | `08 + DDP_GAV=1 DDP_STATIC=1`，bucket 25 MB | 519.96 | 22,517 |
| `11_ddp_b50` | bucket 50 MB | 520.73 | 22,517 |
| `12_ddp_b100` | **bucket 100 MB（Stage 1 最优）** | **518.87** | **22,517** |
| `13_ddp_b200` | bucket 200 MB | 519.39 | 22,517 |
| `14_ddp_b400` | bucket 400 MB | 521.58 | 22,517 |
| `15_ddp_b100_bs64` | `12 + DEVICE_BS=64` | 535.36 | 43,226 |
| `16_s2_cap_fp32` | `12 + SOFTCAP=15 (fp32) UNET=1` | 723.26 | 35,189 |
| `17_s2_cap_bf16` | **`12 + SOFTCAP=15 CAP_BF16=1 CAP_COMPILE=1 UNET=1`** | **582.43** | **25,757** |
| `18_s2_cap_bf16_b64` | `17 + DEVICE_BS=64` | 600.28 | 49,706 |

### 10.2 全部 24 次完整 4× Ascend 910C（8 die）训练运行（报告表 2、图 10 右及第 9.4 节机理与因果干预表）

| 运行（相对 `/mnt/model/NN_Training/260010018/nanogpt_npu/runs/`） | 步数 | 最终 val loss | 训练时间 | ms/step | Peak HBM (MiB) | 用途 |
|---|---|---|---|---|---|---|
| `npu_baseline5/r1` | 5100 | 3.2769 | 4869.5 s | 956.69 | 40,505 | 表 2 基线 (3/3)、图 10 右灰线 |
| `npu_baseline5/r2` | 5100 | 3.2756 | 4872.9 s | 957.35 | 40,505 | 表 2 基线 (3/3) |
| `npu_baseline5/r3` | 5100 | 3.2771 | 4874.4 s | 957.63 | 40,505 | 表 2 基线 (3/3) |
| `npu_stage1/r1` | 5100 | 3.2761 | 2634.6 s | 517.60 | 22,517 | 表 2 Stage 1 (3/3)、图 10 右蓝线 |
| `npu_stage1/r2` | 5100 | 3.2782 | 2634.7 s | 517.62 | 22,517 | 表 2 Stage 1 (3/3) |
| `npu_stage1/r3` | 5100 | 3.2765 | 2637.5 s | 518.18 | 22,517 | 表 2 Stage 1 (3/3) |
| `npu_s1_wd08_n4800/r1` | 4800 | 3.2770 | 2478.6 s | 517.45 | 22,517 | 表 2 Stage 1 + 独立 WD 0.8 (3/3) |
| `npu_s1_wd08_n4800/r2` | 4800 | 3.2766 | 2480.0 s | 517.75 | 22,517 | 表 2 Stage 1 + 独立 WD 0.8 (3/3) |
| `npu_s1_wd08_n4800/r3` | 4800 | 3.2764 | 2479.9 s | 517.73 | 22,517 | 表 2 Stage 1 + 独立 WD 0.8 (3/3) |
| `npu_s2_wd08_n3700/r1` | 3700 | 3.2702 | 2143.4 s | 580.87 | 25,758 | 表 2 最终 @3700 (5/5) + 第 9.4 节 `all` (`log_norms.jsonl`) |
| `npu_s2_wd08_n3700/r2` | 3700 | 3.2751 | 2142.1 s | 580.52 | 25,757 | 表 2 最终 @3700 (5/5) |
| `npu_s2_wd08_n3700/r3` | 3700 | 3.2699 | 2144.3 s | 581.10 | 25,757 | 表 2 最终 @3700 (5/5) |
| `npu_s2_wd08_n3700/r4` | 3700 | 3.2749 | 2142.3 s | 580.56 | 25,757 | 表 2 最终 @3700 (5/5) |
| `npu_s2_wd08_n3700/r5` | 3700 | 3.2759 | 2141.0 s | 580.21 | 25,757 | 表 2 最终 @3700 (5/5) |
| `npu_s2_wd08_n3600/r1` | 3600 | 3.2757 | 2082.8 s | 580.17 | 25,757 | 表 2 最终 @3600 (5/5)、图 10 右绿线 |
| `npu_s2_wd08_n3600/r2` | 3600 | 3.2757 | 2082.7 s | 580.13 | 25,757 | 表 2 最终 @3600 (5/5) |
| `npu_s2_wd08_n3600/r3` | 3600 | 3.2734 | 2084.7 s | 580.68 | 25,757 | 表 2 最终 @3600 (5/5) |
| `npu_s2_wd08_n3600/r4` | 3600 | 3.2750 | 2083.0 s | 580.23 | 25,757 | 表 2 最终 @3600 (5/5) |
| `npu_s2_wd08_n3600/r5` | 3600 | 3.2778 | 2082.5 s | 580.08 | 25,757 | 表 2 最终 @3600 (5/5) |
| `npu_s3_norm/nowd` | 3700 | 3.2840 | 2142.8 s | 580.71 | 25,758 | 第 9.4 节 `none` (`log_norms.jsonl`) |
| `npu_s3_norm/attnonly` | 3700 | 3.2863 | 2141.8 s | 580.44 | 25,758 | 第 9.4 节 `attention only` (`log_norms.jsonl`) |
| `npu_s3_norm/mlponly` | 3700 | 3.2721 | 2138.7 s | 579.58 | 25,758 | 第 9.4 节 `MLP only` (`log_norms.jsonl`) |
| `npu_s3_causal/mlplr14_nowd` | 3700 | 3.2803 | 2142.4 s | 580.60 | 25,758 | 第 9.4 节因果干预 MLP LR ×1.4 无 WD (`log_norms.jsonl`) |
| `npu_s3_causal/mlplr18_nowd` | 3700 | 3.2873 | 2140.8 s | 580.18 | 25,758 | 第 9.4 节因果干预 MLP LR ×1.8 无 WD (`log_norms.jsonl`) |
| `npu_s4_timing/wd_until2000` | 3700 | 3.2771 | 2142.3 s | 580.58 | 25,758 | 第 10 节 衰减只在 warm-down 前 (0–2000) (`log_norms.jsonl`, SPEC_LOG=1) |
| `npu_s4_timing/wd_from2000` | 3700 | 3.2817 | 2143.5 s | 580.90 | 25,758 | 第 10 节 衰减只在 warm-down (2000–3700) (`log_norms.jsonl`, SPEC_LOG=1) |
| `npu_s4_timing/wd_from1000` | 3700 | 3.2712 | 2146.1 s | 581.59 | 25,758 | 第 10 节 衰减从第 1000 步开始 (`log_norms.jsonl`, SPEC_LOG=1) |
| `npu_s5_timing_rep/wd_until2000_r2` | 3700 | 3.2731 | 2146.6 s | 581.73 | 25,758 | 第 10 节 重复：衰减只在 warm-down 前 (0–2000) (`log_norms.jsonl`) |
| `npu_s5_timing_rep/wd_until2000_r3` | 3700 | 3.2751 | 2141.4 s | 580.34 | 25,758 | 第 10 节 重复：衰减只在 warm-down 前 (0–2000) (`log_norms.jsonl`) |
| `npu_s5_timing_rep/wd_from2000_r2` | 3700 | 3.2787 | 2142.4 s | 580.61 | 25,758 | 第 10 节 重复：衰减只在 warm-down (2000–3700) (`log_norms.jsonl`) |
| `npu_s5_timing_rep/wd_from2000_r3` | 3700 | 3.2777 | 2144.2 s | 581.07 | 25,758 | 第 10 节 重复：衰减只在 warm-down (2000–3700) (`log_norms.jsonl`) |
| `npu_s5_timing_rep/wd_from1000_r2` | 3700 | 3.2772 | 2146.9 s | 581.81 | 25,758 | 第 10 节 重复：衰减从第 1000 步开始 (`log_norms.jsonl`) |
| `npu_s5_timing_rep/wd_from1000_r3` | 3700 | 3.2817 | 2143.1 s | 580.77 | 25,758 | 第 10 节 重复：衰减从第 1000 步开始 (`log_norms.jsonl`) |
| `npu_s4_spec/all` | 3700 | 3.2670 | 2146.0 s | 581.57 | 25,758 | 第 10 节 谱/梯度测量，全部矩阵 WD 0.8 (`log_norms.jsonl`, SPEC_LOG=1) |
| `npu_s4_spec/nowd` | 3700 | 3.2816 | 2142.5 s | 580.61 | 25,758 | 第 10 节 谱/梯度测量，无 WD (`log_norms.jsonl`, SPEC_LOG=1) |

**两层小模型 (CPU, 第 10 节):** `experiments/toy_muon_wd.py`，在 atlas-10 调试机 CPU 上运行（`TORCH_DEVICE_BACKEND_AUTOLOAD=0`），7 种设置 × 3 个种子；结果在 `npu_logs/toy/toy_muon_wd.json` 和 `npu_logs/toy/toy.log`。
| `npu_s4_mom/b090` | 3700 | 3.2831 | 2144.1 s | 581.05 | 25,758 | 第 10 节 Muon β=0.90 (`log_norms.jsonl`, SPEC_LOG=1) |
| `npu_s4_mom/b098` | 3700 | 3.2736 | 2144.4 s | 581.13 | 25,758 | 第 10 节 Muon β=0.98 (`log_norms.jsonl`, SPEC_LOG=1) |


## 附录：环境变量开关与最终配置命令（原报告附录 A）

| 变量 | 作用 |
|---|---|
| `MUON_IMPL=dist` | batched Newton–Schulz per canonical shape group (48+24 on 8 dies), split across ranks |
| `DEVICE_BS` | micro-batch per device (128 on 4× H100; 32×2 on 8 Ascend 910C dies) |
| `DDP_BUCKET_MB`, `DDP_GAV=1` | bucket size (200MB H100, 100MB 910C), gradient as bucket view |
| `FOREACH_MOM=1`, `LOG_EVERY=50` | fused momentum, loss read every 50 steps |
| `NPU_ATTN`, `NPU_ROPE`, `NPU_NORM=2` | Ascend 910C: `npu_fusion_attention`, `npu_rotary_mul`, fused add+RMSNorm |
| `NPU_RELU2`, `FUSE_QKV`, `NPU_CE` | Ascend 910C: compiled ReLU², fused QKV, `npu_cross_entropy_loss` |
| `CAP_BF16=1`, `CAP_COMPILE=1` | Ascend 910C: compiled bf16 soft-cap before `npu_cross_entropy_loss` |
| `NUM_ITERS`, `WARMDOWN_ITERS` | number of steps, length of the linear warm-down |
| `SOFTCAP=15`, `MOM_WARMUP=300`, `UNET=1` | logit soft-cap c, Muon momentum 0.85→0.95, U-net skip connections |
| `ADAM_LR_MULT`, `MUON_LR_MULT` | learning rate multipliers (1.5 and 1.2) |
| `MUON_WD`, `MUON_WD_ATTN`, `MUON_WD_MLP` | decoupled Muon weight decay, optionally split |
| `MUON_LR_MLP_MULT`, `NORM_LOG=1` | causal MLP-only Muon LR multiplier; per-layer weight-norm and RMS logging |
| `MUON_WD_START`, `MUON_WD_END` | apply the Muon decay only in a window of steps (报告第 10 节) |
| `SPEC_LOG=1`, `MUON_MOMENTUM` | MLP singular values and gradient norms at each validation; Muon 动量 β |
| `ZLOSS`, `EMA_BETA`, `WARMDOWN_SHAPE`, `NS_STEPS`, `BS_WARMUP`, `HEAD_WD`, `UNTIE`, `CHUNK_HEAD`, `NPU_ADAM` | variants that were tested and not kept |

最终配置（3600 步）：

```bash
# 4x H100 (SenseCore):
MUON_IMPL=dist DEVICE_BS=128 DDP_BUCKET_MB=200 DDP_GAV=1 FOREACH_MOM=1 LOG_EVERY=50 \
NUM_ITERS=3600 WARMDOWN_ITERS=1700 SOFTCAP=15 MOM_WARMUP=300 UNET=1 \
ADAM_LR_MULT=1.5 MUON_LR_MULT=1.2 MUON_WD=0.8 torchrun --nproc_per_node=4 train_gpt2_exp.py

# 4x Ascend 910C, 8 dies (Course Compute):
TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1 MUON_IMPL=dist DEVICE_BS=32 DDP_BUCKET_MB=100 \
DDP_GAV=1 DDP_STATIC=1 FOREACH_MOM=1 LOG_EVERY=50 NPU_ATTN=1 NPU_NORM=2 NPU_ROPE=1 \
NPU_RELU2=1 FUSE_QKV=1 NPU_CE=1 CAP_BF16=1 CAP_COMPILE=1 NUM_ITERS=3600 \
WARMDOWN_ITERS=1700 SOFTCAP=15 MOM_WARMUP=300 UNET=1 ADAM_LR_MULT=1.5 MUON_LR_MULT=1.2 \
MUON_WD=0.8 torchrun --standalone --nproc_per_node=8 train_gpt2_npu.py
```
