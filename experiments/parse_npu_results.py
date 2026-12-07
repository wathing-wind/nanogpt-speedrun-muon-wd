"""Parse archived Ascend 910C logs in experiments/npu_logs/ and output exact summary tables,
one-sided t-test p-values against 3.28, and pgfplots coordinate lists for report.tex.
"""
import json, math, os, re
from statistics import mean, stdev

ROOT = os.path.join(os.path.dirname(__file__), "npu_logs")

def load_metrics(group, tags):
    rows = []
    for t in tags:
        p = os.path.join(ROOT, group, t, "metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            rows.append((t, m["final_val_loss"], m["training_time_ms"] / 1000.0, m["step_avg_ms"], m["peak_mem_mib"]))
    return rows

def one_sided_p_below(vals, target=3.28):
    # Exact one-sided t-test H0: mu >= target vs H1: mu < target
    n = len(vals)
    if n < 2:
        return float("nan")
    mu = mean(vals)
    sd = stdev(vals)
    if sd == 0:
        return 0.0 if mu < target else 1.0
    t_stat = (mu - target) / (sd / math.sqrt(n))
    try:
        from scipy.stats import t as tdist
        return float(tdist.cdf(t_stat, df=n - 1))
    except ImportError:
        # fallback using numerical integration for small df
        df = n - 1
        # Regularized incomplete beta or simple Simpson rule on student-t PDF
        def pdf(x):
            c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
            return c * (1 + x * x / df) ** (-(df + 1) / 2)
        if t_stat >= 0:
            # 0.5 + integral 0..t_stat
            a, b, steps = 0.0, t_stat, 2000
            h = (b - a) / steps
            s = pdf(a) + pdf(b) + sum((4 if i % 2 else 2) * pdf(a + i * h) for i in range(1, steps))
            return 0.5 + s * h / 3.0
        else:
            a, b, steps = 0.0, -t_stat, 2000
            h = (b - a) / steps
            s = pdf(a) + pdf(b) + sum((4 if i % 2 else 2) * pdf(a + i * h) for i in range(1, steps))
            return max(0.0, 0.5 - s * h / 3.0)

groups = [
    ("npu_baseline5", ["r1", "r2", "r3"]),
    ("npu_stage1", ["r1", "r2", "r3"]),
    ("npu_s1_wd08_n4800", ["r1", "r2", "r3"]),
    ("npu_s2_wd08_n3700", ["r1", "r2", "r3", "r4", "r5"]),
    ("npu_s2_wd08_n3600", ["r1", "r2", "r3", "r4", "r5"]),
]

base_rows = load_metrics("npu_baseline5", ["r1", "r2", "r3"])
base_time = mean([r[2] for r in base_rows])
print(f"=== 4x Ascend 910C (8-die) Summary (base_time={base_time:.1f}s from n={len(base_rows)}) ===")
for grp, tags in groups:
    rows = load_metrics(grp, tags)
    if not rows:
        continue
    vals = [r[1] for r in rows]
    times = [r[2] for r in rows]
    ms = [r[3] for r in rows]
    n = len(rows)
    passed = sum(v <= 3.28 for v in vals)
    mu_v = mean(vals); sd_v = stdev(vals) if n > 1 else 0.0
    mu_t = mean(times); sd_t = stdev(times) if n > 1 else 0.0
    red = (mu_t - base_time) / base_time * 100.0
    pval = one_sided_p_below(vals, 3.28)
    print(f"{grp:20s} n={n} pass={passed}/{n} val={mu_v:.4f}±{sd_v:.4f} (p={pval:.5f}) time={mu_t:.1f}±{sd_t:.1f}s ({red:+.1f}%) ms={mean(ms):.2f} peak={rows[0][4]}MiB")
    for r in rows:
        print(f"    {r[0]}: val={r[1]:.4f} time={r[2]:.1f}s ms={r[3]:.2f}")

print("\n=== Val-loss vs Training-time (minutes) curves for pgfplots ===")
curve_runs = [
    ("baseline", "npu_baseline5/r1/log.txt"),
    ("stage1", "npu_stage1/r1/log.txt"),
    ("final3600", "npu_s2_wd08_n3600/r1/log.txt"),
    ("final3700", "npu_s2_wd08_n3700/r1/log.txt"),
]
pat = re.compile(r"step:(\d+)/(\d+)\s+val_loss:([0-9.]+)\s+train_time:(\d+)ms")
for label, rel in curve_runs:
    p = os.path.join(ROOT, rel)
    pts = []
    for line in open(p):
        m = pat.search(line)
        if m:
            step, tot, vl, tms = int(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4))
            if step >= 250:
                pts.append(f"({tms/60000.0:.2f},{vl:.4f})")
    print(f"%{label} ({len(pts)} pts)")
    print(" ".join(pts))

print("\n=== 6-way Weight-Norm & Causal MLP-LR curves (3700 steps) ===")
lr_base = 0.00036 * 1.2
norm_runs = [
    ("nowd", "npu_s3_norm/nowd/log_norms.jsonl", 1.0),
    ("attnonly", "npu_s3_norm/attnonly/log_norms.jsonl", 1.0),
    ("mlplr14_nowd", "npu_s3_causal/mlplr14_nowd/log_norms.jsonl", 1.4),
    ("mlplr18_nowd", "npu_s3_causal/mlplr18_nowd/log_norms.jsonl", 1.8),
    ("mlponly", "npu_s3_norm/mlponly/log_norms.jsonl", 1.0),
    ("all", "npu_s2_wd08_n3700/r1/log_norms.jsonl", 1.0),
]
for label, rel, mult in norm_runs:
    recs = {r["step"]: r for r in (json.loads(l) for l in open(os.path.join(ROOT, rel)) if l.strip())}
    r2k = recs[2000]
    last = recs[max(recs)]
    avg = lambda r, k: sum(r[k]) / len(r[k])
    w1_2k = avg(r2k, "mlp.c_fc")
    rel_w1 = (lr_base * mult * math.sqrt(3072 * 768)) / w1_2k * 100.0
    print(f"{label:12s} @2000: W1={w1_2k:6.2f} rel={rel_w1:.3f}% | @3700: W1={avg(last,'mlp.c_fc'):6.2f} W2={avg(last,'mlp.c_proj'):6.2f} "
          f"WQ={avg(last,'attn.c_q'):5.2f} WV={avg(last,'attn.c_v'):5.2f} "
          f"mlp_out={avg(last,'mlp_out'):5.2f} resid={avg(last,'resid'):5.2f}")
