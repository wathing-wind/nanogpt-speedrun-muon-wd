"""Single-die Ascend 910C step-time breakdown and operator micro-benchmark.
Counterpart to experiments/bench_breakdown.py & experiments/bench_muon.py on H100.
Run on a single NPU die (per-die workload of 4x Ascend 910C = 8 dies: 64 sequences/die).
"""
import os
import math
import time
import torch
import torch_npu
from torch import nn
import torch.nn.functional as F

os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
torch.npu.set_device("npu:0")
device = torch.device("npu:0")

def sync_time(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters

# --- 1. Muon Newton-Schulz micro-benchmark (72 matrices: 48x 768x768, 12x 3072x768, 12x 768x3072) ---
def ns5_single(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = a * X + b * B + c * A @ B
    if G.size(0) > G.size(1):
        X = X.T
    return X

def ns5_batched(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = A @ X
        X = a * X + b * B + c * A @ B
    return X

ns5_batched_compiled = torch.compile(ns5_batched, backend="npu", dynamic=False)

mats_attn = [torch.randn(768, 768, device=device, dtype=torch.float32) for _ in range(48)]
mats_fc = [torch.randn(3072, 768, device=device, dtype=torch.float32) for _ in range(12)]
mats_proj = [torch.randn(768, 3072, device=device, dtype=torch.float32) for _ in range(12)]
all_mats = mats_attn + mats_fc + mats_proj

t_muon_orig = sync_time(lambda: [ns5_single(m) for m in all_mats], warmup=3, iters=15)

def run_batched_full():
    G1 = torch.stack(mats_attn, dim=0)
    G2 = torch.stack([m.T for m in mats_fc] + mats_proj, dim=0)
    return ns5_batched(G1), ns5_batched(G2)

def run_batched_8die_share():
    # Per-die compute of 8-die distributed canonical Muon: 6 attn + 3 MLP
    G1 = torch.stack(mats_attn[:6], dim=0)
    G2 = torch.stack(mats_proj[:3], dim=0)
    return ns5_batched(G1), ns5_batched(G2)

def run_batched_8die_compiled():
    G1 = torch.stack(mats_attn[:6], dim=0)
    G2 = torch.stack(mats_proj[:3], dim=0)
    return ns5_batched_compiled(G1), ns5_batched_compiled(G2)

t_muon_batched = sync_time(run_batched_full, warmup=5, iters=20)
t_muon_8die = sync_time(run_batched_8die_share, warmup=5, iters=30)
t_muon_8die_c = sync_time(run_batched_8die_compiled, warmup=5, iters=30)

# Numerical error check vs fp32 reference
def ns5_fp32(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    X = X / (X.norm() + eps)
    tr = G.size(0) > G.size(1)
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = A @ X
        X = a * X + b * B + c * A @ B
    if tr: X = X.T
    return X

ref_fc = ns5_fp32(mats_fc[0])
err_single = (ns5_single(mats_fc[0]).float() - ref_fc).norm() / ref_fc.norm()
u_b = ns5_batched(torch.stack([m.T for m in mats_fc] + mats_proj, dim=0))[0].T.float()
err_batch = (u_b - ref_fc).norm() / ref_fc.norm()

print(f"[Muon NS5] orig(72 sequential): {t_muon_orig:.2f} ms | batched(48+24): {t_muon_batched:.2f} ms | "
      f"8-die local(6+3) eager: {t_muon_8die:.2f} ms | 8-die compiled: {t_muon_8die_c:.2f} ms")
print(f"[Muon precision vs fp32] orig rel_err={err_single.item():.4f} | batched rel_err={err_batch.item():.4f}")

# --- 2. Attention micro-benchmark (B=32 vs 64, T=1024, H=6, D=128) ---
mask = torch.triu(torch.ones((2048, 2048), device=device, dtype=torch.bool), diagonal=1)
for B in (32, 64):
    q = torch.randn(B, 1024, 6, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, 1024, 6, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, 1024, 6, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(B, 1024, 6, 128, device=device, dtype=torch.bfloat16)

    def run_sdpa():
        q.grad = k.grad = v.grad = None
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2).contiguous()
        y.backward(go)

    def run_npu_fa():
        q.grad = k.grad = v.grad = None
        y = torch_npu.npu_fusion_attention(
            q, k, v, 6, "BSND", atten_mask=mask,
            scale=1.0 / math.sqrt(128), keep_prob=1.0,
            pre_tockens=65536, next_tockens=0, inner_precise=0, sparse_mode=2,
        )[0]
        y.backward(go)

    t_sdpa = sync_time(run_sdpa, warmup=5, iters=20)
    t_fa = sync_time(run_npu_fa, warmup=5, iters=20)
    print(f"[Attn B={B}] F.sdpa (1 layer fwd+bwd): {t_sdpa:.2f} ms (12L={12*t_sdpa:.1f} ms) | "
          f"npu_fusion_attention: {t_fa:.2f} ms (12L={12*t_fa:.1f} ms)")

# --- 3. Output CE & softcap micro-benchmark (B=32 and B=64, T=1024, V=50304) ---
def _softcap_impl(x, c: float = 15.0):
    return c * torch.tanh(x / c)

_softcap_compiled = torch.compile(_softcap_impl, backend="npu", dynamic=False)

for B in (32, 64):
    torch.npu.empty_cache()
    logits_bf16 = torch.randn(B * 1024, 50304, device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 50304, (B * 1024,), device=device, dtype=torch.long)

    def _run_safe(name, fn):
        torch.npu.empty_cache()
        torch.npu.reset_peak_memory_stats()
        try:
            ms = sync_time(fn, warmup=3, iters=10)
            peak = torch.npu.max_memory_allocated() / (1024 ** 3)
            print(f"[CE B={B}] {name:28s}: {ms:6.2f} ms | peak={peak:5.2f} GiB")
        except RuntimeError as e:
            print(f"[CE B={B}] {name:28s}: OOM ({str(e).splitlines()[0][:90]})")
            torch.npu.empty_cache()

    def ce_fp32():
        logits_bf16.grad = None
        loss = F.cross_entropy(logits_bf16.float(), targets)
        loss.backward()

    def ce_npu_bf16():
        logits_bf16.grad = None
        loss = torch_npu.npu_cross_entropy_loss(logits_bf16, targets, None, "mean", -1, 0.0, 0.0, False)[0].squeeze(0)
        loss.backward()

    def ce_softcap_fp32():
        logits_bf16.grad = None
        z = 15.0 * torch.tanh(logits_bf16.float() / 15.0)
        loss = F.cross_entropy(z, targets)
        loss.backward()

    def ce_softcap_bf16_npu():
        logits_bf16.grad = None
        z = 15.0 * torch.tanh(logits_bf16 / 15.0)
        loss = torch_npu.npu_cross_entropy_loss(z, targets, None, "mean", -1, 0.0, 0.0, False)[0].squeeze(0)
        loss.backward()

    def ce_softcap_bf16_comp_npu():
        logits_bf16.grad = None
        z = _softcap_compiled(logits_bf16)
        loss = torch_npu.npu_cross_entropy_loss(z, targets, None, "mean", -1, 0.0, 0.0, False)[0].squeeze(0)
        loss.backward()

    _run_safe("F.ce (fp32)", ce_fp32)
    _run_safe("npu_ce (bf16)", ce_npu_bf16)
    _run_safe("softcap+F.ce (fp32)", ce_softcap_fp32)
    _run_safe("softcap(bf16)+npu_ce", ce_softcap_bf16_npu)
    _run_safe("softcap_comp(bf16)+npu_ce", ce_softcap_bf16_comp_npu)
    del logits_bf16, targets
    torch.npu.empty_cache()

# --- 4. Verify softcap(bf16)+npu_ce vs softcap(fp32)+F.ce numerical accuracy ---
l_test = torch.randn(4096, 50304, device=device, dtype=torch.bfloat16)
t_test = torch.randint(0, 50304, (4096,), device=device, dtype=torch.long)
l1 = l_test.clone().requires_grad_(True)
loss1 = F.cross_entropy(15.0 * torch.tanh(l1.float() / 15.0), t_test)
loss1.backward()
l2 = l_test.clone().requires_grad_(True)
loss2 = torch_npu.npu_cross_entropy_loss(_softcap_compiled(l2), t_test, None, "mean", -1, 0.0, 0.0, False)[0].squeeze(0)
loss2.backward()
grad_rel = (l1.grad.float() - l2.grad.float()).norm() / l1.grad.float().norm()
print(f"[Softcap+CE accuracy] loss_fp32={loss1.item():.6f} loss_bf16_npu={loss2.item():.6f} grad_rel_err={grad_rel.item():.5f}")

# --- 5. AdamW vs NpuFusedAdamW on lm_head (50304 x 768) ---
w_head = nn.Parameter(torch.randn(50304, 768, device=device, dtype=torch.float32))
w_head.grad = torch.randn_like(w_head)
opt_std = torch.optim.AdamW([w_head], lr=0.0036, betas=(0.9, 0.95), fused=False)
t_adam_std = sync_time(lambda: opt_std.step(), warmup=5, iters=30)
opt_npu = torch_npu.optim.NpuFusedAdamW([w_head], lr=0.0036, betas=(0.9, 0.95))
t_adam_npu = sync_time(lambda: opt_npu.step(), warmup=5, iters=30)
print(f"[AdamW lm_head] std(fused=False): {t_adam_std:.2f} ms | NpuFusedAdamW: {t_adam_npu:.2f} ms")

