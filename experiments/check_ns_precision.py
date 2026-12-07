# Compare original (per-matrix, bf16) and batched (bf16) Newton-Schulz against an fp32 run of the same iteration.
import sys, torch
sys.argv=['x']; exec(open('bench_muon.py').read().split('torch.manual_seed(0)')[0])
ns_orig = g['zeropower_via_newtonschulz5']
def ns_fp32(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315); X = G.float() / (G.float().norm() + eps)
    tr = G.size(0) > G.size(1); X = X.T if tr else X
    for _ in range(steps):
        A = X @ X.T; B = A @ X; X = a * X + b * B + c * A @ B
    return X.T if tr else X
torch.manual_seed(0)
for shape in [(768, 768), (3072, 768), (768, 3072)]:
    G = torch.randn(12, *shape, device='cuda')
    ref = torch.stack([ns_fp32(x) for x in G])
    e_orig = max((ns_orig(x, steps=5).float() - r).norm().item() / r.norm().item() for x, r in zip(G, ref))
    e_bat = max(((u.float() - r).norm() / r.norm()).item() for u, r in zip(ns5_batched(G), ref))
    print(f"{shape}: error vs fp32  original={e_orig:.2e}  batched={e_bat:.2e}")
