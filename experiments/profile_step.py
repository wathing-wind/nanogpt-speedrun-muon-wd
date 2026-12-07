# Kernel-level profile of forward+backward (record #5 model), grouped into rough categories.
# Env: MB (default 32), ACCUM (default 1)
import os, sys, glob
import numpy as np, torch
from torch.profiler import profile, ProfilerActivity
src = open('records/track_1_short/2024-10-14_ModernArch/train_gpt2.py').read()
src = src[:src.index('# int main')].replace("with open(sys.argv[0]) as f:\n    code = f.read()", "code=''")
SDPA = os.environ.get('SDPA', 'default')
if SDPA == 'cudnn':
    src = src.replace('class CausalSelfAttention(nn.Module):', "\n# ---- experiment: choose the attention backend explicitly (SDPA=cudnn). Global enable_*_sdp flags did not\n# select cuDNN under torch.compile in our test (fell back to the math kernel); a sdpa_kernel context does.\nfrom torch.nn.attention import sdpa_kernel as _sdpa_kernel, SDPBackend as _SDPBackend\n_SDPA_CUDNN = os.environ.get('SDPA', 'default') == 'cudnn'\ndef _sdpa(q, k, v, is_causal):\n    if _SDPA_CUDNN:\n        with _sdpa_kernel([_SDPBackend.CUDNN_ATTENTION]):\n            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)\n    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)\n" + 'class CausalSelfAttention(nn.Module):').replace('y = F.scaled_dot_product_attention(', 'y = _sdpa(')
g = {'__name__': 'defs'}; exec(compile(src, 'defs', 'exec'), g)
import torch._inductor.config as config
config.coordinate_descent_tuning = True
MB = int(os.environ.get('MB', 32)); T = 1024
tok = np.memmap(sorted(glob.glob('data/fineweb10B/fineweb_train_*.bin'))[0], dtype=np.uint16, mode='r', offset=1024)
x = torch.tensor(tok[:MB * T].astype(np.int64)).view(MB, T).cuda()
y = torch.tensor(tok[1:MB * T + 1].astype(np.int64)).view(MB, T).cuda()
model = g['GPT'](g['GPTConfig'](vocab_size=50304, n_layer=12, n_head=6, n_embd=768)).cuda()
cm = torch.compile(model)
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
def step():
    with ctx:
        _, loss = cm(x, y, return_logits=False)
    loss.backward(); model.zero_grad(set_to_none=True)
for _ in range(8): step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3): step()
    torch.cuda.synchronize()
rows = [(e.key, e.device_time_total / 3 / 1000) for e in prof.key_averages() if e.device_time_total > 0]
def cat(k):
    k = k.lower()
    if 'flash' in k or 'fmha' in k or 'attention' in k or 'sdpa' in k or 'cudnn' in k: return 'attention'
    if 'gemm' in k or 'cutlass' in k or 'sm90' in k or 'nvjet' in k or 'matmul' in k or 'mm' == k[-2:]: return 'matmul'
    if 'triton' in k: return 'triton (fused elementwise/norm/CE)'
    return 'other'
tot = sum(t for _, t in rows); by = {}
for k, t in rows: by[cat(k)] = by.get(cat(k), 0) + t
print(f"MB={MB}  GPU time per fwd+bwd: {tot:.1f} ms")
for c, t in sorted(by.items(), key=lambda a: -a[1]): print(f"  {c:38s} {t:7.2f} ms  {100*t/tot:5.1f}%")
print("top kernels:")
for k, t in sorted(rows, key=lambda a: -a[1])[:18]: print(f"  {t:7.2f} ms  {k[:110]}")
