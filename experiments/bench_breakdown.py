# Single-GPU time breakdown of one record-#5 training step.
# Loads model + Muon definitions verbatim from the record script (everything before "# int main").
# Env: MB=micro-batch (default 64), ACCUM (default 2, = 4-GPU setting), STEPS (default 30), ITEM=1 to call .item() each step
import os, time, sys, glob
import numpy as np, torch
src = open(os.environ.get('REC', 'records/track_1_short/2024-10-14_ModernArch/train_gpt2.py')).read()
src = src[:src.index('# int main')]
sys.argv = ['x']; SDPA = os.environ.get('SDPA', 'default')
if SDPA == 'cudnn':
    src = src.replace('class CausalSelfAttention(nn.Module):', "\n# ---- experiment: choose the attention backend explicitly (SDPA=cudnn). Global enable_*_sdp flags did not\n# select cuDNN under torch.compile in our test (fell back to the math kernel); a sdpa_kernel context does.\nfrom torch.nn.attention import sdpa_kernel as _sdpa_kernel, SDPBackend as _SDPBackend\n_SDPA_CUDNN = os.environ.get('SDPA', 'default') == 'cudnn'\ndef _sdpa(q, k, v, is_causal):\n    if _SDPA_CUDNN:\n        with _sdpa_kernel([_SDPBackend.CUDNN_ATTENTION]):\n            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)\n    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)\n" + 'class CausalSelfAttention(nn.Module):').replace('y = F.scaled_dot_product_attention(', 'y = _sdpa(')
g = {'__name__': 'defs'}
exec(compile(src.replace("with open(sys.argv[0]) as f:\n    code = f.read()", "code=''"), 'defs', 'exec'), g)
GPT, GPTConfig, Muon = g['GPT'], g['GPTConfig'], g['Muon']
import torch._inductor.config as config
config.coordinate_descent_tuning = True
# SDPA=cudnn : use the cuDNN attention backend (exact attention; faster on H100 than FlashAttention-2)
SDPA = os.environ.get('SDPA', 'default')

MB = int(os.environ.get('MB', 64)); ACCUM = int(os.environ.get('ACCUM', 2)); STEPS = int(os.environ.get('STEPS', 30))
ITEM = os.environ.get('ITEM', '1') == '1'
T = 1024
tok = np.memmap(sorted(glob.glob('data/fineweb10B/fineweb_train_*.bin'))[0], dtype=np.uint16, mode='r', offset=1024)
pos = 0
def batch():
    global pos
    buf = torch.tensor(tok[pos:pos + MB * T + 1].astype(np.int32), dtype=torch.long); pos += MB * T
    return buf[:-1].view(MB, T).cuda(), buf[1:].view(MB, T).cuda()

model = GPT(GPTConfig(vocab_size=50304, n_layer=12, n_head=6, n_embd=768)).cuda()
cmodel = torch.compile(model)
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)
opt1 = torch.optim.AdamW(model.lm_head.parameters(), lr=0.0036, betas=(0.9, 0.95), weight_decay=0, fused=True)
if os.environ.get('MUON', 'orig') == 'batched':
    bm = {'__name__': 'bm'}; bsrc = open('bench_muon.py').read().split('torch.manual_seed(0)')[0]
    exec(compile(bsrc, 'bm', 'exec'), bm); Muon = bm['BatchedMuon']
opt2 = Muon(model.transformer.h.parameters(), lr=0.00036, momentum=0.95)

ev = lambda: torch.cuda.Event(enable_timing=True)
acc = {'fwdbwd': 0., 'adam': 0., 'muon': 0., 'step_wall': 0.}
x, y = batch()
for s in range(STEPS + 10):
    torch.cuda.synchronize(); w0 = time.time()
    e0, e1, e2, e3 = ev(), ev(), ev(), ev()
    e0.record()
    for i in range(ACCUM):
        with ctx:
            _, loss = cmodel(x, y, return_logits=False)
        x, y = batch()
        loss.backward()
    for p in model.parameters():
        p.grad /= ACCUM
    e1.record(); opt1.step(); e2.record(); opt2.step(); e3.record()
    model.zero_grad(set_to_none=True)
    if ITEM: loss.item()
    torch.cuda.synchronize()
    if s >= 10:
        acc['fwdbwd'] += e0.elapsed_time(e1); acc['adam'] += e1.elapsed_time(e2); acc['muon'] += e2.elapsed_time(e3)
        acc['step_wall'] += 1000 * (time.time() - w0)
print(f"SDPA={SDPA} MUON={os.environ.get('MUON','orig')} MB={MB} ACCUM={ACCUM} torch={torch.__version__} peak_mem={torch.cuda.max_memory_allocated()/2**30:.1f}GiB")
for k, v in acc.items():
    print(f"  {k:10s} {v / STEPS:8.2f} ms/step")
