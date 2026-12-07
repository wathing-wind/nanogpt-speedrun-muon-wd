# Which way of selecting the cuDNN SDPA backend survives torch.compile?
import torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.profiler import profile, ProfilerActivity
q, k, v = [torch.randn(8, 6, 1024, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
def kernels(fn):
    for _ in range(3): fn().sum().backward()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn().sum().backward(); torch.cuda.synchronize()
    names = [e.key for e in p.key_averages()]
    return sorted({('cudnn' if 'cudnn' in n.lower() or 'sm90' in n.lower() and 'fmha' in n.lower() else 'flash' if 'flash' in n.lower() else 'mem_eff' if 'efficient' in n.lower() or 'fmha_cutlass' in n.lower() else None) for n in names} - {None})
plain = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)
def ctxed():
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_cudnn_sdp(True)
print('eager + global flags   :', kernels(plain))
print('compile + global flags :', kernels(torch.compile(plain)))
print('compile + sdpa_kernel  :', kernels(torch.compile(ctxed)))
