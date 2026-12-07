# Causal attention fwd+bwd, record-#5 shapes (B=128 seq, T=1024, 6 heads x 128), per SDPA backend.
import torch, time
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
B, H, T, D = int(__import__('os').environ.get('B', 32)), 6, 1024, 128
torch.manual_seed(0)
q, k, v = [torch.randn(B, H, T, D, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
do = torch.randn(B, H, T, D, device='cuda', dtype=torch.bfloat16)
def run(be):
    with sdpa_kernel([be]):
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o.backward(do)
    return o
ref = {}
for be in [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]:
    try:
        for _ in range(3): q.grad = k.grad = v.grad = None; o = run(be)
        ref[be] = (o.float(), q.grad.float())
        ts = []
        for rep in range(5):
            torch.cuda.synchronize(); t = time.time()
            for _ in range(10): q.grad = k.grad = v.grad = None; run(be)
            torch.cuda.synchronize(); ts.append((time.time() - t) / 10 * 1000)
        print(f"{be.name:22s} fwd+bwd {min(ts):7.2f} ms (min of 5)  median {sorted(ts)[2]:7.2f}")
    except Exception as e:
        print(be.name, 'unavailable:', str(e)[:100])
f = ref[SDPBackend.FLASH_ATTENTION]
for be, (o, dq) in ref.items():
    print(f"{be.name:22s} rel diff vs flash: out {((o-f[0]).norm()/f[0].norm()).item():.1e}  dq {((dq-f[1]).norm()/f[1].norm()).item():.1e}")
