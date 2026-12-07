# Microbenchmark: original Muon.step vs. a batched Newton-Schulz variant (same per-matrix math).
# Also checks that both produce (nearly) the same parameter update.
import os, sys, time, copy
import torch
src = open('records/track_1_short/2024-10-14_ModernArch/train_gpt2.py').read()
src = src[:src.index('# int main')].replace("with open(sys.argv[0]) as f:\n    code = f.read()", "code=''")
g = {'__name__': 'defs'}; exec(compile(src, 'defs', 'exec'), g)
GPT, GPTConfig, Muon = g['GPT'], g['GPTConfig'], g['Muon']

@torch.compile
def ns5_batched(G, steps: int = 5, eps: float = 1e-7):
    # G: (n, rows, cols). Identical iteration to zeropower_via_newtonschulz5, applied per matrix.
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (X.norm(dim=(1, 2), keepdim=True) + eps)
    tr = G.size(1) > G.size(2)
    if tr: X = X.transpose(1, 2)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = A @ X
        X = a * X + b * B + c * A @ B
    if tr: X = X.transpose(1, 2)
    return X

class BatchedMuon(torch.optim.Optimizer):
    """Same update rule as Muon (nesterov SGD-momentum + NS5 orthogonalization + same scale),
    but parameters with the same shape are orthogonalized together in one batched call."""
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, backend_steps=backend_steps))
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom = group['lr'], group['momentum']
            by_shape = {}
            for p in group['params']:
                if p.grad is None: continue
                by_shape.setdefault(tuple(p.shape), []).append(p)
            for shape, ps in by_shape.items():
                gs = []
                for p in ps:
                    st = self.state[p]
                    if 'momentum_buffer' not in st: st['momentum_buffer'] = torch.zeros_like(p.grad)
                    buf = st['momentum_buffer']; buf.mul_(mom).add_(p.grad)
                    gs.append(p.grad.add(buf, alpha=mom) if group['nesterov'] else buf)
                assert shape[0] != 3 * shape[1]  # record #5 has separate q/k/v, no fused QKV
                U = ns5_batched(torch.stack(gs), steps=group['backend_steps'])
                scale = max(shape) ** 0.5
                torch._foreach_add_(ps, list(U.unbind(0)), alpha=-lr * scale)

torch.manual_seed(0)
model = GPT(GPTConfig(vocab_size=50304, n_layer=12, n_head=6, n_embd=768)).cuda()
for p in model.parameters(): p.data.normal_(0, 0.02)
params = list(model.transformer.h.parameters())
m2 = copy.deepcopy(model); params2 = list(m2.transformer.h.parameters())
opt_a = Muon(params, lr=0.00036, momentum=0.95)
opt_b = BatchedMuon(params2, lr=0.00036, momentum=0.95)
def setgrads():
    for p, q in zip(params, params2):
        gr = torch.randn_like(p) * 1e-3; p.grad = gr.clone(); q.grad = gr.clone()

def bench(opt, n=30):
    for _ in range(5): setgrads(); opt.step()
    tot = 0.
    for _ in range(n):
        setgrads(); torch.cuda.synchronize(); t = time.time(); opt.step(); torch.cuda.synchronize(); tot += time.time() - t
    return 1000 * tot / n
# correctness: same state & grads -> compare one update
m_ref = copy.deepcopy(model); m_ref2 = copy.deepcopy(model)
oa = Muon(list(m_ref.transformer.h.parameters()), lr=0.00036); ob = BatchedMuon(list(m_ref2.transformer.h.parameters()), lr=0.00036)
for p, q in zip(m_ref.transformer.h.parameters(), m_ref2.transformer.h.parameters()):
    gr = torch.randn_like(p) * 1e-3; p.grad = gr.clone(); q.grad = gr.clone()
w0 = [p.detach().clone() for p in m_ref.transformer.h.parameters()]
oa.step(); ob.step()
rel = max(((p - w) - (q - w)).norm().item() / (p - w).norm().item()
          for p, q, w in zip(m_ref.transformer.h.parameters(), m_ref2.transformer.h.parameters(), w0))
print(f"max relative difference of update (original vs batched): {rel:.2e}")
print(f"original Muon.step : {bench(opt_a):6.2f} ms")
print(f"batched  Muon.step : {bench(opt_b):6.2f} ms")
