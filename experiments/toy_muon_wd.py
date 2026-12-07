"""Toy model for the Muon weight-decay mechanism (runs on CPU in a few minutes).

Model: a two-layer ReLU^2 network whose hidden layer is followed by RMSNorm, so the loss is invariant to the
scale of W1 (the same property the transformer MLP gets from the RMSNorm that follows the residual stream).
    h = relu(W1 x)^2,  y_hat = W2 rmsnorm(h)
The task is regression on a fixed random teacher of the same shape plus noise, streamed in fresh mini-batches.
W1 is trained with Muon (Nesterov momentum + 5-step Newton-Schulz, update scale sqrt(max(m,n))), W2 with Adam.

Questions:
  Q1. Does the norm of W1 settle at sqrt(eta*m*n/(2*lambda)) times a factor that depends on how correlated successive
      updates are?  We log the cosine between consecutive Muon updates to check.
  Q2. Without decay, does raising the Muon LR only inflate ||W1|| while the relative step ||dW||/||W|| stays the same?
  Q3. Does a run with decay reach a lower loss after a linear warm-down than runs without decay at any LR?

Usage: python3 toy_muon_wd.py [out.json]
"""
import json, math, sys
import torch
import torch.nn.functional as F

torch.set_num_threads(8)
D_IN, D_H, D_OUT = 64, 256, 16
BATCH, STEPS, WARMDOWN = 256, 6000, 2400
ETA0, ADAM_LR = 0.002, 3e-3


def ns5(G, steps=5, eps=1e-7):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G / (G.norm() + eps)
    tr = G.size(0) > G.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


def make_teacher(seed):
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(D_H, D_IN, generator=g) / math.sqrt(D_IN)
    W2 = torch.randn(D_OUT, D_H, generator=g) / math.sqrt(D_H)
    return W1, W2


def forward(W1, W2, x):
    h = F.relu(x @ W1.T).square()
    return F.rms_norm(h, (D_H,)) @ W2.T


def run(lr_mult=1.0, wd=0.0, wd_start=0, wd_end=10**9, momentum=0.95, seed=0, log_every=100):
    torch.manual_seed(seed)
    T1, T2 = make_teacher(1234)
    W1 = (torch.randn(D_H, D_IN) / math.sqrt(D_IN)).requires_grad_()
    W2 = torch.zeros(D_OUT, D_H, requires_grad=True)
    adam = torch.optim.Adam([W2], lr=ADAM_LR, betas=(0.9, 0.95))
    buf = torch.zeros_like(W1)
    prev_u = None
    scale = math.sqrt(max(W1.shape))
    gen = torch.Generator().manual_seed(seed + 99)
    xv = torch.randn(4096, D_IN, generator=torch.Generator().manual_seed(7))
    yv = forward(T1, T2, xv)
    log = []
    cos_acc, cos_n = 0.0, 0
    for step in range(STEPS + 1):
        frac = 1.0 if step < STEPS - WARMDOWN else (STEPS - step) / WARMDOWN
        eta = ETA0 * lr_mult * frac
        if step % log_every == 0 or step == STEPS:
            with torch.no_grad():
                vl = F.mse_loss(forward(W1, W2, xv), yv).item()
            log.append(dict(step=step, val=vl, w1=W1.norm().item(),
                            cos=(cos_acc / cos_n if cos_n else float('nan')), eta=eta))
            cos_acc, cos_n = 0.0, 0
        if step == STEPS:
            break
        x = torch.randn(BATCH, D_IN, generator=gen)
        y = forward(T1, T2, x) + 0.05 * torch.randn(BATCH, D_OUT, generator=gen)
        loss = F.mse_loss(forward(W1, W2, x), y)
        W1.grad = W2.grad = None
        loss.backward()
        with torch.no_grad():
            buf.mul_(momentum).add_(W1.grad)
            u = ns5(W1.grad + momentum * buf) * scale
            if prev_u is not None:
                cos_acc += F.cosine_similarity(u.flatten(), prev_u.flatten(), dim=0).item(); cos_n += 1
            prev_u = u
            w_before = W1.norm().item()
            if wd > 0 and wd_start <= step < wd_end:
                W1.mul_(1 - eta * wd)
            W1.add_(u, alpha=-eta)
            if step % log_every == 0:
                log[-1]['rel_step'] = eta * u.norm().item() / w_before
        adam.step()
    return log


def _job(kw, seed):
    torch.set_num_threads(1)
    return run(seed=seed, **kw)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'toy_muon_wd.json'
    LAM = 0.2
    cfgs = {
        'nowd_lr1.0': dict(),
        'nowd_lr1.4': dict(lr_mult=1.4),
        'nowd_lr1.8': dict(lr_mult=1.8),
        'wd': dict(wd=LAM),
        'wd_until_warmdown': dict(wd=LAM, wd_end=STEPS - WARMDOWN),
        'wd_in_warmdown': dict(wd=LAM, wd_start=STEPS - WARMDOWN),
        'wd_mom0': dict(wd=LAM, momentum=0.0),
    }
    import multiprocessing as mp
    jobs = [(name, seed) for name in cfgs for seed in range(3)]
    with mp.get_context('fork').Pool(len(jobs)) as pool:
        logs = pool.starmap(_job, [(cfgs[nm], sd) for nm, sd in jobs])
    res = {}
    for (name, seed), log in zip(jobs, logs):
        r = res.setdefault(name, dict(cfg=cfgs[name], final_vals=[]))
        r['final_vals'].append(log[-1]['val'])
        if seed == 0:
            r['log'] = log
    for name in cfgs:
        finals = res[name]['final_vals']
        mid = [r for r in res[name]['log'] if r['step'] == STEPS - WARMDOWN][0]
        print(f"{name:20s} final val {sum(finals)/3:.5f} (+-{torch.tensor(finals).std().item():.5f})  "
              f"||W1|| at warm-down start {mid['w1']:.2f}  rel step {mid.get('rel_step', float('nan')):.4f}  "
              f"cos(u_t,u_t-1) {mid['cos']:.3f}", flush=True)
    m, n = D_H, D_IN
    res['meta'] = dict(lam=LAM, eta0=ETA0, m=m, n=n, steps=STEPS, warmdown=WARMDOWN,
                       w_eq_uncorrelated=math.sqrt(ETA0 * m * n / (2 * LAM)))
    print('predicted equilibrium norm for uncorrelated updates:', res['meta']['w_eq_uncorrelated'])
    json.dump(res, open(out, 'w'))
