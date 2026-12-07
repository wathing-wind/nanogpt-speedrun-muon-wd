import os
import sys
with open(sys.argv[0]) as f:
    code = f.read()  # read the code of this file ASAP, for logging
import uuid
import glob
import time
import json
import math
from dataclasses import dataclass

import numpy as np

os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
if os.environ.get("NPU_COMPILE_CACHE", "1") == "1":
    os.environ.setdefault(
        "TORCH_NPU_COMPILE_CACHE_DIR",
        f"/tmp/nanogpt_npu_cache_{os.environ.get('USER', 'u')}_{os.environ.get('LOCAL_RANK', '0')}",
    )

import torch
import torch_npu
torch.empty(1, device="npu", requires_grad=True).backward()

from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# -----------------------------------------------------------------------------
# Feature / experiment switches (all defaults reproduce record_005_modern_arch)

# Stage 1: cross-platform systems switches (identical training math)
MUON_IMPL = os.environ.get("MUON_IMPL", "orig")          # orig | batched | dist
_NS_COMPILE = os.environ.get("NS_COMPILE", "0") == "1"   # torch.compile(..., backend='npu') on ns5_batched
_FAST_LOADER = os.environ.get("FAST_LOADER", "0") == "1"
LOG_EVERY = int(os.environ.get("LOG_EVERY", "1"))
_FOREACH_MOM = os.environ.get("FOREACH_MOM", "0") == "1"
_SKIP_DIV1 = os.environ.get("SKIP_DIV1", "0") == "1"
_DDP_GAV = os.environ.get("DDP_GAV", "0") == "1"
_DDP_BUCKET_MB = int(os.environ.get("DDP_BUCKET_MB", "25"))
_DDP_STATIC = os.environ.get("DDP_STATIC", "0") == "1"

# Stage 1: Ascend 910C NPU-specific operator switches (identical training math)
_NPU_ATTN = os.environ.get("NPU_ATTN", "0") == "1"       # torch_npu.npu_fusion_attention (BSND)
_NPU_NORM = int(os.environ.get("NPU_NORM", "0"))         # 0: F.rms_norm, 1: npu_rms_norm, 2: npu_rms_norm + compiled fused_add_rms_norm
_NPU_ROPE = os.environ.get("NPU_ROPE", "0") == "1"       # torch_npu.npu_rotary_mul
_NPU_RELU2 = os.environ.get("NPU_RELU2", "0") == "1"     # compiled relu^2 (backend='npu')
_NPU_CE = os.environ.get("NPU_CE", "0") == "1"           # torch_npu.npu_cross_entropy_loss (train only)
_FUSE_QKV = os.environ.get("FUSE_QKV", "0") == "1"       # fuse c_q, c_k, c_v into c_qkv
_NPU_ADAM = os.environ.get("NPU_ADAM", "0") == "1"       # torch_npu.optim.NpuFusedAdamW
_COMPILE_MODEL = os.environ.get("COMPILE_MODEL", "0") == "1"

# Stage 2: optimization / architecture switches (identical to H100 train_gpt2_exp.py)
_SOFTCAP = float(os.environ.get("SOFTCAP", "0"))
_CAP_BF16 = os.environ.get("CAP_BF16", "0") == "1"
_CAP_COMPILE = os.environ.get("CAP_COMPILE", "0") == "1"
_CHUNK_HEAD = int(os.environ.get("CHUNK_HEAD", "0"))     # chunk size in tokens for chunked lm_head+softcap+CE (0 = off)
_UNTIE = os.environ.get("UNTIE", "0") == "1"
_EMB_LR = float(os.environ.get("EMB_LR", "0.3"))
_MOM_WARMUP = int(os.environ.get("MOM_WARMUP", "0"))
_UNET = os.environ.get("UNET", "0") == "1"
_WD_SHAPE = os.environ.get("WARMDOWN_SHAPE", "linear")
_ZLOSS = float(os.environ.get("ZLOSS", "0"))
_MUON_WD = float(os.environ.get("MUON_WD", "0"))
_MUON_WD_ATTN = float(os.environ.get("MUON_WD_ATTN", str(_MUON_WD)))
_MUON_WD_MLP = float(os.environ.get("MUON_WD_MLP", str(_MUON_WD)))
_MUON_LR_MLP_MULT = float(os.environ.get("MUON_LR_MLP_MULT", "1.0"))
_NORM_LOG = os.environ.get("NORM_LOG", "0") == "1"
# Muon weight decay is active only for steps in [MUON_WD_START, MUON_WD_END) (default: always).
_MUON_WD_START = int(os.environ.get("MUON_WD_START", "0"))
_MUON_WD_END = int(os.environ.get("MUON_WD_END", "1000000000"))
_WD_GATE = 1.0  # set by the training loop each step
_SPEC_LOG = os.environ.get("SPEC_LOG", "0") == "1"  # spectral stats + grad norms in the norm log
_GRAD_REC = {}
_SEED = os.environ.get("SEED", "")

# -----------------------------------------------------------------------------
# Ascend NPU helpers (only activated when corresponding switches are on)

_CAUSAL_MASK_CACHE = {}

def get_compressed_causal_mask(device):
    key = str(device)
    mask = _CAUSAL_MASK_CACHE.get(key)
    if mask is None:
        mask = torch.triu(torch.ones((2048, 2048), device=device, dtype=torch.bool), diagonal=1)
        _CAUSAL_MASK_CACHE[key] = mask
    return mask

def _manual_add_rms_norm(a, b, gamma):
    residual = a + b
    rstd = torch.rsqrt((residual * residual).mean(dim=-1, keepdim=True) + torch.finfo(residual.dtype).eps)
    return residual * rstd * gamma, residual

def _mlp_relu2_where(x):
    return torch.where(x > 0, x * x, torch.zeros((), device=x.device, dtype=x.dtype))

def _softcap_fn(x):
    return _SOFTCAP * torch.tanh(x / _SOFTCAP)

_compiled_add_rms_norm = torch.compile(_manual_add_rms_norm, backend="npu", dynamic=False) if _NPU_NORM == 2 else None
_compiled_mlp_relu2 = torch.compile(_mlp_relu2_where, backend="npu", dynamic=False) if _NPU_RELU2 else None
_compiled_softcap = torch.compile(_softcap_fn, backend="npu", dynamic=False) if (_CAP_COMPILE and _SOFTCAP > 0) else None


class _ChunkedHeadCE(torch.autograd.Function):
    """Memory- and bandwidth-efficient chunked lm_head + softcap + CE for large-vocab NPU training.
    Avoids materializing the full (B*T, 50304) logits tensor in HBM; uses analytic softcap derivative
    in backward to stay compatible with torch_npu autograd."""
    @staticmethod
    def forward(ctx, x, weight, targets, chunk_size):
        N = x.size(0)
        w_bf16 = weight.to(x.dtype)
        total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        with torch.no_grad():
            for i in range(0, N, chunk_size):
                xc = x[i:i + chunk_size]
                tc = targets[i:i + chunk_size]
                logits = F.linear(xc, w_bf16)
                if _SOFTCAP > 0:
                    z_in = logits if _CAP_BF16 else logits.float()
                    logits = _SOFTCAP * torch.tanh(z_in / _SOFTCAP)
                elif not _NPU_CE:
                    logits = logits.float()
                if _NPU_CE:
                    lc = torch_npu.npu_cross_entropy_loss(logits, tc, None, "mean", -1, 0.0, 0.0, False)[0].squeeze(0)
                else:
                    lc = F.cross_entropy(logits, tc, ignore_index=-1)
                total_loss += lc.float() * (xc.size(0) / N)
        ctx.save_for_backward(x, weight, targets)
        ctx.chunk_size = chunk_size
        return total_loss

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, targets = ctx.saved_tensors
        N = x.size(0)
        chunk_size = ctx.chunk_size
        w_bf16 = weight.to(x.dtype)
        dx = torch.empty_like(x)
        dw = torch.zeros_like(weight, dtype=torch.float32)
        for i in range(0, N, chunk_size):
            xc = x[i:i + chunk_size]
            tc = targets[i:i + chunk_size]
            scale = xc.size(0) / N
            with torch.no_grad():
                logits = F.linear(xc, w_bf16)
                if _SOFTCAP > 0:
                    z_in = logits if _CAP_BF16 else logits.float()
                    th = torch.tanh(z_in / _SOFTCAP)
                    z_val = _SOFTCAP * th
                else:
                    th = None
                    z_val = logits if _NPU_CE else logits.float()
            with torch.enable_grad():
                z_leaf = z_val.detach().requires_grad_(True)
                if _NPU_CE:
                    lc = torch_npu.npu_cross_entropy_loss(z_leaf, tc, None, "mean", -1, 0.0, 0.0, False)[0].squeeze(0)
                else:
                    lc = F.cross_entropy(z_leaf, tc, ignore_index=-1)
                (dz,) = torch.autograd.grad(lc, (z_leaf,), (grad_output.to(lc.dtype) * scale,))
            with torch.no_grad():
                dlogits = dz * (1.0 - th * th) if th is not None else dz
                dlogits_bf = dlogits.to(x.dtype)
                dx[i:i + chunk_size] = dlogits_bf @ w_bf16
                dw.addmm_(dlogits_bf.T, xc, beta=1.0, alpha=1.0)
        return dx, dw.to(weight.dtype), None, None

# -----------------------------------------------------------------------------
# Muon optimizer

def zeropower_via_svd(G, steps=None):
    U, S, V = G.svd()
    return U @ V.T

def zeropower_via_newtonschulz5(G, steps=10, eps=1e-7):
    assert len(G.shape) == 2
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

zeropower_backends = dict(svd=zeropower_via_svd, newtonschulz5=zeropower_via_newtonschulz5)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend="newtonschulz5", backend_steps=5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, backend=backend, backend_steps=backend_steps)
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            zeropower_backend = zeropower_backends[group["backend"]]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                if group["nesterov"]:
                    g = g.add(buf, alpha=momentum)
                if g.size(0) == 3 * g.size(1):
                    g = torch.cat([zeropower_backend(g1, steps=group["backend_steps"]) for g1 in g.split(g.size(1))])
                    scale = g.size(1) ** 0.5
                    wd = _MUON_WD_ATTN
                else:
                    g = zeropower_backend(g, steps=group["backend_steps"])
                    scale = max(g.size(0), g.size(1)) ** 0.5
                    wd = _MUON_WD_ATTN if p.size(0) == p.size(1) else _MUON_WD_MLP
                if wd > 0 and _WD_GATE > 0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(g, alpha=-lr * scale)


def _ns5_batched_impl(G, steps: int = 5, eps: float = 1e-7):
    # G: (n, rows, cols) with rows <= cols (canonical orientation).
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X = X / (torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = A @ X
        X = a * X + b * B + c * A @ B
    return X

ns5_batched = torch.compile(_ns5_batched_impl, backend="npu", dynamic=False) if _NS_COMPILE else _ns5_batched_impl


class BatchedMuon(torch.optim.Optimizer):
    """Canonical-shape batched & distributed Muon.
    Merges tall (3072, 768) and wide (768, 3072) MLP matrices into one canonical (768, 3072) batch
    of 24 matrices (and keeps 48 attention (768, 768) matrices in one batch, supporting both separate
    c_q/c_k/c_v and fused c_qkv). On 4x Ascend 910C (8 dies), 48/8 = 6 attn and 24/8 = 3 MLP per die
    with zero wasted compute; arbitrary world sizes are handled via zero-padding."""
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend_steps=5, distributed=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, backend_steps=backend_steps))
        self.distributed = distributed

    @torch.no_grad()
    def step(self):
        ws = dist.get_world_size() if self.distributed else 1
        rk = dist.get_rank() if self.distributed else 0
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            steps = group["backend_steps"]
            nesterov = group["nesterov"]

            # 1) Momentum update grouped by exact parameter shape (so _foreach works cleanly)
            by_raw_shape = {}
            for p in group["params"]:
                if p.grad is not None:
                    by_raw_shape.setdefault(tuple(p.shape), []).append(p)

            # Collect canonical-shape NS5 jobs: canonical_shape -> list of (tensor_2d, param, is_transposed, is_qkv_part, scale, wd)
            canon_groups = {}
            qkv_accum = {}  # id(p) -> (p, [None, None, None], scale, wd)

            for shape, ps in by_raw_shape.items():
                grads = [p.grad for p in ps]
                bufs = []
                for p in ps:
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(p.grad)
                    bufs.append(st["momentum_buffer"])
                if _FOREACH_MOM:
                    torch._foreach_mul_(bufs, mom)
                    torch._foreach_add_(bufs, grads)
                    gs = torch._foreach_add(grads, bufs, alpha=mom) if nesterov else bufs
                else:
                    gs = []
                    for g, buf in zip(grads, bufs):
                        buf.mul_(mom).add_(g)
                        gs.append(g.add(buf, alpha=mom) if nesterov else buf)

                is_qkv = (shape[0] == 3 * shape[1])
                if is_qkv:
                    d = shape[1]
                    cshape = (d, d)
                    scale = d ** 0.5
                    wd = _MUON_WD_ATTN
                    for p, g in zip(ps, gs):
                        qkv_accum[id(p)] = (p, [None, None, None], scale, wd)
                        for idx, g_part in enumerate(g.split(d, dim=0)):
                            canon_groups.setdefault(cshape, []).append((g_part, p, False, idx, scale, wd, 1.0))
                else:
                    r, c = shape
                    transposed = r > c
                    cshape = (c, r) if transposed else (r, c)
                    scale = max(r, c) ** 0.5
                    wd = _MUON_WD_ATTN if r == c else _MUON_WD_MLP
                    lr_mult = 1.0 if r == c else _MUON_LR_MLP_MULT
                    for p, g in zip(ps, gs):
                        g_canon = g.transpose(0, 1) if transposed else g
                        canon_groups.setdefault(cshape, []).append((g_canon, p, transposed, -1, scale, wd, lr_mult))

            # 2) Run batched (and optionally distributed) Newton-Schulz per canonical shape
            for cshape, items in canon_groups.items():
                n_real = len(items)
                G = torch.stack([it[0] for it in items], dim=0)  # (n_real, r_c, c_c)
                if ws > 1:
                    pad = (ws - (n_real % ws)) % ws
                    if pad > 0:
                        G_in = torch.cat([G, torch.zeros((pad,) + cshape, dtype=G.dtype, device=G.device)], dim=0)
                    else:
                        G_in = G
                    n_local = G_in.size(0) // ws
                    mine = ns5_batched(G_in[rk * n_local:(rk + 1) * n_local], steps=steps).contiguous()
                    U_all = torch.empty((G_in.size(0),) + cshape, dtype=mine.dtype, device=mine.device)
                    dist.all_gather_into_tensor(U_all, mine)
                    U_list = list(U_all[:n_real].unbind(0))
                else:
                    U_list = list(ns5_batched(G, steps=steps).unbind(0))

                # 3) Apply decoupled weight decay and parameter update
                plain_ps, plain_us, plain_scales, plain_wds, plain_lrm = [], [], [], [], []
                for (_, p, transposed, qkv_idx, scale, wd, lr_mult), u in zip(items, U_list):
                    if qkv_idx >= 0:
                        qkv_accum[id(p)][1][qkv_idx] = u
                    else:
                        u_out = u.transpose(0, 1) if transposed else u
                        plain_ps.append(p)
                        plain_us.append(u_out)
                        plain_scales.append(scale)
                        plain_wds.append(wd)
                        plain_lrm.append(lr_mult)

                # Group plain updates by (scale, wd, lr_mult) so _foreach can be used if enabled
                if plain_ps:
                    by_sw = {}
                    for p, u_out, scale, wd, lr_mult in zip(plain_ps, plain_us, plain_scales, plain_wds, plain_lrm):
                        by_sw.setdefault((scale, wd, lr_mult), ([], []))[0].append(p)
                        by_sw[(scale, wd, lr_mult)][1].append(u_out)
                    for (scale, wd, lr_mult), (ps_g, us_g) in by_sw.items():
                        lr_eff = lr * lr_mult
                        if _FOREACH_MOM:
                            if wd > 0 and _WD_GATE > 0:
                                torch._foreach_mul_(ps_g, 1.0 - lr_eff * wd)
                            torch._foreach_add_(ps_g, us_g, alpha=-lr_eff * scale)
                        else:
                            for p, u_out in zip(ps_g, us_g):
                                if wd > 0 and _WD_GATE > 0:
                                    p.data.mul_(1.0 - lr_eff * wd)
                                p.data.add_(u_out, alpha=-lr_eff * scale)

            # Apply fused QKV updates
            if qkv_accum:
                qkv_ps, qkv_us = [], []
                qkv_scale = qkv_wd = None
                for p, parts, scale, wd in qkv_accum.values():
                    qkv_ps.append(p)
                    qkv_us.append(torch.cat(parts, dim=0))
                    qkv_scale, qkv_wd = scale, wd
                if _FOREACH_MOM:
                    if qkv_wd > 0 and _WD_GATE > 0:
                        torch._foreach_mul_(qkv_ps, 1.0 - lr * qkv_wd)
                    torch._foreach_add_(qkv_ps, qkv_us, alpha=-lr * qkv_scale)
                else:
                    for p, u_cat in zip(qkv_ps, qkv_us):
                        if qkv_wd > 0 and _WD_GATE > 0:
                            p.data.mul_(1.0 - lr * qkv_wd)
                        p.data.add_(u_cat, alpha=-lr * qkv_scale)

# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the GPT-2 model

class Rotary(torch.nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        self.inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.outer(t, self.inv_freq).to(x.device)
            cos = freqs.cos().bfloat16()
            sin = freqs.sin().bfloat16()
            if _NPU_ROPE:
                # npu_rotary_mul('half') computes (x1*cos - x2*sin, x2*cos + x1*sin),
                # so passing -sin matches apply_rotary_emb's (x1*cos + x2*sin, -x1*sin + x2*cos).
                self.cos_cached = torch.cat((cos, cos), dim=-1)
                self.sin_cached = torch.cat((-sin, -sin), dim=-1)
            else:
                self.cos_cached = cos
                self.sin_cached = sin
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)

def _rms_norm(x, weight=None):
    if _NPU_NORM >= 1 and weight is not None:
        w = weight if weight.dtype == x.dtype else weight.to(x.dtype)
        return torch_npu.npu_rms_norm(x, w, torch.finfo(torch.float32).eps)[0]
    return F.rms_norm(x, (x.size(-1),))

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        if _FUSE_QKV:
            self.c_qkv = nn.Linear(self.n_embd, 3 * self.n_embd, bias=False)
        else:
            self.c_q = nn.Linear(self.n_embd, self.n_embd, bias=False)
            self.c_k = nn.Linear(self.n_embd, self.n_embd, bias=False)
            self.c_v = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj.weight.data.zero_()
        self.rotary = Rotary(self.head_dim)
        self.register_buffer("qk_norm_weight", torch.ones(self.head_dim, dtype=torch.bfloat16), persistent=False)

    def forward(self, x):
        B, T, C = x.size()
        if _FUSE_QKV:
            qkv = self.c_qkv(x).view(B, T, 3, self.n_head, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
        else:
            q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
            k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
            v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        cos, sin = self.rotary(q)
        if _NPU_ROPE:
            q = torch_npu.npu_rotary_mul(q, cos, sin, "half")
            k = torch_npu.npu_rotary_mul(k, cos, sin, "half")
        else:
            q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q = _rms_norm(q, self.qk_norm_weight)
        k = _rms_norm(k, self.qk_norm_weight)
        if _NPU_ATTN:
            y = torch_npu.npu_fusion_attention(
                q, k, v, self.n_head, "BSND",
                atten_mask=get_compressed_causal_mask(q.device),
                scale=1.0 / math.sqrt(self.head_dim), keep_prob=1.0,
                pre_tockens=65536, next_tockens=0, inner_precise=0, sparse_mode=2,
            )[0].view_as(x)
        else:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
            y = y.transpose(1, 2).contiguous().view_as(x)
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.c_proj.weight.data.zero_()

    def forward(self, x):
        x = self.c_fc(x)
        if _NPU_RELU2:
            x = _compiled_mlp_relu2(x)
        else:
            x = F.relu(x).square()
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)
        self.register_buffer("rms_weight", torch.ones(config.n_embd), persistent=False)

    def forward(self, x):
        x = x + self.attn(_rms_norm(x, self.rms_weight))
        x = x + self.mlp(_rms_norm(x, self.rms_weight))
        return x

    def forward_fused(self, x, norm_x, return_norm_out=True):
        norm_mid, x = _compiled_add_rms_norm(x, self.attn(norm_x), self.rms_weight)
        mlp_out = self.mlp(norm_mid)
        if return_norm_out:
            norm_out, x = _compiled_add_rms_norm(x, mlp_out, self.rms_weight)
            return x, norm_out
        return x + mlp_out, None


@torch.no_grad()
def _norm_record(gpt, xv, step):
    rec = {"step": step}
    if _FUSE_QKV:
        rec["attn.c_q"], rec["attn.c_k"], rec["attn.c_v"] = [], [], []
        for blk in gpt.transformer.h:
            wq, wk, wv = blk.attn.c_qkv.weight.float().chunk(3, dim=0)
            rec["attn.c_q"].append(wq.norm().item())
            rec["attn.c_k"].append(wk.norm().item())
            rec["attn.c_v"].append(wv.norm().item())
        for nm in ["attn.c_proj", "mlp.c_fc", "mlp.c_proj"]:
            rec[nm] = [blk.get_submodule(nm).weight.float().norm().item() for blk in gpt.transformer.h]
    else:
        for nm in ["attn.c_q", "attn.c_k", "attn.c_v", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]:
            rec[nm] = [blk.get_submodule(nm).weight.float().norm().item() for blk in gpt.transformer.h]
    rms = lambda t: t.float().pow(2).mean().sqrt().item()
    rec["attn_out"], rec["mlp_out"], rec["resid"] = [], [], []
    x = gpt.transformer.wte(xv)
    n_half = len(gpt.transformer.h) // 2
    skips = []
    for i, blk in enumerate(gpt.transformer.h):
        if _UNET and i >= n_half:
            x = x + gpt.skip_weights[i - n_half] * skips.pop()
        a = blk.attn(F.rms_norm(x, (x.size(-1),)))
        x = x + a
        m = blk.mlp(F.rms_norm(x, (x.size(-1),)))
        x = x + m
        rec["attn_out"].append(rms(a))
        rec["mlp_out"].append(rms(m))
        rec["resid"].append(rms(x))
        if _UNET and i < n_half:
            skips.append(x)
    if _UNET:
        rec["skip_w"] = gpt.skip_weights.float().tolist()
    if _SPEC_LOG:
        # singular-value statistics of the MLP matrices (on CPU, outside the timed region)
        for nm in ["mlp.c_fc", "mlp.c_proj"]:
            smax, srank, cond90 = [], [], []
            for blk in gpt.transformer.h:
                sv = torch.linalg.svdvals(blk.get_submodule(nm).weight.detach().float().cpu())
                smax.append(sv[0].item())
                srank.append((sv.pow(2).sum() / sv[0].pow(2)).item())   # stable rank
                cond90.append((sv[0] / sv[int(0.9 * (sv.numel() - 1))]).item())  # sigma_max / sigma_10%-from-bottom
            rec[nm + ".smax"], rec[nm + ".srank"], rec[nm + ".cond90"] = smax, srank, cond90
        rec.update(_GRAD_REC)
    return json.dumps(rec)

@dataclass
class GPTConfig:
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 768

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if _UNTIE:
            self.lm_head.weight.data.zero_()
        else:
            self.transformer.wte.weight = self.lm_head.weight
        if _UNET:
            self.skip_weights = nn.Parameter(torch.ones(config.n_layer // 2))
        self.register_buffer("final_rms_weight", torch.ones(config.n_embd), persistent=False)

    def forward(self, idx, targets=None, return_logits=True):
        x = self.transformer.wte(idx)
        n_layer = len(self.transformer.h)
        n_half = n_layer // 2
        if _NPU_NORM == 2:
            if _UNET:
                skips = []
                norm_x = F.rms_norm(x, (x.size(-1),))
                for i, block in enumerate(self.transformer.h):
                    if i >= n_half:
                        norm_x, x = _compiled_add_rms_norm(x, self.skip_weights[i - n_half] * skips.pop(), block.rms_weight)
                    need_norm_after = (i < n_half - 1) or (i == n_layer - 1)
                    x, norm_x = block.forward_fused(x, norm_x, return_norm_out=need_norm_after)
                    if i < n_half:
                        skips.append(x)
                x = norm_x
            else:
                norm_x = F.rms_norm(x, (x.size(-1),))
                for block in self.transformer.h:
                    x, norm_x = block.forward_fused(x, norm_x, return_norm_out=True)
                x = norm_x
        else:
            if _UNET:
                skips = []
                for i, block in enumerate(self.transformer.h):
                    if i >= n_half:
                        x = x + self.skip_weights[i - n_half] * skips.pop()
                    x = block(x)
                    if i < n_half:
                        skips.append(x)
            else:
                for block in self.transformer.h:
                    x = block(x)
            x = _rms_norm(x, self.final_rms_weight)

        if targets is not None:
            if self.training and _CHUNK_HEAD > 0 and _ZLOSS == 0 and not return_logits:
                logits = None
                loss = _ChunkedHeadCE.apply(x.reshape(-1, x.size(-1)), self.lm_head.weight, targets.reshape(-1), _CHUNK_HEAD)
            else:
                logits = self.lm_head(x)
                if self.training and _NPU_CE and _ZLOSS == 0:
                    if _SOFTCAP > 0:
                        if _CAP_BF16:
                            logits = _compiled_softcap(logits) if _compiled_softcap is not None else (_SOFTCAP * torch.tanh(logits / _SOFTCAP))
                        else:
                            logits = logits.float()
                            logits = _compiled_softcap(logits) if _compiled_softcap is not None else (_SOFTCAP * torch.tanh(logits / _SOFTCAP))
                    loss = torch_npu.npu_cross_entropy_loss(
                        logits.view(-1, logits.size(-1)),
                        targets.view(-1),
                        None,
                        "mean",
                        -1,
                        0.0,
                        0.0,
                        False,
                    )[0].squeeze(0)
                else:
                    if _SOFTCAP > 0 and _CAP_BF16 and self.training:
                        logits = _compiled_softcap(logits) if _compiled_softcap is not None else (_SOFTCAP * torch.tanh(logits / _SOFTCAP))
                    logits = logits.float()
                    if _SOFTCAP > 0 and (not _CAP_BF16 or not self.training):
                        logits = _SOFTCAP * torch.tanh(logits / _SOFTCAP)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
                    if _ZLOSS > 0 and self.training:
                        loss = loss + _ZLOSS * torch.logsumexp(logits, dim=-1).pow(2).mean()
        else:
            logits = self.lm_head(x[:, [-1], :]).float()
            loss = None

        if not return_logits:
            logits = None
        return logits, loss

# -----------------------------------------------------------------------------
# Distributed Data Loader

def _peek_data_shard(filename):
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        sys.exit(1)
    assert header[1] == 1, "unsupported version"
    return header[2]

def _load_data_shard(filename):
    with open(filename, "rb") as f:
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2]
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    return tokens

class DistributedDataLoader:
    def __init__(self, filename_pattern, B, T, process_rank, num_processes):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T
        self.files = sorted(glob.glob(filename_pattern))
        assert len(self.files) > 0, f"did not find any files matching {filename_pattern}"
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self):
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        if _FAST_LOADER:
            dev_buf = buf.pin_memory().to("npu", non_blocking=True)
            return dev_buf[:-1].view(B, T), dev_buf[1:].view(B, T)
        x = (buf[:-1]).view(B, T)
        y = (buf[1:]).view(B, T)
        return x.npu(), y.npu()

# -----------------------------------------------------------------------------
# Main

@dataclass
class Hyperparameters:
    input_bin: str = "data/fineweb10B/fineweb_train_*.bin"
    input_val_bin: str = "data/fineweb10B/fineweb_val_*.bin"
    batch_size: int = 8 * 64
    device_batch_size: int = 32
    sequence_length: int = 1024
    num_iterations: int = 5100
    learning_rate: float = 0.0036
    warmup_iters: int = 0
    warmdown_iters: int = 1450
    weight_decay: float = float(os.environ.get("HEAD_WD", "0"))
    val_loss_every: int = 125
    val_tokens: int = 10485760
    save_every: int = 0

args = Hyperparameters()

data_path = os.environ.get("DATA_PATH", ".")
args.input_bin = os.path.join(data_path, args.input_bin)
args.input_val_bin = os.path.join(data_path, args.input_val_bin)

RESUME_DIR = os.environ.get("RESUME_DIR", "")
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", "0"))
STOP_AFTER = int(os.environ.get("STOP_AFTER", "-1"))
if "DEVICE_BS" in os.environ:
    args.device_batch_size = int(os.environ["DEVICE_BS"])
if "NUM_ITERS" in os.environ:
    args.num_iterations = int(os.environ["NUM_ITERS"])
if "WARMDOWN_ITERS" in os.environ:
    args.warmdown_iters = int(os.environ["WARMDOWN_ITERS"])
if "GLOBAL_BS" in os.environ:
    args.batch_size = int(os.environ["GLOBAL_BS"])
if "VAL_EVERY" in os.environ:
    args.val_loss_every = int(os.environ["VAL_EVERY"])
ADAM_LR_MULT = float(os.environ.get("ADAM_LR_MULT", "1"))
MUON_LR_MULT = float(os.environ.get("MUON_LR_MULT", "1"))
MUON_MOMENTUM = float(os.environ.get("MUON_MOMENTUM", "0.95"))
WARMUP_UNTIMED = 10

assert torch.npu.is_available()
dist.init_process_group(backend="hccl")
ddp_rank = int(os.environ["RANK"])
ddp_local_rank = int(os.environ["LOCAL_RANK"])
ddp_world_size = int(os.environ["WORLD_SIZE"])
device = f"npu:{ddp_local_rank}"
torch.npu.set_device(device)
master_process = (ddp_rank == 0)

if _SEED != "":
    seed_val = int(_SEED)
    torch.manual_seed(seed_val)
    torch.npu.manual_seed_all(seed_val)

print0 = print if master_process else (lambda *a, **k: None)
print0(f"[env] world_size={ddp_world_size} torch={torch.__version__} torch_npu={torch_npu.__version__} "
       f"TASK_QUEUE_ENABLE={os.environ.get('TASK_QUEUE_ENABLE', 'unset')} "
       f"CPU_AFFINITY_CONF={os.environ.get('CPU_AFFINITY_CONF', 'unset')}")

B, T = args.device_batch_size, args.sequence_length
assert args.val_tokens % (B * T * ddp_world_size) == 0
val_steps = args.val_tokens // (B * T * ddp_world_size)
assert args.batch_size % (B * ddp_world_size) == 0
train_accumulation_steps = args.batch_size // (B * ddp_world_size)

train_loader = DistributedDataLoader(args.input_bin, B, T, ddp_rank, ddp_world_size)
val_loader = DistributedDataLoader(args.input_val_bin, B, T, ddp_rank, ddp_world_size)
print0(f"Training DataLoader: {train_loader.ntok_total} tokens across {len(train_loader.files)} files; "
       f"val_steps={val_steps} accum={train_accumulation_steps}")
x, y = train_loader.next_batch()

num_vocab = 50304
model = GPT(GPTConfig(vocab_size=num_vocab, n_layer=12, n_head=6, n_embd=768))
model = model.npu()
if _COMPILE_MODEL:
    model = torch.compile(model, backend="npu")
ddp_kwargs = dict(
    device_ids=[ddp_local_rank],
    gradient_as_bucket_view=_DDP_GAV,
    bucket_cap_mb=_DDP_BUCKET_MB,
)
if _DDP_STATIC:
    ddp_kwargs["broadcast_buffers"] = False
    ddp_kwargs["static_graph"] = True
model = DDP(model, **ddp_kwargs)
raw_model = model.module
ctx = torch.amp.autocast(device_type="npu", dtype=torch.bfloat16)

if _NPU_ADAM:
    optimizer1 = torch_npu.optim.NpuFusedAdamW(
        raw_model.lm_head.parameters(),
        lr=ADAM_LR_MULT * args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
else:
    optimizer1 = torch.optim.AdamW(
        raw_model.lm_head.parameters(),
        lr=ADAM_LR_MULT * args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=False,
    )

ns_steps = int(os.environ.get("NS_STEPS", "5"))
if MUON_IMPL == "orig":
    optimizer2 = Muon(
        raw_model.transformer.h.parameters(),
        lr=MUON_LR_MULT * 0.1 * args.learning_rate,
        momentum=MUON_MOMENTUM,
        backend_steps=ns_steps,
    )
else:
    optimizer2 = BatchedMuon(
        raw_model.transformer.h.parameters(),
        lr=MUON_LR_MULT * 0.1 * args.learning_rate,
        momentum=MUON_MOMENTUM,
        distributed=(MUON_IMPL == "dist"),
        backend_steps=ns_steps,
    )

optimizers = [optimizer1, optimizer2]
if _UNTIE:
    optimizers.append(torch.optim.AdamW([raw_model.transformer.wte.weight], lr=_EMB_LR, betas=(0.9, 0.95), weight_decay=0, fused=False))
if _UNET:
    optimizers.append(torch.optim.Adam([raw_model.skip_weights], lr=0.04, betas=(0.9, 0.95), fused=False))

print0(f"[exp] MUON_IMPL={MUON_IMPL} NS_COMPILE={int(_NS_COMPILE)} DEVICE_BS={B} accum={train_accumulation_steps} "
       f"DDP_GAV={int(_DDP_GAV)} DDP_BUCKET_MB={_DDP_BUCKET_MB} DDP_STATIC={int(_DDP_STATIC)} "
       f"LOG_EVERY={LOG_EVERY} FOREACH_MOM={int(_FOREACH_MOM)} SKIP_DIV1={int(_SKIP_DIV1)} FAST_LOADER={int(_FAST_LOADER)}")
print0(f"[exp] NPU_ATTN={int(_NPU_ATTN)} NPU_NORM={_NPU_NORM} NPU_ROPE={int(_NPU_ROPE)} NPU_RELU2={int(_NPU_RELU2)} "
       f"NPU_CE={int(_NPU_CE)} FUSE_QKV={int(_FUSE_QKV)} NPU_ADAM={int(_NPU_ADAM)} COMPILE_MODEL={int(_COMPILE_MODEL)}")
print0(f"[exp] NUM_ITERS={args.num_iterations} WARMDOWN_ITERS={args.warmdown_iters} SOFTCAP={_SOFTCAP} CAP_BF16={int(_CAP_BF16)} CAP_COMPILE={int(_CAP_COMPILE)} CHUNK_HEAD={_CHUNK_HEAD} "
       f"MOM_WARMUP={_MOM_WARMUP} UNET={int(_UNET)} ADAM_LR_MULT={ADAM_LR_MULT} MUON_LR_MULT={MUON_LR_MULT} MUON_LR_MLP_MULT={_MUON_LR_MLP_MULT} "
       f"MUON_WD_ATTN={_MUON_WD_ATTN} MUON_WD_MLP={_MUON_WD_MLP} MUON_WD_START={_MUON_WD_START} MUON_WD_END={_MUON_WD_END} MUON_MOMENTUM={MUON_MOMENTUM} SPEC_LOG={_SPEC_LOG} NS_STEPS={ns_steps} SEED={_SEED}")

def get_lr(it):
    assert it <= args.num_iterations
    if it < args.warmup_iters:
        return (it + 1) / args.warmup_iters
    elif it < args.num_iterations - args.warmdown_iters:
        return 1.0
    else:
        decay_ratio = (args.num_iterations - it) / args.warmdown_iters
        if _WD_SHAPE == "1sqrt":
            return 1.0 - (1.0 - decay_ratio) ** 0.5
        if _WD_SHAPE == "cos":
            return 0.5 * (1.0 - math.cos(math.pi * decay_ratio))
        return decay_ratio

schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_lr) for opt in optimizers]

ckpt_path = os.path.join(RESUME_DIR, "ckpt.pt") if RESUME_DIR else ""
resume = None
if ckpt_path and os.path.exists(ckpt_path):
    resume = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model.load_state_dict(resume["model"])
    for opt, sd in zip(optimizers, resume["optimizers"]):
        opt.load_state_dict(sd)
    for sched, sd in zip(schedulers, resume["schedulers"]):
        sched.load_state_dict(sd)
    ls = resume["loaders"][ddp_rank]
    train_loader.current_shard = ls["shard"]
    train_loader.tokens = _load_data_shard(train_loader.files[ls["shard"]])
    train_loader.current_position = ls["position"]
    x, y = ls["x"].to(device), ls["y"].to(device)
    del resume["model"], resume["optimizers"], resume["loaders"]
start_step = resume["step"] if resume else 0

logfile = None
if master_process:
    if resume:
        run_id = resume["run_id"]
        logfile = resume["logfile"]
    else:
        run_id = str(uuid.uuid4())
        if RESUME_DIR:
            os.makedirs(RESUME_DIR, exist_ok=True)
            logfile = os.path.join(RESUME_DIR, "log.txt")
        else:
            os.makedirs("logs", exist_ok=True)
            logfile = f"logs/{run_id}.txt"
    if resume:
        msg = f"[resume] continuing from step {start_step}, saved train_time:{resume['training_time_ms']:.0f}ms"
        print(msg)
        with open(logfile, "a") as f:
            f.write(msg + "\n")
    else:
        with open(logfile, "w") as f:
            f.write("=" * 100 + "\n")
            f.write(f"Running pytorch {torch.__version__} torch_npu {torch_npu.__version__} world_size={ddp_world_size}\n")
            import subprocess
            result = subprocess.run(["npu-smi", "info"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            f.write(f"{result.stdout}\n")
            f.write("=" * 100 + "\n")

training_time_ms = resume["training_time_ms"] if resume else 0.0
val_loss = None
torch.npu.synchronize()
t0 = time.time()
if not resume:
    train_loader.reset()

for step in range(start_step, args.num_iterations + 1):
    last_step = (step == args.num_iterations)
    if step == 10 and not resume:
        training_time_ms = 0.0
        t0 = time.time()
    if resume and step == start_step + WARMUP_UNTIMED:
        saved_ms = resume["training_time_ms"]
        saved_avg = saved_ms / max(start_step - 10, 1)
        training_time_ms = saved_ms + WARMUP_UNTIMED * saved_avg
        t0 = time.time()
    timed_steps = float("nan") if step <= 11 else (step - 10) + 1

    if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
        torch.npu.synchronize()
        training_time_ms += 1000.0 * (time.time() - t0)
        model.eval()
        val_loader.reset()
        val_loss = torch.zeros((), device=device, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(val_steps):
                x_val, y_val = val_loader.next_batch()
                with ctx:
                    _, loss = model(x_val, y_val, return_logits=False)
                    val_loss += loss.detach().float()
                    del loss
        dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
        val_loss /= val_steps
        if master_process:
            line = f"step:{step}/{args.num_iterations} val_loss:{val_loss.item():.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/(timed_steps-1):.2f}ms"
            print(line, flush=True)
            with open(logfile, "a") as f:
                f.write(line + "\n")
        if _NORM_LOG and master_process:
            _gpt = getattr(raw_model, "_orig_mod", raw_model)
            val_loader.reset()
            _xv, _ = val_loader.next_batch()
            with ctx:
                _line = _norm_record(_gpt, _xv[:16], step)
            with open(os.path.splitext(logfile)[0] + "_norms.jsonl", "a") as f:
                f.write(_line + "\n")
        torch.npu.synchronize()
        t0 = time.time()

    if (RESUME_DIR and CKPT_EVERY > 0 and not last_step and step % CKPT_EVERY == 0
            and step > max(10, start_step) and (not resume or step >= start_step + WARMUP_UNTIMED)):
        torch.npu.synchronize()
        training_time_ms += 1000.0 * (time.time() - t0)
        loader_state = dict(shard=train_loader.current_shard, position=train_loader.current_position,
                            x=x.cpu(), y=y.cpu())
        gathered = [None] * ddp_world_size
        dist.all_gather_object(gathered, loader_state)
        if master_process:
            state = dict(step=step, training_time_ms=training_time_ms, run_id=run_id, logfile=logfile,
                         model=raw_model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers],
                         schedulers=[s.state_dict() for s in schedulers], loaders=gathered)
            torch.save(state, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            with open(logfile, "a") as f:
                f.write(f"[ckpt] saved at step {step} train_time:{training_time_ms:.0f}ms\n")
        dist.barrier()
        torch.npu.synchronize()
        t0 = time.time()

    if last_step:
        break

    model.train()
    for i in range(1, train_accumulation_steps + 1):
        with ctx:
            _, loss = model(x, y, return_logits=False)
            train_loss = loss.detach()
        x, y = train_loader.next_batch()
        if i < train_accumulation_steps:
            with model.no_sync():
                loss.backward()
        else:
            loss.backward()
    if train_accumulation_steps > 1 or not _SKIP_DIV1:
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= train_accumulation_steps
    _WD_GATE = 1.0 if (_MUON_WD_START <= step < _MUON_WD_END) else 0.0
    if _SPEC_LOG and master_process and args.val_loss_every > 0 and (step + 1) % args.val_loss_every == 0:
        # gradient norms of the step that precedes the next norm record
        _gm = getattr(raw_model, "_orig_mod", raw_model)
        _GRAD_REC.clear()
        _GRAD_REC["grad_step"] = step
        _GRAD_REC["g.mlp.c_fc"] = [b.mlp.c_fc.weight.grad.float().norm().item() for b in _gm.transformer.h]
        _GRAD_REC["g.mlp.c_proj"] = [b.mlp.c_proj.weight.grad.float().norm().item() for b in _gm.transformer.h]
        _GRAD_REC["g.attn.c_proj"] = [b.attn.c_proj.weight.grad.float().norm().item() for b in _gm.transformer.h]
        _GRAD_REC["g.lm_head"] = _gm.lm_head.weight.grad.float().norm().item()
    if _MOM_WARMUP > 0:
        _f = min(step / _MOM_WARMUP, 1.0)
        for _g in optimizer2.param_groups:
            _g["momentum"] = (1.0 - _f) * 0.85 + _f * MUON_MOMENTUM
    for opt, sched in zip(optimizers, schedulers):
        opt.step()
        sched.step()
    model.zero_grad(set_to_none=True)

    if master_process and ((step + 1) % LOG_EVERY == 0 or step + 1 == args.num_iterations):
        approx_time = training_time_ms + 1000.0 * (time.time() - t0)
        line = f"step:{step+1}/{args.num_iterations} train_loss:{train_loss.item():.4f} train_time:{approx_time:.0f}ms step_avg:{approx_time/timed_steps:.2f}ms"
        print(line, flush=True)
        with open(logfile, "a") as f:
            f.write(line + "\n")

    if STOP_AFTER >= 0 and step + 1 >= STOP_AFTER:
        torch.npu.synchronize()
        if master_process:
            synced = training_time_ms + 1000.0 * (time.time() - t0)
            avg = synced / max(step + 1 - 10, 1)
            msg = f"[timing] step {step+1} synced_train_time:{synced:.0f}ms synced_step_avg:{avg:.2f}ms peak_mem_mib:{torch.npu.max_memory_allocated() // 1024 // 1024}"
            print(msg, flush=True)
            with open(logfile, "a") as f:
                f.write(msg + "\n")
        dist.destroy_process_group()
        sys.exit(0)

if master_process:
    peak_mib = torch.npu.max_memory_allocated() // 1024 // 1024
    print(f"peak memory consumption: {peak_mib} MiB", flush=True)
    if RESUME_DIR:
        metrics = {
            "final_val_loss": float(val_loss.item()) if val_loss is not None else None,
            "training_time_ms": training_time_ms,
            "step_avg_ms": training_time_ms / max(args.num_iterations - 10, 1),
            "peak_mem_mib": peak_mib,
        }
        with open(os.path.join(RESUME_DIR, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        open(os.path.join(RESUME_DIR, "DONE"), "w").close()

dist.destroy_process_group()
