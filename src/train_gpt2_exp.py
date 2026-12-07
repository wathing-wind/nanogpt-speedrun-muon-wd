import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import glob
import time
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist
import torch._inductor.config as config
from torch.nn.parallel import DistributedDataParallel as DDP

# -----------------------------------------------------------------------------
# Muon optimizer

def zeropower_via_svd(G, steps=None):
    U, S, V = G.svd()
    return U @ V.T

@torch.compile
def zeropower_via_newtonschulz5(G, steps=10, eps=1e-7):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' \sim Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps) # ensure top singular value <= 1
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
    """
    Muon - MomentUm Orthogonalized by Newton-schulz

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - This optimizer assumes that all parameters passed in are 2D.
    - It should not be used for the embedding layer, the final fully connected layer, or any {0,1}-D
    parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.
    - We believe it is unlikely to work well for training with small batch size.
    - We believe it may not work well for finetuning pretrained models, but we haven't tested this.
    - We have not yet tried this optimizer for training scenarios larger than NanoGPT (124M).

    Arguments:
        lr: The learning rate used by the internal SGD.
        momentum: The momentum used by the internal SGD.
        nesterov: Whether to use Nesterov-style momentum in the internal SGD. (recommended)
        backend: The chosen backend for the orthogonalization step. (recommended: 'newtonschulz5')
        backend_steps: The number of iteration steps to use in the backend, if it is iterative.
    """
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend='newtonschulz5', backend_steps=5):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, backend=backend, backend_steps=backend_steps)
        super().__init__(params, defaults)

    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            zeropower_backend = zeropower_backends[group['backend']]
            for p in group['params']:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(g)
                if group['nesterov']:
                    g = g.add(buf, alpha=momentum)
                if g.size(0) == 3 * g.size(1): # split grouped QKV parameters
                    g = torch.cat([zeropower_backend(g1, steps=group['backend_steps']) for g1 in g.split(g.size(1))])
                    scale = g.size(1)**0.5
                else:
                    g = zeropower_backend(g, steps=group['backend_steps'])
                    scale = max(g.size(0), g.size(1))**0.5 # scale to have update.square().mean() == 1
                p.data.add_(g, alpha=-lr * scale)


# ---- experiment: faster Muon (same per-matrix update rule) ----
@torch.compile
def ns5_batched(G, steps: int = 5, eps: float = 1e-7):
    # G: (n, rows, cols). Same quintic Newton-Schulz as zeropower_via_newtonschulz5, applied to each matrix,
    # but all same-shape matrices go through one batched matmul (far fewer kernel launches).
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

# Host-overhead switches (all keep the training math identical):
# FAST_LOADER=1 : pinned memory + non-blocking host->GPU copy of each batch
# LOG_EVERY=N   : read train_loss (.item(), a CPU-GPU sync) and print only every N steps (default 1 = original)
# DDP_GAV=1     : DDP gradient_as_bucket_view (no copy between grads and the all-reduce buckets)
# DDP_BUCKET_MB : DDP bucket size (default 25)
# FOREACH_MOM=1 : Muon momentum update with one _foreach op per shape group instead of 3 ops per matrix
_FAST_LOADER = os.environ.get('FAST_LOADER', '0') == '1'
LOG_EVERY = int(os.environ.get('LOG_EVERY', '1'))
_FOREACH_MOM = os.environ.get('FOREACH_MOM', '0') == '1'
# SKIP_DIV1=1   : skip `p.grad /= accumulation_steps` when it is 1
_SKIP_DIV1 = os.environ.get('SKIP_DIV1', '0') == '1'

class BatchedMuon(torch.optim.Optimizer):
    """Muon with the same update as above (nesterov momentum, NS5, same scale).
    Same-shape parameters are orthogonalized together. If distributed=True, each rank orthogonalizes
    only its 1/world_size share of every shape group and the results are all-gathered."""
    def __init__(self, params, lr=3e-4, momentum=0.95, nesterov=True, backend_steps=5, distributed=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, backend_steps=backend_steps))
        self.distributed = distributed

    @torch.no_grad()
    def step(self):
        ws = dist.get_world_size() if self.distributed else 1
        rk = dist.get_rank() if self.distributed else 0
        for group in self.param_groups:
            lr, mom = group['lr'], group['momentum']
            by_shape = {}
            for p in group['params']:
                if p.grad is not None:
                    by_shape.setdefault(tuple(p.shape), []).append(p)
            for shape, ps in by_shape.items():
                assert shape[0] != 3 * shape[1]  # no fused QKV in this model
                grads, bufs = [p.grad for p in ps], []
                for p in ps:
                    st = self.state[p]
                    if 'momentum_buffer' not in st:
                        st['momentum_buffer'] = torch.zeros_like(p.grad)
                    bufs.append(st['momentum_buffer'])
                if _FOREACH_MOM:  # same arithmetic, one kernel per op for the whole shape group
                    torch._foreach_mul_(bufs, mom)
                    torch._foreach_add_(bufs, grads)  # buf = mom*buf + g
                    gs = torch._foreach_add(grads, bufs, alpha=mom) if group['nesterov'] else bufs
                else:
                    gs = []
                    for g, buf in zip(grads, bufs):
                        buf.mul_(mom).add_(g)
                        gs.append(g.add(buf, alpha=mom) if group['nesterov'] else buf)
                G = torch.stack(gs)
                if ws > 1 and len(ps) % ws == 0:
                    n = len(ps) // ws
                    mine = ns5_batched(G[rk * n:(rk + 1) * n], steps=group['backend_steps']).contiguous()
                    U = torch.empty((len(ps),) + shape, dtype=mine.dtype, device=mine.device)
                    dist.all_gather_into_tensor(U, mine)
                else:
                    U = ns5_batched(G, steps=group['backend_steps'])
                scale = max(shape) ** 0.5
                wd = _MUON_WD_ATTN if shape[0] == shape[1] else _MUON_WD_MLP  # square = attention, rectangular = MLP
                if wd > 0:  # own idea: decoupled weight decay on the hidden matrices
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                torch._foreach_add_(ps, list(U.unbind(0)), alpha=-lr * scale)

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
            self.cos_cached = freqs.cos().bfloat16()
            self.sin_cached = freqs.sin().bfloat16()
        return self.cos_cached[None, :, None, :], self.sin_cached[None, :, None, :]

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4 # multihead attention
    d = x.shape[3]//2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3).type_as(x)

# ---- experiment: choose the attention backend explicitly (SDPA=cudnn). Global enable_*_sdp flags did not
# select cuDNN under torch.compile in our test (fell back to the math kernel); a sdpa_kernel context does.
from torch.nn.attention import sdpa_kernel as _sdpa_kernel, SDPBackend as _SDPBackend
_SDPA_CUDNN = os.environ.get('SDPA', 'default') == 'cudnn'
def _sdpa(q, k, v, is_causal):
    if _SDPA_CUDNN:
        with _sdpa_kernel([_SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_embd, bias=False)
        # output projection
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.c_proj.weight.data.zero_() # zero init suggested by @Grad62304977
        self.rotary = Rotary(self.head_dim)

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)
        cos, sin = self.rotary(q)
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),)) # QK norm suggested by @Grad62304977
        y = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        y = y.transpose(1, 2).contiguous().view_as(x) # re-assemble all head outputs side by side
        y = self.c_proj(y)
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.c_proj.weight.data.zero_() # zero init suggested by @Grad62304977

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square() # https://arxiv.org/abs/2109.08668v2; ~1-2% better than GELU; suggested by @SKYLINEZ007 and @Grad62304977
        x = self.c_proj(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(F.rms_norm(x, (x.size(-1),)))
        x = x + self.mlp(F.rms_norm(x, (x.size(-1),)))
        return x

# -----------------------------------------------------------------------------
# The main GPT-2 model

# Stage-2 model switches: SOFTCAP=<c> caps logits at c*tanh(z/c) (0 = off); UNTIE=1 unties wte/lm_head,
# EMB_LR is the AdamW learning rate of the separate embedding.
_SOFTCAP = float(os.environ.get('SOFTCAP', '0'))
_UNTIE = os.environ.get('UNTIE', '0') == '1'
_EMB_LR = float(os.environ.get('EMB_LR', '0.3'))
_MOM_WARMUP = int(os.environ.get('MOM_WARMUP', '0'))
_UNET = os.environ.get('UNET', '0') == '1'
# Own Stage-2 ideas (not in the speedrun record list):
# WARMDOWN_SHAPE=linear|1sqrt|cos : shape of the final LR decay (1-sqrt cooldown: Hagele et al. 2024)
# ZLOSS=<c>   : add c * mean(logsumexp(logits)^2) to the TRAINING loss only (PaLM z-loss); val loss stays pure CE
# EMA_BETA=<b>, EMA_START=<step> : keep an EMA of the weights from EMA_START on and evaluate it at the last step
_WD_SHAPE = os.environ.get('WARMDOWN_SHAPE', 'linear')
_ZLOSS = float(os.environ.get('ZLOSS', '0'))
_EMA_BETA = float(os.environ.get('EMA_BETA', '0'))
_EMA_START = int(os.environ.get('EMA_START', '0'))
_CAP_BF16 = os.environ.get('CAP_BF16', '0') == '1'
_BS_WARMUP = int(os.environ.get('BS_WARMUP', '0'))
_MUON_WD = float(os.environ.get('MUON_WD', '0'))
_MUON_WD_ATTN = float(os.environ.get('MUON_WD_ATTN', str(_MUON_WD)))
_MUON_WD_MLP = float(os.environ.get('MUON_WD_MLP', str(_MUON_WD)))
# NORM_LOG=1 : at every validation (clock stopped), rank 0 writes per-layer Frobenius norms of all Muon matrices and the
# RMS of each attention / MLP branch output and of the residual stream (one val micro-batch of 16 sequences) to *_norms.jsonl
_NORM_LOG = os.environ.get('NORM_LOG', '0') == '1'

@torch.no_grad()
def _norm_record(gpt, xv, step):
    import json as _json
    rec = {'step': step}
    for nm in ['attn.c_q', 'attn.c_k', 'attn.c_v', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj']:
        rec[nm] = [blk.get_submodule(nm).weight.float().norm().item() for blk in gpt.transformer.h]
    rms = lambda t: t.float().pow(2).mean().sqrt().item()
    rec['attn_out'], rec['mlp_out'], rec['resid'] = [], [], []
    x = gpt.transformer.wte(xv)
    n_half = len(gpt.transformer.h) // 2
    skips = []
    for i, blk in enumerate(gpt.transformer.h):
        if _UNET and i >= n_half:
            x = x + gpt.skip_weights[i - n_half] * skips.pop()
        a = blk.attn(F.rms_norm(x, (x.size(-1),))); x = x + a
        m = blk.mlp(F.rms_norm(x, (x.size(-1),))); x = x + m
        rec['attn_out'].append(rms(a)); rec['mlp_out'].append(rms(m)); rec['resid'].append(rms(x))
        if _UNET and i < n_half:
            skips.append(x)
    if _UNET:
        rec['skip_w'] = gpt.skip_weights.float().tolist()
    return _json.dumps(rec)

@dataclass
class GPTConfig:
    vocab_size : int = 50304
    n_layer : int = 12
    n_head : int = 6 # head dim 128 suggested by @Grad62304977
    n_embd : int = 768

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if _UNTIE:
            # Stage-2: untied embedding / output head (idea from later modded-nanogpt records);
            # the head starts at zero like the other output projections
            self.lm_head.weight.data.zero_()
        else:
            self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying
        if _UNET:
            # Stage-2: U-net style skips (later records): block i in the 2nd half adds w_i * output of its mirror block
            self.skip_weights = nn.Parameter(torch.ones(config.n_layer // 2))

    def forward(self, idx, targets=None, return_logits=True):

        # forward the GPT model itself
        x = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        if _UNET:
            n_half = len(self.transformer.h) // 2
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
        x = F.rms_norm(x, (x.size(-1),))

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            if _SOFTCAP > 0 and _CAP_BF16:
                # own systems idea: cap in bf16 before the fp32 cast -> the tanh pass moves half the bytes
                logits = _SOFTCAP * torch.tanh(logits / _SOFTCAP)
            logits = logits.float() # use tf32/fp32 for logits
            if _SOFTCAP > 0 and not _CAP_BF16:
                # Stage-2: tanh logit soft-capping (idea from Gemma-2 / later modded-nanogpt records)
                logits = _SOFTCAP * torch.tanh(logits / _SOFTCAP)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            if _ZLOSS > 0 and self.training:
                loss = loss + _ZLOSS * torch.logsumexp(logits, dim=-1).pow(2).mean()
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            logits = logits.float() # use tf32/fp32 for logits
            loss = None

        # there are performance reasons why not returning logits is prudent, if not needed
        if not return_logits:
            logits = None

        return logits, loss

# -----------------------------------------------------------------------------
# Our own simple Distributed Data Loader

def _peek_data_shard(filename):
    # only reads the header, returns header data
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        print("---> HINT: Are you passing in a correct file with --input_bin?")
        print("---> HINT: Dataset encoding changed recently, re-run data prepro or refer again to README")
        print("---> HINT: For example re-run: `python dev/data/tinyshakespeare.py`, then re-try")
        exit(1)
    assert header[1] == 1, "unsupported version"
    ntok = header[2] # number of tokens (claimed)
    return ntok # for now just return the number of tokens

def _load_data_shard(filename):
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256*4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2] # number of tokens (claimed)
        # the rest of it are tokens, stored as uint16
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    return tokens

class DistributedDataLoader:
    def __init__(self, filename_pattern, B, T, process_rank, num_processes):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T

        # glob files that match the pattern
        self.files = sorted(glob.glob(filename_pattern))
        assert len(self.files) > 0, f"did not find any files that match the pattern {filename_pattern}"

        # load and validate all data shards, count number of tokens in total
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += int(shard_ntok)
        self.ntok_total = ntok_total

        # kick things off
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self): # advance to next data shard
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):  # (_FAST_LOADER: see below)
        B = self.B
        T = self.T
        buf = self.tokens[self.current_position : self.current_position+B*T+1]
        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        x = (buf[:-1]).view(B, T) # inputs
        y = (buf[1:]).view(B, T) # targets
        # advance current position and load next shard if necessary
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        if _FAST_LOADER:
            # experiment: pinned host memory + async copy. A copy from pageable memory makes the CPU wait for
            # all queued GPU work, so it could not queue the backward pass while the forward pass runs.
            gpu = buf.pin_memory().cuda(non_blocking=True)
            return gpu[:-1].view(B, T), gpu[1:].view(B, T)
        return x.cuda(), y.cuda()

# -----------------------------------------------------------------------------
# int main

@dataclass
class Hyperparameters:
    # data hyperparams
    input_bin : str = 'data/fineweb10B/fineweb_train_*.bin' # input .bin to train on
    input_val_bin : str = 'data/fineweb10B/fineweb_val_*.bin' # input .bin to eval validation loss on
    # optimization hyperparams
    batch_size : int = 8*64 # batch size, in sequences, across all devices
    device_batch_size : int = 64 # batch size, in sequences, per device
    sequence_length : int = 1024 # sequence length, in tokens
    num_iterations : int = 5100 # number of iterations to run
    learning_rate : float = 0.0036
    warmup_iters : int = 0
    warmdown_iters : int = 1450 # number of iterations of linear warmup/warmdown for triangular or trapezoidal schedule
    weight_decay : float = float(os.environ.get('HEAD_WD', '0'))  # own idea: AdamW decay on the tied embedding/head
    # evaluation and logging hyperparams
    val_loss_every : int = 125 # every how many steps to evaluate val loss? 0 for only at the end
    val_tokens : int = 10485760 # how many tokens of validation data? it's important to keep this fixed for consistent comparisons
    save_every : int = 0 # every how many steps to save the checkpoint? 0 for only at the end
args = Hyperparameters()

# ---- resumable-run additions (infrastructure only; training math unchanged) ----
# RESUME_DIR : per-run directory on shared storage; holds ckpt.pt and the run's log.
#              If ckpt.pt exists there, training continues from it.
# CKPT_EVERY : save a resume checkpoint every N steps (clock is paused while saving).
# NUM_ITERS  : override num_iterations (for short tests only; changes the LR schedule).
# STOP_AFTER : exit right after this step (to simulate a preemption in tests).
RESUME_DIR = os.environ.get('RESUME_DIR', '')
CKPT_EVERY = int(os.environ.get('CKPT_EVERY', '500'))
STOP_AFTER = int(os.environ.get('STOP_AFTER', '-1'))
# Experiment switches (defaults = original behaviour):
# MUON_IMPL : orig | batched | dist
# DEVICE_BS : per-GPU micro-batch in sequences (global batch stays 512; accumulation adjusts)
MUON_IMPL = os.environ.get('MUON_IMPL', 'orig')
# SDPA=cudnn : use the cuDNN attention backend (exact attention; faster on H100 than FlashAttention-2), see _sdpa
SDPA = os.environ.get('SDPA', 'default')
if 'DEVICE_BS' in os.environ:
    args.device_batch_size = int(os.environ['DEVICE_BS'])
if 'NUM_ITERS' in os.environ:
    args.num_iterations = int(os.environ['NUM_ITERS'])
# WARMDOWN_ITERS : length of the final linear LR decay (record default 1450). Stage-2 experiment.
if 'WARMDOWN_ITERS' in os.environ:
    args.warmdown_iters = int(os.environ['WARMDOWN_ITERS'])
# Stage-2 hyperparameter switches (defaults = record #5):
# GLOBAL_BS     : global batch in sequences (default 512)
# ADAM_LR_MULT  : multiply the AdamW (lm_head) learning rate 0.0036
# MUON_LR_MULT  : multiply the Muon learning rate 0.1*0.0036
# MUON_MOMENTUM : Muon momentum (default 0.95)
if 'GLOBAL_BS' in os.environ:
    args.batch_size = int(os.environ['GLOBAL_BS'])
ADAM_LR_MULT = float(os.environ.get('ADAM_LR_MULT', '1'))
MUON_LR_MULT = float(os.environ.get('MUON_LR_MULT', '1'))
MUON_MOMENTUM = float(os.environ.get('MUON_MOMENTUM', '0.95'))
WARMUP_UNTIMED = 10 # steps excluded from timing after (re)start, same as the original script

# set up DDP (distributed data parallel). torchrun sets this env variable
assert torch.cuda.is_available()
dist.init_process_group(backend='nccl')
ddp_rank = int(os.environ['RANK'])
ddp_local_rank = int(os.environ['LOCAL_RANK'])
ddp_world_size = int(os.environ['WORLD_SIZE'])
device = f'cuda:{ddp_local_rank}'
torch.cuda.set_device(device)
print(f"using device: {device}")
master_process = (ddp_rank == 0) # this process will do logging, checkpointing etc.

# convenience variables
B, T = args.device_batch_size, args.sequence_length
# calculate the number of steps to take in the val loop.
assert args.val_tokens % (B * T * ddp_world_size) == 0
val_steps = args.val_tokens // (B * T * ddp_world_size)
# calculate the steps of gradient accumulation required to attain the desired global batch size.
assert args.batch_size % (B * ddp_world_size) == 0
train_accumulation_steps = args.batch_size // (B * ddp_world_size)

# load tokens
train_loader = DistributedDataLoader(args.input_bin, B, T, ddp_rank, ddp_world_size)
val_loader = DistributedDataLoader(args.input_val_bin, B, T, ddp_rank, ddp_world_size)
if master_process:
    print(f"Training DataLoader: total number of tokens: {train_loader.ntok_total} across {len(train_loader.files)} files")
    print(f"Validation DataLoader: total number of tokens: {val_loader.ntok_total} across {len(val_loader.files)} files")
x, y = train_loader.next_batch()

# there are only 50257 unique GPT-2 tokens; we extend to nearest multiple of 128 for efficiency. suggested to me by @Grad62304977.
# this originates from Karpathy's experiments.
num_vocab = 50304
model = GPT(GPTConfig(vocab_size=num_vocab, n_layer=12, n_head=6, n_embd=768))
model = model.cuda()
if hasattr(config, "coordinate_descent_tuning"):
    config.coordinate_descent_tuning = True # suggested by @Chillee
model = torch.compile(model)
# here we wrap model into DDP container
model = DDP(model, device_ids=[ddp_local_rank],
            gradient_as_bucket_view=os.environ.get('DDP_GAV', '0') == '1',
            bucket_cap_mb=int(os.environ.get('DDP_BUCKET_MB', '25')))
raw_model = model.module # always contains the "raw" unwrapped model
ctx = torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16)

# init the optimizer(s)
optimizer1 = torch.optim.AdamW(raw_model.lm_head.parameters(), lr=ADAM_LR_MULT*args.learning_rate, betas=(0.9, 0.95),
                               weight_decay=args.weight_decay, fused=True)
if MUON_IMPL == 'orig':
    optimizer2 = Muon(raw_model.transformer.h.parameters(), lr=0.1*args.learning_rate, momentum=0.95)
else:
    optimizer2 = BatchedMuon(raw_model.transformer.h.parameters(), lr=MUON_LR_MULT*0.1*args.learning_rate, momentum=MUON_MOMENTUM,
                             distributed=(MUON_IMPL == 'dist'), backend_steps=int(os.environ.get('NS_STEPS', '5')))
print0 = print if int(os.environ.get('RANK', 0)) == 0 else (lambda *a, **k: None)
print0(f"[exp] MUON_IMPL={MUON_IMPL} device_batch_size={args.device_batch_size} SDPA={SDPA} "
       f"FAST_LOADER={_FAST_LOADER} LOG_EVERY={LOG_EVERY} FOREACH_MOM={_FOREACH_MOM} SKIP_DIV1={_SKIP_DIV1} "
       f"DDP_GAV={os.environ.get('DDP_GAV', '0')} DDP_BUCKET_MB={os.environ.get('DDP_BUCKET_MB', '25')} "
       f"num_iterations={args.num_iterations} warmdown_iters={args.warmdown_iters} batch_size={args.batch_size} "
       f"ADAM_LR_MULT={ADAM_LR_MULT} MUON_LR_MULT={MUON_LR_MULT} MUON_MOMENTUM={MUON_MOMENTUM}")
optimizers = [optimizer1, optimizer2]
if _UNTIE:
    optimizers.append(torch.optim.AdamW([raw_model.transformer.wte.weight], lr=_EMB_LR, betas=(0.9, 0.95),
                                        weight_decay=0, fused=True))
if _UNET:
    optimizers.append(torch.optim.Adam([raw_model.skip_weights], lr=0.04, betas=(0.9, 0.95), fused=True))
print0(f"[exp] SOFTCAP={_SOFTCAP} UNTIE={_UNTIE} EMB_LR={_EMB_LR} MOM_WARMUP={_MOM_WARMUP} UNET={_UNET}")
# learning rate decay scheduler (linear warmup and warmdown)
def get_lr(it):
    assert it <= args.num_iterations
    # 1) linear warmup for warmup_iters steps
    if it < args.warmup_iters:
        return (it+1) / args.warmup_iters
    # 2) constant lr for a while
    elif it < args.num_iterations - args.warmdown_iters:
        return 1.0
    # 3) linear warmdown
    else:
        decay_ratio = (args.num_iterations - it) / args.warmdown_iters
        if _WD_SHAPE == '1sqrt':
            return 1.0 - (1.0 - decay_ratio) ** 0.5
        if _WD_SHAPE == 'cos':
            return 0.5 * (1.0 - math.cos(math.pi * decay_ratio))
        return decay_ratio
schedulers = [torch.optim.lr_scheduler.LambdaLR(opt, get_lr) for opt in optimizers]
print0(f"[exp] WARMDOWN_SHAPE={_WD_SHAPE} ZLOSS={_ZLOSS} EMA_BETA={_EMA_BETA} EMA_START={_EMA_START}")
_ema_params = list(raw_model.parameters()) if _EMA_BETA > 0 else []
_ema = None  # created at EMA_START (or restored from the checkpoint)

# ---- resume: load checkpoint if one exists ----
ckpt_path = os.path.join(RESUME_DIR, 'ckpt.pt') if RESUME_DIR else ''
resume = None
if ckpt_path and os.path.exists(ckpt_path):
    resume = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model.load_state_dict(resume['model'])
    if resume.get('ema') is not None:
        _ema = [t.to(device) for t in resume['ema']]
    for opt, sd in zip(optimizers, resume['optimizers']):
        opt.load_state_dict(sd)
    for sched, sd in zip(schedulers, resume['schedulers']):
        sched.load_state_dict(sd)
    ls = resume['loaders'][ddp_rank]
    train_loader.current_shard = ls['shard']
    train_loader.tokens = _load_data_shard(train_loader.files[ls['shard']])
    train_loader.current_position = ls['position']
    x, y = ls['x'].to(device), ls['y'].to(device)
    del resume['model'], resume['optimizers'], resume['loaders']
start_step = resume['step'] if resume else 0

# begin logging
if master_process:
    if resume:
        run_id = resume['run_id']
        logdir = 'logs/%s/' % run_id
        logfile = resume['logfile']
    else:
        run_id = str(uuid.uuid4())
        logdir = 'logs/%s/' % run_id
        logfile = os.path.join(RESUME_DIR, 'log.txt') if RESUME_DIR else 'logs/%s.txt' % run_id
    os.makedirs(logdir, exist_ok=True)
if master_process and resume:
    msg = (f"[resume] continuing from step {start_step}, saved train_time:{resume['training_time_ms']:.0f}ms; "
           f"the first {WARMUP_UNTIMED} steps after resume are not timed and are counted at the saved step_avg")
    print(msg)
    with open(logfile, "a") as f:
        f.write(msg + '\n')
if master_process and not resume:
    # create the log file
    with open(logfile, "w") as f:
        # begin the log by printing this file (the Python code)
        f.write('='*100 + '\n')
        f.write(code)
        f.write('='*100 + '\n')
        # log information about the hardware/software environment this is running on
        # and print the full `nvidia-smi` to file
        f.write(f"Running pytorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}\nnvidia-smi:\n")
        import subprocess
        result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        f.write(f'{result.stdout}\n')
        f.write('='*100 + '\n')

training_time_ms = resume['training_time_ms'] if resume else 0 # (display only until the post-resume reset)
# start the clock
torch.cuda.synchronize()
t0 = time.time()
# begin training
if not resume:
    train_loader.reset()
for step in range(start_step, args.num_iterations + 1):
    last_step = (step == args.num_iterations)
    # This effectively ignores timing first 10 steps, which are slower for weird reasons.
    # Alternately, and slightly more correctly in terms of benchmarking, we could do 10
    # steps with dummy data first, and then re-initialize the model and reset the loader.
    if step == 10 and not resume:
        training_time_ms = 0
        t0 = time.time()
    if resume and step == start_step + WARMUP_UNTIMED:
        # after a resume, the first steps recompile; do not time them, and instead
        # count them at the step_avg measured before the interruption
        saved_ms = resume['training_time_ms']
        saved_avg = saved_ms / max(start_step - 10, 1)
        training_time_ms = saved_ms + WARMUP_UNTIMED * saved_avg
        t0 = time.time()
    timed_steps = float('nan') if step <= 11 else (step - 10) + 1 # <= 11 to avoid bug in val

    # once in a while evaluate the validation dataset
    if (last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0)):
        # stop the clock
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.time() - t0)
        if last_step and _ema is not None:
            with torch.no_grad():
                torch._foreach_copy_(_ema_params, _ema)  # evaluate the averaged weights
        # run validation batches
        model.eval()
        val_loader.reset()
        val_loss = 0.0
        for _ in range(val_steps):
            x_val, y_val = val_loader.next_batch()
            with ctx: # of course, we'd like to use no_grad() here too, but that creates a torch.compile error for some reason
                _, loss = model(x_val, y_val, return_logits=False)
                val_loss += loss.detach()
                del loss
        dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
        val_loss /= val_steps
        # log val loss to console and to logfile
        if master_process:
            print(f'step:{step}/{args.num_iterations} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/(timed_steps-1):.2f}ms')
            with open(logfile, "a") as f:
                f.write(f'step:{step}/{args.num_iterations} val_loss:{val_loss:.4f} train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms/(timed_steps-1):.2f}ms\n')
        if _NORM_LOG and master_process:
            _gpt = getattr(raw_model, '_orig_mod', raw_model)
            val_loader.reset()
            _xv, _ = val_loader.next_batch()
            with ctx:
                _line = _norm_record(_gpt, _xv[:16], step)
            with open(os.path.splitext(logfile)[0] + '_norms.jsonl', 'a') as f:
                f.write(_line + '\n')
        # start the clock again
        torch.cuda.synchronize()
        t0 = time.time()

    if master_process and (last_step or (args.save_every > 0 and step % args.save_every == 0)):
        # stop the clock
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.time() - t0)
        # save the state of the training process
        log = dict(step=step, code=code, model=raw_model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers])
        torch.save(log, 'logs/%s/state_step%06d.pt' % (run_id, step))
        # start the clock again
        torch.cuda.synchronize()
        t0 = time.time()

    # ---- resume checkpoint (clock paused). Not at start_step itself, nor during
    # the untimed steps right after a resume, so training_time_ms is well defined.
    if (RESUME_DIR and CKPT_EVERY > 0 and not last_step and step % CKPT_EVERY == 0
            and step > max(10, start_step) and (not resume or step >= start_step + WARMUP_UNTIMED)):
        torch.cuda.synchronize()
        training_time_ms += 1000 * (time.time() - t0)
        loader_state = dict(shard=train_loader.current_shard, position=train_loader.current_position,
                            x=x.cpu(), y=y.cpu())
        gathered = [None] * ddp_world_size
        dist.all_gather_object(gathered, loader_state)
        if master_process:
            state = dict(step=step, training_time_ms=training_time_ms, run_id=run_id, logfile=logfile,
                         model=raw_model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers],
                         schedulers=[s.state_dict() for s in schedulers], loaders=gathered,
                         ema=[t.cpu() for t in _ema] if _ema is not None else None)
            torch.save(state, ckpt_path + '.tmp')
            os.replace(ckpt_path + '.tmp', ckpt_path) # atomic: never leaves a half-written ckpt
            with open(logfile, "a") as f:
                f.write(f'[ckpt] saved at step {step} train_time:{training_time_ms:.0f}ms\n')
        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.time()

    # bit confusing: we want to make sure to eval on 0th iteration
    # but also after the very last iteration. so we loop for step <= num_iterations
    # instead of just < num_iterations (one extra due to <=), only to do
    # the validation/sampling one last time, and then we break right here as we're done.
    if last_step:
        break

    # --------------- TRAINING SECTION BEGIN -----------------
    model.train()
    for i in range(1, train_accumulation_steps+1):
        # forward pass
        with ctx:
            if step < _BS_WARMUP:
                # own idea: batch-size warm-up -- the first steps use half of each micro-batch (half the cost)
                _, loss = model(x[:x.size(0) // 2], y[:y.size(0) // 2], return_logits=False)
            else:
                _, loss = model(x, y, return_logits=False)
            train_loss = loss.detach()
        # advance the dataset for the next batch
        x, y = train_loader.next_batch()
        # backward pass
        if i < train_accumulation_steps:
            with model.no_sync(): # there's no need to sync gradients every accumulation step
                loss.backward()
        else:
            loss.backward() # just sync on the last step
    if train_accumulation_steps > 1 or not _SKIP_DIV1:  # dividing by 1 is a no-op (72 tiny kernels)
        for p in model.parameters():
            p.grad /= train_accumulation_steps
    # Stage-2: Muon momentum warmup 0.85 -> MUON_MOMENTUM over MOM_WARMUP steps (idea from later records)
    if _MOM_WARMUP > 0:
        _f = min(step / _MOM_WARMUP, 1.0)
        for _g in optimizer2.param_groups:
            _g['momentum'] = (1 - _f) * 0.85 + _f * MUON_MOMENTUM
    # step the optimizers and schedulers
    for opt, sched in zip(optimizers, schedulers):
        opt.step()
        sched.step()
    if _EMA_BETA > 0 and step + 1 >= _EMA_START:
        with torch.no_grad():
            if _ema is None:
                _ema = [p.detach().clone() for p in _ema_params]
            else:
                torch._foreach_lerp_(_ema, [p.detach() for p in _ema_params], 1.0 - _EMA_BETA)
    # null the gradients
    model.zero_grad(set_to_none=True)
    # --------------- TRAINING SECTION END -------------------
    # everything that follows now is just diagnostics, prints, logging, etc.

    #dist.all_reduce(train_loss, op=dist.ReduceOp.AVG) # all-reducing the training loss would be more correct in terms of logging, but slower
    if master_process and ((step + 1) % LOG_EVERY == 0 or step + 1 == args.num_iterations):
        approx_time = training_time_ms + 1000 * (time.time() - t0)
        print(f"step:{step+1}/{args.num_iterations} train_loss:{train_loss.item():.4f} train_time:{approx_time:.0f}ms step_avg:{approx_time/timed_steps:.2f}ms")
        with open(logfile, "a") as f:
            f.write(f"step:{step+1}/{args.num_iterations} train_loss:{train_loss.item():.4f} train_time:{approx_time:.0f}ms step_avg:{approx_time/timed_steps:.2f}ms\n")

    if STOP_AFTER >= 0 and step + 1 >= STOP_AFTER:
        torch.cuda.synchronize()
        if master_process:
            synced = training_time_ms + 1000 * (time.time() - t0)
            print(f"[timing] step {step+1} synced_train_time:{synced:.0f}ms synced_step_avg:{synced/(step+1-10):.2f}ms")
            print(f"[test] simulated preemption after step {step+1}")
        dist.destroy_process_group()
        sys.exit(0)

if master_process:
    print(f"peak memory consumption: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")
    if RESUME_DIR:
        open(os.path.join(RESUME_DIR, 'DONE'), 'w').close()

# -------------------------------------------------------------------------
# clean up nice
dist.destroy_process_group()
