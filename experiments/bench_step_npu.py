"""Single-die step-time breakdown on Ascend 910C (exact counterpart to bench_breakdown.py on H100).
Per-die workload of 4x Ascend 910C (8 dies) = 64 sequences/die (MB=32 x ACCUM=2 or MB=64 x ACCUM=1).
Measures fwdbwd, adam, muon, and total step_wall cleanly using torch.npu.Event.
"""
import os
import sys
import time
import glob
import math
import numpy as np
import torch
import torch_npu
from torch import nn
import torch.nn.functional as F

os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
torch.npu.set_device("npu:0")
torch.empty(1, device="npu", requires_grad=True).backward()

# Load model/optimizer defs from train_gpt2_npu.py (everything before "# Main")
import types
with open(os.path.join(os.path.dirname(__file__), "train_gpt2_npu.py")) as f:
    src = f.read()
src = src[:src.index("# Main\n")]
src = src.replace('with open(sys.argv[0]) as f:\n    code = f.read()  # read the code of this file ASAP, for logging', 'code = ""')
mod = types.ModuleType("npu_defs")
mod.__file__ = __file__
sys.modules["npu_defs"] = mod
exec(compile(src, "npu_defs", "exec"), mod.__dict__)
ns = mod.__dict__

GPT, GPTConfig = ns["GPT"], ns["GPTConfig"]
Muon, BatchedMuon = ns["Muon"], ns["BatchedMuon"]

MB = int(os.environ.get("MB", "32"))
ACCUM = int(os.environ.get("ACCUM", "2"))
STEPS = int(os.environ.get("STEPS", "20"))
MUON_IMPL = os.environ.get("MUON_IMPL", "orig")
NPU_ADAM = os.environ.get("NPU_ADAM", "0") == "1"
ITEM = os.environ.get("ITEM", "1") == "1"
T = 1024

tok = np.memmap(sorted(glob.glob("data/fineweb10B/fineweb_train_*.bin"))[0], dtype=np.uint16, mode="r", offset=1024)
pos = 0
def batch():
    global pos
    buf = torch.tensor(tok[pos:pos + MB * T + 1].astype(np.int32), dtype=torch.long)
    pos += MB * T
    return buf[:-1].view(MB, T).npu(), buf[1:].view(MB, T).npu()

model = GPT(GPTConfig(vocab_size=50304, n_layer=12, n_head=6, n_embd=768)).npu()
ctx = torch.amp.autocast(device_type="npu", dtype=torch.bfloat16)
if NPU_ADAM:
    opt1 = torch_npu.optim.NpuFusedAdamW(model.lm_head.parameters(), lr=0.0036, betas=(0.9, 0.95))
else:
    opt1 = torch.optim.AdamW(model.lm_head.parameters(), lr=0.0036, betas=(0.9, 0.95), fused=False)
if MUON_IMPL == "orig":
    opt2 = Muon(model.transformer.h.parameters(), lr=0.00036, momentum=0.95)
else:
    opt2 = BatchedMuon(model.transformer.h.parameters(), lr=0.00036, momentum=0.95, distributed=False)

ev = lambda: torch.npu.Event(enable_timing=True)
acc = {"fwdbwd": 0.0, "adam": 0.0, "muon": 0.0, "step_wall": 0.0}
x, y = batch()
torch.npu.reset_peak_memory_stats()
for s in range(STEPS + 6):
    torch.npu.synchronize()
    w0 = time.perf_counter()
    e0, e1, e2, e3 = ev(), ev(), ev(), ev()
    e0.record()
    for _ in range(ACCUM):
        with ctx:
            _, loss = model(x, y, return_logits=False)
        x, y = batch()
        loss.backward()
    if ACCUM > 1:
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= ACCUM
    e1.record()
    opt1.step()
    e2.record()
    opt2.step()
    e3.record()
    model.zero_grad(set_to_none=True)
    if ITEM:
        _ = loss.item()
    torch.npu.synchronize()
    if s >= 6:
        acc["fwdbwd"] += e0.elapsed_time(e1)
        acc["adam"] += e1.elapsed_time(e2)
        acc["muon"] += e2.elapsed_time(e3)
        acc["step_wall"] += 1000.0 * (time.perf_counter() - w0)

peak = torch.npu.max_memory_allocated() / (1024 ** 3)
print(
    f"MB={MB} ACCUM={ACCUM} MUON={MUON_IMPL} NPU_ADAM={int(NPU_ADAM)} "
    f"NPU_ATTN={os.environ.get('NPU_ATTN','0')} NPU_NORM={os.environ.get('NPU_NORM','0')} "
    f"NPU_ROPE={os.environ.get('NPU_ROPE','0')} NPU_RELU2={os.environ.get('NPU_RELU2','0')} "
    f"NPU_CE={os.environ.get('NPU_CE','0')} FUSE_QKV={os.environ.get('FUSE_QKV','0')} "
    f"SOFTCAP={os.environ.get('SOFTCAP','0')} CAP_BF16={os.environ.get('CAP_BF16','0')} "
    f"peak={peak:.2f}GiB"
)
for k, v in acc.items():
    print(f"  {k:10s} {v / STEPS:8.2f} ms/step")
