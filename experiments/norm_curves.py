"""Turn *_norms.jsonl files (written with NORM_LOG=1) into pgfplots coordinate lists.

Usage: python3 norm_curves.py <dir with one sub-folder per run, each containing log_norms.jsonl>
Prints, per run and quantity, a line "%<run> <quantity>" followed by "(step,value) ..." where the value is
the mean over the 12 layers. Quantities: Frobenius norm of each matrix type, RMS of attention/MLP branch output.
"""
import json, os, sys

KEYS = ['attn.c_q', 'attn.c_k', 'attn.c_v', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj', 'attn_out', 'mlp_out', 'resid']

def load(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r['step']] = r  # a resumed run may repeat steps; keep the last record
    return [recs[s] for s in sorted(recs)]

root = sys.argv[1]
for run in sorted(os.listdir(root)):
    f = os.path.join(root, run, 'log_norms.jsonl')
    if not os.path.exists(f):
        continue
    recs = load(f)
    for k in KEYS:
        pts = ' '.join(f"({r['step']},{sum(r[k]) / len(r[k]):.4f})" for r in recs)
        print(f'%{run} {k}')
        print(pts)
