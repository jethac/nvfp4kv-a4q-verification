#!/usr/bin/env python3
# Triage the A-vs-B divergence: alignment, per-quartile drift, and whether B's
# predicted tokens are sane (real compounding) or garbage (masquerade).
import json, glob, sys
A = json.load(open("out_A.json"))["rows"]
B = json.load(open("out_B.json"))["rows"]
a = {r["pos"]: r for r in A}; b = {r["pos"]: r for r in B}
common = sorted(set(a) & set(b))
mis = sum(1 for p in common if a[p]["tid"] != b[p]["tid"])
print("positions:", len(common), "| tid MISALIGNMENTS:", mis, "(must be 0)")
q = max(len(common) // 4, 1)
def md(lo, hi):
    ds = [abs(a[p]["actual_logprob"] - b[p]["actual_logprob"]) for p in common[lo:hi]
          if a[p]["actual_logprob"] is not None and b[p]["actual_logprob"] is not None]
    return round(sum(ds) / len(ds), 3) if ds else 0.0
print("mean|delta actual-logprob| by quartile:", [md(i*q, (i+1)*q) for i in range(4)])
tok = None
try:
    from transformers import AutoTokenizer
    ck = json.load(open("out_A.json")).get("ckpt")
    tok = AutoTokenizer.from_pretrained(ck)
except Exception as e:
    print("no tokenizer:", e)
def dec(x): return tok.decode([x]) if tok else x
def topdec(xs): return [(dec(t), round(lp, 2)) for t, lp in xs[:5]]
for p in [common[len(common)//3], common[len(common)//2], common[-30]]:
    print(f"\npos {p}  actual={dec(a[p]['tid'])!r}")
    print("  A top:", topdec(a[p]["top"]))
    print("  B top:", topdec(b[p]["top"]))
