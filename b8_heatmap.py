"""
b8_heatmap.py — the plot that ends the "format vs wiring" argument (Fable).

Consumes out_A.json (bf16/fp8 KV) + out_B.json (nvfp4 KV) from b8_logprob_divergence.py
(per-position conditional logprobs on a fixed trace) and buckets the per-position
divergence |Δ actual-logprob| by (position mod 16) — the nvfp4 scale-block stride — and by
(position mod page_size). Interpretation:
  * FLAT across mod-16 residues  => a genuine 4-bit PRECISION FLOOR (every position equally
    noisier). Acceptable/expected format cost.
  * PERIODIC spike at particular residues => a WIRING / SF-stride bug (the miswired index
    walks off every 16 values). Not the format — a plumbing bug to fix.
This is the deterministic discriminator between "nvfp4 is lossy" (fine) and "we miswired
the scale factors" (bug), which is the exact confusion that masqueraded all campaign.

Usage:  python b8_heatmap.py out_A.json out_B.json [page_size=16]
"""
import sys, json, math
A = json.load(open(sys.argv[1]))["rows"]; B = json.load(open(sys.argv[2]))["rows"]
PAGE = int(sys.argv[3]) if len(sys.argv) > 3 else 16
a = {r["pos"]: r for r in A}; b = {r["pos"]: r for r in B}
common = sorted(set(a) & set(b))

def dlp(p):
    return abs(a[p]["actual_logprob"] - b[p]["actual_logprob"])

# bucket by position mod 16 (scale-block stride)
def bucketed(mod):
    buck = {i: [] for i in range(mod)}
    for p in common:
        buck[p % mod].append(dlp(p))
    return {i: (sum(v)/len(v) if v else 0.0, len(v)) for i, v in buck.items()}

b16 = bucketed(16)
overall = sum(dlp(p) for p in common) / max(len(common), 1)
print(f"n={len(common)} positions | overall mean|Δlp| = {overall:.4f}")
print("\nmean|Δlp| by (position mod 16)  [nvfp4 scale-block residue]:")
mx = max(v for v, _ in b16.values()) or 1.0
for i in range(16):
    v, n = b16[i]
    bar = "#" * int(40 * v / mx)
    print(f"  r{i:2d} | {v:7.4f} | {bar}")
vals = [v for v, _ in b16.values()]
mean_r = sum(vals)/len(vals); peak = max(vals); trough = min(vals)
ratio = peak / (trough + 1e-9)
# verdict: periodic if peak-to-trough ratio across residues is large
print(f"\nresidue mean={mean_r:.4f}  peak={peak:.4f}  trough={trough:.4f}  peak/trough={ratio:.2f}")
if ratio >= 2.0:
    print("VERDICT: PERIODIC (peak/trough >= 2) => WIRING / SF-stride bug, NOT the format. "
          f"Spike residues: {[i for i in range(16) if b16[i][0] >= 0.7*peak]}")
else:
    print("VERDICT: FLAT (peak/trough < 2) => genuine 4-bit precision floor, uniform across "
          "scale-block positions. Not a wiring bug.")
print("HEATMAP_JSON:" + json.dumps({"overall": overall, "by_mod16": {i: b16[i][0] for i in range(16)},
      "peak_over_trough": ratio, "verdict": "periodic-wiring" if ratio >= 2.0 else "flat-floor"}))
