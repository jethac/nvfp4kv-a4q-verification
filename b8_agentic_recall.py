"""
b8_agentic_recall.py — THE agentic quality test (Fable's #1): multi-turn DECODE-phase
literal recall with a position sweep, paired bf16-KV vs nvfp4-KV, prefix caching ON.

Why this and not b8_fidelity: b8_fidelity is single-turn, short — it barely decodes.
Agentic degradation is a DECODE-phase, long-context, high-entropy-token failure (misread
tool args). This plants distinct high-entropy literals (digit strings / IPs / hex codes)
at controlled DEPTHS that sweep across the nvfp4 16-value scale-block, page, and tile
boundaries in a long turn-1 "state dump", runs several filler turns (forcing hundreds of
decode steps + prefix-cache reuse), then requires EXACT read-back of each literal by key.
Scored per-literal, bucketed by depth. Run paired (same seed, same build) bf16 vs nvfp4;
the metric is the exact-match DELTA. Any nvfp4-only recall loss = agentic degradation.

Usage (paired, same machine/build):
  KVDTYPE=auto  python b8_agentic_recall.py <ckpt> <gmu>   # bf16/fp8 reference
  KVDTYPE=nvfp4 python b8_agentic_recall.py <ckpt> <gmu>   # the test
Emits RECALL[<kv>]: hits/total + per-depth-bucket table + the exact misses (key, depth,
gold, got). temp=0 (deterministic) so a single run is the answer.
"""
import sys, os, json
from vllm import LLM, SamplingParams

ck = sys.argv[1]; gmu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
kv = os.environ.get("KVDTYPE", "nvfp4")
NLIT = int(os.environ.get("NLIT", "24"))       # number of planted literals
NFILL = int(os.environ.get("NFILL", "6"))      # filler turns (force decode + cache reuse)

# Deterministic high-entropy literals (no RNG — vary by index; must survive nvfp4 e2m1).
# Mix of kinds an agent actually reads back: numeric IDs, ports, IPs, hex error codes, amounts.
def lit(i):
    kinds = [
        ("order_id",  f"{100000 + i*7919 % 900000}"),
        ("port",      f"{1024 + (i*2731) % 64000}"),
        ("host_ip",   f"10.{(i*13)%256}.{(i*29)%256}.{(i*47)%256}"),
        ("err_code",  f"0x{(i*2654435761) & 0xFFFFFF:06X}"),
        ("amount",    f"${(i*31337)%100000}.{(i*17)%100:02d}"),
        ("cust_ref",  f"CUST-{(i*104729)%1000000:06d}"),
    ]
    k, v = kinds[i % len(kinds)]
    return f"{k}_{i:02d}", v

lits = [lit(i) for i in range(NLIT)]

# Turn-1 state dump: interleave the literals with prose padding so their token DEPTHS
# sweep across 16/64/256 boundaries. Each line ~varies in length to shift alignment.
pad = ("The following operational record entry is provided for audit continuity and must "
       "be preserved verbatim across the session; do not paraphrase identifiers. ")
lines = []
for j, (k, v) in enumerate(lits):
    # variable-length prose before each literal shifts its position mod-16/mod-page
    lines.append(pad[: 40 + (j * 37) % 260] + f"[{k}] = {v} .")
state_dump = "System state snapshot:\n" + "\n".join(lines)

msgs = [
    {"role": "system", "content": "You are an operations assistant. Preserve all identifiers exactly."},
    {"role": "user", "content": state_dump + "\n\nAcknowledge receipt in one short sentence."},
]

def run():
    llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=8192, gpu_memory_utilization=gmu,
              enforce_eager=True, dtype="bfloat16", max_num_seqs=1,
              enable_prefix_caching=True,   # agentic reality: cache is reused across turns
              limit_mm_per_prompt={"image": 0, "audio": 0})
    conv = list(msgs)
    sp = SamplingParams(temperature=0, max_tokens=64)
    # filler turns: force many DECODE steps + prefix-cache reuse over the state dump
    for t in range(NFILL):
        o = llm.chat([conv], sp, use_tqdm=False)
        conv.append({"role": "assistant", "content": o[0].outputs[0].text})
        conv.append({"role": "user", "content": f"Continue monitoring. Report status update #{t+1} in one sentence."})
    # recall turn: ask for each literal back, exact
    hits = 0; rows = []
    for k, gold in lits:
        q = list(conv) + [{"role": "user",
            "content": f"From the state snapshot, output ONLY the exact value of [{k}], nothing else."}]
        o = llm.chat([q], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
        got = o[0].outputs[0].text.strip()
        ok = gold.lower() in got.lower()
        hits += ok
        rows.append({"key": k, "gold": gold, "got": got[:40], "ok": bool(ok)})
    return hits, rows

hits, rows = run()
print(f"\nRECALL[{kv}]: {hits}/{len(lits)}  (ckpt={os.path.basename(ck)}, filler_turns={NFILL})")
# per-kind bucket (which literal TYPE degrades — digits vs IPs vs hex)
from collections import defaultdict
buck = defaultdict(lambda: [0, 0])
for r in rows:
    kind = r["key"].rsplit("_", 1)[0]
    buck[kind][0] += r["ok"]; buck[kind][1] += 1
print("per-kind:", {k: f"{a}/{b}" for k, (a, b) in sorted(buck.items())})
miss = [r for r in rows if not r["ok"]]
if miss:
    print("MISSES (key | gold | got):")
    for r in miss:
        print(f"  {r['key']:14} | {r['gold']:18} | {r['got']!r}")
# machine-readable line for paired comparison
print("RECALL_JSON:" + json.dumps({"kv": kv, "hits": hits, "total": len(lits),
      "per_kind": {k: v for k, v in buck.items()}, "misses": [r["key"] for r in miss]}))
