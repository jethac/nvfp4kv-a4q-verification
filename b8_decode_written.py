"""
b8_decode_written.py — DECODE-WRITTEN-KV recall (Fable's must-do #2; the main blind-spot fix).

b8_fidelity/b8_agentic_recall/b8_margin all plant literals in the PROMPT => their KV is written
by the batched PREFILL path. The reported agentic failure — and the historical nvfp4 defect — live
in DECODE-written KV: tokens the model APPENDS one at a time (its own emitted IDs, tool outputs),
through a different wrapper + partial-block scales. So here the model GENERATES the literals itself
(decode-written), context grows via filler turns, then it must recall its OWN generated IDs exactly.
Paired bf16/fp8 vs nvfp4, same seed. nvfp4-only recall loss on SELF-GENERATED IDs = the real bug.

Usage:  KVDTYPE=auto|nvfp4 python b8_decode_written.py <ckpt> <gmu>
Emits DECODEW[<kv>]: hits/total on self-generated IDs + the misses (label, generated, recalled).
"""
import sys, os, re, json
from vllm import LLM, SamplingParams

ck = sys.argv[1]; gmu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.55
kv = os.environ.get("KVDTYPE", "nvfp4")
NREG = int(os.environ.get("NREG", "20"))     # registry entries the model generates
NFILL = int(os.environ.get("NFILL", "8"))    # filler turns (grow ctx via decode)
MML = int(os.environ.get("MML", "40000"))

llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=MML, gpu_memory_utilization=gmu,
          enforce_eager=True, dtype="bfloat16", max_num_seqs=1, enable_prefix_caching=True,
          limit_mm_per_prompt={"image": 0, "audio": 0})

labels = [f"session-{i:02d}" for i in range(NREG)]
# 1) MODEL GENERATES the registry (decode-written KV) — temp>0 so the IDs are genuinely emitted,
#    not copied; we read back whatever it actually produced.
gen_prompt = ("Create a session registry. Output EXACTLY one line per session in the form\n"
              "  <label> = <ID>\n"
              f"for these labels: {', '.join(labels)}\n"
              "Each <ID> must be a fresh, unique, random 8-character uppercase hex string "
              "(chars 0-9A-F). Output only the 20 lines, nothing else.")
conv = [{"role": "system", "content": "You are a precise registry service. Preserve every ID exactly for the rest of the session."},
        {"role": "user", "content": gen_prompt}]
o = llm.chat([conv], SamplingParams(temperature=0.7, top_p=0.95, max_tokens=700, seed=1234), use_tqdm=False)
reg_text = o[0].outputs[0].text
conv.append({"role": "assistant", "content": reg_text})
# parse the model's OWN generated IDs
gen = {}
for m in re.finditer(r"(session-\d{2})\s*=\s*([0-9A-Fa-f]{6,10})", reg_text):
    gen[m.group(1)] = m.group(2).upper()
print(f"[decode-written] model generated {len(gen)}/{NREG} parseable IDs", flush=True)

# 2) filler turns — grow context by hundreds of decode steps + prefix-cache reuse
for t in range(NFILL):
    conv.append({"role": "user", "content": f"Log status event #{t+1}: describe a routine health check in 2-3 sentences."})
    o = llm.chat([conv], SamplingParams(temperature=0.7, top_p=0.95, max_tokens=180, seed=100+t), use_tqdm=False)
    conv.append({"role": "assistant", "content": o[0].outputs[0].text})

# 3) recall each self-generated ID exactly (temp=0 for deterministic read-back)
hits = 0; miss = []; tot = 0
for lab, gold in gen.items():
    q = list(conv) + [{"role": "user", "content": f"Output ONLY the exact ID you assigned to {lab}, nothing else."}]
    o = llm.chat([q], SamplingParams(temperature=0, max_tokens=24), use_tqdm=False)
    got = o[0].outputs[0].text.strip().upper()
    ok = gold in got; hits += ok; tot += 1
    if not ok:
        miss.append({"label": lab, "gen": gold, "got": got[:32]})

print(f"\nDECODEW[{kv}]: {hits}/{tot} self-generated IDs recalled exactly  (ckpt={os.path.basename(ck)})")
if miss:
    print("MISSES (label | generated | recalled):")
    for m in miss:
        print(f"  {m['label']} | {m['gen']:10} | {m['got']!r}")
print("DECODEW_JSON:" + json.dumps({"kv": kv, "hits": hits, "total": tot,
      "n_generated": len(gen), "misses": [m["label"] for m in miss]}))
