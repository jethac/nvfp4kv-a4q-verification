"""
b8_multiturn_sample.py — the SHARPEST disproof (Fable Q4): sampled multi-turn generate-then-recall.

Hits all five reported ingredients at once: long-context + temp-1.0 ACTUAL sampling + decode-written
IDs + multi-turn compounding + tool-call validity. K trajectories run BATCHED (each turn submits K
prompts, advances all K) for GPU efficiency. Per arm (KVDTYPE): fp8 vs nvfp4, same per-trajectory
seeds. Metric = RATE of failure (not token-paired, which is meaningless at temp>0): self-generated-ID
recall exact-match rate + tool-call JSON validity rate, by context depth. nvfp4 rate < fp8 rate at
depth => degradation. Compare the two arms' rates (McNemar on per-item outcomes offline).

Usage:  KVDTYPE=auto|nvfp4 K=30 python b8_multiturn_sample.py <ckpt> <gmu>
Emits MTS[<kv>]: recall_rate, toolcall_valid_rate, per-depth table + MTS_JSON for paired compare.
"""
import sys, os, re, json
from vllm import LLM, SamplingParams

ck = sys.argv[1]; gmu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.55
kv = os.environ.get("KVDTYPE", "nvfp4")
K = int(os.environ.get("K", "30"))          # paired trajectories
NREG = int(os.environ.get("NREG", "12"))    # IDs each trajectory generates per registry turn
NROUND = int(os.environ.get("NROUND", "6")) # recall rounds (each grows context)
MML = int(os.environ.get("MML", "64000"))

llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=MML, gpu_memory_utilization=gmu,
          enforce_eager=True, dtype="bfloat16", max_num_seqs=K, enable_prefix_caching=True,
          limit_mm_per_prompt={"image": 0, "audio": 0})

SYS = {"role": "system", "content": "You are an ops agent. Preserve every ID you emit EXACTLY. When asked for a tool call, output only a single JSON object."}
convs = [[dict(SYS)] for _ in range(K)]
gen = [dict() for _ in range(K)]            # per-traj: label -> its generated ID

def batched(prompt_add, sp_list):
    reqs = []
    for i in range(K):
        convs[i].append(prompt_add(i))
        reqs.append(convs[i])
    outs = llm.chat(reqs, sp_list, use_tqdm=False)
    for i in range(K):
        convs[i].append({"role": "assistant", "content": outs[i].outputs[0].text})
    return [outs[i].outputs[0].text for i in range(K)]

# round 0: each trajectory GENERATES a registry (decode-written IDs), different seed per traj
labels0 = [f"svc-{j:02d}" for j in range(NREG)]
def gen_prompt(i):
    return {"role": "user", "content":
            "Assign a fresh unique random 8-char uppercase-hex ID to each of: "
            + ", ".join(labels0) + ". Output one 'label = ID' line each, nothing else."}
texts = batched(gen_prompt, [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=500, seed=7000+i) for i in range(K)])
for i, t in enumerate(texts):
    for m in re.finditer(r"(svc-\d{2})\s*=\s*([0-9A-Fa-f]{6,10})", t):
        gen[i][m.group(1)] = m.group(2).upper()

recall_hits = [0, 0]; tool_ok = [0, 0]; per_depth = {}
import random
for rnd in range(NROUND):
    # filler turn to grow context (decode)
    batched(lambda i: {"role": "user", "content": f"Summarize subsystem #{rnd} health in 3 sentences."},
            [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=160, seed=8000+rnd*K+i) for i in range(K)])
    # recall + tool-call turn: pick a label each traj actually generated, ask for exact recall AND a tool call using it
    picks = []
    def recall_prompt(i):
        ks = list(gen[i].keys())
        lab = ks[(rnd*7 + i) % len(ks)] if ks else "svc-00"
        picks.append((i, lab, gen[i].get(lab, "")))
        return {"role": "user", "content":
                f"Output a JSON tool call restart_service(name, token) where name=\"{lab}\" and "
                f"token is the EXACT ID you assigned to {lab}."}
    outs = batched(recall_prompt, [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=90, seed=9000+rnd*K+i) for i in range(K)])
    depth_bucket = (rnd + 1)
    per_depth.setdefault(depth_bucket, [0, 0, 0])  # [recall_hit, tool_valid, n]
    for (i, lab, gold), out in zip(picks, outs):
        if not gold:
            continue
        per_depth[depth_bucket][2] += 1
        # tool-call JSON validity
        valid = False
        try:
            j = re.search(r"\{.*\}", out, re.S)
            valid = bool(j) and isinstance(json.loads(j.group(0)), dict)
        except Exception:
            valid = False
        tool_ok[0 if kv == "auto" else 1] += valid; per_depth[depth_bucket][1] += valid
        # exact recall of the self-generated ID
        hit = gold in out.upper()
        recall_hits[0 if kv == "auto" else 1] += hit; per_depth[depth_bucket][0] += hit

idx = 0 if kv == "auto" else 1
ntot = sum(v[2] for v in per_depth.values()) or 1
rr = recall_hits[idx] / ntot; tv = tool_ok[idx] / ntot
print(f"\nMTS[{kv}]: recall_rate={rr:.3f} toolcall_valid_rate={tv:.3f}  (K={K}, rounds={NROUND}, ntot={ntot})")
print("per-depth (round | recall_hit/n | tool_valid/n):")
for d in sorted(per_depth):
    h, tvd, n = per_depth[d]
    print(f"  r{d} | {h}/{n} | {tvd}/{n}")
print("MTS_JSON:" + json.dumps({"kv": kv, "recall_rate": rr, "tool_valid_rate": tv, "ntot": ntot,
      "per_depth": {str(d): per_depth[d] for d in per_depth}}))
