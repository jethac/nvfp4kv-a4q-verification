#!/usr/bin/env python3
"""B8 — logprob-divergence-vs-position: the H2/H3 crux of the agentic-hardening matrix.

Teacher-forces ONE fixed long multi-turn tool-calling trace through an arm (a KV
config) and records, per token position, the conditional logprob of the actual
token + the top-K distribution. Run once per arm; the compare step then plots
divergence-vs-position between arms.

  Arm A: kv_cache_dtype=auto (bf16 KV)      -> reference
  Arm B: kv_cache_dtype=nvfp4, A4Q OFF      -> NVFP4-KV foundation alone (#46329) [subkleo]
  Arm C: kv_cache_dtype=nvfp4, A4Q ON       -> + 4-bit-Q (A4Q) [ares]   (delta over B)
  diagnostics: k8v4 (fp8-K/nvfp4-V), B-uncal (uncalibrated scales)

WHY divergence-vs-position: subkleo's signature is "divergence adds up with ctx,
worse at higher temp." If the NVFP4-KV foundation has irreducible per-token error
that COMPOUNDS autoregressively, Arm B's per-position divergence from Arm A GROWS
with position. If A4Q's 4-bit Q adds on top, Arm C > Arm B. If nothing grows,
subkleo's report is a serving-side masquerade / confound (H1/H4), not the format.

Usage (one arm at a time, on the Spark):
  ARM=A CKPT=<bf16-or-nvfp4-ckpt> KVDTYPE=auto  python b8_logprob_divergence.py trace.json out_A.json
  ARM=B CKPT=<nvfp4-ckpt>        KVDTYPE=nvfp4  python b8_logprob_divergence.py trace.json out_B.json
  ARM=C CKPT=<nvfp4-ckpt> KVDTYPE=nvfp4 A4Q=1   python b8_logprob_divergence.py trace.json out_C.json
Then:  python b8_logprob_divergence.py --compare out_A.json out_B.json out_C.json

The A4Q toggle and any calibrated-KV-scale loading are threaded via env (set by
the caller) so this harness stays agnostic to the exact serve knobs — CONFIRM
those against the campaign's serve before trusting a divergence signal (a wrong
scale would masquerade as H2).
"""
import sys, os, json, math

def run_arm(trace_path, out_path):
    from vllm import LLM, SamplingParams
    msgs = json.load(open(trace_path))["messages"]
    ck = os.environ["CKPT"]
    kv = os.environ.get("KVDTYPE", "auto")
    topk = int(os.environ.get("TOPK", "20"))
    llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=8192,
              gpu_memory_utilization=float(os.environ.get("GMU", "0.85")),
              enforce_eager=True, dtype="bfloat16",
              max_num_seqs=1, limit_mm_per_prompt={"image": 0, "audio": 0})
    # render the full multi-turn trace to one token sequence, then teacher-force
    # it and read prompt_logprobs (the conditional logprob at every position).
    tok = llm.get_tokenizer()
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    sp = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=topk)
    out = llm.generate([prompt], sp, use_tqdm=False)[0]
    pls = out.prompt_logprobs  # list[ dict[token_id -> Logprob] | None ], per position
    ids = out.prompt_token_ids
    rows = []
    for pos, (tid, lp) in enumerate(zip(ids, pls)):
        if lp is None:  # first position has no conditional
            continue
        actual = lp.get(tid)
        rows.append({
            "pos": pos,
            "tid": tid,
            "actual_logprob": (actual.logprob if actual is not None else None),
            "top": sorted(((int(k), v.logprob) for k, v in lp.items()),
                          key=lambda x: -x[1])[:topk],
        })
    json.dump({"arm": os.environ.get("ARM", "?"), "ckpt": ck, "kv": kv,
               "a4q": os.environ.get("A4Q", "0"), "n_pos": len(rows), "rows": rows},
              open(out_path, "w"))
    print(f"[b8] arm={os.environ.get('ARM','?')} wrote {len(rows)} positions -> {out_path}")

def kl_topk(pA, pX):
    """approx KL(A||X) over the union of top-K, softmaxed within the sampled support."""
    a = {t: lp for t, lp in pA}; x = {t: lp for t, lp in pX}
    toks = set(a) | set(x)
    FL = -30.0
    la = {t: a.get(t, FL) for t in toks}; lx = {t: x.get(t, FL) for t in toks}
    za = math.log(sum(math.exp(v) for v in la.values()))
    zx = math.log(sum(math.exp(v) for v in lx.values()))
    kl = 0.0
    for t in toks:
        pa = math.exp(la[t] - za)
        kl += pa * ((la[t] - za) - (lx[t] - zx))
    return kl

def compare(paths):
    data = {json.load(open(p))["arm"]: json.load(open(p)) for p in paths}
    ref = data.get("A")
    if ref is None:
        print("need Arm A as reference"); return
    refrows = {r["pos"]: r for r in ref["rows"]}
    print(f"{'arm':4} {'n':>5} {'mean|Δlp|':>10} {'meanKL':>9} {'KL@1stQ':>9} {'KL@lastQ':>9}  compounds?")
    for arm, d in sorted(data.items()):
        if arm == "A":
            continue
        dlp, kls, poss = [], [], []
        for r in d["rows"]:
            rr = refrows.get(r["pos"])
            if not rr or rr["actual_logprob"] is None or r["actual_logprob"] is None:
                continue
            dlp.append(abs(rr["actual_logprob"] - r["actual_logprob"]))
            kls.append(kl_topk(rr["top"], r["top"])); poss.append(r["pos"])
        if not kls:
            continue
        n = len(kls); q = n // 4
        first_q = sum(kls[:q]) / max(q, 1); last_q = sum(kls[-q:]) / max(q, 1)
        grows = "YES (grows w/ ctx)" if last_q > 1.5 * first_q + 1e-6 else "no (flat)"
        print(f"{arm:4} {n:5d} {sum(dlp)/n:10.4f} {sum(kls)/n:9.4f} {first_q:9.4f} {last_q:9.4f}  {grows}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--compare":
        compare(sys.argv[2:])
    else:
        run_arm(sys.argv[1], sys.argv[2])
