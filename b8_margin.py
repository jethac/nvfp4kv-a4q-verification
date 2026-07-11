"""
b8_margin.py — the certification INSTRUMENT (Fable's design): paired DECODE-path
logit-margin of correct literal tokens vs context length, with analytic temperature.

Why margin, not sampling: the reported failure is "higher temp makes it worse" = near-top
logit perturbations that temp=0 argmax MASKS. Measuring the correct literal token's decode
logprob + margin-to-runner-up turns the stochastic temp-sensitive failure into a
deterministic, high-powered temp=0 measurement. From the top-K decode logprobs we compute,
in CLOSED FORM, the implied P(sample a wrong token) at any temperature — no seeds.

Three arms give the credibility centerpiece (one plot, three curves):
  (a) baseline  KVDTYPE=auto   -> reference, Δ≡0
  (b) candidate KVDTYPE=nvfp4  + VLLM_NVFP4_KV_LINEAR_V_SF=1  -> must be flat ~0
  (c) POSITIVE CONTROL: KVDTYPE=nvfp4 WITHOUT the flag -> KNOWN-broken, must DIVERGE
The positive control is free: nvfp4-minus-the-flag is the exact garbage config we proved.

Method: build a context of CTXLEN high-entropy filler tokens (code/hex/logs, not prose)
with K distinct literals planted at swept depths; for each literal, prompt "output [key]"
and GENERATE (decode) at temp=0 with logprobs=K; capture, per decode step of the literal,
the logprob of the token actually emitted + the margin to the runner-up. Report mean
logprob(literal tokens), mean margin, and implied corruption rate at temp=1.0. Run this at
several CTXLEN to get the "divergence adds up with context" curve.

Usage:  CTXLEN=<toks> KVDTYPE=auto|nvfp4 python b8_margin.py <ckpt> <gmu>
Writes MARGIN_JSON:{...} for the runner to aggregate across arms x context lengths.
"""
import sys, os, json, math
from vllm import LLM, SamplingParams

ck = sys.argv[1]; gmu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
kv = os.environ.get("KVDTYPE", "nvfp4")
CTXLEN = int(os.environ.get("CTXLEN", "8000"))     # target context tokens
NLIT = int(os.environ.get("NLIT", "16"))
# model natively supports 262144 (256k); give headroom for the question + generation.
MML = int(os.environ.get("MML", str(min(262144, CTXLEN + 4096))))
TOPK = 20
ARMTAG = os.environ.get("ARMTAG", kv + ("+linvsf" if os.environ.get("VLLM_NVFP4_KV_LINEAR_V_SF") == "1" else ""))

def lit(i):
    return f"KEY{i:02d}", f"{(i*2654435761) & 0xFFFFFFFF:08X}"   # 8-hex-digit high-entropy literal
lits = [lit(i) for i in range(NLIT)]

# high-entropy filler (hex/log-like, NOT prose — stresses the e2m1 per-16-block floor)
def filler_block(seed):
    return " ".join(f"{(seed*97 + j*193) & 0xFFFF:04x}" for j in range(24))
# build context ~CTXLEN tokens. Each 24-word hex block tokenizes to ~80 tokens; cap the
# target under the model's max context (MML) with headroom for the question + generation.
eff_ctx = min(CTXLEN, MML - 1024)
nblocks = max(1, eff_ctx // 80)
ctx_lines = []
lit_positions = {}
for blk in range(nblocks):
    ctx_lines.append(filler_block(blk))
    # plant literals at swept depths across the context
    li = blk * NLIT // nblocks
    if li < NLIT and blk % max(1, nblocks // NLIT) == 0 and lits[li][0] not in lit_positions:
        k, v = lits[li]; ctx_lines.append(f"RECORD {k} = {v} END"); lit_positions[k] = v
# ensure all literals planted
for k, v in lits:
    if k not in lit_positions:
        ctx_lines.append(f"RECORD {k} = {v} END"); lit_positions[k] = v
context = "Machine log (preserve all RECORD values exactly):\n" + "\n".join(ctx_lines)

llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=MML, gpu_memory_utilization=gmu,
          enforce_eager=True, dtype="bfloat16", max_num_seqs=1, enable_prefix_caching=True,
          limit_mm_per_prompt={"image": 0, "audio": 0})

# POSITIVE CONTROL is applied at the RUNNER level via VLLM_NVFP4_KV_CALIB pointing at a
# deliberately-WRONG-scale wildcard JSON — the real worker-side calibration override path
# (_apply_nvfp4_kv_calib in attention.py). Main-process monkeypatching CANNOT work in vLLM
# v1 (the model runs in the EngineCore subprocess), so the control must go through env/config
# the worker reads at load. ARMTAG carries the arm label from the runner.

def temp_wrong_prob(tok_lp, top_lps, T):
    # P(argmax-sample != this token) under temperature T, from top-K logprobs (a lower bound
    # on corruption using observed support). tok_lp = logprob of the emitted token.
    xs = [lp / T for lp in top_lps]
    m = max(xs); z = sum(math.exp(x - m) for x in xs)
    p_tok = math.exp(tok_lp / T - m) / z
    return max(0.0, 1.0 - p_tok)

margins = []; lit_lps = []; wrongT1 = []; n_tok = 0; n_wrong_argmax = 0
for k, gold in lits:
    q = [{"role": "system", "content": "Output the requested RECORD value exactly, nothing else."},
         {"role": "user", "content": context + f"\n\nOutput ONLY the value of RECORD {k}:"}]
    o = llm.chat([q], SamplingParams(temperature=0, max_tokens=24, logprobs=TOPK), use_tqdm=False)
    out = o[0].outputs[0]
    txt = out.text.strip()
    argmax_ok = gold.lower() in txt.lower()
    n_wrong_argmax += (not argmax_ok)
    # per decode-step margin on the emitted tokens (decode path)
    for step in (out.logprobs or []):
        if not step:
            continue
        # step: dict{token_id -> Logprob}; the emitted token is the top one (temp=0)
        items = sorted(step.values(), key=lambda L: -L.logprob)
        tok_lp = items[0].logprob
        runner = items[1].logprob if len(items) > 1 else (tok_lp - 20.0)
        margins.append(tok_lp - runner); lit_lps.append(tok_lp)
        wrongT1.append(temp_wrong_prob(tok_lp, [it.logprob for it in items], 1.0))
        n_tok += 1

def mean(x): return sum(x)/len(x) if x else 0.0
res = {"arm": ARMTAG, "kv": kv, "ctxlen": CTXLEN, "n_lit": NLIT,
       "argmax_recall": (NLIT - n_wrong_argmax), "argmax_total": NLIT,
       "mean_lit_logprob": round(mean(lit_lps), 4),
       "mean_margin": round(mean(margins), 4),
       "implied_corrupt_rate_T1": round(mean(wrongT1), 5),
       "n_decode_tok": n_tok}
print(f"MARGIN[{ARMTAG}] ctx={CTXLEN}: argmax_recall={res['argmax_recall']}/{NLIT} "
      f"mean_lit_logprob={res['mean_lit_logprob']} mean_margin={res['mean_margin']} "
      f"corrupt@T1={res['implied_corrupt_rate_T1']}")
print("MARGIN_JSON:" + json.dumps(res))
