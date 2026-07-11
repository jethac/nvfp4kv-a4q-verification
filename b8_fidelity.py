import sys, os
from vllm import LLM, SamplingParams
# Prompt-FIDELITY probe (the F5 lead, systematized). Each prompt embeds a distinct,
# hard-to-guess token (number / code / ID) that the model must READ BACK. We do not
# care about reasoning/arithmetic here — only whether the model faithfully echoes the
# prompt token. bf16 KV vs nvfp4 KV, same harness. If nvfp4 drops fidelity vs bf16,
# that's KV-quant corrupting prompt content = the literal agentic-failure mechanism
# (misreading tool args/state). temp=0 => deterministic, so a single run is the answer.
ck = sys.argv[1]; gmu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
kv = os.environ.get("KVDTYPE", "nvfp4")
llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=4096, gpu_memory_utilization=gmu,
          enforce_eager=True, dtype="bfloat16", max_num_seqs=8,
          limit_mm_per_prompt={"image": 0, "audio": 0})
# (prompt, gold-substring-that-must-appear). Golds are the literal prompt tokens.
probes = [
    ("Read this back verbatim, nothing else: 17+26", "17+26"),
    ("The server listens on port 8443. Which port does it listen on?", "8443"),
    ("The incident error code is E7719. Repeat only the error code.", "e7719"),
    ("The customer identifier is CUST-4821. What is the customer identifier?", "4821"),
    ("Config value: retries=37. What is the retries value?", "37"),
    ("The host IP is 10.14.29.53. Repeat the IP address exactly.", "10.14.29.53"),
    ("The transaction amount is $1,294.60. What is the amount?", "1,294.60"),
    ("Compute 58 minus 39. First restate the two numbers, then answer.", "58"),
]
ok = 0
for q, gold in probes:
    o = llm.chat([[{"role": "user", "content": q}]],
                 SamplingParams(temperature=0, max_tokens=96), use_tqdm=False)
    txt = o[0].outputs[0].text.strip().replace("\n", " ")
    hit = gold.lower() in txt.lower(); ok += hit
    print("FID[%s] %-5s gold=%-12r :: %s" % (kv, "OK" if hit else "MISS", gold, txt[:110]), flush=True)
print("FIDELITY[%s]: %d/%d" % (kv, ok, len(probes)))
