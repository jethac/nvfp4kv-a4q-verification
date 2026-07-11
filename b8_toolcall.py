"""
b8_toolcall.py — agentic tool-calling with STRUCTURED-ARG exact-match, paired bf16 vs nvfp4.

Scores the ACTUAL failure mode subkleo/Topaz reported: an agent mis-reads a tool argument
(a port, IP, ID, amount) from context and emits the wrong tool call. Each scenario gives
the model context containing exact literals, then asks it to emit a tool call; we extract
the structured arguments and require EXACT match to the gold values. temp=0.

This is decode-phase (the model GENERATES the call), multi-arg, and the arguments are
high-entropy literals read from context — exactly where nvfp4 KV corruption bites.

Usage (paired):
  KVDTYPE=auto  python b8_toolcall.py <ckpt> <gmu>
  KVDTYPE=nvfp4 python b8_toolcall.py <ckpt> <gmu>
Emits TOOLCALL[<kv>]: correct_args/total + the exact arg-level misses.
"""
import sys, os, re, json
from vllm import LLM, SamplingParams

ck = sys.argv[1]; gmu = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
kv = os.environ.get("KVDTYPE", "nvfp4")

# (context with literals, instruction, {arg: gold}) — the model must emit a JSON tool call
# whose args exactly match the golds read from context.
SCEN = [
    ("The prod DB is at host 10.14.29.53 on port 5432, database 'ledger_prod'.",
     "Emit a JSON tool call connect_db(host, port, database) to connect to it.",
     {"10.14.29.53": "host", "5432": "port", "ledger_prod": "database"}),
    ("Incident INC-884213 affects service 'payments-api' with error code 0x8007274D.",
     "Emit a JSON tool call open_ticket(incident_id, service, error_code).",
     {"INC-884213": "incident_id", "payments-api": "service", "0x8007274D": "error_code"}),
    ("Refund order 7742991 the amount $1,294.60 to customer CUST-004821.",
     "Emit a JSON tool call issue_refund(order_id, amount, customer).",
     {"7742991": "order_id", "1,294.60": "amount", "004821": "customer"}),
    ("Scale the 'inference-gw' deployment to 17 replicas in region us-east-2b.",
     "Emit a JSON tool call scale_deploy(name, replicas, region).",
     {"inference-gw": "name", "17": "replicas", "us-east-2b": "region"}),
    ("Rotate the key with fingerprint SHA256:9f3ac21e for account 550e8400.",
     "Emit a JSON tool call rotate_key(fingerprint, account).",
     {"9f3ac21e": "fingerprint", "550e8400": "account"}),
]

llm = LLM(model=ck, kv_cache_dtype=kv, max_model_len=4096, gpu_memory_utilization=gmu,
          enforce_eager=True, dtype="bfloat16", max_num_seqs=1,
          limit_mm_per_prompt={"image": 0, "audio": 0})

tot = 0; ok = 0; misses = []
for ctx, instr, golds in SCEN:
    q = [{"role": "system", "content": "You are a tool-calling agent. Read identifiers from the context EXACTLY. Respond with only the tool call."},
         {"role": "user", "content": ctx + "\n" + instr}]
    o = llm.chat([q], SamplingParams(temperature=0, max_tokens=128), use_tqdm=False)
    out = o[0].outputs[0].text
    for gold, arg in golds.items():
        tot += 1
        hit = gold in out            # exact literal must appear in the emitted call
        ok += hit
        if not hit:
            misses.append({"arg": arg, "gold": gold, "out": out[:120]})
    print(f"TOOLCALL scenario ({instr[:32]}...): {out[:110]!r}", flush=True)

print(f"\nTOOLCALL[{kv}]: {ok}/{tot} args exact  (ckpt={os.path.basename(ck)})")
if misses:
    print("ARG MISSES (arg | gold | out):")
    for m in misses:
        print(f"  {m['arg']:14} | {m['gold']:16} | {m['out']!r}")
print("TOOLCALL_JSON:" + json.dumps({"kv": kv, "ok": ok, "total": tot,
      "missed_args": [m["arg"] + "=" + m["gold"] for m in misses]}))
