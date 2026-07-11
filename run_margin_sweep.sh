#!/bin/bash
# Certification instrument runner: 3 arms x context-length sweep, paired decode-path
# literal logit-margin (b8_margin.py). Produces the 3-curve credibility centerpiece.
#   (a) baseline      : KVDTYPE=auto  (fp8 control; head-512 needs the mm-prefix/vosplit flags)
#   (b) candidate     : KVDTYPE=nvfp4 + VLLM_NVFP4_KV_LINEAR_V_SF=1  (the ship config)
#   (c) POSITIVE CTRL : candidate + BROKEN_SCALE=4.0  (deliberately-wrong calibration; MUST diverge)
# Usage: run_margin_sweep.sh <ckpt> "<ctxlens>" [gmu]   e.g. "4000 8000 16000 32000"
set -u
# Parameterized paths (defaults = the environment these were validated on)
VENV_DIR="${HARNESS_VENV:-$HOME/nvfp4-pr/venv}"
WORK_DIR="${HARNESS_WORK:-$HOME/nvfp4-pr/work}"
source $VENV_DIR/bin/activate
export PATH=$VENV_DIR/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
PY=$VENV_DIR/bin/python; cd $WORK_DIR
CK="${1:?usage: run_margin_sweep.sh <ckpt> \"<ctxlens>\" [gmu]}"; CTXLENS="${2:?ctxlens}"; GMU="${3:-0.6}"
OUT=$WORK_DIR/margin_results.jsonl; : > "$OUT"
kill_e(){ pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null; sleep 3; }
run_arm(){ # $1=label $2=extra-env
  local L="$1" E="$2" C="$3"
  kill_e
  echo "=== $L ctx=$C ==="
  env $E CTXLEN=$C ARMTAG=$L VLLM_NVFP4_KV_VOSPLIT=1 $PY b8_margin.py "$CK" "$GMU" 2>/dev/null \
    | grep -E "MARGIN\[|MARGIN_JSON|positive-control" | tee -a "$OUT"
}
for C in $CTXLENS; do
  run_arm "baseline"  "KVDTYPE=auto VLLM_FLASHINFER_MM_PREFIX=1 VLLM_FLASHINFER_VOSPLIT=1" "$C"
  run_arm "candidate" "KVDTYPE=nvfp4 VLLM_NVFP4_KV_LINEAR_V_SF=1" "$C"
  run_arm "broken"    "KVDTYPE=nvfp4 VLLM_NVFP4_KV_LINEAR_V_SF=1 BROKEN_SCALE=4.0" "$C"
done
echo "=== SWEEP DONE — margin_results.jsonl ==="
grep MARGIN_JSON "$OUT" | sed 's/^.*MARGIN_JSON://' | $PY -c "import sys,json
rows=[json.loads(l) for l in sys.stdin]
print(f\"{'arm':16} {'ctx':>7} {'recall':>8} {'lit_lp':>9} {'margin':>8} {'corrupt@T1':>11}\")
for r in rows: print(f\"{r['arm']:16} {r['ctxlen']:7} {r['argmax_recall']}/{r['n_lit']:>4} {r['mean_lit_logprob']:9} {r['mean_margin']:8} {r['implied_corrupt_rate_T1']:11}\")"
echo MARGIN_SWEEP_DONE
