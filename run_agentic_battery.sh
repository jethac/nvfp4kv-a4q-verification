#!/bin/bash
# AGENTIC QUALITY BATTERY (paired bf16-KV vs nvfp4-KV) — the real acceptance bar:
# prove agentic usage does NOT degrade under nvfp4 KV. Run ONLY after the basic fidelity
# gate passes on the matched wheel. Each test runs auto (bf16/fp8 reference) then nvfp4;
# the metric is the DELTA (nvfp4 must match the reference). temp=0, prefix caching on.
#   1. b8_agentic_recall.py  — multi-turn DECODE-phase literal recall, position-swept (THE test)
#   2. b8_toolcall.py        — tool-calling structured-arg exact-match (the reported failure mode)
#   3. b8_heatmap.py         — logprob divergence by pos mod-16 (flat=floor / periodic=wiring bug)
# Usage: run_agentic_battery.sh <ckpt> [gmu]   (ckpt = a CALIBRATED nvfp4 checkpoint)
set -u
# Parameterized paths (defaults = the environment these were validated on)
VENV_DIR="${HARNESS_VENV:-$HOME/nvfp4-pr/venv}"
WORK_DIR="${HARNESS_WORK:-$HOME/nvfp4-pr/work}"
source $VENV_DIR/bin/activate
export PATH=$VENV_DIR/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NVFP4_KV_VOSPLIT=1 HF_HUB_OFFLINE=1
PY=$VENV_DIR/bin/python; cd $WORK_DIR
CK="${1:?usage: run_agentic_battery.sh <ckpt> [gmu]}"; GMU="${2:-0.6}"
kill_e() { pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null; sleep 3; }

echo "############ 1. AGENTIC RECALL (position-swept, multi-turn decode) ############"
kill_e; KVDTYPE=auto  $PY b8_agentic_recall.py "$CK" "$GMU" 2>/dev/null | grep -E "RECALL\[|per-kind|MISSES|RECALL_JSON|^  [a-z]"
kill_e; KVDTYPE=nvfp4 $PY b8_agentic_recall.py "$CK" "$GMU" 2>/dev/null | grep -E "RECALL\[|per-kind|MISSES|RECALL_JSON|^  [a-z]"

echo "############ 2. TOOL-CALL STRUCTURED-ARG EXACT-MATCH ############"
kill_e; KVDTYPE=auto  $PY b8_toolcall.py "$CK" "$GMU" 2>/dev/null | grep -E "TOOLCALL\[|ARG MISSES|TOOLCALL_JSON|^  [a-z]"
kill_e; KVDTYPE=nvfp4 $PY b8_toolcall.py "$CK" "$GMU" 2>/dev/null | grep -E "TOOLCALL\[|ARG MISSES|TOOLCALL_JSON|^  [a-z]"

echo "############ 3. LOGPROB HEAT-MAP (flat=floor / periodic=wiring bug) ############"
kill_e; ARM=A CKPT="$CK" KVDTYPE=auto  GMU="$GMU" $PY b8_logprob_divergence.py trace_agentic.json out_A_bat.json 2>/dev/null | tail -1
kill_e; ARM=B CKPT="$CK" KVDTYPE=nvfp4 GMU="$GMU" $PY b8_logprob_divergence.py trace_agentic.json out_B_bat.json 2>/dev/null | tail -1
$PY b8_heatmap.py out_A_bat.json out_B_bat.json 16

echo "############ AGENTIC BATTERY DONE ############"
echo "PASS = nvfp4 RECALL == auto RECALL, nvfp4 TOOLCALL == auto TOOLCALL, heat-map VERDICT=flat-floor."
