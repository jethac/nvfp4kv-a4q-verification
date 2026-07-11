#!/bin/bash
# B8 A-vs-B: NVFP4-KV foundation compounding on the lead model (Qwen3.6-35B-A3B).
set -u
# Parameterized paths (defaults = the environment these were validated on)
VENV_DIR="${HARNESS_VENV:-$HOME/nvfp4-pr/venv}"
WORK_DIR="${HARNESS_WORK:-$HOME/nvfp4-pr/work}"
export PATH=$VENV_DIR/bin:/usr/local/cuda/bin:/usr/bin:/bin
export CUDA_HOME=/usr/local/cuda
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NVFP4_KV_VOSPLIT=1 HF_HUB_OFFLINE=1
# NOTE: VLLM_ATTENTION_BACKEND is an UNKNOWN/ignored env in this fork -> don't set it;
# Nemotron-Nano's full-attn layers auto-select the validated FlashInfer nvfp4-KV path.
cd $WORK_DIR
CK="${HARNESS_MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4}"   # shipped vLLM+FlashInfer path (home model)
PY=$VENV_DIR/bin/python
echo "=== Arm A (bf16 KV) $(date) ==="
ARM=A CKPT=$CK KVDTYPE=auto  GMU=0.7 $PY b8_logprob_divergence.py trace_agentic.json out_A.json
echo "=== Arm B (nvfp4 KV) $(date) ==="
ARM=B CKPT=$CK KVDTYPE=nvfp4 GMU=0.7 $PY b8_logprob_divergence.py trace_agentic.json out_B.json
echo "=== compare $(date) ==="
$PY b8_logprob_divergence.py --compare out_A.json out_B.json
echo "=== attention backend actually selected (must be FLASHINFER for a valid nvfp4-KV arm) ==="
grep -oE "Using [A-Z_]+ attention backend|attention backend out of" b8_run.log | sort | uniq -c
echo "=== triage: alignment + per-quartile drift + top-token sanity ==="
$PY b8_triage.py
echo "B8_DONE $(date)"
