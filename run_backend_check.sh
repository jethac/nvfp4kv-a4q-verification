#!/bin/bash
# Reconcile F5's 0/8: is Arm B on the VALIDATED nvfp4 decode path, or a fallback
# (2nd masquerade)? Capture the full vLLM backend banner + reproduce nvfp4 fidelity
# (determinism check at temp=0). Grep for the attention/KV backend selection.
set -u
# Parameterized paths (defaults = the environment these were validated on)
VENV_DIR="${HARNESS_VENV:-$HOME/nvfp4-pr/venv}"
WORK_DIR="${HARNESS_WORK:-$HOME/nvfp4-pr/work}"
export PATH=$VENV_DIR/bin:/usr/local/cuda/bin:/usr/bin:/bin
export CUDA_HOME=/usr/local/cuda
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NVFP4_KV_VOSPLIT=1 HF_HUB_OFFLINE=1 KVDTYPE=nvfp4
cd $WORK_DIR
pkill -9 -f "VLLM::EngineCore" 2>/dev/null; sleep 3
LOG=$WORK_DIR/backend_check.log
$VENV_DIR/bin/python b8_fidelity.py nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 0.7 > "$LOG" 2>&1
echo "===== BACKEND / KV PATH LINES ====="
grep -iE "backend|flashinfer|flash_attn|triton|paged|kv.?cache.?dtype|attention_backend|Using .* for" "$LOG" | grep -ivE "warn|deprecat" | head -40
echo "===== FIDELITY RESULT ====="
grep -E "FID\[|FIDELITY\[" "$LOG"
echo "BACKEND_CHECK_DONE"
