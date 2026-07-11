#!/bin/bash
# Prompt-fidelity battery, CLEAN KV-only ablation: SAME NVFP4 checkpoint (fp4 weights
# held constant) for both arms; vary ONLY kv_cache_dtype. Arm A = auto (bf16 KV),
# Arm B = nvfp4 KV. This matches the F2 logprob Arm A/B semantics and isolates the KV
# cache as the sole variable (the BF16-vs-NVFP4 checkpoint smoke also moved the weights).
set -u
# Parameterized paths (defaults = the environment these were validated on)
VENV_DIR="${HARNESS_VENV:-$HOME/nvfp4-pr/venv}"
WORK_DIR="${HARNESS_WORK:-$HOME/nvfp4-pr/work}"
export PATH=$VENV_DIR/bin:/usr/local/cuda/bin:/usr/bin:/bin
export CUDA_HOME=/usr/local/cuda
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NVFP4_KV_VOSPLIT=1 HF_HUB_OFFLINE=1
cd $WORK_DIR
CK="${HARNESS_MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4}"
echo "=== ARM A: bf16 KV (auto) on NVFP4 ckpt ==="
pkill -9 -f "VLLM::EngineCore" 2>/dev/null; sleep 3
KVDTYPE=auto $VENV_DIR/bin/python b8_fidelity.py $CK 0.7 2>/dev/null
echo "=== ARM B: nvfp4 KV on NVFP4 ckpt ==="
pkill -9 -f "VLLM::EngineCore" 2>/dev/null; sleep 3
KVDTYPE=nvfp4 $VENV_DIR/bin/python b8_fidelity.py $CK 0.7 2>/dev/null
echo "FIDELITY_DONE"
