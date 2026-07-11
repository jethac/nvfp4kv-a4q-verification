"""
make_broken_ckpt.py — POSITIVE CONTROL via checkpoint scale corruption (Fable's must-do #1).

The env knob VLLM_NVFP4_KV_CALIB is a no-op on a checkpoint that carries baked k/v scales
(the loaded quant weights win). So to make a serving-but-corrupted arm we corrupt the BAKED
scales directly: copy the checkpoint and multiply every layer's k_scale / v_scale weight by a
known FACTOR. Serving the copy should make the margin instrument go RED — that proves detection
power, and a factor sweep (1.25/2/4) gives a sensitivity curve. No venv edit, uses the real
load path.

Usage:  python make_broken_ckpt.py <src_ckpt_dir> <dst_ckpt_dir> <factor>
Copies config/tokenizer/index verbatim; rewrites only the *_scale tensors in the safetensors.
"""
import sys, os, shutil, glob, json
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, dst, factor = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(dst, exist_ok=True)
# copy everything non-safetensors verbatim (config, tokenizer, processor, index)
for f in glob.glob(os.path.join(src, "*")):
    b = os.path.basename(f)
    if b.endswith(".safetensors"):
        continue
    (shutil.copytree if os.path.isdir(f) else shutil.copy2)(f, os.path.join(dst, b))

SCALE_KEYS = ("k_scale", "v_scale")   # NVFP4 KV per-layer global scales
n_scaled = 0
for sf in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
    tensors = {}
    with safe_open(sf, framework="pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if any(k.endswith("." + s) or k.endswith(s) for s in SCALE_KEYS) and \
               any(s in k for s in SCALE_KEYS):
                t = (t.float() * factor).to(t.dtype)
                n_scaled += 1
            tensors[k] = t
    save_file(tensors, os.path.join(dst, os.path.basename(sf)), metadata=meta)
print(f"BROKEN_CKPT_DONE: scaled {n_scaled} k/v_scale tensors by x{factor} -> {dst}")
