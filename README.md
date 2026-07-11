# NVFP4-KV Certification Harness

> Canonical repository: `https://github.com/jethac/nvfp4kv-a4q-verification`
> Companion wheels (vLLM sm120a/sm121a + patched FlashInfer): release tag
> `wheels/20260710-v884e01b-f25c9256-a4q` on
> [jethac/vllm](https://github.com/jethac/vllm/releases) and
> [jethac/flashinfer](https://github.com/jethac/flashinfer/releases).
> Claim ledger: [`CLAIMS.md`](CLAIMS.md) · pre-committed gates:
> [`PREREGISTRATION.md`](PREREGISTRATION.md) · deviations: [`OVERRIDE_LOG.md`](OVERRIDE_LOG.md)

A reproducible instrument for certifying (or falsifying) the claim that NVFP4 (4-bit) KV-cache
quantization does **not** degrade agentic / long-context quality relative to a bf16 or fp8 KV
reference, on your own hardware. Everything here runs against a stock vLLM API (`LLM(...)` +
`SamplingParams`) plus a small set of serve-time environment flags; no proprietary data, no
tokens, no network access required beyond fetching a checkpoint.

The harness exists because we were burned repeatedly by **config masquerades**: results that
looked like a 4-bit precision failure but were actually a broken serving configuration. The
instrument is therefore designed so that a broken config *fails loudly* (positive control,
backend check, manifest) instead of silently contaminating an arm.

---

## 1. Threat model: config masquerades

Any of the following produces a serving-but-wrong arm that masquerades as "NVFP4 is bad":

1. **Wrong attention backend.** If the engine silently falls back to a Triton / FA2 path that
   does not implement the nvfp4 KV read, you measure garbage or a different kernel entirely.
   Mitigation: `run_backend_check.sh` greps the engine banner; a valid nvfp4 arm MUST report
   FLASHINFER. Do not trust an arm whose backend line you have not captured.
2. **Stale JIT cache.** FlashInfer JIT-compiles kernels; a cache built by an older source tree
   can serve stale binaries. Mitigation: clear `~/.cache/flashinfer` (or the configured JIT dir)
   when the kernel source changes, and record the flashinfer commit in the manifest.
3. **Missing calibration.** An nvfp4 checkpoint without baked per-layer `k_scale`/`v_scale`
   (or with runtime scale computation dividing by the wrong constant) under- or over-ranges the
   e2m1 grid. Mitigation: use a calibrated checkpoint; the positive control (§2) proves the
   instrument would catch a wrong scale.
4. **Missing serve flags.** The head-512 (Gemma-4 full-attention) shapes require the VO-split
   flags (§3); omitting them either crashes or routes to a fallback. Historically, omitting
   `--attention-backend flashinfer` sent fp4 to Triton and SIGQUIT'd — a crash that was blamed
   on the format.
5. **Stock wheel.** A stock vLLM/FlashInfer wheel without the NVFP4-KV patches will not error —
   it will run a different code path. Mitigation: the manifest (§6) must pin the exact fork
   commits and wheel hashes; reviewers should rebuild from the pinned commits.

The harness treats every one of these as a hypothesis to be excluded per-run, not as a
"probably fine" assumption.

## 2. Instrument design

- **Decode-path logit margin + analytic temperature** (`b8_margin.py`). The reported failure is
  "worse at higher temperature" — i.e. near-top logit perturbations that temp=0 argmax masks.
  Instead of sampling, we teacher-read the top-K decode logprobs of planted high-entropy
  literals and compute, in closed form, the implied wrong-token probability at any temperature.
  Deterministic, seed-free, and orders of magnitude more statistically efficient than sampling.
- **Positive control via scale-corrupted checkpoint** (`make_broken_ckpt.py`). Env-knob
  overrides are a no-op when a checkpoint carries baked scales, so the control corrupts the
  baked `k_scale`/`v_scale` tensors by a known factor (sweep 1.25/2/4) through the *real* load
  path. The margin instrument MUST go red on the broken arm; if it does not, the instrument has
  no detection power and no green result means anything.
- **Mod-16 flat-vs-periodic discriminator** (`b8_heatmap.py`). Per-position logprob divergence
  bucketed by position mod 16 (the nvfp4 scale-block stride). FLAT across residues = genuine
  4-bit precision floor (expected format cost). PERIODIC spikes at specific residues = a
  scale-factor stride/wiring bug (a fixable plumbing defect, not the format). This is the
  deterministic answer to "is nvfp4 lossy, or did you miswire it?"
- **Decode-WRITTEN vs prefill-written KV** (`b8_decode_written.py`, `b8_multiturn_sample.py`).
  Literals planted in a prompt exercise only the batched *prefill* KV write path. Agentic
  failures live in KV written one token at a time during *decode* (the model's own emitted IDs,
  tool outputs) — a different wrapper with partial-block scales. So the model *generates* its
  own IDs, context grows over filler turns, and it must recall its own decode-written tokens.
  A harness that only plants prompt literals has a blind spot exactly where the bug lives.
- **Heavy-tail power math.** Agentic corruption is a rare-event rate. To bound a per-token
  corruption rate at the 1e-5 level with useful confidence you need on the order of
  **>= 200,000 decode tokens per arm** (zero observed events in N tokens gives a ~3/N upper
  bound at 95%: 200k tokens -> ~1.5e-5). Budget token counts before claiming a rate bound;
  the analytic-temperature margin instrument reaches equivalent sensitivity with far fewer
  tokens because it reads probabilities instead of counting rare samples.
- Supporting probes: `b8_fidelity.py` (single-turn prompt read-back gate),
  `b8_agentic_recall.py` (multi-turn position-swept recall, prefix caching ON),
  `b8_toolcall.py` (structured tool-arg exact match — the reported failure mode),
  `b8_logprob_divergence.py` (per-position divergence on a fixed trace, `trace_agentic.json`),
  `b8_triage.py` (alignment / drift sanity on the divergence outputs).

## 3. REQUIRED serve flags per model shape

All nvfp4-KV arms: `VLLM_USE_FLASHINFER_SAMPLER=0`, `HF_HUB_OFFLINE=1` (after prefetch), and
verify the FLASHINFER backend line (§1.1).

| Shape / arm | Required env flags |
|---|---|
| Gemma-4 head-512 full-attn, nvfp4 KV | `VLLM_NVFP4_KV_VOSPLIT=1 VLLM_NVFP4_KV_LINEAR_V_SF=1` |
| fp8 / bf16 control on the same head-512 shape | above **plus** `VLLM_FLASHINFER_MM_PREFIX=1 VLLM_FLASHINFER_VOSPLIT=1` |
| Symmetric head_dim<=256 shapes (Gemma-3, Nemotron full-attn), nvfp4 KV | `VLLM_NVFP4_KV_VOSPLIT=1 VLLM_NVFP4_KV_LINEAR_V_SF=1` (VOSPLIT is a no-op but harmless) |
| Positive control | candidate flags, served against the `make_broken_ckpt.py` output |

Do NOT set `VLLM_ATTENTION_BACKEND` on the fork — it is unknown/ignored; the fork auto-selects
FlashInfer for full-attention layers. An arm run with the wrong flag set is INVALID, not merely
noisy; discard and rerun.

## 4. Leftover-engine kill trap

vLLM v1 runs the model in an `EngineCore` subprocess that outlives a crashed or interrupted
parent and holds the GPU. Every runner calls, between arms:

```sh
kill_e(){ pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null; sleep 3; }
```

A leftover engine from the previous arm is itself a masquerade (OOM-driven fallback, or worse,
answering requests with the previous arm's config). If an arm fails to start, check
`nvidia-smi` for orphans before blaming anything else.

## 5. Pre-committed pass/fail thresholds

Committed **before** running; do not move after seeing data.

- `b8_fidelity`: nvfp4 hits == auto hits (8/8 expected on healthy models). Any nvfp4-only miss = FAIL.
- `b8_agentic_recall` / `b8_toolcall` / `b8_decode_written`: nvfp4 exact-match count == reference count (delta 0 at temp=0). Any nvfp4-only miss = FAIL.
- `b8_margin` sweep: candidate `mean_margin` and `implied_corrupt_rate_T1` within noise of baseline at every context length (candidate corrupt@T1 <= baseline + 1e-4); positive control MUST diverge visibly (corrupt@T1 >= 10x baseline) or the run is void.
- `b8_heatmap`: verdict `flat-floor` (peak/trough < 2.0 across mod-16 residues). `periodic-wiring` = FAIL (wiring bug).
- `b8_logprob_divergence` compare: last-quartile KL <= 1.5x first-quartile KL (no compounding with position).
- `b8_multiturn_sample` (temp=1.0 rates): nvfp4 recall/tool-valid rates not significantly below reference (McNemar on paired per-item outcomes, alpha=0.05).
- Rate claims: state the token budget; a "no degradation" claim at 1e-5 requires >= 200k decode tokens per arm or the analytic-margin equivalent.

## 6. Manifest requirement

Every published run MUST ship a `manifest.json` alongside results:

```json
{
  "date": "...", "gpu": "...", "driver": "...", "cuda": "...",
  "vllm_commit": "...", "flashinfer_commit": "...", "wheel_sha256": "...",
  "checkpoint": "...", "checkpoint_revision_or_hash": "...",
  "env_flags": {"VLLM_NVFP4_KV_VOSPLIT": "1", "...": "..."},
  "backend_banner_line": "<verbatim 'Using FLASHINFER ...' log line>",
  "jit_cache_cleared": true,
  "positive_control": {"factor": 4.0, "went_red": true},
  "scripts_sha256": {"b8_margin.py": "...", "...": "..."}
}
```

No manifest (or a manifest missing the backend banner or positive-control result) = the run is
not certifiable.

## 7. Claim form template

```
CLAIM: NVFP4 KV-cache on <model> / <GPU arch> shows no agentic degradation vs <reference KV>.
RATE BOUND: per-decode-token corruption <= <X> at 95% CI, from <N> decode tokens per arm
            (analytic-margin equivalent: corrupt@T1 delta <= <Y> over <ctx lengths>).
POSITIVE CONTROL: factor <F> scale corruption detected (corrupt@T1 = <Z> vs baseline <B>).

ENVELOPE (every cell filled or marked UNTESTED):
| model | GPU arch | head_dim shape | ctx lengths | temp | prefill-written | decode-written | multiturn t=1 | verdict |
|-------|----------|----------------|-------------|------|-----------------|----------------|---------------|---------|
| ...   | sm120    | 128 symmetric  | 4k-32k      | 0/1  | PASS            | PASS           | PASS          | GREEN   |
| ...   | sm121    | 512 VO-split   | UNTESTED    | -    | UNTESTED        | UNTESTED       | UNTESTED      | -       |
```

Claims apply ONLY to tested cells. Extrapolation across GPU arch, head_dim shape, or context
range is explicitly out of scope; mark those cells UNTESTED rather than omitting the row.

## 8. Running it

```sh
export HARNESS_VENV=$HOME/nvfp4-pr/venv    # venv with the patched vLLM+FlashInfer wheels
export HARNESS_WORK=$HOME/nvfp4-pr/work    # scratch dir (scripts copied/run here)
export HARNESS_MODEL=nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4  # default checkpoint

./run_backend_check.sh                          # 0. gate: FLASHINFER banner + fidelity 8/8
./run_fidelity.sh                               # 1. KV-only ablation (same ckpt, auto vs nvfp4)
python make_broken_ckpt.py <src> <dst> 4.0      # 2. build the positive control
./run_margin_sweep.sh <ckpt> "4000 8000 16000 32000"   # 3. 3-arm margin curves
./run_agentic_battery.sh <ckpt>                 # 4. recall + toolcall + mod-16 heatmap
./run_b8.sh                                     # 5. divergence-vs-position + triage
KVDTYPE=auto  python b8_decode_written.py <ckpt> 0.55   # 6. decode-written KV, both arms
KVDTYPE=nvfp4 python b8_decode_written.py <ckpt> 0.55
KVDTYPE=auto  K=30 python b8_multiturn_sample.py <ckpt> 0.55  # 7. temp=1.0 rates, both arms
KVDTYPE=nvfp4 K=30 python b8_multiturn_sample.py <ckpt> 0.55
```

Write the manifest, fill the claim form, publish all three together.
