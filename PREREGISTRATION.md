# PREREGISTRATION — NVFP4-KV certification analysis plan

**Status: COMMITTED BEFORE MEASUREMENT.** This document is the analysis plan of
record for the NVFP4 KV-cache certification line (Gemma-4 VO-split qk512/vo256 +
A4Q, sm120/sm121). It exists so that a skeptic can verify we cannot move
goalposts: every statistic, gate, and reporting form below is fixed in advance.
Any verdict that disagrees with a committed gate can be overridden **only**
through the Override Protocol (§6), which leaves a permanent audit entry in
`OVERRIDE_LOG.md`. A result reported without either (a) passing the committed
gate as written, or (b) a numbered override entry, is not a certified result.

Version: 2.1 (supersedes the §5 thresholds in `README.md` where they conflict;
the change from v1 is itself logged as `OVERRIDE_LOG.md` entry 001).
v2 → v2.1 diff (2026-07-09, before any G-SLOPE verdict was issued; logged as
`OVERRIDE_LOG.md` entry 002): the G-SLOPE formula in §1.1 said "slope CI upper
bound ≤ 0", which contradicted the gate's own stated intent in the same bullet
("divergence that is flat or shrinks … is the expected signature") — a flat
run whose CI straddles 0 would have failed. Corrected to the intended one-sided
rule: FAIL iff the slope 95% CI lies entirely above 0. Also stated G-BIAS in
its mechanical form (FAIL iff the bootstrap CI lies entirely outside
±0.05 nats), matching `cert/tools/precommit_stats.py`. No thresholds changed.

---

## 1. Pre-committed statistics and gates

All comparisons are candidate (nvfp4 KV, or nvfp4+A4Q) vs reference arm
(bf16 or fp8 KV, same checkpoint, same engine, same serve flags per
`README.md` §3), same prompts, temp=0 unless the test is explicitly a
sampled-rate test. Arm identity MUST be read back from the **engine**
(cache-dtype log line / manifest), never inferred from the env intent —
`kv_cache_dtype=auto` resolves differently per checkpoint (bf16 on the calib
checkpoint, fp8_e4m3 elsewhere).

### 1.1 Logprob divergence vs TRUE reference KV (`b8_logprob_divergence`)

The unit is per-position delta-logprob (dlp, nats) of the reference-arm token
under the candidate arm, on the fixed trace (`trace_agentic.json`).

Because the dlp distribution is **heavy-tailed** (empirically: median ~0.07,
p90 ~1.2, mean inflated by the tail), the mean of |dlp| is NOT a committed
statistic. The committed statistics are:

- **G-BIAS (signed bias):** the 95% CI of mean *signed* dlp must intersect
  the band ±0.05 nats — mechanically, FAIL iff the CI lies **entirely
  outside** ±0.05. (Bootstrap CI, 10,000 resamples, positions as the
  resampling unit.) A signed bias outside ±0.05 nats = FAIL: the candidate
  systematically down-weights the reference continuation, which is
  degradation, not jitter.
- **G-TAIL (p95 tail bound):** candidate p95(|dlp|) ≤ 1.5 nats, AND
  candidate p95 ≤ 2× the same-trace reference-vs-reference rerun p95 when a
  rerun arm is available. Unbounded tails = FAIL even at zero bias.
- **G-SLOPE (compounding):** regress per-position KL (candidate vs reference
  next-token distribution) — and |dlp| — on position; **FAIL iff the slope's
  95% bootstrap CI lies entirely above 0** (CI lower bound > 0, i.e. a
  statistically significant positive slope; equivalently in quartile-ratio
  form, last-quartile KL > 1.0× first-quartile KL at the CI *lower* bound).
  Divergence that *grows* with context = compounding = FAIL. Divergence that
  is flat or shrinks (attention dilution) passes — it is the expected
  signature of a stateless per-write precision floor. (v2.1 wording fix; the
  v2 formula "CI upper bound ≤ 0" contradicted this intent — see header.)

### 1.2 Periodicity (`b8_heatmap`) — coprime-controlled rule

Raw mod-16 peak/trough ratio is NOT a committed statistic (proven vulnerable
to small-sample artifacts). The committed rule:

- Compute peak/trough of mean |dlp| bucketed by position mod m, for
  m ∈ {16, 13, 17} (13 and 17 are coprime to the SF block stride and to
  each other; they are pure sample-size controls).
- **PERIODIC (FAIL, wiring bug)** only if ratio(mod 16) ≥ 2.0 **and**
  ratio(mod 16) ≥ 1.5 × max(ratio(mod 13), ratio(mod 17)).
- Otherwise FLAT-FLOOR (pass). A high mod-16 ratio matched by the coprime
  controls is a sample-size artifact, not SF-stride structure.

### 1.3 Behavioral gates (primary detectors)

The margin/divergence instruments are blind to ≤×16 uniform scale corruption
(§4 detection floor), so behavioral exact-match tests are the **primary**
detectors, not a formality.

- **G-FID (`b8_fidelity`):** candidate hits == reference hits (8/8 on
  healthy models). Any candidate-only miss = FAIL.
- **G-RECALL (`b8_agentic_recall`, `b8_decode_written`):** candidate
  exact-match count == reference count at temp=0 (delta 0). Any
  candidate-only miss = FAIL. Decode-written and prefill-written paths are
  gated separately (they are different KV write paths).
- **G-TOOL (`b8_toolcall`):** structured tool-arg exact-match and JSON
  validity rates == reference within the paired CI: McNemar exact test on
  paired per-item outcomes, alpha = 0.05, two-sided. Same test for
  **G-SAMPLED** (`b8_multiturn_sample`, temp=1.0 recall / tool-validity
  rates).
- **G-MARGIN (`b8_margin` sweep):** candidate implied corrupt@T1 ≤
  reference + 1e-4 at every committed context length; candidate mean margin
  within the reference band at every length.

### 1.4 Rate-bound reporting form (mandatory wording)

Rate claims use the zero-event binomial bound and MUST be reported in this
form, with N stated:

> "No added corruption above **3/N per decode token** (95% upper bound),
> from N = <N> observed decode tokens per arm with zero candidate-only
> corruption events."

(e.g. N = 200,000 → ≤ 1.5e-5.) A "no degradation" claim without N, or with
N too small for the headline rate, is not permitted. The analytic-margin
instrument may substitute for raw token counting only with its equivalence
(probability-read vs sample-count) stated alongside.

## 2. Validity gates (run admissibility)

A run is VOID (not FAIL — it does not count in either direction) if:

- **Control-arm floor:** the reference arm scores < 0.8 on the behavioral
  task in question. A task both arms fail is measuring the task, not the KV
  format (cf. the reasoning-preamble + max_tokens=24 artifact that faked
  0/16 on BOTH arms).
- **Ceiling flag:** both arms at 100% on a task intended to discriminate →
  the task is flagged at-ceiling; it may gate (a miss still means
  something) but may NOT be cited as affirmative evidence of parity power.
- **Config gates:** missing/failed `preflight_probe.py`, missing FLASHINFER
  backend banner, missing manifest fields (`README.md` §6), leftover
  EngineCore from a prior arm, or arm identity not confirmed from engine
  logs.

## 3. Detection-power ladder (admissibility of a battery)

A battery is admissible **only** with a validated-to-fire positive-control
vector: a known-bad configuration, run through the *real* load path, that the
battery detects at the committed thresholds. For this line: the
`make_broken_ckpt.py` baked-scale corruption at **×64** (the validated firing
point: recall 15/16, margin 14.75→10.31, corrupt@T1 5.85e-3). If the
positive control does not go red, the battery has no detection power and any
green it produces is meaningless — the run is VOID.

## 4. Declared detection floor

The two-level scale scheme self-compensates uniform global-scale error (the
adaptive write-time block scale preserves the product) until the e4m3 block
scale underflows at ~×64. Consequence, stated up front: margin/fidelity
instruments are **blind to ≤×16 uniform baked-scale corruption** (including
K-only ×4). Claims are therefore scoped to what the behavioral +
margin battery can detect; "no uniform scale error at all" is NOT a claim
this instrument can support, and we do not make it.

## 5. Scope / envelope discipline

Claims apply only to tested cells of the envelope table (`README.md` §7):
model × GPU arch × head-shape × context range × temp × write path. Untested
cells are printed as UNTESTED, never omitted. Known red cells are declared,
not hidden: E2B (kv_heads=1 + VO-split) init-hang; G3-1b kv_heads=1
sm120-x86 long-context limit; turboquant_k8v4 does not load on Gemma-4
(not evaluable, N7).

## 6. OVERRIDE PROTOCOL

Committed gates are wrong sometimes — a gate can encode a bad statistic (see
entry 001). The escape hatch is loud, logged, and reviewable, never silent:

1. Any verdict that disagrees with a committed gate as written REQUIRES an
   entry in `harness_pub/OVERRIDE_LOG.md` **before** the verdict is
   published, containing: (a) the gate as committed, (b) the measured
   value, (c) the override rationale with the supporting evidence, (d) the
   corrective action (usually: a new committed statistic added HERE, with a
   version bump), and (e) the reviewer (a named human, not the agent that
   ran the battery).
2. The overridden gate's raw measured value is still reported in the
   results — an override changes the verdict, never the data.
3. An override may not be reused implicitly: if the same gate would be
   overridden the same way twice, the gate text must be amended in this
   document (version bump) citing the log entry.
4. Deleting or rewording a log entry is prohibited; corrections are new
   entries referencing the old one.

## 7. Amendment rule

This document changes only by version bump, with the diff summarized at the
top and, when the change is verdict-affecting, a corresponding
`OVERRIDE_LOG.md` entry. Post-hoc edits without a version bump void the
preregistration.
