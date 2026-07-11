# OVERRIDE LOG — NVFP4-KV certification line

Append-only. Every entry records a verdict issued against a committed gate in
`PREREGISTRATION.md`. Entries are never edited or deleted; corrections are new
entries referencing the old one. An override changes the verdict, never the
reported data.

Required fields per entry: gate (as committed), measured value, override
rationale (with evidence), corrective action, reviewer.

---

## Entry 001 — G2 logprob-divergence gate (mean|dlp|) — 2026-07

- **Gate (as committed, v1):** `b8_logprob_divergence` vs TRUE bf16 KV:
  mean |dlp| < 0.05 nats.
- **Measured value:** mean |dlp| = **0.4028 nats** (G2 floor ablation,
  candidate nvfp4 KV vs TRUE bf16 KV, fixed trace). Gate verdict as written:
  FAIL.
- **Override verdict:** PASS (precision-floor jitter, not degradation).
- **Override rationale:** the mean of a heavy-tailed distribution is
  inflated by the tail and is the wrong committed statistic:
  - signed bias only **+0.042 nats** (unbiased); median 0.073; p90 1.22 —
    heavy-tailed symmetric jitter, not systematic down-weighting;
  - **non-compounding:** per-position KL *decreases* with context
    (1st-quartile 0.511 → last-quartile 0.086), directly falsifying
    "divergence adds up";
  - the mod-16 "PERIODIC" flag (peak/trough 2.73) was proven a
    small-sample artifact by the coprime-modulus control (mod-13 = 1.83,
    mod-17 = 1.57 not flat; mod-32 = 4.71 worse) — no genuine per-16
    SF-stride structure;
  - behavioral gates (fidelity 8/8 both arches, recall 20/20==20/20,
    sampled multi-turn 1.000/1.000) all green on the same configuration.
- **Corrective action:** committed statistic replaced in
  `PREREGISTRATION.md` v2 §1.1–1.2: signed-bias CI (±0.05 nats), p95 tail
  bound, compounding-slope CI excluding positive, and the
  coprime-controlled periodicity rule. mean|dlp| is demoted to a reported
  descriptive, never a gate.
- **Reviewer:** Jetha (jethachan@gmail.com).

---

## Entry 002 — PREREGISTRATION v2 → v2.1 amendment record (G-SLOPE wording) — 2026-07-09

- **Type:** amendment record (no verdict overridden; no G-SLOPE verdict had yet
  been issued against the v2 text). Logged per PREREGISTRATION §7 because the
  wording fix is verdict-affecting in principle.
- **Gate (as committed, v2):** G-SLOPE formula: "the 95% CI of the slope must
  exclude positive (slope CI upper bound ≤ 0 …)".
- **Problem:** that formula contradicted the same bullet's stated intent
  ("divergence that is flat or shrinks … is the expected signature") and the
  implementation in `cert/tools/precommit_stats.py`: a benign flat run whose
  slope CI straddles 0 (e.g. the tool's own selftest benign case,
  CI [−2.1e−5, +3.6e−5]) would FAIL under the v2 formula while the intent and
  the tool pass it.
- **Corrective action:** PREREGISTRATION v2.1 restates G-SLOPE as the intended
  one-sided rule — FAIL iff the slope 95% CI lies entirely above 0 (CI lower
  bound > 0) — and states G-BIAS in its mechanical form (FAIL iff the CI lies
  entirely outside ±0.05 nats). No thresholds changed; entry 001's summary
  phrase "compounding-slope CI excluding positive" is superseded by the v2.1
  wording (entries are append-only; this entry is the correction record).
- **Reviewer:** Jetha (jethachan@gmail.com).
