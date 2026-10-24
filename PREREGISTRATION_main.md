# Pre-registration: main study (communication-aware deadline management)

**Status: FROZEN.** No main seed (810000–810999) had been run when it was frozen. The results of this
run are reported in full whatever they show.

**Frozen:** 2026-10-24 13:16 CEST, at commit `2719a7f`, before any main seed was run.
**Code and data:** sha256 `83df874f06169e603c06d7e20c07b9c4881235a5aacfef88f43ceaca9f5ff9d7` over the 20 files in `results/FROZEN_HASH_main.txt`
(`commneg/*.py`, `scripts/run_direction_a.py`, `scripts/analyze_direction_a.py`,
`scripts/analyze_main.py`, `bank/utterances.jsonl`, `bank/extractions.jsonl`), name + committed
content (`scripts/freeze_hash.py`, tested against the pilot hash).
Tests: 65 passing. `scripts/check_pilot_replay.py`: OK.

The design follows the ADEMP structure for simulation studies (Morris, White and Crowther,
*Statistics in Medicine* 2019): aims, data-generating mechanisms, estimands, methods,
performance measures.

## A — Aims

Under lossy field-network channels and tight deadlines, does a negotiating DSO that plans with a
**channel-state filter** reach better outcomes than the **same planner that ignores the
channel**, when the aggregator speaks **real LLM text** and cues come from a **real LLM
extractor**?

## What changed since the pilot, and why (all decided on development or validation seeds)

- **Real LLM text is the main condition** (`provider.utterance_source="bank"`). E1 measured the
  extractor (`gpt-4.1-mini-2025-04-14`): issue misread 0.033, gap hallucination 0 of 60. A
  second model (`gpt-4o-mini-2024-07-18`) gave the same picture. The pilot's MockLLM assumed a
  gap-hallucination rate of 0.5, which two models and two prompts do not support.
- **H1 decision rule.** Validation (seeds 700000–700199, real text) estimated H1 at −0.014 Jt
  (pilot with MockLLM: −0.022). The pilot's GO rule (point ≤ −0.01 and CI < 0) has only 50%
  power if the true effect is −0.010. The pilot rule was a go/no-go rule, not a confirmatory
  test. H1 is now a standard superiority test; −0.01 is kept as the smallest effect of interest
  and reported separately. This change was made before the main runs.
- **n = 1,000 seeds per cell**, from the power analysis (`results/power_main.log`).
- **Urgency (E4) is exploratory.** The change in the filter's gain under urgency (+0.009, sd per
  seed 0.10) cannot be powered at any feasible size.
- **Not in the main study** (development findings only): the k-packet model (E2a, no gain over
  the 1-packet model), the delay channel (E2b, small gain), the model-quality mix (E5).
  Trace replay (E2c) is impossible: no measured traces are available.

## D — Data-generating mechanisms

| Item | Value |
|---|---|
| Simulator | `commneg` at the frozen hash; option-1 Bayesian opponent model with reactive hypotheses; deterministic proposer |
| Provider voice and cues | `source=bank`: 560 cached texts from `gpt-4.1-mini-2025-04-14` (prompt v1), cues from the cached extractions of the same model. No API call during the runs |
| Agent parameters | config defaults plus `policy="eu"`, `hold_rule="tactic"`, `pacc_cal=(0,1)`, `use_llm_proposer=False` |
| Conditions | D ∈ {8, 12} × {clean, bursty 15%, bursty 30%, independent 30%}; wide link; miss rate = message-level miss at the 300 ms budget; no urgency |
| Providers | Boulware, Linear, Conceder, TFT, balanced by seed index (i mod 4) |
| Seeds | **810000–810999**, n = 1,000 per cell, never used before; the same seeds in every arm and condition |

## E — Estimands

Outcome per negotiation: Jt = J / J₀ (no deal: Jt = 1). Secondary outcome: agreement. Each
estimand is a mean paired difference of Jt between two arms over the stated cells, with the seed
as the unit.

## M — Methods (arms)

**EU-blind**, **EU-ge** (primary); EU-heur (ρ-based effective deadline); EU-ge@bursty15 (filter
assumes 15% bursty regardless of the truth); INFO-blind, INFO-ge, INFO-clairv (true provider;
clairv also knows future losses); B0 (v2 safe tactic). The same planner code in all EU and INFO
arms; only the channel model differs.

## P — Performance measures, hypotheses and decision rules

Inference: cluster bootstrap over seeds, 10,000 resamples, percentile CIs. No exclusions.

- **H1 (primary).** Jt(EU-ge) − Jt(EU-blind), pooled over the six impaired cells.
  **SUPPORTED** if the 95% CI lies entirely below 0 (one-sided α = 0.025). Reported in addition,
  not as a test: whether the point estimate is ≤ −0.01 (smallest effect of interest).
- **H2 (descriptive).** The point difference is ≤ 0 in at least 5 of the 6 impaired cells.
- **H3.** Jt(EU-ge) − Jt(EU-heur), pooled impaired, < 0.
- **H4a.** EU-ge is identical to EU-blind on the clean channel (by construction).
- **H4b.** Jt(EU-ge@bursty15) − Jt(EU-blind) on clean, pooled over D. Non-inferiority: one-sided
  upper 95% bound ≤ +0.02.
- **H5.** Jt(INFO-ge) − Jt(INFO-blind), pooled impaired, < 0. Also reported: the share of the
  clairvoyant's gain that INFO-ge achieves.
- **H6.** Jt(EU-ge) − Jt(B0), pooled over all 8 cells, < 0.

H3, H4b, H5 and H6: one-sided α = 0.05, Holm adjustment.

**Power** (normal approximation, validation sd per seed 0.084 for H1): at n = 1,000 the SE of H1
is 0.0027. Power for H1 is 1.00 at the validation estimate (−0.014), 0.96 at −0.010 and 0.63 at
−0.006. H3 (estimate −0.005) has power 0.63 at Bonferroni α; it is reported either way.
**Monte Carlo SE** of each estimate is reported with it.

## Sensitivity analysis (pre-specified, not in any test family)

H1 re-estimated with cues from the second extractor (`gpt-4o-mini-2024-07-18`, same texts),
arms EU-blind and EU-ge, same seeds and cells. Reported with its CI.

## Exploratory analysis (labelled as such, no test)

Urgency 7 min/round, EU-blind and EU-ge, seeds 810000–810199 (n = 200; urgency runs are slow).
Reported: the filter's gain and its paired difference from the main run on the same seeds.

## Runs and analysis (in this order, after freezing)

```
py -3.12 scripts/run_direction_a.py --seed0 810000 --n 1000 --tag main --hold tactic --source bank --arms EU-blind,EU-ge,EU-heur,EU-ge@bursty15,INFO-blind,INFO-ge,INFO-clairv,B0 --procs 3
py -3.12 scripts/run_direction_a.py --seed0 810000 --n 1000 --tag mainSens --hold tactic --source bank --extractor gpt-4o-mini-2024-07-18 --arms EU-blind,EU-ge --procs 3
py -3.12 scripts/run_direction_a.py --seed0 810000 --n 200 --tag mainUrg7 --hold tactic --source bank --urgency 7 --arms EU-blind,EU-ge --procs 3
py -3.12 scripts/analyze_main.py main --sens mainSens --urg mainUrg7
```

About 64,000 + 16,000 + 3,200 negotiations; roughly 80 min, 20 min and 10 min on this machine.

## What each outcome will mean

- **H1 supported:** the filter improves outcomes with real LLM text. This is the paper's core
  claim. The point estimate against −0.01 says whether the effect is practically relevant.
- **H1 not supported, H5 supported:** channel-aware timing works with an accurate opponent model
  but not with the learned one. E5 (development) suggests the large value appears only near a
  certain acceptance model. The paper is framed around that condition.
- **Neither:** direction A is not supported with real LLM text and is reported as a negative
  result.

Negative results are reported in full.

## Limitations declared in advance

- The channel is simulated (Gilbert–Elliott with ARQ). No measured traces are available.
- The filter knows the channel class parameters; H4b and E3 (development) test misspecification.
- Real LLM text comes from one generator model, one prompt version, and a bank of 560 texts.
  Both extractor models are from one vendor. The extraction prompt asks for "none" when nothing
  supports a cue. Extractors overstate the strength of cues by about one level.
- The offer proposer is deterministic, not an LLM.
- Bilateral negotiation only. Wide link only in the confirmatory part.
- The only cost of time in the confirmatory part is the deadline; urgency is exploratory.
