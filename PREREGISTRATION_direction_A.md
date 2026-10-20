# Pre-registration: direction-A pilot (communication-aware deadline management)

**Frozen:** 2026-10-20 02:26 CEST, before any pilot seed was run.
**Code:** sha256 `9feab32e40e52ae11d4fbd2b1732e776c419ac0d1e9d998375cf607f86bb527f` over the 16 files listed in `results/FROZEN_HASH.txt` (`commneg/*.py`, `scripts/run_direction_a.py`, `scripts/analyze_direction_a.py`). Tests: 37 passing.

## Question

Under lossy field-network channels and tight deadlines, does a negotiating DSO that plans with a **channel-state filter** reach better outcomes than the **same planner that ignores the channel**?

## What was decided during development (dev seeds 500000–500119 only)

Everything below was fixed using dev seeds. None of the pilot seeds were touched.
- **Planner.** The expected-utility closing rule (`policy="eu"`) does backward induction over the remaining rounds and the two channel states (QMDP). It uses the acceptance curve of the Bayesian opponent model over future rounds. It accepts the provider's latest offer if that offer is worth more than its best move.
- **Hold rule `tactic`.** While waiting, the planner concedes along the safe tactic whenever that is no worse than waiting. The alternative rule `near` deadlocked against tit-for-tat providers (0 of 30 agreements on the clean channel).
- **No P_acc recalibration.** A clean-channel recalibration (a = −0.92, b = 0.80) did not help, so it is not used.
- **Dropped hypothesis.** A noisy-oracle precision sweep did not support "opponent uncertainty hedges against loss", so it is not tested here.
- **Dev effect for H1:** −0.024 Jt pooled over the six impaired cells; per-negotiation SD of the paired difference 0.195.

## Design

| Item | Value |
|---|---|
| Simulator | `commneg`: option-1 Bayesian opponent model with reactive hypotheses; mock LLM cue extractor; deterministic proposer |
| Agent parameters | config defaults plus `policy="eu"`, `hold_rule="tactic"`, `pacc_cal=(0,1)`, `use_llm_proposer=False` |
| Arms | **EU-blind**, **EU-ge** (primary); EU-heur (ρ-based effective deadline); EU-ge@bursty15 (filter assumes 15% bursty regardless of the truth); INFO-blind, INFO-ge, INFO-clairv (true provider; clairv also knows future losses); B0 (v2 safe tactic) |
| Conditions | D ∈ {8, 12} × {clean, bursty 15%, bursty 30%, independent 30%}; wide link; miss rate = message-level miss at the 300 ms budget |
| Providers | Boulware, Linear, Conceder, TFT, balanced by seed index (i mod 4) |
| Seeds | **600000–600399**, n = 400 per cell, never used before; the same seeds in every arm and condition |
| Run | `python scripts/run_direction_a.py --seed0 600000 --n 400 --tag pilotA --hold tactic --arms EU-blind,EU-ge,EU-heur,EU-ge@bursty15,INFO-blind,INFO-ge,INFO-clairv,B0` |
| Analysis | `python scripts/analyze_direction_a.py pilotA` (frozen) |

**Outcome.** Jt = J / J₀ per negotiation (no deal: Jt = 1). Secondary outcome: agreement.
**Inference.** Cluster bootstrap over seeds (each seed is one provider instance, seen in all cells), 10,000 resamples, percentile CIs. No exclusions.

## Hypotheses and decision rules

- **H1 (primary).** Mean paired difference Jt(EU-ge) − Jt(EU-blind), pooled over the six impaired cells. **GO** if the point estimate ≤ −0.01 *and* the 95% CI lies entirely below 0.
- **H2.** The point difference is ≤ 0 in at least 5 of the 6 impaired cells.
- **H3.** EU-ge beats the ρ-heuristic: Jt(EU-ge) − Jt(EU-heur), pooled impaired, < 0.
- **H4a.** EU-ge is identical to EU-blind on the clean channel (well-specified model). Expected exactly, by construction.
- **H4b.** Cost of a wrong assumption: Jt(EU-ge@bursty15) − Jt(EU-blind) on clean, pooled over D. Non-inferiority: one-sided upper 95% bound ≤ +0.02.
- **H5.** With a perfect opponent model, the filter helps: Jt(INFO-ge) − Jt(INFO-blind), pooled impaired, < 0. Also reported: the share of the clairvoyant's gain that INFO-ge achieves.
- **H6.** The learned planner beats the v2 safe tactic: Jt(EU-ge) − Jt(B0), pooled over all 8 cells, < 0.

H3, H4b, H5 and H6 are one-sided at α = 0.05 with Holm adjustment.

**Power.** With n = 400 per cell, the SE of H1 is about 0.004. If the true effect is half the dev effect (−0.012), power is about 0.85.

## What each outcome will mean

- **GO:** direction A becomes the paper's core. Next steps: real LLM extractor, narrow links (fragmentation), delay channel, proposal v3.
- **NO-GO, H5 supported:** channel-aware timing works only with accurate opponent models. The paper is framed around that condition, and the learned agent is a stated limitation.
- **NO-GO, H5 not supported:** direction A is not supported and is reported as a negative result.

## Limitations declared in advance

- The mock LLM extractor has preset error rates.
- The channel is simulated. The filter knows the channel class parameters (H4b tests one misspecification).
- Wide link only.
- The only cost of time is the deadline itself; there is no per-round cost.
- The same planner code is used in all arms; only the channel model differs.
