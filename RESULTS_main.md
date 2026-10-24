# Results: main study (pre-registered in `PREREGISTRATION_main.md`)

**Frozen:** 2026-10-24 13:16 CEST, hash `83df874f…f9d7`. **Run:** 2026-10-24 13:16–14:18 CEST, seeds
810000–810999, with the exact commands of the pre-registration. Before the analysis the frozen hash was
checked against the code (match) and the frozen files had no changes. **Analysis:** `scripts/analyze_main.py`,
unchanged; output in `results/main_analysis.log` and `results/analysis_main_main.json`. Figure:
`results/fig_direction_a_main.png`.

**Deviations from the plan:** none. All three result files are complete (64,000, 16,000 and 3,200
negotiations; every seed and cell present).

## Confirmatory results

| Test | Estimate (Jt) | 95% CI | Verdict |
|---|---|---|---|
| **H1** EU-ge − EU-blind, pooled impaired | **−0.0166** | [−0.0227, −0.0108] | **Supported**; point ≤ −0.01 (meets the smallest effect of interest) |
| H2 impaired cells with a gain (descriptive) | 6 of 6 | −0.007 to −0.038 | — |
| H3 EU-ge − EU-heur | −0.0095 | [−0.0136, −0.0055] | Supported (Holm) |
| H4a clean: EU-ge vs EU-blind, negotiations that differ | 0 of 2,000 | — | Supported |
| H4b wrong assumption on clean (margin +0.02) | +0.0021 | [−0.0034, +0.0073] | Supported (non-inferior) |
| H5 INFO-ge − INFO-blind | −0.1082 | [−0.1188, −0.0981] | Supported (Holm) |
| H5 share of the clairvoyant's gain | 82.1% | [79.8%, 84.2%] | — |
| H6 EU-ge − B0, all 8 cells | −0.0561 | [−0.0663, −0.0460] | Supported (Holm) |

Agreement under loss rises by 6.2 points (EU-ge vs EU-blind). At J₀ = 4,000 € per event, H1 is about 66 € and
H5 about 430 € per event.

## Sensitivity (pre-specified, not tested)

H1 with cues from the second extractor (`gpt-4o-mini-2024-07-18`): −0.0168 [−0.0228, −0.0111]. Same as the main
extractor.

## Exploratory (no test)

Urgency 7 min/round, first 200 seeds: the filter's gain is −0.0051 [−0.0131, +0.0025]; against the main run on
the same seeds it is smaller by +0.0238 [+0.0106, +0.0380]. When time itself is costly, the gain mostly disappears.

## Jt (agreement) per cell, 1,000 negotiations each

| D | Channel | B0 | EU-blind | EU-ge | INFO-blind | INFO-ge | INFO-clairv |
|---|---|---|---|---|---|---|---|
| 8 | clean | 0.564 (0.64) | 0.485 (0.74) | 0.485 (0.74) | 0.405 (0.81) | 0.405 (0.81) | 0.405 (0.81) |
| 8 | bursty 15% | 0.613 (0.56) | 0.555 (0.64) | 0.548 (0.68) | 0.528 (0.64) | 0.483 (0.72) | 0.458 (0.74) |
| 8 | bursty 30% | 0.662 (0.48) | 0.605 (0.57) | 0.593 (0.63) | 0.645 (0.48) | 0.524 (0.69) | 0.500 (0.69) |
| 8 | indep 30% | 0.650 (0.50) | 0.616 (0.55) | 0.607 (0.61) | 0.677 (0.44) | 0.525 (0.68) | 0.504 (0.69) |
| 12 | clean | 0.537 (0.69) | 0.478 (0.74) | 0.478 (0.74) | 0.405 (0.81) | 0.405 (0.81) | 0.405 (0.81) |
| 12 | bursty 15% | 0.570 (0.63) | 0.541 (0.65) | 0.528 (0.69) | 0.512 (0.67) | 0.467 (0.75) | 0.443 (0.76) |
| 12 | bursty 30% | 0.624 (0.55) | 0.611 (0.55) | 0.573 (0.65) | 0.648 (0.48) | 0.518 (0.70) | 0.491 (0.71) |
| 12 | indep 30% | 0.607 (0.57) | 0.588 (0.58) | 0.568 (0.66) | 0.653 (0.48) | 0.497 (0.73) | 0.477 (0.73) |

## Reading

- The channel-aware closing rule lowers the operator's cost with real LLM text, in every impaired cell, and by
  more than the smallest effect of interest. The result does not depend on which of the two extractors is used.
- With exact knowledge of the provider the gain is six times larger and captures 82% of a clairvoyant agent's
  gain. A planner that knows the provider but ignores the channel is worse than the safe tactic B0 under 30%
  loss (e.g. 0.677 vs 0.650 at D = 8, independent 30%).
- Assuming loss on a clean channel costs +0.002, well within the margin.
- Exploratory: a per-round cost of time removes most of the gain.
