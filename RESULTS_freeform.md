# Results: free-form LLM provider (pre-registered in `PREREGISTRATION_freeform.md`)

**Frozen:** 2026-10-24 15:28 CEST, hash `501fde5f…c92d`. **Run:** seeds 820000–820299, 300 per cell, arms EU-blind
and EU-ge, the main study's eight cells; once with free-form text (`ffFree`) and once with bank text on the same
seeds (`ffBank`). The frozen hash was checked against the code before the analysis (match). Analysis output:
`results/freeform_analysis.log`, `results/freeform_extractor.txt`.

**Deviation from the plan (execution only):** the first run stopped with an out-of-memory error before writing
any result (`results/freeform_run_failed_memory.log`). Both runs were then made with `--procs 1` instead of 3;
the number of processes does not change any result.

## Results

| Test | Estimate (Jt) | 95% CI | Verdict |
|---|---|---|---|
| **F1** EU-ge − EU-blind, free-form text, pooled impaired | −0.0107 | [−0.0227, +0.0006] | **Not supported** (CI reaches 0) |
| same with bank text on the same seeds (reference) | −0.0106 | [−0.0221, +0.0005] | — |
| **F2** gain with free-form text − gain with bank text | **−0.0001** | [−0.0047, +0.0045] | Within ±0.01: the bank does not change the result |
| F3 clean channel: negotiations that differ | 0 of 600 | — | Supported |

Cells with a gain (point ≤ 0): 5 of 6 with free-form text, 4 of 6 with bank text.

**F4, extractor on the free-form texts** (3,600 texts: 1,616 hints, 1,078 neutral, 906 back-references):

| Measure | Rate | 95% CI |
|---|---|---|
| Hint: issue read correctly | 1.000 | [0.998, 1.000] |
| Hint: relation read correctly | 0.999 | [0.997, 1.000] |
| Back-reference recognized | 0.990 | [0.981, 0.995] |
| Back-reference, referent missing: cue (gap hallucination) | 0.021 | [0.013, 0.033] |
| Neutral text: cue found | 0.456 | [0.427, 0.486] |

## Reading

- **The bank does not change the result.** On the same 300 seeds, free-form text and bank text give the same
  filter gain (difference −0.0001). The main study's use of the bank is not a source of bias.
- **F1 is not supported on these 300 seeds**, and it would not be with bank text either: these provider instances
  show a smaller gain (about −0.011) than the main study's 1,000 (−0.0166), and the upper end of the interval
  just reaches 0. The text source plays no part in this.
- With free-form text the extractor rarely invents a cue when the referent is missing (2.1%).
- Free-form "neutral" messages often carry a hint of their own (46% yield a cue): the generator does not always
  keep to "no information". This is a property of the texts, not an extractor error, and it does not change the
  filter's gain (F2).

## Addendum (2026-12-14)

- F2 was descriptive. Its two-sided bootstrap p-value is 0.96 (`scripts/report_review2.py`, section 1, log
  `results/review2_analysis.log`). "The bank does not change the result" means only that the difference lies within
  ±0.01 on these 300 instances, for this writer; the replication (`RESULTS_freeform2.md`) gives the same reading.
- The extractor found a cue in 45.6% of the free-form "neutral" messages (492 of 1,078); the 46% above is this
  number rounded.
- The sentence above that the neutral-text cues are "a property of the texts, not an extractor error" is withdrawn:
  without independent readings it cannot be told how many of these cues the writer put in and how many the extractor
  read in.
