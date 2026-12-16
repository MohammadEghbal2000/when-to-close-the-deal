# Results: the main result with an open-weight extractor of another vendor (PREREGISTRATION_gemma.md)

Pre-registration frozen 2026-12-13 00:40 WEST (commit `7c81757`, freeze record `8ae39ea`, hash `49b998fb…a57d` over
33 files). Runs `gemO` (main extractor, `gpt-4.1-mini-2025-04-14`) and `gemG` (`gemma-4-26b-a4b-it`), seeds
840000–840999, n = 1,000 per cell, each 16,000 records, both with exit 0 on the first try (00:41–01:51 and
01:51–03:21). Analysis run 2026-12-13 03:22 at HEAD `8ae39ea`, after a check that the committed and working-copy
files match the frozen hash. Full output: `results/gemma_analysis.log` (`results/gemma_gemG.json`).

## Results

| | Estimate | 95% CI | Outcome |
|---|---|---|---|
| **G1** EU-ge − EU-blind with Gemma's cues, pooled impaired | −0.0145 | [−0.0205, −0.0089] | **supported** (one-sided p < 0.0001) |
| **G2** gain with Gemma − gain with main extractor, pooled impaired, within ±0.01 | −0.0017 | [−0.0035, −0.0000] | **supported** (both one-sided p < 0.0001) |

Holm over G1–G2 at one-sided alpha 0.025: both supported.

**Descriptive (no test):**

| | Main extractor | Gemma |
|---|---|---|
| Gain, pooled impaired | −0.0128 [−0.0187, −0.0073] | −0.0145 [−0.0205, −0.0089] |
| D = 8, bursty 15% | +0.0043 [−0.0037, +0.0120] | +0.0036 [−0.0042, +0.0113] |
| D = 8, bursty 30% | −0.0076 [−0.0199, +0.0038] | −0.0084 [−0.0204, +0.0029] |
| D = 8, independent 30% | −0.0125 [−0.0247, −0.0002] | −0.0116 [−0.0240, +0.0004] |
| D = 12, bursty 15% | −0.0059 [−0.0147, +0.0025] | −0.0091 [−0.0184, −0.0002] |
| D = 12, bursty 30% | −0.0298 [−0.0432, −0.0168] | −0.0326 [−0.0464, −0.0193] |
| D = 12, independent 30% | −0.0255 [−0.0386, −0.0129] | −0.0292 [−0.0426, −0.0164] |
| Clean cells, negotiations where EU-ge and EU-blind differ | 0 of 2,000 | 0 of 2,000 |

Same arm, Gemma's cues minus the main extractor's cues, all eight cells: EU-blind +0.0011 [−0.0003, +0.0026];
EU-ge −0.0002 [−0.0012, +0.0007].

## Reading, as pre-registered

- **G1 supported:** the gain does not need the main study's extractor; an open-weight model of another vendor
  gives it too.
- **G2 supported:** the size of the gain changes by less than 0.01 between the two extractors; the interval
  [−0.0035, −0.0000] lies well inside ±0.01. With Gemma's cues the gain was slightly larger.

## Limits

- On these seeds the gain with the main extractor (−0.0128) is smaller than in the main study (−0.0166) and in the
  controls study (−0.0212); the three intervals overlap. In the D = 8, bursty 15% cell the point estimate is above
  0 with both extractors (interval includes 0); in the main study it was −0.0067.
- Only the extractor changes. The bank texts were all written by one model (`gpt-4.1-mini`); texts written by
  another vendor's model are not tested here.
- The hypotheses were written after the replay of the main study's seeds with Gemma's cues (−0.0171) had been
  seen; this study replicates that result on fresh seeds.

## Deviations and record

None. Both runs finished on the first try with the registered commands, run one after the other by a queue script
(`results/gemma_queue_status.txt`, run logs `results/gemma_run_O.log`, `results/gemma_run_G.log`). The `-u` flag
(unbuffered output) was added to the registered commands, as in the controls study; it does not change results.

## Addendum (2026-12-14)

- G2 is an equivalence test. Its interval, [−0.0035, −0.000043], lies within ±0.01; that it just excludes zero was
  not a hypothesis and is not read as a better extractor. Changing only the reader changed the cost of EU-blind by
  +0.0011 [−0.0003, +0.0026] and of EU-ge by −0.0002 [−0.0012, +0.0007] over all eight cells (descriptive;
  `scripts/report_posthoc.py`, section 1).
- Times in this file are UTC+01:00. "WEST" is how the Git shell of this machine names that offset.
