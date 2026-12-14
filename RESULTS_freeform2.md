# Results: free-form replication (PREREGISTRATION_freeform2.md)

Pre-registration frozen 2026-12-01 11:43 CET (freeze commit `7b7eaa8`, hash `f834df3b…9c09` over 35 files).
Runs: `ffRep` and `ffRepBank`, seeds 820300–821299, n = 1,000 per cell, both finished 2026-12-01 with exit 0
(16,000 records each, all 1,000 seeds). Analysis run 2026-12-03 at HEAD `7b7eaa8`, after a check that the
committed and working-copy files match the frozen hash. Full output: `results/freeform2_analysis.log`.

## Results

| | Estimate | 95% CI | Outcome |
|---|---|---|---|
| **R1** EU-ge − EU-blind, pooled impaired, free-form | **−0.0191** | [−0.0249, −0.0134] | **supported** (one-sided p < 0.0001) |
| R1 per cell | 6 of 6 cells below 0; 5 of 6 CIs below 0 | | D8 indep30: −0.0104 [−0.0215, +0.0002] |
| **R2** gain(free-form) − gain(bank) | +0.0003 | [−0.0024, +0.0032] | within ±0.01 |
| Same seeds, bank text: EU-ge − EU-blind | −0.0194 | [−0.0253, −0.0136] | |
| **R3** clean-channel identity | 0 of 2,000 negotiations differ | | holds |
| **R5** pooled with the first check (1,300 seeds) | −0.0172 | [−0.0224, −0.0121] | |

**R4, extractor on the 12,000 new texts:** issue correct 0.999 (5,463/5,468), relation correct 0.998
(5,455/5,468); back-references recognised 0.988 (2,996/3,031); gap hallucination 0.013 (39/3,031); a cue on
"neutral" texts 0.446 (1,562/3,501). The last value matches the first check (0.456): the writer often puts a hint
into messages meant to be neutral.

**Reading (as pre-registered):** R1 supported and R2 within ±0.01. With free-form text written by
`gpt-4.1-mini` the rule lowers the cost under loss, and using the bank does not change the conclusion. The first
check's F1 (−0.0107, CI touching 0, 300 seeds) was underpowered; the effect here is close to the main study's.

## Limits

- One writer and one extractor, both `gpt-4.1-mini`. On development seeds, texts by another vendor's model gave no
  gain (see "What was known before freezing"); this replication does not answer that.
- 7,756 of the 12,000 texts are distinct (64.6%), so variety in wording is limited.

## Deviations and record

- Both runs used `--procs 1` instead of the frozen `--procs 2`, because of low memory (7.2 GB RAM). This changes only
  how the work is split over processes; seeds, arms and code are as frozen.
- Co-author: the first author reported on 2026-12-01 at about 12:03, after the freeze and after both runs had
  started, and before any result was seen, that Mohammad Hossein Yaghmaee Moghaddam agreed. Whether the agreement
  was given before 11:43 is not recorded here.

## Addendum (2026-12-14)

Two sentences of the reading above go beyond the evidence and are withdrawn; the results do not change.
- "The first check's F1 (−0.0107, CI touching 0, 300 seeds) was underpowered." F1 had 319 of 10,000 bootstrap
  resamples on the null side and its interval included 0. No power target for that check makes this inference, and
  the replication does not show why F1 missed its threshold.
- "The writer often puts a hint into messages meant to be neutral." The extractor found a cue in 1,562 of 3,501
  "neutral" texts, but without independent readings it cannot be told how many of these cues the writer put in and
  how many the extractor added (as `RESULTS_freeform.md` and Supplementary Section S3 say).
