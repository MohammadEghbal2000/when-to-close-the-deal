# Pre-registration: free-form replication with more provider instances

**Status: DRAFT, not frozen.** No seed 820300–821299 has been run. It is frozen only after the authors have read
it, the free-form texts and their extractions are built, and the hash below is filled in. The results will be
reported in full whatever they show.

**Frozen:** (date and commit, when frozen)
**Code and data:** sha256 (to be filled in) over the files listed in `results/FROZEN_HASH_freeform2.txt`
(`commneg/*.py`, the run and analysis scripts, the bank, and the new free-form texts and extractions), name +
committed content (`scripts/freeze_hash.py results/FROZEN_HASH_freeform2.txt freeform2`).

## Aim

The pre-registered free-form check (`PREREGISTRATION_freeform.md`, seeds 820000–820299) found that the bank does
not change the filter's gain (F2: −0.0001 [−0.0047, +0.0045]), but its own superiority test F1 was not supported
on 300 instances (−0.0107 [−0.0227, +0.0006]). This replication asks the same question with more instances:
with one LLM-written text generated for every provider message, does the channel-aware closing rule lower the
operator's cost under loss?

## What was known before freezing

The design (arms, seeds, n, tests) was drafted before the runs below and was not changed after them.
- The first check: F1 not supported (above).
- 30 Nov 2026, development seeds 576000–576099: with texts written by `gemini-3.1-flash-lite` the filter gave no
  gain (+0.0034 [−0.0085, +0.0146]); with bank text on the same seeds −0.0038 [−0.0153, +0.0074]; difference
  +0.0071 [+0.0010, +0.0142]. This replication uses only texts by `gpt-4.1-mini` and does not answer whether the
  gain holds with another writer.
- `gpt-4.1-mini-2025-04-14` is shut down by its provider on 14 Jan 2027, so the texts are built before that date.

## Design

| Item | Value |
|---|---|
| Texts | as in the first check: one message per (seed, k), content fixed by the provider's own random stream; `gpt-4.1-mini-2025-04-14`, temperature 0, prompt `ff1`, persona chosen by the seed. Built before freezing into `bank/freeform_rep_texts.jsonl` and `bank/freeform_rep_extractions.jsonl` (`scripts/build_freeform.py --set rep`); no API call during the runs |
| Extractor | the main study's extractor and prompt (`v1`) |
| Arms | EU-blind, EU-ge |
| Conditions | D ∈ {8, 12} × {clean, bursty 15%, bursty 30%, independent 30%}; wide link |
| Seeds | **820300–821299**, n = 1,000 per cell, never used before; the same seeds in every arm and condition |
| Comparison run | the same seeds with the bank texts (`--source bank`), for a paired comparison |

The frozen files of the first check are not changed: the new texts live in their own files, read through
`commneg/freeform_ext.py` (set `rep`).

## Hypotheses and analyses

Inference: cluster bootstrap over seeds, 10,000 resamples (the pilot's frozen functions). No exclusions.

- **R1 (primary).** With free-form text, Jt(EU-ge) − Jt(EU-blind), pooled over the six impaired cells, is below
  0 (95% CI entirely below 0).
- **R2 (descriptive).** The difference between the filter's gain with free-form text and with bank text on the
  same seeds, with its 95% CI. A difference within ±0.01 means the bank does not change the conclusion.
- **R3.** On the clean channel EU-ge and EU-blind are identical.
- **R4 (descriptive).** Extractor quality on the new texts: issue and relation accuracy on hints, false cues on
  neutral texts, gap hallucination on back-references whose referent is missing.
- **R5 (descriptive).** R1 pooled with the first check's 300 seeds (1,300 seeds).

**Power.** In the first check the per-seed standard deviation of the pooled difference was 0.102. At n = 1,000 the
standard error of R1 is 0.0032; the one-sided test at 0.025 has power 0.91 if the true effect is −0.0107 (the
first check's estimate) and 1.00 if it is the main study's −0.0166.

## Runs and analysis (after freezing)

```
py -3.12 scripts/run_freeform_ext.py --set rep --seed0 820300 --n 1000 --tag ffRep --procs 2
py -3.12 scripts/run_direction_a.py --seed0 820300 --n 1000 --tag ffRepBank --hold tactic --source bank --arms EU-blind,EU-ge --procs 2
py -3.12 scripts/analyze_pairs.py ffRep EU-ge:EU-blind              # R1, R3
py -3.12 scripts/analyze_e1_dev.py ffRepBank ffRep                  # R2: gain(free-form) - gain(bank)
py -3.12 scripts/report_freeform_ext.py --set rep --seeds 820300-821299   # R4
py -3.12 scripts/analyze_pooled_runs.py ffFree ffRep                # R5
```

R5 is computed by concatenating the per-seed differences of `ffFree` and `ffRep` and bootstrapping over the
1,300 seeds with the same function.

## What each outcome will mean

- **R1 supported and R2 within ±0.01:** with free-form text the rule lowers the cost under loss, and the bank
  does not change the conclusion.
- **R1 supported, R2 outside ±0.01:** the gain holds but its size depends on how the provider writes; reported as
  a limitation.
- **R1 not supported:** with free-form text the gain is not shown; reported in full, next to the main study.

## Texts as built (30 Nov 2026, before freezing)

12,000 messages (5,468 hints, 3,501 neutral, 3,031 back-references) and the 10,168 extractions they need; none is
missing. Cost: 5.05 M prompt and 0.71 M completion tokens.

**The texts are not all different.** Temperature 0 and a limited set of personas often give the same prompt and so
the same text: 7,756 of the 12,000 texts are distinct (64.6%); one text occurs 71 times. The first check had 2,764
distinct texts of 3,600 (76.8%), which its report did not state. The negotiations differ by seed in all other
respects, and the bootstrap is over seeds. This limits how much variety in wording the check covers.
