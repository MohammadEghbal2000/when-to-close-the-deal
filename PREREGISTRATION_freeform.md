# Pre-registration: free-form LLM provider (sensitivity check for the utterance bank)

**Status: FROZEN.** No seed 820000–820299 had been run when it was frozen. The results are reported in full
whatever they show.

**Frozen:** 2026-10-24 15:28 CEST, at commit `32d9081`, before any of its seeds was run.
**Code and data:** sha256 `501fde5f4951ac907cd89081fbaacbbbb1096a4c22370a494f3445674c14c92d` over the files in `results/FROZEN_HASH_freeform.txt` (`commneg/*.py`, the run
and analysis scripts, the bank and the free-form texts and extractions), name + committed content
(`scripts/freeze_hash.py ... freeform`).

## Aim

The main study (`PREREGISTRATION_main.md`) uses an utterance bank: 560 fixed LLM texts reused by every
negotiation. Does the main result depend on that bank? Here every provider message has its own text,
written by the same LLM in a persona chosen by the seed, and the cue extractor reads these texts.

## Design

| Item | Value |
|---|---|
| Texts | `commneg/freeform.py`: one message per (seed, k), k = the provider's k-th message, content fixed by the provider's own random stream (tested to be independent of the round); `gpt-4.1-mini-2025-04-14`, temperature 0, prompt `ff1`, persona = style and business chosen by the seed. Built before freezing: 3,600 texts and their extractions, all cached, no API call during the runs |
| Extractor | the main study's extractor and prompt (`v1`) |
| Arms | EU-blind, EU-ge (as in the main study) |
| Conditions | D ∈ {8, 12} × {clean, bursty 15%, bursty 30%, independent 30%}; wide link |
| Seeds | **820000–820299**, n = 300 per cell, never used before; the same seeds in every arm and condition |
| Comparison run | the same seeds with the bank texts (`--source bank`), for a paired comparison |

## Hypotheses and analyses

Inference: cluster bootstrap over seeds, 10,000 resamples. No exclusions.

- **F1.** With free-form text, Jt(EU-ge) − Jt(EU-blind), pooled over the six impaired cells, is below 0
  (95% CI entirely below 0).
- **F2 (descriptive).** The difference between the filter's gain with free-form text and with bank text on the
  same seeds, with its 95% CI and two-sided bootstrap p. A difference within ±0.01 means the bank does not
  change the conclusion.
- **F3.** On the clean channel EU-ge and EU-blind are identical.
- **F4 (descriptive).** Extractor quality on the free-form texts: issue and relation accuracy on hints, false
  cues on neutral texts, and the gap-hallucination rate on back-references whose referent is missing.

**Power** (per-seed sd 0.084 from validation): at n = 300 the SE of F1 is 0.0049; power 0.92 if the true effect
equals the main study's −0.0166.

## Runs and analysis (after freezing)

```
py -3.12 scripts/run_freeform.py --seed0 820000 --n 300 --tag ffFree --procs 3
py -3.12 scripts/run_direction_a.py --seed0 820000 --n 300 --tag ffBank --hold tactic --source bank --arms EU-blind,EU-ge --procs 3
py -3.12 scripts/analyze_pairs.py ffFree EU-ge:EU-blind          # F1, F3
py -3.12 scripts/analyze_e1_dev.py ffBank ffFree                 # F2: gain(B) - gain(A), B = free-form
py -3.12 scripts/report_freeform.py                              # F4
```

## What each outcome will mean

- **F1 supported and F2 within ±0.01:** the main result does not depend on the bank.
- **F1 supported, F2 outside ±0.01:** the gain holds but its size depends on how the provider writes; reported
  as a limitation.
- **F1 not supported:** the main result may depend on the bank; reported in full.
