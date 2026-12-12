# Pre-registration: the main result with an open-weight extractor of another vendor

**Status: FROZEN.** No negotiation on seeds 840000–840999 had been run when it was frozen. The results are reported
in full whatever they show.

**Frozen:** 2026-12-13 00:40 WEST, at commit `7c81757`, before any negotiation on its seeds was run.
**Code and data:** sha256 `49b998fb37b8649bb52c813a6042ed6f2cad3b376816211ea3119cf9b114a57d` over the 33 files listed in
`results/FROZEN_HASH_gemma.txt` (`commneg/*.py`, the run and analysis scripts, the bank texts and both extraction
files), name + committed content (`scripts/freeze_hash.py results/FROZEN_HASH_gemma.txt gemma`).

## Aim

In the main study (`PREREGISTRATION_main.md`, seeds 810000–810999) the cues in the provider's text were read by
`gpt-4.1-mini`, and the sensitivity check used a second model of the same vendor. This study asks whether the
main result (H1: EU-ge lowers the operator's cost under loss compared with EU-blind) holds when an open-weight
model of another vendor reads the cues, and whether the size of the gain depends on which model reads them.

## What was known before freezing

The hypotheses below were written after the results listed here. This study is therefore a replication of a
sensitivity result on fresh seeds.

- 30 Nov – 5 Dec 2026: `gemma-4-26b-a4b-it` read the 560 bank texts with the main study's prompt, schema and
  temperature 0 (`bank/extractions_extra.jsonl`). On the 480 labelled hints: issue and relation correct 0.965,
  exact strength 0.398 (it reads most hints as stronger than meant), false cues on neutral texts 0/20, gap
  hallucination 0/60 (`results/extractor_report_E1_gemma-4-26b-a4b-it.txt`).
- `gemini-3.5-flash-lite` also read the bank texts (issue and relation 0.973); no negotiation has been run with
  its cues, and it is not part of this study. Gemma was chosen because its weights are open.
- 11 Dec 2026, replay of the main study's seeds 810000–810999 with Gemma's cues (`mainSensGemma`,
  `results/main_sens_gemma_analysis.log`): EU-ge − EU-blind pooled impaired −0.0171 [−0.0233, −0.0113], all six
  impaired cells below 0, clean cells 0 of 2,000 differ; with the main extractor on the same seeds −0.0166.
- 13 Dec 2026, from the same two runs: gain with Gemma minus gain with the main extractor −0.0005, standard
  error over seeds 0.0010 (this plan's analysis script gives −0.0005 [−0.0025, +0.0014]).

## Arms and runs

Two runs on the same seeds, each with the arms EU-blind and EU-ge of the main study (learned opponent model, bank
text, the wide link, the safe tactic as hold rule). The runs differ only in the model that reads the cues:

| Run | Extractor |
|---|---|
| `gemO` | `gpt-4.1-mini-2025-04-14`, the main study's extractor (`bank/extractions.jsonl`) |
| `gemG` | `gemma-4-26b-a4b-it`, open weights (`bank/extractions_extra.jsonl`) |

## Design

| Item | Value |
|---|---|
| Conditions | D ∈ {8, 12} × {clean, bursty 15%, bursty 30%, independent 30%}; wide link |
| Seeds | **840000–840999**, n = 1,000 per cell, never used before; the same seeds in both runs, arms and conditions |
| No API calls | all texts and extractions are cached in `bank/` |
| Check | the analysis script refuses runs whose seeds or settings differ, other than the extractor |

## Hypotheses and analyses

Inference: cluster bootstrap over seeds, 10,000 resamples (the pilot's frozen functions), one-sided p-values as
in the main study. No exclusions. Negative = the first arm lowers the cost.

- **G1.** With Gemma's cues, Jt(EU-ge) − Jt(EU-blind), pooled over the six impaired cells, is below 0.
- **G2 (equivalence).** The gain with Gemma's cues minus the gain with the main extractor's cues, pooled over the
  six impaired cells, lies within ±0.01, the main study's smallest effect of interest: two one-sided tests; p is
  the larger of the two one-sided p-values.

G1 and G2 form one family: Holm at one-sided alpha 0.025 (`scripts/analyze_gemma.py`).

**Descriptive (95% CI, no test):** the gain with the main extractor (the main comparison on new seeds); the gain
in each impaired cell with each extractor; EU-blind and EU-ge with Gemma's cues minus the same arm with the main
extractor's cues, over all eight cells. Clean-channel identity: EU-ge and EU-blind agree in every clean
negotiation, in both runs.

**Power.** From the replay on seeds 810000–810999 at n = 1,000: G1 (−0.0171, SE 0.0030) and G2 (−0.0005,
SE 0.0010, margin ±0.01) both have power above 0.99 at the strictest Holm level (one-sided 0.0125). If the true
gain is half the replay's estimate, G1 has power 0.71 at 0.0125 and 0.80 at 0.025.

## Runs and analysis (after freezing)

```
py -3.12 scripts/run_ext.py --seed0 840000 --n 1000 --tag gemO --hold tactic --source bank --arms EU-blind,EU-ge --procs 1
py -3.12 scripts/run_ext.py --seed0 840000 --n 1000 --tag gemG --hold tactic --source bank --arms EU-blind,EU-ge --extractor gemma-4-26b-a4b-it --procs 1
py -3.12 scripts/analyze_gemma.py gemO gemG
```

## What each outcome will mean

- **G1 supported:** the gain does not need the main study's extractor; an open-weight model of another vendor
  gives it too. **Not supported:** the gain may depend on the extractor; the paper reports this.
- **G2 supported:** the size of the gain changes by less than 0.01 between the two extractors. **Not supported:**
  the difference may be as large as the smallest effect of interest; the paper reports the interval.

All results are reported in full whatever they show.
