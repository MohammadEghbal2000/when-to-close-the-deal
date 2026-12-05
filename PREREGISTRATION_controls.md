# Pre-registration: controls for the source of the filter's gain

**Status: FROZEN.** No negotiation on seeds 830000–830999 had been run when it was frozen. The results are reported
in full whatever they show.

**Frozen:** 2026-12-05 02:03 WEST, at commit `887d87c`, before any negotiation on its seeds was run.
**Code and data:** sha256 `44495cd8a32e095dc5dad5c40320df4409d5caaf9dfacbea6ecf119a48933003` over the 32 files listed in
`results/FROZEN_HASH_controls.txt` (`commneg/*.py`, the run, merge and analysis scripts, the bank texts and
extractions), name + committed content (`scripts/freeze_hash.py results/FROZEN_HASH_controls.txt controls`).

## Aim

The main study (`PREREGISTRATION_main.md`, seeds 810000–810999) found that the channel-aware closing rule
(EU-ge) lowers the operator's cost under loss compared with the same planner that assumes perfect delivery
(EU-blind). EU-ge differs from EU-blind in two ways: it knows the average loss of the link, and it tracks the
link's current state from the arrival of the provider's messages. It also closes earlier. This study asks
where the gain comes from:

1. Does tracking the current burst state add to knowing the average loss? (EU-ge vs STAT-ge)
2. Is the gain more than a fixed earlier close? (EU-ge vs LEAD1-blind)
3. Does the gain need the cues that the LLM extracts from the provider's text? (NOCUE arms)

## What was known before freezing

The arms and the closing lead were chosen on development seeds, and the hypotheses below were written after
the development runs listed here. They are therefore a replication of development findings on fresh seeds.

- 3 Dec 2026, seeds 595000–595199 (`devLeadTune`, impaired cells): the fixed lead L was tuned against
  EU-blind. LEAD1 −0.0118 [−0.0270, +0.0036], LEAD2 +0.0050, LEAD3 +0.0250, LEAD4 +0.0365; L = 1 was chosen.
- 4 Dec 2026, seeds 596000–596999 (`devCtl`, all arms of this plan), pooled over the impaired cells unless
  stated: EU-ge − EU-blind −0.0197 [−0.0262, −0.0135]; EU-ge − STAT-ge on the bursty cells +0.0009
  [−0.0012, +0.0031], identical on the independent cells; EU-ge − LEAD1-blind −0.0106 [−0.0161, −0.0052];
  LEAD1-blind − EU-blind on clean +0.042 (D = 8) and +0.023 (D = 12); TRUECUE-ge − TRUECUE-blind −0.0211
  [−0.0277, −0.0146]; NOCUE-ge − NOCUE-blind −0.0235
  [−0.0301, −0.0169]; NOCUE-ge − EU-ge over all eight cells +0.0103 [+0.0068, +0.0141]. All clean-channel identities
  held (`results/controls_dev_analysis.log`, run with this plan's analysis script).
- 4 Dec 2026, seeds 597000–597199 (`devLongBurst`, bursty 30% with P(B→G) = 0.30, 0.10 and 0.05): EU-ge −
  STAT-ge −0.0008 [−0.0067, +0.0054].
- Because the development runs found no difference between EU-ge and STAT-ge, K1 was changed from a superiority
  test (EU-ge better) to an equivalence test before freezing.

## Arms

All arms use the main study's learned opponent model, bank text, extractor and prompt, the wide link and the
safe tactic as hold rule (`--hold tactic`), unless stated.

| Arm | What it is |
|---|---|
| EU-blind | planner that assumes perfect delivery (main study) |
| EU-ge | planner with the burst filter (main study) |
| STAT-ge | EU-ge, but the belief about the link state is held at the stationary distribution of the true channel model: it knows the average loss, not the current state (`commneg/controls.py`, `belief="stationary"`) |
| LEAD1-blind | EU-blind whose planning horizon ends one round before the last offer round: a fixed earlier close (`close_lead=1`) |
| NOCUE-blind, NOCUE-ge | EU-blind / EU-ge with the cue likelihood set to 0.5 for every strength: the opponent model learns from bids only |
| TRUECUE-blind, TRUECUE-ge | EU-blind / EU-ge with the intended cue of every message passed directly, without misreading or invented back-references (structured cues instead of LLM text) |

## Design

| Item | Value |
|---|---|
| Conditions | D ∈ {8, 12} × {clean, bursty 15%, bursty 30%, independent 30%}; wide link |
| Seeds | **830000–830999**, n = 1,000 per cell, never used before; the same seeds in every arm and condition |
| Runs | four runs of two arms each on the same seeds, merged with `scripts/merge_arms.py` (refuses different seeds) |
| No API calls | all texts and extractions are cached in `bank/` |

## Hypotheses and analyses

Inference: cluster bootstrap over seeds, 10,000 resamples (the pilot's frozen functions), one-sided p-values as
in the main study. No exclusions. Negative = the first arm lowers the cost.

- **K1 (equivalence).** Jt(EU-ge) − Jt(STAT-ge), pooled over the four bursty cells, lies within ±0.01, the main
  study's smallest effect of interest: two one-sided tests, each at the Holm-adjusted level; p is the larger of
  the two one-sided p-values (`scripts/analyze_controls.py`).
- **K2.** Jt(EU-ge) − Jt(LEAD1-blind), pooled over the six impaired cells, is below 0.
- **K3.** Jt(NOCUE-ge) − Jt(NOCUE-blind), pooled over the six impaired cells, is below 0.

K1–K3 form one family: Holm at one-sided alpha 0.025.

**Descriptive (95% CI, no test):** EU-ge − EU-blind (the main comparison on new seeds); EU-ge − STAT-ge on the
two independent cells (expected near 0: there the current state carries no information); STAT-ge − EU-blind;
LEAD1-blind − EU-blind on impaired and on clean cells (the cost of closing early when nothing is lost);
NOCUE-ge − EU-ge and TRUECUE-ge − EU-ge over all eight cells (what the cues are worth);
TRUECUE-ge − TRUECUE-blind; the gain with bids only and with structured cues minus the gain with bank cues.
Clean-channel identities: EU-ge, STAT-ge vs EU-blind; NOCUE-ge vs NOCUE-blind; TRUECUE-ge vs TRUECUE-blind.

**Power.** From the development standard errors at n = 1,000: K2 (−0.0106, SE 0.0028) has power 0.92 at the
strictest Holm level (one-sided 0.0083) and 0.97 at 0.025; K1 (+0.0009, SE 0.0011, margin ±0.01) and K3 (−0.0235,
SE 0.0017) have power above 0.99. If the true K2 effect is half the development estimate, its power at 0.025 is 0.47.

## Runs and analysis (after freezing)

```
py -3.12 scripts/run_ext.py --seed0 830000 --n 1000 --tag ctlA --hold tactic --source bank --arms EU-blind,EU-ge --procs 1
py -3.12 scripts/run_ext.py --seed0 830000 --n 1000 --tag ctlB --hold tactic --source bank --arms STAT-ge,LEAD1-blind --procs 1
py -3.12 scripts/run_ext.py --seed0 830000 --n 1000 --tag ctlC --hold tactic --source bank --arms NOCUE-blind,NOCUE-ge --procs 1
py -3.12 scripts/run_ext.py --seed0 830000 --n 1000 --tag ctlD --hold tactic --source bank --arms TRUECUE-blind,TRUECUE-ge --procs 1
py -3.12 scripts/merge_arms.py ctl ctlA ctlB ctlC ctlD
py -3.12 scripts/analyze_controls.py ctl
```

## What each outcome will mean

- **K1 supported:** tracking the current burst state adds less than 0.01 to knowing the average loss; the gain
  comes from planning with the link's delivery probabilities. **Not supported:** the difference may be as large
  as the smallest effect of interest; the paper reports the interval and does not attribute the gain.
- **K2 supported:** the rule is more than closing one round earlier. **Not supported:** a tuned fixed lead does
  as well under loss; the paper reports this next to its cost on the clean channel.
- **K3 supported:** the gain does not need the LLM cues. **Not supported:** the gain depends on the cues.

All results are reported in full whatever they show.
