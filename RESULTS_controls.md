# Results: controls for the source of the filter's gain (PREREGISTRATION_controls.md)

Pre-registration frozen 2026-12-05 02:03 WEST (commit `887d87c`, freeze record `02abddf`, hash `44495cd8…3003` over
32 files). Runs `ctlA`–`ctlD`, seeds 830000–830999, n = 1,000 per cell, each 16,000 records, all with exit 0.
Merged with `merge_arms.py` (64,000 records). Analysis run 2026-12-11 17:43 at HEAD `02abddf`, after a check that the
committed and working-copy files match the frozen hash. Full output: `results/controls_analysis.log`
(`results/controls_ctl.json`).

## Results

| | Estimate | 95% CI | Outcome |
|---|---|---|---|
| **K1** EU-ge − STAT-ge, pooled bursty, within ±0.01 | −0.0006 | [−0.0024, +0.0013] | **supported** (both one-sided p < 0.0001) |
| **K2** EU-ge − LEAD1-blind, pooled impaired | −0.0085 | [−0.0133, −0.0039] | **supported** (one-sided p 0.0006) |
| **K3** NOCUE-ge − NOCUE-blind, pooled impaired | −0.0183 | [−0.0254, −0.0115] | **supported** (one-sided p < 0.0001) |

Holm over K1–K3 at one-sided alpha 0.025: all three supported.

**Descriptive (no test):**

| | Estimate | 95% CI |
|---|---|---|
| Main gain EU-ge − EU-blind, impaired | −0.0212 | [−0.0281, −0.0143] |
| STAT-ge − EU-blind, impaired | −0.0208 | [−0.0277, −0.0142] |
| EU-ge − STAT-ge, independent cells | 0 | identical |
| LEAD1-blind − EU-blind, impaired | −0.0126 | [−0.0207, −0.0046] |
| LEAD1-blind − EU-blind, clean | +0.0279 | [+0.0185, +0.0371] (D = 8: +0.040; D = 12: +0.016) |
| TRUECUE-ge − TRUECUE-blind, impaired | −0.0207 | [−0.0277, −0.0138] |
| gain(NOCUE) − gain(bank cues) | +0.0029 | [−0.0023, +0.0081] |
| gain(TRUECUE) − gain(bank cues) | +0.0005 | [−0.0025, +0.0035] |
| NOCUE-ge − EU-ge, all cells (value of the LLM cues) | +0.0087 | [+0.0053, +0.0120] |
| TRUECUE-ge − EU-ge, all cells | +0.0006 | [−0.0013, +0.0025] |

Clean-channel identities: EU-ge = EU-blind, STAT-ge = EU-blind, NOCUE-ge = NOCUE-blind and TRUECUE-ge = TRUECUE-blind
in all 2,000 clean negotiations.

**Reading (as pre-registered):**
- K1 supported: tracking the current burst state adds less than 0.01 to knowing the average loss. The gain comes
  from planning with the link's delivery probabilities.
- K2 supported: the rule is more than closing one round earlier. The tuned fixed lead also costs 0.016–0.040 on the
  clean channel, where the rule costs nothing.
- K3 supported: the gain does not need the LLM cues. The cues lower every arm's cost by about 0.009, as much as the
  intended cues do.

The development run (`devCtl`, seeds 596000–596999, `results/controls_dev_analysis.log`) gave the same picture.

## Limits

- Bad periods of 3.3 rounds on average. With bad periods of 10 or 20 rounds the result rests on a development run
  of 200 seeds (`devLongBurst`, EU-ge − STAT-ge −0.0008 [−0.0067, +0.0054]); it was not part of this test.
- One text bank and one extractor (`gpt-4.1-mini`), as in the main study.
- LEAD1-blind is the best fixed lead on tuning seeds; it is not the best possible fixed-lead rule for every cell.

## Deviations and record

No change to arms, seeds, code or analysis. Some runs stopped before they finished and were started again with the
same command. A run that stops writes no result file, so nothing from those attempts entered the analysis.

- 2026-12-05 02:29–02:30: the first attempt of all four parts stopped at start-up with a memory error ("paging
  file too small"), before any negotiation finished (`results/ctl_confirm_run_*_startfail1.log`). Cause: too
  little free memory on the machine (7.2 GB RAM), with other programs open.
- Part A was started again at 02:35 and finished at 10:33 (`results/ctl_confirm_run_A.log`).
- Parts B–D were queued after A, but the queue stopped when its controlling session ended. They were started on
  2026-12-11, after a new check that the code matches the frozen hash.
- 2026-12-11 14:11: the first attempt of part B ended without output or result (the process was closed; empty
  `results/ctl_confirm_run_B_killed1.log`). It was started again at 14:32 and finished at 15:39. Part C ran
  15:39–16:51 and part D 16:51–17:43, each on its first attempt.
- All runs used `py -3.12 -u` (unbuffered output) with output redirected to the log; the arguments are the
  registered ones.

## Addendum (2026-12-14)

- The plan's power paragraph printed a standard error of 0.0017 for K3 from the development run. The correct value is
  0.0034 (per-seed standard deviation 0.1065 at n = 1,000). K3's power is still above 0.99. The analysis, the test
  and the result do not change.
- "The cues lower every arm's cost by about 0.009" is too broad. Over all eight cells, removing the cues raised the
  cost of EU-ge by 0.0087 [0.0053, 0.0120] (higher in 8 of 8 cells, interval above zero in 6) and of EU-blind by
  0.0065 [0.0016, 0.0114] (higher in 8 of 8, interval above zero in 2). The intended cues changed the cost of
  EU-ge by +0.0006 [−0.0013, +0.0025] and of EU-blind by +0.0003 [−0.0025, +0.0030]. Descriptive; from
  `scripts/report_review2.py`, section 4 (`results/review2_analysis.log`).
- Times in this file are UTC+01:00. "WEST" is how the Git shell of this machine names that offset.
- "Limits" above gives −0.0008 [−0.0067, +0.0054] for bad periods of 10 or 20 rounds. That value pools all three
  settings of the development run (3.3, 10 and 20 rounds). The two longer settings alone give −0.0012 [−0.0099,
  +0.0080], and 3.3 rounds alone +0.0001 [−0.0010, +0.0012] (`scripts/report_review2.py`, section 5). Development
  data, not part of K1.
