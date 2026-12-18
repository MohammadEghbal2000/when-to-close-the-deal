# When to Close the Deal: Communication-Aware Deadline Management for LLM-Assisted Emergency Flexibility Negotiation

**Authors:** Mohammad Eghbal Kordi (Dipartimento di Automatica e Informatica, Politecnico di Torino); Mohammad Hossein Yaghmaee Moghaddam (Ferdowsi University of Mashhad)

**Archived release for the paper:** tag `iotj-v2.2`, [doi:10.5281/zenodo.25363186](https://doi.org/10.5281/zenodo.25363186) (Zenodo; all versions: [doi:10.5281/zenodo.25363185](https://doi.org/10.5281/zenodo.25363185)).

Simulator (`commneg`), data and pre-registered analyses for the paper above. A DSO agent negotiates
emergency flexibility with an aggregator over a lossy field network; a burst filter and an
expected-utility closing rule decide **when to close**. The main study uses real LLM text through a
cached utterance bank (`bank/`), so reproducing the results needs no API access. The history below
starts with the earlier design (communication-aware confidence gating, proposal v2) and its tests.

## Layout

| File | What it implements (Proposal v2 section) |
|---|---|
| `commneg/config.py` | every parameter; `[v2]` = from the proposal, `[choice]` = must be frozen before test, `[fix]` = change found during implementation |
| `commneg/domain.py` | 8,330-bid grid, operator cost J, Uop, provider issue values, feasibility F (4.2) |
| `commneg/channel.py` | Gilbert–Elliott state shared by both directions, ARQ inside the budget, fragmentation, miss-rate matching, common random numbers (4.5) |
| `commneg/provider.py` | Boulware / Linear / Conceder / relative TFT, hint facts (some wrong), back-references (4.3) |
| `commneg/llm.py` | `MockLLM`: cue extractor, proposer, utterance writer. Error rates are parameters. Replace with a real backend (same 3 methods) |
| `commneg/opponent_model.py` | Bayesian model, 286 weight hypotheses × 20 concession hypotheses (time-dependent + reactive), C_model, decision confidence P_acc, in-reply-to view (5.1–5.2) |
| `commneg/gate.py` | rho_t, A_t, g_t; gate P and B2; hysteresis (4.6, 5.3–5.4) |
| `commneg/validator.py` | feasibility + utility band, repair by projection (5.5) |
| `commneg/dso.py` | Algorithm 1; `policy="tactic"` (v2) or `"target"` (option 1); Pareto filter; all bids in shadow mode; label Y_t |
| `commneg/protocol.py` | non-blocking rounds, accept + ack, receipt rule, outcome and trace |
| `commneg/metrics.py` | ECE (equal mass), OG, AUC, negotiation-level bootstrap, constrained logistic fit, risk-controlled tau_H |
| `commneg/parallel.py` | process-parallel map (results identical to serial) |
| `commneg/deadline.py` | **direction A**: Gilbert–Elliott burst filter, expected-utility closing rule (backward induction over rounds × channel state), clairvoyant reference |
| `scripts/run_pilot.py` | pre-declared pilot, G1 (literal and recalibrated) and G2 |
| `scripts/sweep_mechanism_c.py` | how strong LLM gap-hallucination must be before anything shows |
| `scripts/fit_gate.py` | validation (random modes), gate fit, thresholds, dry test B0/B1/B2/P/ORACLE/INFO |
| `scripts/run_pilot_decision.py` | option-1 go/no-go pilot on the decision event (P_acc vs actual acceptance) |
| `scripts/sweep_severity.py` | deadline × loss sweep: does the channel hurt outcomes anywhere? (incl. in-reply-to arm) |
| `tests/test_worked_examples.py` | every worked example in v2 as a unit test + a calibration test of the Bayes engine |
| `tests/test_option1.py` | Pareto filter, P_acc (time-dependent and TFT), normaliser accuracy, hysteresis cap, in-reply-to |
| `tests/test_deadline.py` | filter vs brute-force enumeration, planner vs hand example and Monte Carlo of the protocol, clairvoyant = planner on a perfect channel, fast multi-round P_acc = direct, filter arm = blind arm on clean |
| `scripts/run_direction_a.py` | direction-A arms (EU / INFO / NOISY × blind / heur / ge / clairv, B0) on any seed range |
| `scripts/analyze_direction_a.py` | pre-registered analysis (H1–H6, cluster bootstrap over seeds, Holm) |
| `PREREGISTRATION_direction_A.md` | frozen design, hypotheses and decision rules (also saved in the project) |

```
pip install numpy scipy pytest
python -m pytest -q tests                 # 123 tests; tests/test_main_tools.py needs a Git clone
python scripts/check_pilot_replay.py      # defaults still reproduce the pre-registered pilot
python scripts/run_pilot.py --n 200 --tag A_default        # v2 belief-level pilot
python scripts/sweep_mechanism_c.py 160
python scripts/run_pilot_decision.py --n 300 --tag v3      # option-1 decision-level pilot
python scripts/fit_gate.py 40 40
python scripts/sweep_severity.py 100
python scripts/run_direction_a.py --seed0 600000 --n 400 --tag pilotA --hold tactic \
    --arms EU-blind,EU-ge,EU-heur,EU-ge@bursty15,INFO-blind,INFO-ge,INFO-clairv,B0
python scripts/analyze_direction_a.py pilotA
```

## Changes to v2 forced by the implementation

1. **Offer likelihood normalised per hypothesis.** v2's `P(o|h,τ) ∝ exp(...)` used as a score over h is not a likelihood; hypotheses with few bids near ū get a free bonus. Fixed (`offer_norm=True`).
2. **Concession curve is unknown → joint posterior over (w, e, r).** With v2's single fixed curve the model is *worse than the prior mean* (L1 0.59 vs 0.64) for Boulware and Conceder opponents. Joint model: L1 0.32 (σ_o = 0.05).
3. **Cue likelihood meaning.** In v2's binary form, ℓ = 0.75 means the speaker names the true issue only 50% of the time (0.75 / (0.75 + 3·0.25)). `cue_form="categorical"` makes ℓ the probability of a correct cue. Decide which one the paper uses.
4. **Commitment rule for contracts.** A two-message handshake cannot guarantee common knowledge at a deadline (two generals). A side commits when it receives the other side's accept and acknowledges it; while its own accept is pending, the operator ignores received accepts and commits only on the acknowledgment of its own. The score counts a contract if either side committed, which without a crossing (both sides accepted) is the first receipt; `in_doubt` and `conflict` are counted separately. The main study's −0.0166 is scored by this rule of the frozen code; if the first receipt made the contract it would be −0.0147 (see "Commitment, crossings and inputs" below).
5. **Pilot G1 must be relative to clean.** See finding A.

## Option 1 (chosen 20 Oct 2026): the opponent model sets the concession

`agent.policy = "target"` (v2 behaviour kept as `"tactic"`).

- **Safe mode** = the operator's time-dependent tactic (unchanged).
- **Full mode** = offer the best bid for the operator among those the model predicts the provider accepts next round, with P_acc(b) ≥ 0.5. The model only uses this bid when it is at least as good as the tactic level u*(t), or in the last `lead` = 2 rounds. Otherwise it holds on the tactic band.
- **P_acc(b)** = Σ_{h,k} p(h,k)·1[U_h(b) ≥ T_{h,k}(t+1)], the model's own probability that the provider accepts b. This is the **decision confidence** and replaces C_model as the gate input. C_model and E_t are still logged for the H1 analysis.
- **Shrinkage** = the same rule with a stricter requirement P_acc ≥ p* + (1−p*)(1−C).
- **Acceptance rule** = AC_next: accept the provider's offer if it is at least as good as the bid I would send.
- **Validator**: in full mode the tactic band becomes a floor, Uop ≥ u_min.
- **Label Y_t** = 0 only if the safe bid would be accepted next round and the full bid would not, or if both would be accepted and the full bid gives up more than 0.01 Uop.
- **Reference methods**: `INFO` (full mode with the true provider), `ORACLE` (gate that knows Y_t).

Model changes needed for option 1:
6. **Reactive (TFT) hypotheses** in the concession family. Without them, the bids chosen for TFT providers were rated at 0.75 acceptance and accepted 0 of 62 times. A TFT hypothesis needs to know which DSO offers the provider has *seen*. The model assumes all its own offers were delivered. Under DSO→provider loss this assumption is wrong, which gives a real communication mechanism (common-ground uncertainty).
7. **Fast normaliser**: per-hypothesis utility histogram plus a precomputed table (error < 0.02 in log-likelihood). Runtime 0.13 s per negotiation.
8. **Hysteresis cap**: η ≤ (1 − τ_H)/2. Otherwise a risk-controlled τ_H near 1 makes full mode unreachable.

## Dry-pilot findings (mock LLM, 200 negotiations per condition, wide link)

**A. The model is overconfident on the clean channel already (OG ≈ +0.26).** The v2 rule "OG ≥ 0.10 in an impaired condition" passes with no communication effect at all. After recalibrating C_model on clean seeds (what B2 does anyway), the residual gap is ≈ 0.00 in every impaired condition (CI ±0.07).

**B. No residual overconfidence even with an extreme mock LLM.** Sweep: gap-hallucination 0 → 100%, high strength, back-references 30% → 60%, narrow link (unsupported cues up to 30%). Recalibrated OG stays between −0.05 and −0.02; G2 dAUC ≈ 0. Reason: ~20 numeric offers dominate a handful of cues, and content-independent loss is *ignorable* for a Bayesian posterior (Rubin 1976).

**C. The gate has no headroom in the current decision design.** Y_t base rate 0.86; C_model AUC for Y_t = 0.53; fitted gate weights on rho, A, g = 0. Always-full (B1) Jt 0.516 vs Oracle 0.520 (impaired). The full value of opponent modelling is B0 − B1 ≈ 0.04 Jt. Cause: every candidate lies on the operator's iso-utility band, so a wrong model only costs the provider's satisfaction (a second-order effect on acceptance time).

These are properties of the *design*, not of the mock LLM, so they will hold with a real LLM unless the design changes.

## Option-1 findings (20 Oct 2026, mock LLM)

Scripts: `scripts/run_pilot_decision.py --n 300` (log `results/pilot_decision_v3.log`), `scripts/fit_gate.py 40 40` (log `results/fit_gate_v3.log`), `scripts/sweep_severity.py 100` (log `results/sweep_severity.log`).

**D. Option 1 creates real stakes.** Dry test, 40 seeds × 20 cells per method:

| Method | Jt clean | Jt impaired | Agreement |
|---|---|---|---|
| B0 safe tactic | 0.497 | 0.504 | 0.73 |
| B1 always full | 0.483 | 0.494 | 0.73 |
| ORACLE gate (knows Y_t) | 0.454 | 0.465 | 0.78 |
| INFO (true provider) | 0.421 | 0.434 | 0.81 |

So a perfect gate is worth about 0.03 Jt (≈ €120 per event) and a perfect model about 0.06 Jt. Under v2's design these were about 0.004 and 0.04.

**E. The decision confidence P_acc is overconfident on the clean channel, and not because of communication.** On rounds where the model claims "the provider accepts this bid": P_acc 0.73 vs actual 0.41 (TFT 0.74 vs 0.17). Over *random* bids P_acc is well calibrated (ECE 0.05). The two causes:
  - the **optimizer's curse**: picking the best bid among those rated acceptable selects bids whose acceptability is overestimated (Smith & Winkler 2006);
  - **reactive vs time-dependent opponents cannot be told apart** while the DSO concedes on a fixed schedule: posterior mass on TFT hypotheses is 0.2–0.45 for TFT providers and about the same for Linear providers.

**F. Decision-event pilot: NO-GO for the communication hypothesis.** After recalibrating P_acc on clean seeds, the held-out gap in every impaired condition is between −0.005 and +0.027 (95% CIs about ±0.10). G2': ΔAUC −0.009 [−0.033, +0.017]. In the refit, the learned gates again give zero weight to confidence (θ₁ = 0, b = 0). P and B2 collapse to constant policies ("always full" and "always shrinkage").

**G. Why: ignorability.** For a Bayesian model with a correct likelihood, losing or delaying messages independently of their content (bursty loss included, since bursts depend on the channel state and not on content) keeps the posterior calibrated, only less sharp. A channel can bias beliefs only through a *non-ignorable* mechanism:
  1. timing misattribution: avoided here by using send timestamps;
  2. **common-ground failure**: a reactive provider acts on the DSO offers *it received*, while the model assumes it received all of them;
  3. LLM misreadings that depend on gaps: tested in sweep B, no detectable effect.

  Mechanism 2 is real but rare at 15% loss: the provider's anchor offer differs from the model's assumption in 1–4% of TFT rounds. The protocol fix is FIPA-ACL-style **in-reply-to**: each provider offer states which DSO offers it is based on (`model.reply_to=True`).

**H. The channel hurts outcomes through *time*, not beliefs** (`sweep_severity.py`, 100 seeds per cell, same seeds across channels). Increase in Jt versus clean:

| Deadline | Channel | B0 | B1 | INFO (true model) |
|---|---|---|---|---|
| D = 8 | bursty 15% | +0.069 | +0.064 | +0.088 |
| D = 8 | bursty 30% | +0.095 | +0.107 | +0.128 |
| D = 20 | bursty 30% | +0.058 | +0.049 | +0.058 |

The agent with *perfect* beliefs loses as much as the others, so better beliefs cannot recover this loss. At D = 8, agreement for INFO falls from 0.76 to 0.57 under 30% bursty loss. Tight deadlines also raise the value of modelling: at D = 8, B0 0.632 / B1 0.564 / ORACLE 0.523 / INFO 0.475. In-reply-to (B1rt) changes Jt by at most 0.009.

**I. Channel-aware timing helps a little** (`agent.channel_aware=True`; `sweep_timing.py`). The DSO concedes and closes on an effective deadline D_eff = t + (D − t)·q, where q is the smoothed round-trip success estimated from ρ_t (q = 1 on a clean channel). For B0 at D = 8 this recovers 0.019–0.033 Jt (≈ 2 SE, about 30% of the channel loss) and adds 4–6 points of agreement. For B1 and INFO the effect is within noise. This is a crude heuristic, not a designed policy.

## Verdict after option 1

The v2 hypothesis (communication evidence makes the confidence gate better) is now contradicted three ways:
1. **Theory:** ignorable loss does not bias a correct Bayesian model.
2. **Belief-level pilot:** finding A/B.
3. **Decision-level pilot:** finding F.

What the simulator *does* support:
- option 1 makes opponent modelling and gating worth real money (findings D and H);
- the channel's cost is lost time at tight deadlines (finding H);
- the same communication evidence is useful for *timing* (finding I).

Decision pending with the author: (A) communication-aware deadline management, (B) a decision-confidence gate against misspecification and the optimizer's curse, or (C) keep v2 and test with a real LLM.


## Direction A: communication-aware deadline management (chosen 20 Oct 2026)

**Idea.** Use the communication evidence to decide *when to close*, not whether to trust the model.

**Mechanism.** A Gilbert–Elliott filter turns the arrival record of provider messages (on time, late, missing) into P(burst now). The expected-utility closing rule (`policy="eu"`) runs backward induction over the remaining rounds × channel state, so it accounts for the chance that an offer, and later the accept, get through before the deadline. The same code with the channel model switched off is the blind arm, so the comparison isolates the channel model.

**Development findings (dev seeds only):**
- **Headroom with a perfect opponent model is large.** At D = 8 with 30% bursty loss, the blind planner loses 0.29 Jt against a clean channel. It waits for the provider's lowest threshold, which comes in the last round, exactly where bursts kill deals. The filter planner recovers about half of this, which is ~86% of what a clairvoyant agent recovers.
- **The learned-model planner first deadlocked against TFT**, with 0 agreements. The hold rule `tactic` (keep conceding on the safe path while waiting) fixed it. After the fix, the learned planner beats the v2 safe tactic on the clean channel (0.459 vs 0.510 at D = 8), and the filter beats the blind arm in all six impaired cells (pooled −0.024 Jt).
- **Not supported:** "opponent uncertainty acts as a hedge". In the noisy-oracle sweep, the channel-aware gain stays large at every noise level. Dropped before pre-registration.
- **Side finding:** the noisy oracle's acceptance probabilities are calibrated for each bid, but the planner's *chosen* bids are overestimated, because picking the best bid also picks the most favourable noise (the winner's curse again).

**Pre-registration:** `PREREGISTRATION_direction_A.md`, frozen at code hash `9feab32e…527f` before any pilot seed was run.

### Pre-registered pilot result (fresh seeds 600000–600399, 400 per cell): **GO**

Run with the frozen code (hash verified at start). Logs: `results/pilotA_run.log`, `results/pilotA_analysis.log`; figure: `results/fig_direction_a_pilotA.png`.

| Test | Estimate (Jt) | 95% CI | Verdict |
|---|---|---|---|
| **H1** EU-ge − EU-blind, pooled impaired | **−0.022** | [−0.031, −0.013] | **GO** (≤ −0.01 and CI < 0) |
| H2 cells with a gain | 6 of 6 | −0.002 to −0.041 | supported |
| H3 EU-ge − EU-heur | −0.008 | [−0.014, −0.002] | supported (Holm) |
| H4a clean: EU-ge vs EU-blind | 0 of 800 negotiations differ | — | supported |
| H4b wrong assumption on clean | +0.010 | [+0.002, +0.017] | supported (bound ≤ 0.02), but the cost is real |
| H5 INFO-ge − INFO-blind | −0.102 | [−0.117, −0.086] | supported |
| H5 share of the clairvoyant's gain | 80% | [76%, 83%] | — |
| H6 EU-ge − B0 (all 8 cells) | −0.048 | [−0.066, −0.031] | supported |

Agreement under loss rises by 7.0 points (EU-ge vs EU-blind). In money, at J₀ = €4,000 per event, H1 is about €88 per event and H5 about €400.

Jt (agreement) for the main arms:

| D | Channel | B0 | EU-blind | EU-ge | INFO-blind | INFO-ge | INFO-clairv |
|---|---|---|---|---|---|---|---|
| 8 | clean | 0.545 (0.66) | 0.477 (0.76) | 0.477 (0.76) | 0.401 (0.81) | 0.401 (0.81) | 0.401 (0.81) |
| 8 | bursty 15% | 0.615 (0.55) | 0.558 (0.64) | 0.555 (0.67) | 0.545 (0.62) | 0.495 (0.70) | 0.470 (0.72) |
| 8 | bursty 30% | 0.669 (0.47) | 0.631 (0.54) | 0.612 (0.60) | 0.669 (0.45) | 0.560 (0.63) | 0.534 (0.64) |
| 8 | indep 30% | 0.659 (0.48) | 0.628 (0.54) | 0.587 (0.65) | 0.657 (0.47) | 0.521 (0.69) | 0.497 (0.69) |
| 12 | clean | 0.524 (0.70) | 0.475 (0.75) | 0.475 (0.75) | 0.401 (0.81) | 0.401 (0.81) | 0.401 (0.81) |
| 12 | bursty 15% | 0.563 (0.64) | 0.536 (0.66) | 0.534 (0.69) | 0.517 (0.66) | 0.464 (0.76) | 0.436 (0.77) |
| 12 | bursty 30% | 0.603 (0.57) | 0.605 (0.56) | 0.575 (0.65) | 0.646 (0.49) | 0.508 (0.71) | 0.482 (0.72) |
| 12 | indep 30% | 0.596 (0.58) | 0.612 (0.54) | 0.574 (0.64) | 0.625 (0.52) | 0.501 (0.71) | 0.479 (0.72) |

**Reading.**
- A planner that is rational about the deadline but blind to the channel is fragile: it pushes agreement to the last rounds. INFO-blind under 30% loss is no better than the v2 safe tactic.
- The channel filter fixes most of this. The gain is large with an accurate opponent model (0.10 Jt) and smaller but reliable with the learned one (0.022 Jt).
- The gap between the two suggests the filter's value will grow as opponent models (LLMs) improve. That is an interpretation, not something this pilot tested.

**Not shown yet:**
- a real LLM as the DSO's proposer and writer (E1 covers the provider's voice and the cue extractor);
- narrow links, delay channels and measured traces;
- more than one misspecified channel model;
- a per-round cost of time;
- several providers at once.

## E1: real LLM through an utterance bank (21 Oct 2026, development only)

**What.** The provider now speaks real LLM text, and cues come from a real extractor. Model:
`gpt-4.1-mini-2025-04-14` (OpenAI), temperature 0, prompt `v1`. The bank was built once and is
cached in `bank/`. The simulation makes no API calls. Flag: `provider.utterance_source="bank"`
(default `"template"` keeps the pilot). Code: `commneg/llm_bank.py`; scripts
`build_utterance_bank.py`, `extract_bank.py`, `report_extractor.py`, `analyze_e1_dev.py`.

**Bank.** 560 texts: 8 facts × 3 strengths × 20 hint paraphrases, 60 back-references, 20 neutral
offers. 1,100 extractions. 1,127 API calls in all (about 287k input and 31k output tokens).

**Extractor quality** (`results/extractor_report_E1.txt`, 95% Wilson intervals):

| | Real extractor | MockLLM |
|---|---|---|
| Wrong issue, given a cue | 0.033 [0.021, 0.053] | 0.05 |
| Wrong relation | 0 of 480 | 0 |
| Cue with referent missing (gap hallucination) | **0 of 60** [0, 0.06] | **0.5** |
| Same, prompt without "messages were lost" | 0 of 60 [0, 0.06] | — |
| False cue on neutral offers | 0 of 20 | 0 |
| Strength exact | 0.44 | 1 |

- All 16 issue errors are duration texts that say "delivery timeframe", which can also mean the
  start time. They are kept as realistic misreads.
- Strength is read about one level too high (low → medium, medium → high). The opponent model
  therefore trusts cues more than it should. This is the main new error.
- **The mock's gap hallucination (0.5) is not supported.** This extractor never guessed a cue
  when the referent was missing, with or without being told that messages were lost.
- This holds for one model, one prompt and generated back-references. The system prompt still
  says "otherwise answer none", which discourages guessing. Another model, a prompt without that
  sentence, or back-references that half-name the issue may give a higher rate.

**Development run** (seeds 520000–520099, 100 per cell, EU-blind vs EU-ge, `hold=tactic`;
`results/e1_devrun.log`, `results/e1_dev_analysis.log`). Same seeds for both sources.

| | Template + MockLLM | Bank + real extractor |
|---|---|---|
| H1 EU-ge − EU-blind, pooled impaired | −0.018 [−0.038, −0.001] | −0.013 [−0.030, +0.003] |
| H2 cells with a gain | 5 of 6 | 5 of 6 |
| H4a clean identity | 0 differ | 0 differ |

- The filter's gain is a little smaller with the real extractor: +0.006 [−0.004, +0.017]. The
  difference is not significant at 100 seeds.
- Both arms do slightly better with the real extractor (Jt −0.010 for EU-blind, −0.006 for
  EU-ge, CIs touch 0). Fewer false cues give a better opponent model.
- These are development numbers with a quarter of the pilot's seeds. They are not a test.

**Windows note.** `pmap` now uses `spawn` when `fork` is missing and limits each worker to one
BLAS thread. Use `--procs 3` on a machine with little free memory.

## E3: wrong channel model (21 Oct 2026, development only)

**What.** The filter assumes one channel class; the true channel may be another (H-A4). Arms:
EU-blind, EU-ge (correct), and EU-ge@{clean, indep15, indep30, bursty15, bursty30}, on four true
channels × D ∈ {8, 12}. Seeds 520000–520099, 100 per cell, same seeds for all arms, `hold=tactic`,
template utterances. Run: `results/e3_devrun.log`; analysis: `scripts/analyze_e3.py`,
`results/e3_analysis.log`; figure: `results/fig_e3_heatmap_devE3.png`. No code in `commneg/` changed.

**Jt(EU-ge@assumed) − Jt(EU-blind)**, pooled over D (negative = the filter helps; 95% CI over seeds):

| Assumed \ true | clean | bursty 15% | bursty 30% | indep 30% |
|---|---|---|---|---|
| clean | 0 | 0 | 0 | 0 |
| indep 15% | **+0.017** [+0.004, +0.029] | +0.004 | **−0.027** [−0.055, −0.004] | −0.021 |
| indep 30% | **+0.027** [+0.013, +0.039] | −0.006 | **−0.038** [−0.073, −0.007] | −0.018 (correct) |
| bursty 15% | **+0.013** [+0.003, +0.022] | +0.001 (correct) | **−0.031** [−0.064, −0.003] | −0.019 |
| bursty 30% | **+0.027** [+0.014, +0.040] | +0.002 | **−0.038** [−0.073, −0.007] (correct) | −0.016 |

**Identity checks.** A correct assumption reproduces EU-ge exactly, and "assume clean" reproduces
EU-blind exactly (0 differing negotiations each).

**Reading.**
- **Whether there is loss matters more than its kind or rate.** On a lossy channel, every lossy
  assumption gives about the same gain. Against the correct filter, the cost of a wrong lossy
  assumption is within ±0.011 and never significant.
- **Assuming loss on a clean channel costs real money:** +0.013 to +0.027 Jt. That is as large as
  the filter's gain on bursty 30%. The pilot saw the same effect (H4b, +0.010).
- **Assuming a clean channel when there is loss loses the whole gain** (it is the blind arm).
- At bursty 15% the filter does not help under any assumption in this sample.
- So the risk is asymmetric and sits in one question: is the channel clean or not? A learned
  channel model (`ge-learned`, optional step 3) would mainly need to answer that. Not built.


## E2: channel realism (21 Oct 2026, development only)

**What.** (a) Narrow link: a message is split into k packets of 200 bytes (offers 2–4, accepts
1). New `channel_model="gek"`: the filter and planner know k (on time iff all packets are, lost
iff any is). (b) Delay-only channel: 15% or 30% of messages arrive 1–2 rounds late, none are
lost. The filter and planner now handle delays of d rounds; before, EU-ge crashed on this
channel. (c) Trace replay: not done on 21 Oct, because there were no measured traces; done later with a public
dataset (see "Measured traces" below). Code: `commneg/deadline.py` (`k_pmf`, `ge_params(kp)`, delay model), tests
`tests/test_e2_channel.py`; analysis `scripts/analyze_pairs.py`, `results/e2_analysis.log`.

**Shortcut.** An offer of ours that arrives late still counts as failed in the planner (as in
the pilot). Counting it needs several pending offers in the state.

**Results** (seeds 520000–520099, 100 per cell, `hold=tactic`; pooled over the impaired cells;
negative = lower operator cost):

| Comparison | Learned model (EU) | Perfect model (INFO) |
|---|---|---|
| (a) narrow: filter (1-packet) − blind | **−0.018** [−0.033, −0.004] | **−0.117** [−0.153, −0.082] |
| (a) narrow: filter (k-packet) − blind | −0.012 [−0.028, +0.003] | **−0.118** [−0.155, −0.083] |
| (a) narrow: k-packet − 1-packet | +0.006 [−0.001, +0.012] | −0.002 [−0.008, +0.004] |
| (b) delay: filter − blind | −0.005 [−0.025, +0.013] | — |

Clean-channel identities hold: 0 of 200 negotiations differ in every comparison.

**Reading.**
- **The filter still works on a narrow link.** The blind planner suffers more there (INFO-blind
  0.82 at D = 8, indep 30%), so the filter's gain with a perfect model is a bit larger than on
  the wide link in the pilot (−0.117 vs −0.102).
- **Knowing the packet count adds nothing.** The k-packet model is exact (it matches a Monte
  Carlo of the channel), but it does not beat the simple 1-packet model, with either opponent
  model. This agrees with E3: whether there is loss matters, not its exact rate.
- **On a delay-only channel the filter gains little** (−0.005, not significant). There is no
  hidden burst state to track; the planner only has to allow for late replies.

## E4: cost of time (urgency) (21 Oct 2026, development only)

**What.** New flag `domain.urgency_min_per_round` (Δ, default 0). Each round the earliest start
moves Δ minutes later, so feasible bids shrink as the talk goes on. Everyone sees the same
shrinking set: the provider (feasible set, Umax and concession per round), the operator
(candidates and band for the next round) and the opponent model (Umax per hypothesis per round,
offer normaliser per round, acceptance 0 for a bid that is no longer feasible). Implemented for
`policy="eu"` only; other policies raise an error when Δ > 0. Δ × D must stay ≤ 90 min (the last
start on the grid is 19:00). Tests: `tests/test_e4_urgency.py` (brute-force P_acc under urgency,
nested sets, clean identity). Δ = 0 is unchanged (pilot replay OK).

**Run.** Seeds 520000–520099, 100 per cell, EU-blind vs EU-ge, `hold=tactic`. Δ = 0 is the E1
template run on the same seeds. Logs: `results/e4_devrun.log`, `results/e4_analysis.log`.

| Δ (min/round) | Filter gain, pooled impaired | Cells with a gain | Jt change, EU-ge vs Δ = 0 |
|---|---|---|---|
| 0 | −0.018 [−0.038, −0.001] | 5 of 6 | — |
| 3 | −0.015 [−0.034, +0.001] | 4 of 6 | +0.005 [+0.002, +0.009] |
| 7 | −0.010 [−0.022, −0.000] | 3 of 6 | +0.028 [+0.002, +0.055] |

**Reading.**
- Urgency costs the operator, as it should: at Δ = 7, Jt rises by about 0.03, most at D = 12
  (clean: 0.49 → 0.55), where the window shrinks the most.
- **The filter's gain shrinks as time gets more expensive.** At D = 8 it stays (−0.010 to −0.045
  per impaired cell at Δ = 7). At D = 12 with Δ = 7 it is gone (+0.001 to +0.005). The change
  against Δ = 0 is not significant at 100 seeds (+0.008 [−0.007, +0.025]).
- A likely reason: when waiting is costly, the blind planner already closes early, because its
  model knows the feasible set shrinks. The channel then adds little extra reason to close.
- Cost: each negotiation is about 6× slower under urgency (a normaliser table per feasible set).
  Not profiled; optimise before a large run.

## E5: opponent-model quality axis (21 Oct 2026, development only)

**What.** New flag `agent.pacc_mix` λ (analysis only, default 0): the planner uses
P = λ·P_true + (1 − λ)·P_model. Runner arm `MIX<λ>-<cm>`. Identities (tested,
`tests/test_e5_mix.py`): MIX0 = EU (learned model), MIX1 = INFO (true acceptance). Seeds
520000–520099, 100 per cell, λ ∈ {0, 0.25, 0.5, 0.75, 1}. Logs: `results/e5_devrun.log`,
`results/e5_analysis.log`.

| λ | Jt blind | Jt filter | Filter gain, pooled impaired | Agreement blind / filter |
|---|---|---|---|---|
| 0 (learned) | 0.617 | 0.599 | −0.018 [−0.038, −0.001] | 0.55 / 0.61 |
| 0.25 | 0.586 | 0.566 | −0.019 [−0.039, −0.002] | 0.59 / 0.65 |
| 0.5 | 0.579 | 0.558 | −0.021 [−0.039, −0.005] | 0.59 / 0.65 |
| 0.75 | 0.581 | 0.560 | −0.021 [−0.039, −0.005] | 0.58 / 0.64 |
| 1 (true) | 0.640 | 0.545 | **−0.095** [−0.130, −0.062] | 0.49 / 0.65 |

Gain at λ = 0.75 minus gain at λ = 0: −0.003 [−0.019, +0.014]. At λ = 1 minus λ = 0:
−0.077 [−0.111, −0.044].

**Reading.**
- **"The filter matters more as opponent models improve" holds only at the end.** The gain is
  flat (about −0.02) from λ = 0 to 0.75 and jumps only when the model is exact.
- The jump comes from the blind arm, not the filter. With the filter, cost falls steadily as the
  model improves (0.599 → 0.545). The blind arm improves with partial knowledge, then gets worse
  with perfect knowledge (0.581 → 0.640): sure of the provider's lowest threshold, it waits for
  the last rounds, where bursts kill deals. A little model uncertainty protects it.
- So the filter's large value is protection against confident waiting. It grows sharply as the
  acceptance model approaches certainty, not smoothly with model quality.

## Sensitivity: second extractor model (21 Oct 2026)

`gpt-4o-mini-2024-07-18` (`LLM_MODEL_ID_SENS`) ran the same 1,100 extractions on the same bank
texts (`results/extractor_report_E1_gpt-4o-mini-2024-07-18.txt`). Same picture: issue misread
0.035, relation wrong 2/480, **gap hallucination 0/60 with both prompts**, false cues 0/20. Strength
is inflated even more (exact 0.37; most "low" read as medium or high). Both models are from one
vendor; that is a limit.

## Validation runs and power analysis (21 Oct 2026, seeds 700000–700199)

Planning only, not results. V1: the pilot's eight arms with real LLM text (`source=bank`),
200 seeds per cell. V2: urgency 7 min/round, EU-blind vs EU-ge. Logs:
`results/validation_run.log`, `results/power_main.log`; script `scripts/power_main.py`
(tests `tests/test_power.py`).

| Estimand | Estimate | sd per seed | Seeds for 90% power (estimate / conservative) |
|---|---|---|---|
| H1 EU-ge − EU-blind, impaired | −0.014 | 0.084 | 836 / not reachable under the pilot rule |
| H3 EU-ge − EU-heur | −0.005 | 0.061 | 1,864 / not reachable |
| H4b wrong assumption on clean (margin 0.02) | +0.007 | 0.060 | 292 / 888 |
| H5 INFO-ge − INFO-blind | −0.098 | 0.170 | 40 / 56 |
| H6 EU-ge − B0 | −0.043 | 0.141 | 144 / 288 |
| HU urgency changes the gain | +0.009 | 0.102 | 1,632 / not reachable |

- **With real LLM text the effect is smaller than in the pilot** (−0.014 vs −0.022 with
  MockLLM), close to the pilot's GO threshold of −0.01.
- At 1,000 seeds per cell, a standard superiority test (one-sided 0.025) has power 0.96 if the
  true effect is −0.010 and 1.00 at −0.014. The pilot rule (point ≤ −0.01 and CI < 0) has power
  0.50 at −0.010. H3 has power 0.63.
- HU is not powered at any feasible size, and urgency runs are slow (V2: 70 min for 3,200
  negotiations, against 12.5 min for 12,800 in V1).

## Main study (pre-registered, 24 Oct 2026): H1 supported

Seeds 810000–810999, real LLM text, frozen design and analysis (`PREREGISTRATION_main.md`). Full report:
`RESULTS_main.md`. H1 (EU-ge − EU-blind, pooled impaired): **−0.0166 [−0.0227, −0.0108]**, supported and
beyond the smallest effect of interest (−0.01); 6 of 6 impaired cells; agreement +6.2 points. H3, H4b, H5, H6
supported (Holm). H5: −0.108, 82% of the clairvoyant gain. Sensitivity with the second extractor: −0.0168.
Exploratory urgency: the gain mostly disappears (−0.005).

## Free-form check (pre-registered, 24 Oct 2026): the bank does not change the result

Seeds 820000–820299, 300 per cell, EU-blind vs EU-ge. Every provider message has its own LLM-written text
(`commneg/freeform.py`, built once by `scripts/build_freeform.py`, cached in `bank/freeform_*.jsonl`); the same
seeds were also run with bank text. Full report: `RESULTS_freeform.md`. The gain is the same with free-form and
bank text (difference −0.0001 [−0.0047, +0.0045]). F1 (gain with free-form text below 0) is not supported on these
300 seeds: −0.0107 [−0.0227, +0.0006], and the same with bank text (−0.0106). Gap hallucination on free-form
back-references: 2.1%.

## Free-form replication (pre-registered, 1 Dec 2026): R1 supported

`PREREGISTRATION_freeform2.md`, seeds 820300–821299, 1,000 per cell, the first check's design with new texts
(`bank/freeform_rep_*.jsonl`, 12,000 texts, 7,756 distinct). Full report: `RESULTS_freeform2.md`. Gain with
free-form text **−0.0191 [−0.0249, −0.0134]**, 6 of 6 impaired cells; difference from bank text +0.0003
[−0.0024, +0.0032]; clean channel identical; pooled with the first check (1,300 seeds) −0.0172 [−0.0224, −0.0121].
Deviation: `--procs 1` instead of 2 (memory).

## Learned channel model (13 Nov 2026, development only)

**What.** Until now the burst filter was given the channel class. `commneg/ge_learn.py` fits it instead: a
two-state hidden Markov model is fitted with the Baum-Welch algorithm to a delivery log of n past messages (on
time, late, lost) from an independent realisation of the true channel. The fitted transition matrix and
per-state probabilities replace `deadline.ge_params`; the frozen filter and planner are unchanged. A log without
a miss gives the clean model. Arm `EU-ge@bw<n>` in `scripts/run_ext.py` (the runner for everything added after
the main freeze; the frozen files are not touched). Tests: `tests/test_ge_learn.py` (likelihood against the sum
over all state paths, recovery of known parameters, clean-channel identity).

Seeds 560000-560199, 200 per cell, real LLM text (`source=bank`). Logs: `results/bw_devrun.log`,
`results/bw_analysis.log`.

| Filter parameters | Gain over EU-blind, pooled impaired | Difference from the true parameters |
|---|---|---|
| true channel class | -0.0142 [-0.0281, -0.0011] | |
| fitted, 100 messages | -0.0127 [-0.0257, -0.0006] | +0.0015 [-0.0017, +0.0048] |
| fitted, 300 messages | -0.0143 [-0.0281, -0.0013] | -0.0001 [-0.0031, +0.0025] |
| fitted, 1000 messages | -0.0134 [-0.0268, -0.0006] | +0.0008 [-0.0010, +0.0028] |

**Reading.**
- A filter fitted to a few hundred messages keeps the whole gain; 100 messages are already enough. In no cell
  does a fitted filter differ from the true one by more than 0.007.
- On the clean channel the log has no miss, the fitted model is the clean one, and 0 of 400 negotiations differ
  from the blind planner. This removes the main risk found in E3 (a lossy assumption on a clean channel).
- Limit: the log comes from the same stationary channel as the negotiation. A channel that changes between the
  log and the emergency is not covered. Development seeds only; not a confirmatory result.

## Measured traces (14 Nov 2026, development only)

Public IEEE 802.15.4g SUN traces (Tuset-Peiro et al., Data 5(3):64, 2020; 11 nodes × 3 modulations = 33 links,
one message per minute for 103 days). `commneg/traces.py`; `scripts/build_traces.py` rebuilds
`bank/traces_uoc.npz` (not in the repository) from the public files; summary `results/traces_report.txt`. Channel
`trace` in `scripts/run_ext.py`; the filter is fitted to the same link's 300 messages just before the negotiation.
Seeds 580000–580399, D ∈ {8, 12}, real LLM text. Logs: `results/trace_analysis.log`, `results/trace_analysis_c.log`.

| | All 800 | No miss (535) | Miss ≤ 20% (98) | Miss > 20% (167) |
|---|---|---|---|---|
| EU-ge@bw300 − EU-blind | +0.0005 [−0.0068, +0.0070] | +0.0030 [+0.0017, +0.0045] | +0.0219 [+0.0068, +0.0416] | −0.0203 [−0.0526, +0.0081] |
| INFO-ge@bw300 − INFO-blind | −0.0352 [−0.0496, −0.0223] | +0.0016 [+0.0008, +0.0025] | −0.0497 [−0.0990, −0.0103] | −0.1443 [−0.1991, −0.0937] |

With the learned opponent model the fitted filter gives **no net gain** on measured traces: a small cost on good
links cancels the gain on bad ones. With the exact opponent model it gains. Logs of 100 or 1,000 messages, or a
filter started from the state at the end of the log (`bwc`), change little.

## LLM proposer, further extractors and writers (Nov 2026, development only)

Exploratory: development seeds, no pre-registration, no correction for multiple comparisons.

- `commneg/llm_proposer.py`: a real LLM writes the operator's offers (three per round: ambitious, balanced,
  conceding); the validator drops infeasible offers and offers below the reservation; the closing rule decides
  when to send. Responses are cached in `bank/proposals.jsonl` by `scripts/build_proposals.py`; runs need no API
  access. Prompts p3-p6 were screened on 10 other seeds before p3 and p6 were run. Seeds 570000-570099, filter's
  gain (EU-ge or LLM-ge minus blind) pooled over the six impaired cells (`results/llm_devrun100_p236.log`):

| Offers written by | Gain | Significant cells |
|---|---|---|
| numeric planner | -0.0240 [-0.0429, -0.0071] | 3 better |
| `gpt-4.1-mini`, p2 | -0.0000 [-0.0053, +0.0051] | 1 worse (D8 bursty30) |
| `gpt-4.1-mini`, p3 | -0.0014 [-0.0115, +0.0076] | none |
| `gpt-4.1-mini`, p6 | -0.0102 [-0.0204, -0.0015] | 1 better (D12 indep30), 1 worse (D12 bursty15) |

  Only one of the three prompts shows a gain. The numeric planner is better than p6 by 0.159 [0.124, 0.197].
- Cue extractor of another vendor (`gemini-3.5-flash-lite`, `bank/extractions_extra.jsonl`) on the bank's texts:
  issue and relation correct 0.973, gap hallucination 0/60, false cues on neutral texts 2/20. No negotiations have
  been run with it.
- Texts written by another vendor (`gemini-3.1-flash-lite`, `bank/freeform_gemini_*.jsonl`), read by the main
  extractor, seeds 576000-576099 (`results/freeform_gemini_devrun.log`): issue correct 0.957, gap hallucination
  25/326. Gain +0.0034 [-0.0085, +0.0146]; with bank text on the same seeds -0.0038 [-0.0153, +0.0074]; difference
  +0.0071 [+0.0010, +0.0142]. No gain is seen on these seeds, and it is smaller with the Gemini texts.
- Validator on LLM-written offers (`scripts/count_validator.py devLLM100p236`, replay of the cached run, 0 of
  4,800 results differ; `results/validator_llm.log`): of about 20,000 distinct offers per arm it rejected 50% (p2),
  33% (p3), 26% (p6), almost all below the operator's reservation floor (at most 11 per arm infeasible for another
  reason); all three offers were rejected in 2.3% (p2), 0.7% (p3), 0.05% (p6) of rounds.
- One burst filter for several providers (`scripts/check_shared_filter.py`, seeds 590000–591999, 2,000 runs of 12
  rounds, `results/shared_filter.log`): pooling the arrivals of K = 2–8 links improves the prediction of one
  link's next message (Brier −0.005 to −0.011) when all links share one burst state, and worsens it (+0.011 to
  +0.065) when they have separate states. Prediction only; the negotiation cost was not tested.
- Cue extractor `gemma-4-26b-a4b-it` (open weights, another vendor; `scripts/report_extractor_extra.py`,
  `results/extractor_report_E1_gemma-4-26b-a4b-it.txt`) on the bank's texts: issue and relation correct 0.965,
  exact strength 0.398 (it reads most hints as stronger than meant), false cues on neutral texts 0/20, gap
  hallucination 0/60. Replay of the main study (seeds 810000–810999) with its cues: `mainSensGemma`,
  EU-ge − EU-blind pooled impaired −0.0171 [−0.0233, −0.0113], all six cells below 0, clean cells 0 of 2,000 differ
  (`results/main_sens_gemma_analysis.log`; main extractor −0.0166). Sensitivity check, not pre-registered;
  replicated on fresh seeds in a pre-registered study (section below).

## Controls: where the gain comes from (4 Dec 2026, development only)

Seeds 596000–596999 (`devCtlA`–`devCtlD`, merged with `scripts/merge_arms.py`), the main design, bank text.
Arms in `commneg/controls.py` and `scripts/run_ext.py`: STAT-ge (belief held at the stationary distribution: knows
the average loss, not the current state), LEAD1-blind (blind planner whose horizon ends one round early; L = 1 was
the best fixed lead on seeds 595000–595199, `devLeadTune`), NOCUE (bids only), TRUECUE (the intended cue of each
message, no LLM reading). Pooled over the six impaired cells unless stated:

| Comparison | Jt difference [95% CI] |
|---|---|
| EU-ge − EU-blind | −0.0197 [−0.0262, −0.0135] |
| EU-ge − STAT-ge, bursty cells | +0.0009 [−0.0012, +0.0031]; identical on the independent cells |
| EU-ge − LEAD1-blind | −0.0106 [−0.0161, −0.0052] |
| LEAD1-blind − EU-blind, clean | +0.042 (D = 8), +0.023 (D = 12) |
| TRUECUE-ge − TRUECUE-blind | −0.0211 [−0.0277, −0.0146]; minus the bank-cue gain −0.0014 [−0.0043, +0.0016] |

With longer bad periods (P(B→G) 0.10 and 0.05 instead of 0.30, seeds 597000–597199, `devLongBurst`,
`results/longburst_analysis.log`) EU-ge − STAT-ge is −0.0008 [−0.0067, +0.0054]. **The gain comes from planning
with the link's delivery probabilities; tracking the current burst state added nothing on these channels.** A
fixed earlier close does worse under loss and costs on the clean channel. A confirmatory run is pre-registered in
`PREREGISTRATION_controls.md`.

## Controls (pre-registered, frozen 5 Dec 2026): K1, K2 and K3 supported

`PREREGISTRATION_controls.md`, seeds 830000–830999, runs `ctlA`–`ctlD`, analysis `scripts/analyze_controls.py ctl`
(`results/controls_analysis.log`). Full record, including runs that stopped and were started again:
`RESULTS_controls.md`. Pooled over the six impaired cells unless stated:

| Test | Jt difference [95% CI] | Outcome |
|---|---|---|
| K1 EU-ge − STAT-ge, bursty cells, within ±0.01 | −0.0006 [−0.0024, +0.0013] | supported |
| K2 EU-ge − LEAD1-blind | −0.0085 [−0.0133, −0.0039] | supported |
| K3 NOCUE-ge − NOCUE-blind | −0.0183 [−0.0254, −0.0115] | supported |

Holm, one-sided alpha 0.025. The main gain EU-ge − EU-blind was −0.0212 [−0.0281, −0.0143]; LEAD1-blind costs
+0.0279 [+0.0185, +0.0371] on the clean channel. The gain comes from planning with the link's delivery
probabilities, not from tracking its current burst state, and it does not need the LLM cues.

## Open-weight extractor (pre-registered, frozen 13 Dec 2026): G1 and G2 supported

`PREREGISTRATION_gemma.md`, seeds 840000–840999, runs `gemO` (main extractor) and `gemG` (`gemma-4-26b-a4b-it`),
analysis `scripts/analyze_gemma.py gemO gemG` (`results/gemma_analysis.log`, full record `RESULTS_gemma.md`).
Pooled over the six impaired cells:

| Test | Jt difference [95% CI] | Outcome |
|---|---|---|
| G1 EU-ge − EU-blind with Gemma's cues | −0.0145 [−0.0205, −0.0089] | supported |
| G2 gain with Gemma − gain with main extractor, within ±0.01 | −0.0017 [−0.0035, −0.0000] | supported |

Holm, one-sided alpha 0.025. With the main extractor the gain on these seeds was −0.0128 [−0.0187, −0.0073];
clean cells 0 of 2,000 differ in both runs. The gain does not depend on which vendor's model reads the cues.

## Further checks (4 Dec 2026)

- Late offers (`scripts/count_delayed.py main`, replay of the main study, 0 of 24,000 results differ;
  `results/delayed_offers.log`): 2.9% (EU-blind), 3.0% (EU-ge), 2.0% (INFO-blind) and 2.9% (INFO-ge) of the
  agreements under loss came from an operator offer that reached the provider late, which the planner does not
  credit.
- Decision latency (`scripts/time_planner.py`, `results/planner_latency.log`): EU-ge, bursty 30%, 1,759 decisions,
  median 21.5 ms, 99th percentile 36.6 ms on one laptop core.
- Measured traces by node and time (`scripts/analyze_trace_blocks.py`, `results/trace_blocks.log`): with the 11
  nodes as bootstrap clusters the learned-model gain is +0.0005 [−0.0043, +0.0055] and the exact-model gain −0.0352
  [−0.0505, −0.0218]; leaving out one node moves them within [−0.0014, +0.0021] and [−0.0386, −0.0290].
- Decorrelated directions (`--channels tracedec`, `commneg/traces_dec.py`: the operator's messages come from an
  independent window of the same link; seeds 580000–580399, `results/trace_analysis_dec.log`): −0.0009 [−0.0073,
  +0.0051] (learned) and −0.0356 [−0.0497, −0.0231] (exact), as with the shared direction.
- `scripts/rebuild_all.py` also rebuilds the free-form checks, the traces, the LLM offers, the other vendor's
  writer, stale state and the post hoc analyses into `results/rebuild/`; all numbers match the committed logs.

## Post hoc checks (14 Dec 2026)

Exploratory or descriptive; no registered result changes. `scripts/report_posthoc.py` prints all of them
(`results/posthoc_analysis.log`, `results/posthoc_report.json`); `docs/EXHIBITS.md` maps each number to its command.

- One-state planner ONE-ge (`commneg/onestate.py`, `scripts/run_onestate.py --seed0 830000 --n 1000 --tag ctlE
  --hold tactic --source bank --arms ONE-ge --procs 1`, `tests/test_onestate.py`): the planner of EU-ge with one
  channel state whose on-time, late and lost probabilities are the stationary averages of the true two-state model.
  It ran once on the controls seeds (14 Dec 2026, 10:55–11:38, UTC+1, one process), paired with the stored `ctl`
  arms. ONE-ge − EU-blind under loss −0.0205 [−0.0275, −0.0137] (bursty −0.0164, independent −0.0287); EU-ge −
  ONE-ge −0.0007 [−0.0022, +0.0009] (bursty cells −0.0010 [−0.0033, +0.0014]); STAT-ge − ONE-ge −0.0003 [−0.0016,
  +0.0010]. ONE-ge has the same final cost as EU-ge and STAT-ge on the independent cells and as EU-blind on the
  clean cells (0 of 2,000 differ). In these settings the link's average delivery probabilities sufficed for the gain;
  this does not show that they are necessary.
- Contract audit (`scripts/audit_contracts.py main 810000 1000`, `results/audit_contracts_main.log` and `.json`):
  a replay of the 12,000 impaired negotiations of EU-blind and EU-ge of the main study; 0 differ from the stored
  records. Contracts in doubt: 1,607 and 1,176, of them an accept of the aggregator received without an
  acknowledgment in 1,534 and 1,140. No lost accept was credited. Counting only confirmed contracts, EU-ge − EU-blind
  is −0.0734 [−0.0823, −0.0648]. In all 93,188 planning steps the best bid was worth at least holding, and all 1,203
  accepts of the operator's agent were worth at least the hold value.
- Event replay (`scripts/audit_events.py main 810000 1000`, `results/audit_events_main.json` and `.log`; it replaced
  an unfinished per-round script): every accept, acknowledgment, commitment and offer below the floor of the same
  12,000 negotiations; 0 differ from the stored records. See the next section.
- When agreements close (main study, all records): under loss 30% of EU-blind's agreements and 53% of EU-ge's were
  confirmed before the last round (INFO-blind 4%, INFO-ge 52%); on the clean channel 34% (EU) and 2% (INFO).
- Inference ledger (raw and Holm p, resample counts, Monte Carlo SE), cue contrasts per arm, long-burst pooling,
  the paired trace contrast and the radio arithmetic: `scripts/report_posthoc.py`. Cell intervals of the main pairs:
  `results/main_pairs.log`; K1 per bursty cell: `results/ctl_K1_cells.log`.
- Window manifest of the trace replays: `scripts/trace_windows.py 580000 400` → `results/trace_windows.csv` (link,
  segment, window, fitting prefix, second window, overlap flags; needs the rebuilt traces).
- `docs/EXHIBITS.md` (exhibit map), `CITATION.cff`, `requirements.txt` (package versions used).

## Commitment, crossings and inputs (14 Dec 2026)

Descriptive; no registered result changes. Numbers from `scripts/report_posthoc.py` (section 8 of
`results/posthoc_analysis.log`) unless stated.

- Commitment rules of the frozen code: an agent with no accept pending commits to the latest accept it receives and
  acknowledges it. The aggregator does so even with its own accept pending; the operator, while its accept is
  pending, ignores received accepts and commits only on the acknowledgment of its own. The score records a contract
  if at least one side committed. Without a crossing (both sides sent an accept) the first accept to arrive makes
  the contract (11,786 negotiations, 0 differ).
- Crossings (impaired cells, main study): 91 with EU-blind and 123 with EU-ge; 45 and 102 ended with a contract, always
  on the bid accepted by the operator (13 and 14 of them in doubt); in 33 and 15 no contract formed although the operator
  had received the aggregator's accept. Per crossing: `results/audit_crossings_main.csv` (214 rows).
- EU-ge − EU-blind under four scorings of the same negotiations: frozen −0.0166 [−0.0227, −0.0108]; first receipt
  makes the contract −0.0147 [−0.0207, −0.0091]; every crossing fails −0.0106 [−0.0174, −0.0041]; only confirmed
  contracts −0.0734 [−0.0823, −0.0648].
- Contracts in doubt that became binding in round D: 1,433 of 1,607 (EU-blind) and 1,022 of 1,176 (EU-ge). An
  aggregator dispatching on its own unacknowledged accept would have acted without a contract 440 and 342 times
  (486 and 363 with the failed crossings). Dispatch is not simulated.
- Offers below the operator's floor: 2,371 (EU-blind) and 2,052 (EU-ge), all in round D, where the safe tactic's
  bid may lie up to 0.03 below the floor; no agreement below the floor in any of the 64,000 stored negotiations.
- `tests/test_eu_rules.py`: the branches of the agent's round (pending accept, round D, hold with an inferior safe
  bid, floor).
- Inputs: `scripts/input_manifest.py --traces-src <clone of wine-uoc/wisun_traces>` writes
  `results/input_manifest.csv` (rows, keys and SHA-256 of every LLM cache in `bank/`; Git blob id and SHA-256 of each
  trace input at commit 66c350d; content digest of `bank/traces_uoc.npz`) and checks that converting the 11 public
  files again reproduces the trace arrays exactly (it did on 14 Dec 2026).
- Withdrawn wording: two sentences of `RESULTS_freeform2.md` (addendum there); the long-burst pool in
  `RESULTS_controls.md` (addendum there).
- Offline rebuild (`scripts/offline_rebuild.sh`, log `results/offline_rebuild.log`, 15 Dec 2026, commit a9d97e6): in
  a fresh clone with Python's network connections blocked and no API key set, the traces were rebuilt from the public
  files, the pilot replay printed OK and `scripts/rebuild_all.py` reproduced every tracked output byte for byte except
  `results/rebuild/traces.log`, which gained 29 lines (the devTraceDec sections, the same as in
  `results/trace_analysis_dec.log`; committed since). The log predates the changes of 16 Dec 2026: post hoc files
  renamed, the time split of the trace replay by whole seeds, and failed steps reported in the exit status.
