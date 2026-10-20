# Extension plan (proposal v3, Section 7)

Do the extensions in this order: **E1 → E3 → E2 → E4 → E5**. Each one ends with its
acceptance checks. Development seeds only (520000–599999). After all five: validation runs
(700000+), power analysis, `PREREGISTRATION_main.md`, then the main study (800000+).

---

## E1 — Real LLM through an utterance bank (most important)

**Goal.** Replace the stand-in LLM with a real one for (a) the provider's utterances and (b) cue
extraction, with about 1,000 API calls in total, all cached, and no API calls during
simulation.

**Why a bank.** The provider's hint facts form a small set: relation {top, flex} × issue
{q, s, d, c} = 8 facts, × 3 strengths. Paraphrases of these facts can be generated once and
reused by every negotiation. The number of calls then depends on the size of the bank, not on
the number of negotiations.

**Steps**
1. `scripts/build_utterance_bank.py`. For each fact × strength, ask the LLM for 20 distinct
   paraphrases written as an aggregator in an emergency flexibility negotiation. Also 20
   back-references ("as I said before…" without naming the issue) and 20 neutral offer
   utterances. Write `bank/utterances.jsonl` with fields
   `{id, kind, fact, strength, text, model, prompt_version}`.
2. `scripts/extract_bank.py`. Run the cue extractor once per bank text, with JSON output
   `{issue, relation, strength, refers_back}`. For back-references, run it once per context:
   referent received (8 possible facts) or referent missing. Cache the results in
   `bank/extractions.jsonl`, keyed by `sha256(model + prompt_version + context + text)`.
3. `commneg/llm_bank.py`: class `BankLLM` with the same interface as `MockLLM`. `extract()`
   only looks up the cache and raises an error on a missing key.
4. New flag `provider.utterance_source = "template"` (default) or `"bank"`. Bank items are
   picked deterministically from (seed, round).
5. `scripts/report_extractor.py`: accuracy against the true facts (issue, relation), confusion
   matrix, unsupported-cue rate for back-references whose referent is missing (the real
   gap-hallucination rate), compared with `MockLLM`'s `p_misread` and `p_gap_hallucination`.

**Model and budget.** Use a small, inexpensive model for both generation and extraction, and
pin its exact id in `config.py` (check the current model list and prices first). Calls:
about 24×20 + 60 generation items in batches, plus about 700–1,000 extraction calls.

**Acceptance**
- All tests pass; `check_pilot_replay.py` prints OK (the defaults still use `MockLLM`).
- Unit tests for `BankLLM` (cache hit, missing key raises, deterministic choice).
- The extractor report.
- A development run of EU-blind vs EU-ge with `utterance_source="bank"` on seeds 520000+.

---

## E3 — Wrong channel model (cheap)

**Goal.** Measure the cost of a wrong channel assumption (hypothesis H-A4).

**Steps**
1. Run arms `EU-ge@<assumed>` for assumed ∈ {clean, indep15, indep30, bursty15, bursty30} on
   every true channel (the `@` syntax already exists in `run_direction_a.py`).
2. Plot a heatmap of Jt(EU-ge@assumed) − Jt(EU-blind) per (assumed, true) pair.
3. Optional: `channel_model="ge-learned"`, which estimates the channel parameters online from
   arrivals (a grid posterior over p_gb, p_bg and the loss levels) instead of assuming them.

**Acceptance.** Heatmap with paired confidence intervals; tests for `ge-learned`, if built
(for example, it recovers known parameters on long synthetic sequences).

---

## E2 — Channel realism

**a) Narrow link (fragmentation).** Generalize `deadline.ge_params` to k packets per message:
on time = (1 − p^n_in)^k, lost = 1 − (1 − p^n_tot)^k, late = the rest. Our own k is known
from the message size; the provider's k comes from its size distribution. Test against a
Monte Carlo of `Channel.transmit`.

**b) Delay-only channel.** Messages can be 1–2 rounds late. Extend the filter's observation
model (late by d rounds) and the planner (a late offer still counts if it arrives by D). Add
unit tests.

**c) Trace replay.** New channel `"trace"`: per-round states or per-message outcomes read from
a CSV; the seed picks the starting offset. **Ask the user for real traces; never invent data.**

**Acceptance.** Tests for each part; clean-channel identity; development runs.

---

## E4 — Cost of time (urgency)

New flag `domain.urgency_min_per_round` (default 0): the earliest start moves later by Δ
minutes each round, so the feasible bids shrink as the talk goes on. Feasibility must then
depend on the round in the validator, the provider and the model (`accept_prob_rounds` must
use the feasible set of round s).

**Acceptance.** With Δ = 0 the results are identical (replay OK); tests for the per-round
feasibility.

---

## E5 — Opponent-model quality axis

New flag `agent.pacc_mix` λ ∈ [0, 1] (analysis only): P = λ·P_true + (1 − λ)·P_model. Sweep
λ ∈ {0, 0.25, 0.5, 0.75, 1} and measure the filter's gain against λ. This tests the
interpretation that the rule matters more as opponent models improve.

