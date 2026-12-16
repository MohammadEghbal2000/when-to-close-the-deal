# Exhibit map

Where every table, figure and key number of the paper and its Supplementary Material comes from. All commands run
from the repository root with `py -3.12`. None of them calls an API: LLM texts and readings are cached in `bank/`.
`scripts/rebuild_all.py` re-runs every analysis below that does not re-run a simulation and writes the later ones to
`results/rebuild/`; compare its output with the logs named here.

Raw results are `results/direction_a_<tag>.json` (one record per negotiation). Seeds per tag are in the
pre-registrations and in `README.md`.

## Main paper

| Exhibit or number | Output | Command (inputs) |
|---|---|---|
| Fig. 1 (architecture) | drawn in the manuscript | no data |
| Fig. 2 (filter effect per cell) | `results/fig_direction_a_main.png` | `scripts/figure_direction_a.py main` (`direction_a_main.json`) |
| Table I: H1–H6, second extractor; urgency (Results) | `results/main_analysis.log` | `scripts/analyze_main.py main --sens mainSens --urg mainUrg7` |
| Table I: F1, F2 | `results/freeform_analysis.log` | see `rebuild_all.py` (`ffFree`, `ffBank`) |
| Table I: R1, R2, R5 | `results/freeform2_analysis.log` | see `rebuild_all.py` (`ffRep`, `ffRepBank`) |
| Table I: G1, G2 | `results/gemma_analysis.log` | `scripts/analyze_gemma.py gemO gemG` |
| Cell intervals of H1 and H5 (Results) | `results/main_pairs.log` | `scripts/analyze_pairs.py main EU-ge:EU-blind INFO-ge:INFO-blind` |
| Contracts in doubt (1,607 and 1,176; −0.073) | `results/doubt_analysis.log` | `scripts/analyze_doubt.py main` |
| Contract states, accept-rule check | `results/audit_contracts_main.json`, `.log` | `scripts/audit_contracts.py main 810000 1000` (replay, about 1 h) |
| Accepts, acknowledgments, commitments, crossings, offers below the floor | `results/audit_events_main.json`, `.log` | `scripts/audit_events.py main 810000 1000` (replay, about 2 h) |
| Closing time and contracts in doubt (Results): crossings, four scorings, binding rounds, dispatch counts | `results/posthoc_analysis.log` (section 8), `results/audit_crossings_main.csv` | `scripts/report_posthoc.py` (reads both audit files) |
| One-state planner (ONE-ge) | `results/direction_a_ctlE.json` | `scripts/run_onestate.py --seed0 830000 --n 1000 --tag ctlE --hold tactic --source bank --arms ONE-ge --procs 1` (about 50 min) |
| p-values, MCSE, radio and filter arithmetic, INFO-blind vs B0, cue contrasts, long bursts, trace difference, ONE-ge, audits | `results/posthoc_analysis.log`, `results/posthoc_report.json` | `scripts/report_posthoc.py` |
| When agreements close (30% and 53% before the last round) | `results/posthoc_analysis.log` (section 9) | `scripts/report_posthoc.py` (`direction_a_main.json`) |
| Late offers (2.9%, 3.0%) | `results/delayed_offers.log` | `scripts/count_delayed.py main --n 1000 --arms EU-blind,EU-ge,INFO-blind,INFO-ge --procs 1` (replay) |
| Decision time (22 ms, 37 ms) | `results/planner_latency.log` | `scripts/time_planner.py` |
| Bank and extractor quality (560 texts, 1,127 responses) | printed | `scripts/report_extractor.py`, `scripts/report_extractor.py gpt-4o-mini-2024-07-18` |
| Validation estimate and power | `results/power_main.log` | `scripts/power_main.py valV1 valV2_u7` |
| Controls K1–K3 | `results/controls_analysis.log` | `scripts/merge_arms.py ctl ctlA ctlB ctlC ctlD`, `scripts/analyze_controls.py ctl` |
| Trust gate without gain from communication evidence (Related work) | `results/fit_gate_v3.log`, `results/fit_gate.json` | `scripts/fit_gate.py 40 40` (re-runs simulations) |
| Development results (Section VIII) | see the Supplementary rows below | |

## Supplementary Material

| Exhibit | Output | Command (inputs) |
|---|---|---|
| Table S1 (tests on earlier pilots) | belief pilot `results/pilot_A_default.json`; decision pilot `results/pilot_decision_v3.json`, `.log`; extractor guesses at gaps and broken common ground: README findings B and G (their raw output was not stored) | `scripts/run_pilot.py --n 200 --tag A_default`, `scripts/run_pilot_decision.py --n 300 --tag v3`, `scripts/sweep_mechanism_c.py 160` (re-run simulations) |
| Table S2 (channel damage) | `results/sweep_severity.log` | `scripts/sweep_severity.py 100` (re-runs simulations) |
| Table S3 (extractor quality) | printed | `scripts/report_extractor.py` (both models) |
| Open-weight extractor on the bank and its main-study replay | `results/gemma_extract.log`, `results/main_sens_gemma_analysis.log` | `scripts/report_extractor_extra.py`, `scripts/analyze_pairs.py mainSensGemma EU-ge:EU-blind` |
| Section S3 (free-form checks) | `results/freeform_analysis.log`, `results/freeform2_analysis.log` | `scripts/report_freeform.py`, `scripts/report_freeform_ext.py --set rep --seeds 820300-821299` |
| Fig. S1 (wrong channel model) | `results/fig_e3_heatmap_devE3.png`, `results/e3_analysis.log` | `scripts/analyze_e3.py devE3` |
| Table S4 (fitted filter) | `results/bw_analysis.log` | see `rebuild_all.py` (`devBW`) |
| Narrow link, pure delay | `results/e2_analysis.log` | see `rebuild_all.py` (`devE2a`, `devE2b`) |
| Cost of time | `results/e4_analysis.log` | see `rebuild_all.py` (`devE4_u3`, `devE4_u7`) |
| Opponent-model quality | `results/e5_analysis.log` | see `rebuild_all.py` (`devE5`) |
| Measured traces | `results/trace_analysis.log`, `trace_analysis_c.log`, `trace_analysis_dec.log`, `trace_blocks.log` | `scripts/analyze_trace.py`, `scripts/analyze_trace_blocks.py` (`devTrace`, `devTraceC`, `devTraceDec`); traces rebuilt by `scripts/build_traces.py` from the public dataset |
| Window manifest of the trace replays (link, segment, window, fitting prefix, second window, overlap flags) | `results/trace_windows.csv` | `scripts/trace_windows.py 580000 400` (needs the rebuilt traces) |
| LLM-written offers, validator counts | `results/rebuild/llm_offers.log`, `results/validator_llm.log` | see `rebuild_all.py` (`devLLM100p236`); `scripts/count_validator.py devLLM100p236 --procs 1` (replay) |
| Writer of another vendor | `results/rebuild/gemini_writer.log` | see `rebuild_all.py` (`ffGemini`, `ffGeminiBank`) |
| Several providers (Brier scores) | `results/shared_filter.log` | `scripts/check_shared_filter.py` |
| Stale state | `results/hist_analysis.log` | see `rebuild_all.py` (`devHist`) |
| Table S5 (results per cell) | `results/main_analysis.log` (first table) | `scripts/analyze_main.py main` |
| K1 per bursty cell (Section S8) | `results/ctl_K1_cells.log` | `scripts/analyze_pairs.py ctl EU-ge:STAT-ge` |
| Table S6 (controls) | `results/controls_analysis.log`, `results/controls_dev_analysis.log`, `results/posthoc_analysis.log` (sections 4, 5, 7) | as above |
| Table S7 (open-weight extractor) | `results/gemma_analysis.log` | `scripts/analyze_gemma.py gemO gemG` |
| Table S8 (contract audit) and Section S10 | `results/posthoc_analysis.log` (sections 8 and 9) | `scripts/report_posthoc.py` |
| Table S9 (parameters) | `commneg/config.py` (defaults), `commneg/provider.py` (utterance draws), `commneg/dso.py` (agent rules) | read from the code; `tests/test_eu_rules.py` checks the agent's branches |
| Table S10 (registration record) | `PREREGISTRATION_*.md`, `results/FROZEN_HASH_*.txt`, `RESULTS_*.md`, run logs | `git log` |
| Table S11 (inference ledger) | `results/posthoc_analysis.log` (section 1) | `scripts/report_posthoc.py` |

## Offline rebuild

`bash scripts/offline_rebuild.sh <clone of wine-uoc/wisun_traces>`, run in a fresh clone, blocks every network
connection of Python, unsets the API key variables, rebuilds the traces, checks the input manifest and the pilot
replay, and re-runs `scripts/rebuild_all.py`; its exit status is non-zero if any step fails. Its log of 15 Dec 2026
(commit a9d97e6, before the changes of 16 Dec 2026) is `results/offline_rebuild.log`: every tracked output came out
byte for byte the same except `results/rebuild/traces.log`, which gained 29 lines, the devTraceDec sections (the same
lines as `results/trace_analysis_dec.log`); the logs it added to `results/rebuild/` match the committed logs apart
from their headers. The exhibits that re-run simulations or replays are not part of it; their commands
are in the tables above.

## Inputs and checksums

`scripts/input_manifest.py --traces-src <clone of https://github.com/wine-uoc/wisun_traces>` writes
`results/input_manifest.csv`: rows, distinct keys, file SHA-256 and a digest of the sorted keys of every LLM cache in
`bank/`; the Git blob id (commit 66c350d) and SHA-256 of each of the 11 trace inputs; a digest of the arrays in
`bank/traces_uoc.npz`. The npz is not in the repository; it is derived from the public dataset, and `scripts/build_traces.py --src
<clone>` rebuilds it offline, and the manifest script checks that the conversion reproduces it array by array.


The release lists the SHA-256 checksum of every tracked file in `SHA256SUMS.txt`
(`git ls-files -z | xargs -0 sha256sum > SHA256SUMS.txt`, run in a clean clone).
