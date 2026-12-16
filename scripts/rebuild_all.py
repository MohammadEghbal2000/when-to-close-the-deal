"""Rebuild every analysis log, table and figure from the stored raw results.

No simulation and no API call: it only re-reads results/direction_a_<tag>.json and bank/*.jsonl,
re-runs the analysis scripts (bootstrap seeds are fixed, so the numbers are identical) and redraws
the figures. At the end it lists the files that changed; for a faithful rebuild only the PNG
figures may differ (matplotlib version).

The later analyses (free-form checks F1-F4 and R1-R5, measured traces, LLM-written offers, the other
vendor's writer, stale state, the post-hoc analyses, the controls K1-K3, the open-weight extractor
study G1-G2 and the main-study replay with that extractor's cues) are written to results/rebuild/, so that the
logs that were frozen with their headers stay as committed; compare the numbers with
results/freeform_analysis.log, freeform2_analysis.log, trace_analysis*.log, controls_analysis.log,
gemma_analysis.log and the others.

Not covered: the frozen pilot (its files stay as committed; scripts/check_pilot_replay.py checks
it), and the analyses that re-run simulations: the v2 tests and the severity sweep
(scripts/sweep_severity.py, run_pilot_decision.py), the validator counts (count_validator.py), the shared
filter check (check_shared_filter.py), the delayed-offer count (count_delayed.py), the planner latency
(time_planner.py), the contract audits (audit_contracts.py, audit_events.py; report_posthoc.py reads their
stored output), the one-state run (run_onestate.py) and the input manifest (input_manifest.py, which needs the
trace dataset). docs/EXHIBITS.md gives the command of every exhibit, including these.

Usage: py -3.12 scripts/rebuild_all.py
"""
import os, subprocess, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = sys.executable
SENS = "gpt-4o-mini-2024-07-18"
E2A = ["EU-gek:EU-blind", "EU-ge:EU-blind", "EU-gek:EU-ge"]
E2I = ["INFO-gek:INFO-blind", "INFO-ge:INFO-blind", "INFO-gek:INFO-ge"]
E5 = [f"MIX{l}-ge:MIX{l}-blind" for l in ("0", "0.25", "0.5", "0.75", "1")] + \
     ["MIX0.75-ge:MIX0.75-blind/MIX0-ge:MIX0-blind", "MIX1-ge:MIX1-blind/MIX0-ge:MIX0-blind"]
BW = ["EU-ge:EU-blind"] + [f"EU-ge@bw{n}:{b}" for n in (100, 300, 1000) for b in ("EU-blind", "EU-ge")]

# (log file or None, [(header or None, script, args), ...])
STEPS = [
    (None, [(None, "report_extractor.py", []), (None, "report_extractor.py", [SENS])]),
    ("results/e1_dev_analysis.log", [(None, "analyze_e1_dev.py", ["devE1_template", "devE1_bank"])]),
    ("results/e2_analysis.log", [(None, "analyze_pairs.py", ["devE2a", *E2A]),
                                 (None, "analyze_pairs.py", ["devE2b", "EU-ge:EU-blind"]),
                                 (None, "analyze_pairs.py", ["devE2a_info", *E2I])]),
    ("results/e3_analysis.log", [(None, "analyze_e3.py", ["devE3"])]),
    ("results/e4_analysis.log", [("===== no urgency vs urgency 3", "analyze_e1_dev.py", ["devE1_template", "devE4_u3"]),
                                 ("===== no urgency vs urgency 7", "analyze_e1_dev.py", ["devE1_template", "devE4_u7"])]),
    ("results/e5_analysis.log", [(None, "analyze_pairs.py", ["devE5", *E5])]),
    ("results/bw_analysis.log", [(None, "analyze_pairs.py", ["devBW", *BW])]),
    ("results/power_main.log", [(None, "power_main.py", ["valV1", "valV2_u7"])]),
    ("results/main_analysis.log", [(None, "analyze_main.py", ["main", "--sens", "mainSens", "--urg", "mainUrg7"])]),
    (None, [(None, "figure_direction_a.py", ["main"])]),
]
TRACE = ["EU-ge@bw100:EU-blind", "EU-ge@bw300:EU-blind", "EU-ge@bw1000:EU-blind", "INFO-ge@bw300:INFO-blind"]
LLM = ["EU-ge:EU-blind", "LLM-ge:LLM-blind", "LLMp3-ge:LLMp3-blind", "LLMp6-ge:LLMp6-blind", "LLMp3-ge:LLM-ge",
       "LLMp6-ge:LLM-ge", "LLMp6-ge:LLMp3-ge", "EU-ge:LLMp3-ge", "EU-ge:LLMp6-ge"]
HIST = ["EU-ge:EU-blind", "HIST1-ge:HIST1-blind", "HIST3-ge:HIST3-blind", "HIST1-blind:EU-blind",
        "HIST3-blind:EU-blind", "HIST3-ge:HIST3-blind/EU-ge:EU-blind"]
RB = "results/rebuild/"
LATER = [
    (RB + "freeform_F1-F4.log", [(None, "analyze_pairs.py", ["ffFree", "EU-ge:EU-blind"]),
                                 (None, "analyze_e1_dev.py", ["ffBank", "ffFree"]),
                                 (None, "report_freeform.py", [])]),
    (RB + "freeform2_R1-R5.log", [(None, "analyze_pairs.py", ["ffRep", "EU-ge:EU-blind"]),
                                  (None, "analyze_e1_dev.py", ["ffRepBank", "ffRep"]),
                                  (None, "report_freeform_ext.py", ["--set", "rep", "--seeds", "820300-821299"]),
                                  (None, "analyze_pooled_runs.py", ["ffFree", "ffRep"])]),
    (RB + "gemini_writer.log", [(None, "analyze_pairs.py", ["ffGemini", "EU-ge:EU-blind"]),
                                (None, "analyze_pairs.py", ["ffGeminiBank", "EU-ge:EU-blind"]),
                                (None, "analyze_e1_dev.py", ["ffGeminiBank", "ffGemini"])]),
    (RB + "llm_offers.log", [(None, "analyze_pairs.py", ["devLLM100p236", *LLM])]),
    (RB + "stale_state.log", [(None, "analyze_pairs.py", ["devHist", *HIST])]),
    (RB + "traces.log", [(None, "analyze_trace.py", ["devTrace", *TRACE]),
                         (None, "analyze_trace.py", ["devTraceC", *[p.replace("@bw", "@bwc") for p in TRACE]]),
                         (None, "analyze_trace_blocks.py", ["devTrace", "EU-ge@bw300:EU-blind",
                                                            "INFO-ge@bw300:INFO-blind"]),
                         (None, "analyze_trace.py", ["devTraceDec", "EU-ge@bw300:EU-blind", "INFO-ge@bw300:INFO-blind"]),
                         (None, "analyze_trace_blocks.py", ["devTraceDec", "EU-ge@bw300:EU-blind",
                                                            "INFO-ge@bw300:INFO-blind"])]),
    (RB + "doubt.log", [(None, "analyze_doubt.py", ["main"])]),
    (RB + "controls_dev.log", [(None, "merge_arms.py", ["devCtl", "devCtlA", "devCtlB", "devCtlC", "devCtlD"]),
                               (None, "analyze_controls.py", ["devCtl"])]),
    (RB + "controls_K1-K3.log", [(None, "merge_arms.py", ["ctl", "ctlA", "ctlB", "ctlC", "ctlD"]),
                                 (None, "analyze_controls.py", ["ctl"])]),
    (RB + "gemma_G1-G2.log", [(None, "analyze_gemma.py", ["gemO", "gemG"])]),
    (RB + "main_sens_gemma.log", [(None, "analyze_pairs.py", ["mainSensGemma", "EU-ge:EU-blind"])]),
    (RB + "main_pairs.log", [(None, "analyze_pairs.py", ["main", "EU-ge:EU-blind", "INFO-ge:INFO-blind"])]),
    (RB + "ctl_K1_cells.log", [(None, "analyze_pairs.py", ["ctl", "EU-ge:STAT-ge"])]),
    (RB + "posthoc.log", [(None, "report_posthoc.py", [])]),
]


def run(script, args):
    r = subprocess.run([PY, os.path.join("scripts", script), *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"FAILED: {script} {' '.join(args)}\n{r.stderr[-2000:]}")
    return r.stdout


def main():
    os.makedirs(os.path.join(ROOT, RB), exist_ok=True)
    for log, cmds in STEPS + LATER:
        out, body = [], ""
        for header, script, args in cmds:
            print("running", script, *args)
            body += (r := run(script, args))
            out += ([header + "\n"] if header else []) + [r]
        if log:
            if not body.strip():                             # a log without output counts as a failure
                sys.exit(f"FAILED: no output for {log}")
            with open(os.path.join(ROOT, log), "w", encoding="utf-8") as f:
                f.write("".join(out))
    g = subprocess.run(["git", "status", "--short", "results"], cwd=ROOT, capture_output=True, text=True)
    if g.returncode:
        sys.exit("not a Git checkout: the rebuilt files cannot be compared with the tracked ones")
    print("files that changed against git:\n" + (g.stdout or "  none"))


if __name__ == "__main__":
    main()
