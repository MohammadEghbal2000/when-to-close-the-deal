"""Rebuild every analysis log, table and figure from the stored raw results.

No simulation and no API call: it only re-reads results/direction_a_<tag>.json and bank/*.jsonl,
re-runs the analysis scripts (bootstrap seeds are fixed, so the numbers are identical) and redraws
the figures. At the end it lists the files that changed; for a faithful rebuild only the PNG
figures may differ (matplotlib version).

Not covered: the frozen pilot (its files stay as committed; scripts/check_pilot_replay.py checks
it), and the v2 tests and the severity sweep, which re-run simulations
(scripts/sweep_severity.py, run_pilot_decision.py).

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
    (None, [(None, "figure_direction_a.py", ["main", "Pre-registered main study, real LLM text"])]),
]


def run(script, args):
    r = subprocess.run([PY, os.path.join("scripts", script), *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"FAILED: {script} {' '.join(args)}\n{r.stderr[-2000:]}")
    return r.stdout


def main():
    for log, cmds in STEPS:
        out = []
        for header, script, args in cmds:
            print("running", script, *args)
            out += ([header + "\n"] if header else []) + [run(script, args)]
        if log:
            with open(os.path.join(ROOT, log), "w", encoding="utf-8") as f:
                f.write("".join(out))
    changed = subprocess.run(["git", "status", "--short", "results"], cwd=ROOT,
                             capture_output=True, text=True).stdout
    print("files that changed against git:\n" + (changed or "  none"))


if __name__ == "__main__":
    main()
