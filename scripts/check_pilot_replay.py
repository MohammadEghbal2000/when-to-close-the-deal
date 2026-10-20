"""Regression guard: the default code must still reproduce the pre-registered pilot exactly.

Re-runs a fixed subset of pilot A (4 arms x D=8 x clean and bursty 30% x the first 12 seeds)
and compares every Jt with results/direction_a_pilotA.json. Prints OK or the mismatches.
Usage: python scripts/check_pilot_replay.py
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from commneg.protocol import run_negotiation
from run_direction_a import arm_cfg, TAC

ARMS = ["EU-blind", "EU-ge", "INFO-ge", "B0"]
CELLS = [(8, "clean"), (8, "bursty30")]
N = 12


def main():
    path = os.path.join(os.path.dirname(__file__), "..", "results", "direction_a_pilotA.json")
    data = json.load(open(path))
    args = data["args"]
    ref = {(r["arm"], r["D"], r["ch"], r["i"]): r["Jt"] for r in data["records"]}
    bad = []
    for arm in ARMS:
        for D, ch in CELLS:
            for i in range(N):
                cfg = arm_cfg(arm, D, ch, TAC[i % 4], tuple(args["cal"]), args["assumed"], args["hold"])
                res, _ = run_negotiation(cfg, args["seed0"] + i, keep_rows=False)
                if res["Jt"] != ref[(arm, D, ch, i)]:
                    bad.append((arm, D, ch, i, res["Jt"], ref[(arm, D, ch, i)]))
    n = len(ARMS) * len(CELLS) * N
    if bad:
        print(f"MISMATCH in {len(bad)} of {n} negotiations (arm, D, channel, i, now, pilot):")
        for b in bad[:20]:
            print("  ", b)
        sys.exit(1)
    print(f"OK: {n} negotiations reproduce the pre-registered pilot exactly")


if __name__ == "__main__":
    main()
