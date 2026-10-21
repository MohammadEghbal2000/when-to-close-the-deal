"""Development analysis (NOT confirmatory): paired Jt differences between arms of one run.

For each pair A-B: mean Jt(A) - Jt(B) per (D, channel) cell and pooled over the non-clean
cells, with 95% cluster-bootstrap CIs over seeds (the pilot's frozen functions), and the
number of negotiations that differ on clean cells (identity check where it applies).
Negative = A lowers operator cost.

Usage: py -3.12 scripts/analyze_pairs.py devE2a EU-gek:EU-blind EU-ge:EU-blind EU-gek:EU-ge
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import boot


def main():
    tag, pairs = sys.argv[1], [p.split(":") for p in sys.argv[2:]]
    recs = json.load(open(f"results/direction_a_{tag}.json"))["records"]
    J = {(r["arm"], r["D"], r["ch"], r["i"]): r["Jt"] for r in recs}
    n = max(r["i"] for r in recs) + 1
    cells = sorted({(r["D"], r["ch"]) for r in recs})
    impaired = [c for c in cells if not c[1].startswith("clean")]
    print(f"'{tag}': {n} seeds per cell. Jt(A) - Jt(B), 95% CI over seeds; negative = A better.")
    for a, b in pairs:
        diff = lambda cs: np.array([[J[(a, D, ch, i)] - J[(b, D, ch, i)] for D, ch in cs] for i in range(n)])
        print(f"\n{a} - {b}")
        for name, cs in [(f"D{D} {ch}", [(D, ch)]) for D, ch in cells] + [("pooled impaired", impaired)]:
            M = diff(cs)
            lo, hi = np.percentile(boot(M, lambda X: X.mean()), [2.5, 97.5])
            mark = " *" if hi < 0 or lo > 0 else ""
            print(f"  {name:18s} {M.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]{mark}")
        clean = [c for c in cells if c not in impaired]
        if clean:
            print(f"  clean cells: {int(np.sum(diff(clean) != 0))} of {n * len(clean)} negotiations differ")


if __name__ == "__main__":
    main()
