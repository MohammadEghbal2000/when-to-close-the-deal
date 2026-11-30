"""Development analysis (NOT confirmatory) of a run on measured traces (channel "trace").

Paired Jt differences between arms, pooled over all negotiations and split by how many of the
negotiation's own messages the trace failed to deliver on time (none / up to 20% / more), with
95% cluster-bootstrap CIs over seeds (the pilot's frozen bootstrap). Negative = A lowers cost.

Usage: py -3.12 scripts/analyze_trace.py devTrace EU-ge@bw300:EU-blind INFO-ge@bw300:INFO-blind
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analyze_direction_a import boot
from commneg.traces import STEP, span_for, window

STRATA = [("no miss", lambda m: m == 0), ("miss up to 20%", lambda m: (m > 0) & (m <= 0.2)),
          ("miss above 20%", lambda m: m > 0.2)]


def main():
    tag, pairs = sys.argv[1], [p.split(":") for p in sys.argv[2:]]
    run = json.load(open(f"results/direction_a_{tag}.json"))
    recs, seed0 = run["records"], run["args"]["seed0"]
    J = {(r["arm"], r["D"], r["i"]): r["Jt"] for r in recs}
    A = {(r["arm"], r["D"], r["i"]): r["agree"] for r in recs}
    n, Ds = max(r["i"] for r in recs) + 1, sorted({r["D"] for r in recs})
    miss = np.empty((n, len(Ds)))                          # share of the 2D samples a negotiation uses
    for j, D in enumerate(Ds):
        for i in range(n):
            _, x, start = window(seed0 + i, span_for(D))
            miss[i, j] = np.mean(x[start:start + STEP * D] > 0)
    print(f"'{tag}': {n} seeds, D = {Ds}; measured traces. Mean share of missed messages {miss.mean():.3f}; "
          + "; ".join(f"{name}: {int(f(miss).sum())}" for name, f in STRATA) + f" of {miss.size} negotiations")
    arms = sorted({r["arm"] for r in recs})
    print("Jt (agreement): " + "  ".join(
        f"{a} {np.mean([J[(a, D, i)] for D in Ds for i in range(n)]):.3f} "
        f"({np.mean([A[(a, D, i)] for D in Ds for i in range(n)]):.2f})" for a in arms))
    for a, b in pairs:
        M = np.array([[J[(a, D, i)] - J[(b, D, i)] for D in Ds] for i in range(n)])
        print(f"\n({a} - {b})")
        for name, sel in [("all negotiations", np.ones_like(miss, bool))] + [(s, f(miss)) for s, f in STRATA]:
            X = np.where(sel, M, np.nan)
            stat = lambda Y: np.nanmean(Y) if np.isfinite(Y).any() else np.nan
            lo, hi = np.nanpercentile(boot(X, stat), [2.5, 97.5])
            mark = " *" if hi < 0 or lo > 0 else ""
            print(f"  {name:18s} {np.nanmean(X):+.4f}  [{lo:+.4f}, {hi:+.4f}]{mark}   "
                  f"(n = {int(sel.sum())}, differ: {int(np.sum((M != 0) & sel))})")


if __name__ == "__main__":
    main()
