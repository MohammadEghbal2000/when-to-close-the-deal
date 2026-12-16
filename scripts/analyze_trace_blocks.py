"""Node- and time-block sensitivity of a measured-trace run (development, post hoc).

A negotiation's window lies on one node's link (series <node>_<modulation>). Negotiations on the same node are
not independent, so besides the bootstrap over seeds this gives (1) a bootstrap over the 11 nodes,
(2) the range of the estimate when one node is left out, and (3) the estimate in the first and second half of
the deployment (window position within its series), with whole seeds resampled, as both deadlines of a seed
fall in the same half. Negative = A lowers cost.

Usage: py -3.12 scripts/analyze_trace_blocks.py devTrace EU-ge@bw300:EU-blind INFO-ge@bw300:INFO-blind
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analyze_direction_a import boot
from commneg.traces import load_traces, span_for, window


def place(seed, D):
    """(node, position of the window start in its series, series length), positions in minutes."""
    name, seg, start = window(seed, span_for(D))
    segs = dict(load_traces())[name]
    k = next(j for j, s in enumerate(segs) if s is seg)
    off = sum(len(s) for s in segs[:k])
    return name.split("_")[0], off + start, sum(len(s) for s in segs)


def node_boot(d, nodes, B=10_000, seed=0):
    """Bootstrap of the mean over nodes as clusters."""
    u = sorted(set(nodes))
    idx = {v: np.flatnonzero(nodes == v) for v in u}
    rng = np.random.default_rng(seed)
    return np.array([np.concatenate([d[idx[u[j]]] for j in rng.integers(len(u), size=len(u))]).mean()
                     for _ in range(B)])


def main():
    tag, pairs = sys.argv[1], [p.split(":") for p in sys.argv[2:]]
    run = json.load(open(f"results/direction_a_{tag}.json"))
    recs, seed0 = run["records"], run["args"]["seed0"]
    J = {(r["arm"], r["D"], r["i"]): r["Jt"] for r in recs}
    n, Ds = max(r["i"] for r in recs) + 1, sorted({r["D"] for r in recs})
    keys = [(D, i) for i in range(n) for D in Ds]
    P = [place(seed0 + i, D) for D, i in keys]
    nodes = np.array([p[0] for p in P])
    late = np.array([p[1] / p[2] >= 0.5 for p in P])
    print(f"'{tag}': {len(keys)} negotiations on {len(set(nodes))} nodes; "
          f"{int((~late).sum())} in the first half of the deployment, {int(late.sum())} in the second")
    for a, b in pairs:
        d = np.array([J[(a, D, i)] - J[(b, D, i)] for D, i in keys])
        M = d.reshape(n, len(Ds))                            # seeds as clusters, as in analyze_trace.py
        lo, hi = np.percentile(boot(M, lambda X: X.mean()), [2.5, 97.5])
        nlo, nhi = np.percentile(node_boot(d, nodes), [2.5, 97.5])
        loo = [d[nodes != v].mean() for v in sorted(set(nodes))]
        print(f"\n({a} - {b})  {d.mean():+.4f}")
        print(f"  bootstrap over seeds   [{lo:+.4f}, {hi:+.4f}]")
        print(f"  bootstrap over nodes   [{nlo:+.4f}, {nhi:+.4f}]")
        print(f"  one node left out      {min(loo):+.4f} to {max(loo):+.4f}")
        L = late.reshape(n, len(Ds))
        assert (L.all(1) == L.any(1)).all(), "a seed has windows in both halves"
        for name, m in [("first half", ~L[:, 0]), ("second half", L[:, 0])]:
            Mh = M[m]                                        # whole seeds, both deadlines
            hlo, hhi = np.percentile(boot(Mh, lambda X: X.mean()), [2.5, 97.5])
            print(f"  {name:12s} ({m.sum():3d} seeds)  {Mh.mean():+.4f}  [{hlo:+.4f}, {hhi:+.4f}]")


if __name__ == "__main__":
    main()
