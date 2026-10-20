"""Does the channel hurt OUTCOMES anywhere? Deadline x loss severity sweep.

For each deadline D and channel, run B0 (safe tactic), B1 (always trust the model),
ORACLE (gate that knows the one-step label) and INFO (true provider model) on the same
seeds (common random numbers), and report normalised cost Jt and agreement.
channel effect = Jt(channel) - Jt(clean) with a paired standard error.

Usage: python scripts/sweep_severity.py [n_per_cell]
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, with_
from commneg.protocol import run_negotiation
from commneg.parallel import pmap

DEADLINES = (8, 12, 20)
CHANNELS = [("clean", 0.0), ("bursty", 0.15), ("bursty", 0.30), ("indep", 0.30)]
METHODS = ("B0", "B1", "B1rt", "ORACLE", "INFO")   # B1rt = B1 + in-reply-to protocol
TAC = ["boulware", "linear", "conceder", "tft"]


def _one(args):
    D, ch, miss, meth, i = args
    cfg = with_(SimCfg(), channel=dict(name=ch, target_miss=miss),
                provider=dict(tactic=TAC[i % 4]),
                agent=dict(method="B1" if meth == "B1rt" else meth, deadline=D),
                model=dict(reply_to=(meth == "B1rt")))
    r, _ = run_negotiation(cfg, 400_000 + i, keep_rows=False)
    return (D, ch, miss, meth, i, r["Jt"], r["agreement"], r["in_doubt"])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    t0 = time.time()
    items = [(D, ch, m, meth, i) for D in DEADLINES for ch, m in CHANNELS for meth in METHODS
             for i in range(n)]
    out = pmap(_one, items)
    R = {}
    for D, ch, m, meth, i, J, a, d in out:
        R[(D, ch, m, meth, i)] = (J, a, d)
    print(f"severity sweep, n={n} per cell ({time.time() - t0:.0f}s)")
    print(f"{'D':>3s} {'channel':12s} " + " ".join(f"{m:>15s}" for m in METHODS)
          + "   (Jt mean / agreement)")
    table = []
    for D in DEADLINES:
        for ch, m in CHANNELS:
            cells = []
            for meth in METHODS:
                J = np.array([R[(D, ch, m, meth, i)][0] for i in range(n)])
                A = np.array([R[(D, ch, m, meth, i)][1] for i in range(n)])
                J0 = np.array([R[(D, "clean", 0.0, meth, i)][0] for i in range(n)])
                dd = J - J0
                cells.append(dict(method=meth, Jt=float(J.mean()), agree=float(A.mean()),
                                  ch_effect=float(dd.mean()), ch_se=float(dd.std(ddof=1) / np.sqrt(n))))
            table.append(dict(D=D, channel=f"{ch}{int(m * 100)}", cells=cells))
            print(f"{D:3d} {ch + str(int(m * 100)):12s} "
                  + " ".join(f"{c['Jt']:7.3f} / {c['agree']:4.2f} " for c in cells))
        print(f"{'':3s} {'channel effect vs clean (Jt, +-SE):'}")
        for row in table[-len(CHANNELS) + 1:]:
            print(f"{'':3s} {row['channel']:12s} " + " ".join(
                f"{c['ch_effect']:+7.3f}+-{c['ch_se']:.3f}" for c in row["cells"]))
    os.makedirs("results", exist_ok=True)
    json.dump(table, open("results/sweep_severity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
