"""Channel-aware timing: concede and close on the effective deadline.

Same seeds (CRN) for each method with and without agent.channel_aware.
Reports Jt / agreement and the paired effect (aware - unaware) with SE.
Usage: python scripts/sweep_timing.py [n_per_cell]
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, with_
from commneg.protocol import run_negotiation
from commneg.parallel import pmap

DEADLINES = (8, 12)
CHANNELS = [("clean", 0.0), ("bursty", 0.15), ("bursty", 0.30), ("indep", 0.30)]
METHODS = ("B0", "B1", "INFO")
TAC = ["boulware", "linear", "conceder", "tft"]


def _one(args):
    D, ch, miss, meth, aware, i = args
    cfg = with_(SimCfg(), channel=dict(name=ch, target_miss=miss), provider=dict(tactic=TAC[i % 4]),
                agent=dict(method=meth, deadline=D, channel_aware=aware))
    r, _ = run_negotiation(cfg, 400_000 + i, keep_rows=False)
    return (D, ch, miss, meth, aware, i, r["Jt"], r["agreement"], r["Uop"])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    t0 = time.time()
    items = [(D, ch, m, meth, aw, i) for D in DEADLINES for ch, m in CHANNELS for meth in METHODS
             for aw in (False, True) for i in range(n)]
    R = {k[:6]: k[6:] for k in pmap(_one, items)}
    print(f"channel-aware timing sweep, n={n} per cell ({time.time() - t0:.0f}s)")
    print("cells: Jt unaware -> aware (agreement unaware -> aware); effect = aware - unaware, paired SE")
    table = []
    for D in DEADLINES:
        for ch, m in CHANNELS:
            parts = []
            for meth in METHODS:
                J0 = np.array([R[(D, ch, m, meth, False, i)][0] for i in range(n)])
                J1 = np.array([R[(D, ch, m, meth, True, i)][0] for i in range(n)])
                A0 = np.mean([R[(D, ch, m, meth, False, i)][1] for i in range(n)])
                A1 = np.mean([R[(D, ch, m, meth, True, i)][1] for i in range(n)])
                d = J1 - J0
                se = d.std(ddof=1) / np.sqrt(n)
                parts.append(f"{meth}: {J0.mean():.3f}->{J1.mean():.3f} ({A0:.2f}->{A1:.2f}) "
                             f"{d.mean():+.3f}+-{se:.3f}")
                table.append(dict(D=D, channel=f"{ch}{int(m * 100)}", method=meth, Jt_unaware=float(J0.mean()),
                                  Jt_aware=float(J1.mean()), agree_unaware=float(A0), agree_aware=float(A1),
                                  effect=float(d.mean()), se=float(se)))
            print(f"D={D:2d} {ch + str(int(m * 100)):9s} | " + " | ".join(parts))
    os.makedirs("results", exist_ok=True)
    json.dump(table, open("results/sweep_timing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
