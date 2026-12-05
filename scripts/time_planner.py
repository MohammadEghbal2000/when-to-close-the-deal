"""Per-round decision latency of the DSO agent (filter + planner + validator; extraction is cached).

Times every DSOAgent.act call on the first seeds of the main design, EU-ge, bursty 30%, D in {8, 12}, and
prints percentiles. One process, so the numbers are for one laptop core.

  py -3.12 scripts/time_planner.py --n 100
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from run_direction_a import TAC, arm_cfg
from commneg import protocol

TIMES = []


class TimedDSO(protocol.DSOAgent):
    def act(self, *a, **kw):
        t0 = time.perf_counter()
        out = super().act(*a, **kw)
        TIMES.append(time.perf_counter() - t0)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=810000)
    a = ap.parse_args()
    protocol.DSOAgent = TimedDSO
    for D in (8, 12):
        for i in range(a.n):
            cfg = arm_cfg("EU-ge", D, "bursty30", TAC[i % 4], (0.0, 1.0), "true", "tactic", "bank", "wide")
            protocol.run_negotiation(cfg, a.seed0 + i, keep_rows=False)
    ms = 1000 * np.array(TIMES)
    p = np.percentile(ms, [50, 90, 99, 100])
    print(f"{len(ms)} decisions (EU-ge, bursty 30%, D 8 and 12, {a.n} seeds each): median {p[0]:.1f} ms, "
          f"90th {p[1]:.1f} ms, 99th {p[2]:.1f} ms, max {p[3]:.1f} ms")


if __name__ == "__main__":
    main()
