"""Power analysis for the main study, from the validation runs (seeds 700000-700199).

Unit: the seed (all cells of one seed share the provider instance), as in the frozen
analysis. For each estimand, d_i = mean over its cells of the paired difference for seed i;
sigma = sd(d_i). Required seeds for 90% power (normal approximation):
  H1 (pilot decision rule: point <= -0.01 and 95% CI upper bound < 0):
      power(n) = Phi((min(-0.01, -1.96 sigma / sqrt n) - mu) / (sigma / sqrt n))
  one-sided secondary tests at Bonferroni alpha = 0.05 / m (conservative for Holm):
      n = ((z_alpha + z_0.9) sigma / |mu - margin|)^2
mu is the validation estimate ("planning") and, more conservatively, the end of its 80% CI
nearest the null. MCSE at n = sigma / sqrt(n) (Morris et al. 2019; Siepe et al. 2024).
Validation estimates are for planning only; they are not results.

Usage: py -3.12 scripts/power_main.py valV1 valV2_u7
"""
import json, math, sys
import numpy as np
from statistics import NormalDist

Z = NormalDist().inv_cdf
PHI = NormalDist().cdf
IMPAIRED = [(D, ch) for D in (8, 12) for ch in ("bursty15", "bursty30", "indep30")]
ALL = [(D, ch) for D in (8, 12) for ch in ("clean", "bursty15", "bursty30", "indep30")]
CLEAN = [(8, "clean"), (12, "clean")]


def load(tag):
    recs = json.load(open(f"results/direction_a_{tag}.json"))["records"]
    return {(r["arm"], r["D"], r["ch"], r["i"]): r["Jt"] for r in recs}, max(r["i"] for r in recs) + 1


def per_seed(J, n, a, b, cells):
    return np.array([np.mean([J[(a, D, ch, i)] - J[(b, D, ch, i)] for D, ch in cells]) for i in range(n)])


def n_h1(mu, sd, power=0.9):
    for n in range(4, 100_001, 4):                 # multiples of 4: tactics cycle with i % 4
        se = sd / math.sqrt(n)
        if PHI((min(-0.01, -1.96 * se) - mu) / se) >= power:
            return n
    return None


def n_one_sided(mu, sd, alpha, margin=0.0, power=0.9):
    gap = abs(mu - margin)
    if gap < 1e-12:
        return None
    n = ((Z(1 - alpha) + Z(power)) * sd / gap) ** 2
    return int(math.ceil(n / 4) * 4)


def main():
    J1, n = load(sys.argv[1])
    J2, n2 = load(sys.argv[2])
    assert n == n2, "validation runs must share seeds"
    est = {
        "H1 EU-ge - EU-blind, impaired": (per_seed(J1, n, "EU-ge", "EU-blind", IMPAIRED), "less", 0.0),
        "H3 EU-ge - EU-heur, impaired": (per_seed(J1, n, "EU-ge", "EU-heur", IMPAIRED), "less", 0.0),
        "H4b EU-ge@bursty15 - EU-blind, clean (margin +0.02)":
            (per_seed(J1, n, "EU-ge@bursty15", "EU-blind", CLEAN), "less", 0.02),
        "H5 INFO-ge - INFO-blind, impaired": (per_seed(J1, n, "INFO-ge", "INFO-blind", IMPAIRED), "less", 0.0),
        "H6 EU-ge - B0, all cells": (per_seed(J1, n, "EU-ge", "B0", ALL), "less", 0.0),
        "HU gain(urgency 7) - gain(no urgency), impaired":
            (per_seed(J2, n, "EU-ge", "EU-blind", IMPAIRED) - per_seed(J1, n, "EU-ge", "EU-blind", IMPAIRED),
             "greater", 0.0),
    }
    m = len(est) - 1                                # secondary family size (all but H1)
    rows, out = [], {}
    print(f"Power analysis from {sys.argv[1]} + {sys.argv[2]}: {n} validation seeds per cell.")
    print(f"Secondary tests: one-sided, Bonferroni alpha = 0.05/{m} (conservative for Holm). Power 0.90.\n")
    print(f"{'estimand':52s} {'estimate':>9s} {'sd/seed':>8s} {'80% CI near null':>16s} {'n (est)':>8s} {'n (cons)':>9s} {'MCSE@n':>7s}")
    for name, (d, alt, margin) in est.items():
        mu, sd = float(d.mean()), float(d.std(ddof=1))
        half = Z(0.9) * sd / math.sqrt(n)
        cons = mu + half if alt == "less" else mu - half          # 80% CI end nearest the null
        if name.startswith("H1"):
            ne, nc = n_h1(mu, sd), (n_h1(cons, sd) if cons < 0 else None)
        else:
            right_side = (mu < margin) if alt == "less" else (mu > margin)
            ok_c = (cons < margin) if alt == "less" else (cons > margin)
            ne = n_one_sided(mu, sd, 0.05 / m, margin) if right_side else None
            nc = n_one_sided(cons, sd, 0.05 / m, margin) if ok_c else None
        mc = sd / math.sqrt(nc or ne) if (nc or ne) else float("nan")
        fmt = lambda v: f"{v:>8d}" if v else f"{'n/a':>8s}"
        print(f"{name:52s} {mu:+9.4f} {sd:8.4f} {cons:+16.4f} {fmt(ne)} {fmt(nc):>9s} {mc:7.4f}")
        out[name] = dict(estimate=mu, sd=sd, cons=cons, n_est=ne, n_cons=nc, mcse=mc)
    print("\nn/a = the estimate (or its conservative end) is on the wrong side of the null: not powered.")
    json.dump(dict(n_validation=n, family=m, estimands=out), open("results/power_main.json", "w"), indent=1)


if __name__ == "__main__":
    main()
