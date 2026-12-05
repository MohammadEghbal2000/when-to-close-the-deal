"""Analysis for the controls study (PREREGISTRATION_controls.md), written before any of its seeds was run.

Input: one results file with all arms on the same seeds (scripts/merge_arms.py). Unit of resampling: the seed.
Cluster bootstrap over seeds, 10,000 resamples, percentile CIs (the pilot's frozen functions).
Negative = the first arm lowers the operator's cost.

K1  equivalence: Jt(EU-ge) - Jt(STAT-ge), pooled over the 4 bursty cells, lies within +-0.01 (the main
    study's smallest effect of interest): tracking the current burst state adds less than that to knowing the
    average loss. Two one-sided tests; p = the larger of the two.
K2  Jt(EU-ge) - Jt(LEAD1-blind), pooled over the 6 impaired cells, < 0: the gain is not a fixed
    earlier close.
K3  Jt(NOCUE-ge) - Jt(NOCUE-blind), pooled impaired, < 0: the filter's gain without text cues.
K1-K3: one family, one-sided, Holm at alpha 0.025.
Descriptive: the main comparison EU-ge - EU-blind; TRUECUE gain; differences of gains (NOCUE, TRUECUE vs
bank cues); NOCUE-ge and TRUECUE-ge - EU-ge over all cells (what the cues are worth);
LEAD1-blind - EU-blind on the clean channel (cost of closing early when nothing is lost);
STAT-ge - EU-ge on the independent cells; clean-channel identities.

Usage: py -3.12 scripts/analyze_controls.py ctl
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import load, diff_matrix, boot, report_diff, IMPAIRED, ALLCELLS

CLEAN = [(8, "clean"), (12, "clean")]
BURSTY = [c for c in IMPAIRED if c[1].startswith("bursty")]
INDEP = [c for c in IMPAIRED if c[1].startswith("indep")]
ALPHA = 0.025
MARGIN = 0.01


def ci(M):
    lo, hi = np.percentile(boot(M, lambda X: X.mean()), [2.5, 97.5])
    return dict(point=float(M.mean()), ci=(float(lo), float(hi)))


def holm(ps, alpha=ALPHA):
    """Holm step-down; returns {name: rejected}."""
    out, stop = {}, False
    for r, k in enumerate(sorted(ps, key=ps.get)):
        ok = (not stop) and ps[k] <= alpha / (len(ps) - r)
        stop = stop or not ok
        out[k] = bool(ok)
    return out


def main():
    tag = sys.argv[1]
    J, A, n = load(tag)
    d = lambda a, b, cells: diff_matrix(J, n, a, b, cells)
    arms = sorted({k[0] for k in J})
    print(f"controls '{tag}': {n} seeds per cell, arms: {', '.join(arms)}\n")
    for D, ch in ALLCELLS:
        print(f"{D:3d} {ch:9s} " + " ".join(f"{np.mean([J[(x, D, ch, i)] for i in range(n)]):.3f}" for x in arms))
    out, fam = {}, {}
    print()
    M1 = d("EU-ge", "STAT-ge", BURSTY)
    lo_ = report_diff("K1  EU-ge - STAT-ge, pooled bursty, > -0.01", M1, alt="greater", margin=-MARGIN)
    hi_ = report_diff("K1  EU-ge - STAT-ge, pooled bursty, < +0.01", M1, alt="less", margin=MARGIN)
    fam["K1"] = dict(point=hi_["point"], ci=hi_["ci"], p=max(lo_["p"], hi_["p"]))
    fam["K2"] = report_diff("K2  EU-ge - LEAD1-blind, pooled impaired", d("EU-ge", "LEAD1-blind", IMPAIRED))
    fam["K3"] = report_diff("K3  NOCUE-ge - NOCUE-blind, pooled impaired", d("NOCUE-ge", "NOCUE-blind", IMPAIRED))
    rej = holm({k: v["p"] for k, v in fam.items()})
    print(f"\nHolm, one-sided alpha {ALPHA}:")
    for k in fam:
        fam[k]["holm_reject"] = rej[k]
        print(f"  {k}: p {fam[k]['p']:.4f} -> {'supported' if rej[k] else 'not supported'}")
    out.update(fam)
    print("\nDescriptive (95% CI, no test):")
    desc = {
        "main gain EU-ge - EU-blind, impaired": d("EU-ge", "EU-blind", IMPAIRED),
        "TRUECUE-ge - TRUECUE-blind, impaired": d("TRUECUE-ge", "TRUECUE-blind", IMPAIRED),
        "gain(NOCUE) - gain(bank cues)": d("NOCUE-ge", "NOCUE-blind", IMPAIRED) - d("EU-ge", "EU-blind", IMPAIRED),
        "gain(TRUECUE) - gain(bank cues)": d("TRUECUE-ge", "TRUECUE-blind", IMPAIRED) - d("EU-ge", "EU-blind", IMPAIRED),
        "LEAD1-blind - EU-blind, impaired": d("LEAD1-blind", "EU-blind", IMPAIRED),
        "LEAD1-blind - EU-blind, clean": d("LEAD1-blind", "EU-blind", CLEAN),
        "STAT-ge - EU-blind, impaired": d("STAT-ge", "EU-blind", IMPAIRED),
        "NOCUE-ge - EU-ge, all cells (value of LLM cues)": d("NOCUE-ge", "EU-ge", ALLCELLS),
        "TRUECUE-ge - EU-ge, all cells": d("TRUECUE-ge", "EU-ge", ALLCELLS),
        "EU-ge - STAT-ge, independent cells": d("EU-ge", "STAT-ge", INDEP),
    }
    for name, M in desc.items():
        out[name] = ci(M)
        print(f"  {name:48s} {out[name]['point']:+.4f}  [{out[name]['ci'][0]:+.4f}, {out[name]['ci'][1]:+.4f}]")
    print("\nClean-channel identities (negotiations that differ):")
    for a, b in [("EU-ge", "EU-blind"), ("STAT-ge", "EU-blind"), ("NOCUE-ge", "NOCUE-blind"),
                 ("TRUECUE-ge", "TRUECUE-blind")]:
        k = f"clean {a} vs {b}"
        out[k] = int(np.sum(d(a, b, CLEAN) != 0))
        print(f"  {a} vs {b}: {out[k]} of {2 * n}")
    json.dump(out, open(f"results/controls_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
