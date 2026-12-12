"""Analysis for the open-weight extractor replication (PREREGISTRATION_gemma.md), written before any of its
seeds was run.

Input: two runs on the same seeds, each with the arms EU-blind and EU-ge (scripts/run_ext.py): one with the main
study's extractor (gpt-4.1-mini, `--extractor` not given), one with the open-weight extractor of another vendor
(`--extractor gemma-4-26b-a4b-it`). The runs differ only in the cues read from the bank texts. Unit of
resampling: the seed. Cluster bootstrap over seeds, 10,000 resamples, percentile CIs (the pilot's frozen
functions). Negative = the first arm lowers the operator's cost.

G1  Jt(EU-ge) - Jt(EU-blind) with the open-weight extractor's cues, pooled over the 6 impaired cells, < 0
    (the main study's H1 with another vendor's extractor).
G2  equivalence: gain with the open-weight extractor minus gain with the main extractor, pooled over the 6
    impaired cells, lies within +-0.01 (the main study's smallest effect of interest). Two one-sided tests;
    p = the larger of the two.
G1-G2: one family, one-sided, Holm at alpha 0.025.
Descriptive: the gain with the main extractor; the gain per impaired cell with each extractor; EU-blind and
EU-ge with the open-weight extractor minus the same arm with the main extractor, over all cells (what the
extractor changes for each planner); clean-channel identities in both runs.

Usage: py -3.12 scripts/analyze_gemma.py gemO gemG
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import load, diff_matrix, report_diff, IMPAIRED, ALLCELLS
from analyze_controls import ci, holm, ALPHA, MARGIN, CLEAN

GEMMA = "gemma-4-26b-a4b-it"
ARMS = {"EU-blind", "EU-ge"}


def check_runs(args_o, args_g, recs_o, recs_g):
    """Return a list of problems: the two runs must use the same seeds and settings except the extractor."""
    bad = []
    skip = {"tag", "extractor", "procs"}
    for k in sorted((set(args_o) | set(args_g)) - skip):
        if args_o.get(k) != args_g.get(k):
            bad.append(f"setting {k}: {args_o.get(k)!r} vs {args_g.get(k)!r}")
    if args_o.get("extractor", "") != "":
        bad.append(f"first run must use the main extractor, not {args_o.get('extractor')!r}")
    if args_g.get("extractor") != GEMMA:
        bad.append(f"second run must use {GEMMA}, not {args_g.get('extractor')!r}")
    key = lambda r: (r["arm"], r["D"], r["ch"], r["i"], r["seed"])
    if {key(r) for r in recs_o} != {key(r) for r in recs_g}:
        bad.append("the runs do not hold the same (arm, cell, seed) records")
    for name, recs in (("first", recs_o), ("second", recs_g)):
        if {r["arm"] for r in recs} != ARMS:
            bad.append(f"{name} run arms {sorted({r['arm'] for r in recs})}, expected {sorted(ARMS)}")
    return bad


def gain(J, n, cells):
    """(n seeds, n cells) matrix of Jt(EU-ge) - Jt(EU-blind)."""
    return diff_matrix(J, n, "EU-ge", "EU-blind", cells)


def cross(Jg, Jo, n, arm, cells):
    """(n seeds, n cells) matrix of Jt(arm, open-weight cues) - Jt(arm, main cues)."""
    return np.array([[Jg[(arm, D, ch, i)] - Jo[(arm, D, ch, i)] for (D, ch) in cells] for i in range(n)])


def main():
    tag_o, tag_g = sys.argv[1], sys.argv[2]
    raw = [json.load(open(f"results/direction_a_{t}.json")) for t in (tag_o, tag_g)]
    bad = check_runs(raw[0]["args"], raw[1]["args"], raw[0]["records"], raw[1]["records"])
    if bad:
        sys.exit("runs do not match:\n  " + "\n  ".join(bad))
    Jo, _, n = load(tag_o)
    Jg, _, ng = load(tag_g)
    assert n == ng
    print(f"open-weight extractor replication: main extractor '{tag_o}', {GEMMA} '{tag_g}', {n} seeds per cell\n")
    print(f"{'D':>3s} {'channel':9s}  blind/main  ge/main  blind/open  ge/open")
    for D, ch in ALLCELLS:
        m = lambda J, a: np.mean([J[(a, D, ch, i)] for i in range(n)])
        print(f"{D:3d} {ch:9s}  {m(Jo, 'EU-blind'):10.3f} {m(Jo, 'EU-ge'):8.3f} {m(Jg, 'EU-blind'):10.3f} "
              f"{m(Jg, 'EU-ge'):8.3f}")
    print()
    out, fam = {}, {}
    fam["G1"] = report_diff("G1  EU-ge - EU-blind, open-weight cues, pooled impaired", gain(Jg, n, IMPAIRED))
    M2 = gain(Jg, n, IMPAIRED) - gain(Jo, n, IMPAIRED)
    lo_ = report_diff("G2  gain(open) - gain(main), pooled impaired, > -0.01", M2, alt="greater", margin=-MARGIN)
    hi_ = report_diff("G2  gain(open) - gain(main), pooled impaired, < +0.01", M2, alt="less", margin=MARGIN)
    fam["G2"] = dict(point=hi_["point"], ci=hi_["ci"], p=max(lo_["p"], hi_["p"]))
    rej = holm({k: v["p"] for k, v in fam.items()})
    print(f"\nHolm, one-sided alpha {ALPHA}:")
    for k in fam:
        fam[k]["holm_reject"] = rej[k]
        print(f"  {k}: p {fam[k]['p']:.4f} -> {'supported' if rej[k] else 'not supported'}")
    out.update(fam)
    print("\nDescriptive (95% CI, no test):")
    desc = {"gain EU-ge - EU-blind, main extractor, impaired": gain(Jo, n, IMPAIRED)}
    for D, ch in IMPAIRED:
        desc[f"gain, open-weight, D{D} {ch}"] = gain(Jg, n, [(D, ch)])
        desc[f"gain, main, D{D} {ch}"] = gain(Jo, n, [(D, ch)])
    desc["EU-blind open - EU-blind main, all cells"] = cross(Jg, Jo, n, "EU-blind", ALLCELLS)
    desc["EU-ge open - EU-ge main, all cells"] = cross(Jg, Jo, n, "EU-ge", ALLCELLS)
    for name, M in desc.items():
        out[name] = ci(M)
        print(f"  {name:48s} {out[name]['point']:+.4f}  [{out[name]['ci'][0]:+.4f}, {out[name]['ci'][1]:+.4f}]")
    print("\nClean-channel identities (negotiations where EU-ge and EU-blind differ):")
    for name, J in (("main", Jo), ("open-weight", Jg)):
        k = f"clean EU-ge vs EU-blind, {name}"
        out[k] = int(np.sum(gain(J, n, CLEAN) != 0))
        print(f"  {name}: {out[k]} of {2 * n}")
    json.dump(out, open(f"results/gemma_{tag_g}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
