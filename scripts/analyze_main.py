"""Pre-registered analysis for the main study (PREREGISTRATION_main.md), written before any
main seed (800000-800999) was run.

Input: results/direction_a_<tag>.json from scripts/run_direction_a.py. Unit of resampling: the
seed, shared by all arms and cells (common random numbers). Cluster bootstrap over seeds, 10,000
resamples, percentile CIs (the pilot's frozen functions).

H1 (primary)  mean paired diff Jt(EU-ge) - Jt(EU-blind), pooled over the 6 impaired cells.
              SUPPORTED if the 95% CI lies entirely below 0 (one-sided alpha 0.025).
              Practical relevance, reported but not a test: point <= -0.01 (SESOI).
H2            descriptive: point diff <= 0 in at least 5 of the 6 impaired cells.
H3            Jt(EU-ge) - Jt(EU-heur), pooled impaired, < 0.
H4a           EU-ge identical to EU-blind on the clean channel.
H4b           Jt(EU-ge@bursty15) - Jt(EU-blind) on clean (pooled D): upper 95% bound <= +0.02.
H5            Jt(INFO-ge) - Jt(INFO-blind), pooled impaired, < 0; recovery share vs clairvoyant.
H6            Jt(EU-ge) - Jt(B0), pooled over all 8 cells, < 0.
Secondary H3, H4b, H5, H6: one-sided alpha 0.05, Holm.
Sensitivity (not in any family): H1 re-estimated with the second extractor (--sens <tag>).
Exploratory (no test): urgency 7 min/round on the first seeds (--urg <tag>): the filter's gain
and its paired difference from the main run on the same seeds.

Usage: py -3.12 scripts/analyze_main.py main [--sens mainSens] [--urg mainUrg7]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import load, diff_matrix, boot, report_diff, IMPAIRED, ALLCELLS

CLEAN = [(8, "clean"), (12, "clean")]


def ci(M):
    lo, hi = np.percentile(boot(M, lambda X: X.mean()), [2.5, 97.5])
    return dict(point=float(M.mean()), ci=(float(lo), float(hi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--sens", default=None)
    ap.add_argument("--urg", default=None)
    a = ap.parse_args()
    J, A, n = load(a.tag)
    arms = sorted({k[0] for k in J})
    print(f"main study '{a.tag}': {n} seeds per cell, arms: {', '.join(arms)}\n")
    print(f"{'D':>3s} {'channel':9s} " + " ".join(f"{x:>15s}" for x in arms) + "   Jt (agreement)")
    for D, ch in ALLCELLS:
        print(f"{D:3d} {ch:9s} " + " ".join(
            f"{np.mean([J[(x, D, ch, i)] for i in range(n)]):7.3f} ({np.mean([A[(x, D, ch, i)] for i in range(n)]):.2f})"
            for x in arms))
    out = {}
    # ---- H1 / H2 ----
    M1 = diff_matrix(J, n, "EU-ge", "EU-blind", IMPAIRED)
    out["H1"] = ci(M1)
    out["H1"]["supported"] = bool(out["H1"]["ci"][1] < 0)
    out["H1"]["meets_sesoi"] = bool(out["H1"]["point"] <= -0.01)
    print(f"\nH1  EU-ge - EU-blind, pooled impaired: {out['H1']['point']:+.4f}  "
          f"95% CI [{out['H1']['ci'][0]:+.4f}, {out['H1']['ci'][1]:+.4f}]  -> "
          f"{'SUPPORTED' if out['H1']['supported'] else 'NOT SUPPORTED'}; "
          f"point {'<=' if out['H1']['meets_sesoi'] else '>'} -0.01 (SESOI)")
    cells = M1.mean(0)
    out["H2"] = dict(cells=[(f"D{D}-{ch}", round(float(v), 4)) for (D, ch), v in zip(IMPAIRED, cells)],
                     n_le0=int(np.sum(cells <= 0)))
    print(f"H2  per-cell points: {out['H2']['cells']} -> {out['H2']['n_le0']}/6 <= 0")
    # ---- secondary (as in the pilot) ----
    sec = {}
    sec["H3"] = report_diff("H3  EU-ge - EU-heur, pooled impaired", diff_matrix(J, n, "EU-ge", "EU-heur", IMPAIRED))
    out["H4a"] = dict(nonidentical=int(np.sum(diff_matrix(J, n, "EU-ge", "EU-blind", CLEAN) != 0)))
    print(f"H4a EU-ge vs EU-blind on clean: {out['H4a']['nonidentical']} non-identical negotiations")
    sec["H4b"] = report_diff("H4b EU-ge@bursty15 - EU-blind on clean (non-inferiority 0.02)",
                             diff_matrix(J, n, "EU-ge@bursty15", "EU-blind", CLEAN), alt="less", margin=0.02)
    sec["H5"] = report_diff("H5  INFO-ge - INFO-blind, pooled impaired",
                            diff_matrix(J, n, "INFO-ge", "INFO-blind", IMPAIRED))
    sec["H6"] = report_diff("H6  EU-ge - B0, pooled over all 8 cells", diff_matrix(J, n, "EU-ge", "B0", ALLCELLS))
    gain = diff_matrix(J, n, "INFO-blind", "INFO-ge", IMPAIRED)
    best = diff_matrix(J, n, "INFO-blind", "INFO-clairv", IMPAIRED)
    rng = np.random.default_rng(1)
    shares = [gain[idx].sum() / max(best[idx].sum(), 1e-12)
              for idx in (rng.integers(n, size=n) for _ in range(10_000))]
    out["H5_share"] = dict(point=float(gain.sum() / best.sum()), ci=tuple(np.percentile(shares, [2.5, 97.5])))
    print(f"H5  share of the clairvoyant's gain achieved by INFO-ge: {out['H5_share']['point']:.3f}  "
          f"95% CI [{out['H5_share']['ci'][0]:.3f}, {out['H5_share']['ci'][1]:.3f}]")
    names, stop = sorted(sec, key=lambda k: sec[k]["p"]), False
    print("\nHolm-adjusted secondary tests (alpha 0.05):")
    for r, k in enumerate(names):
        thr = 0.05 / (len(names) - r)
        ok = (not stop) and sec[k]["p"] <= thr
        stop = stop or not ok
        sec[k]["holm_reject"] = bool(ok)
        print(f"  {k}: p {sec[k]['p']:.4f} vs {thr:.4f} -> {'supported' if ok else 'not supported'}")
    out.update(sec)
    Ag = np.array([[A[("EU-ge", D, ch, i)] - A[("EU-blind", D, ch, i)] for D, ch in IMPAIRED] for i in range(n)])
    out["agreement_change"] = float(Ag.mean())
    print(f"\nagreement change EU-ge vs EU-blind (impaired, pooled): {Ag.mean():+.4f}")
    # ---- sensitivity: second extractor ----
    if a.sens:
        Js, _, ns = load(a.sens)
        out["sens_H1"] = ci(diff_matrix(Js, ns, "EU-ge", "EU-blind", IMPAIRED))
        print(f"\nSENSITIVITY H1 with the second extractor ('{a.sens}', {ns} seeds): "
              f"{out['sens_H1']['point']:+.4f}  95% CI [{out['sens_H1']['ci'][0]:+.4f}, {out['sens_H1']['ci'][1]:+.4f}]")
    # ---- exploratory: urgency ----
    if a.urg:
        Ju, _, nu = load(a.urg)
        Gu = diff_matrix(Ju, nu, "EU-ge", "EU-blind", IMPAIRED)
        out["urg_gain"] = ci(Gu)
        out["urg_minus_main"] = ci(Gu - diff_matrix(J, nu, "EU-ge", "EU-blind", IMPAIRED))
        print(f"EXPLORATORY urgency ('{a.urg}', first {nu} seeds): gain {out['urg_gain']['point']:+.4f} "
              f"[{out['urg_gain']['ci'][0]:+.4f}, {out['urg_gain']['ci'][1]:+.4f}]; minus main gain on the same "
              f"seeds {out['urg_minus_main']['point']:+.4f} "
              f"[{out['urg_minus_main']['ci'][0]:+.4f}, {out['urg_minus_main']['ci'][1]:+.4f}]")
    print(f"\nPRIMARY RESULT (H1): {'SUPPORTED' if out['H1']['supported'] else 'NOT SUPPORTED'}")
    json.dump(out, open(f"results/analysis_main_{a.tag}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
