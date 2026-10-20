"""Pre-registered analysis for the direction-A pilot (written before the pilot was run).

Input: results/direction_a_<tag>.json from scripts/run_direction_a.py.
Unit of resampling: the seed (provider instance), which is shared by all arms and all
conditions (common random numbers). Cluster bootstrap over seeds, 10,000 resamples.

H1 (primary)  mean paired diff Jt(EU-ge) - Jt(EU-blind), pooled over the 6 impaired cells.
              GO if point <= -0.01 and the 95% CI lies entirely below 0.
H2            point diff <= 0 in at least 5 of the 6 impaired cells.
H3            Jt(EU-ge) - Jt(EU-heur), pooled impaired, < 0.
H4a           EU-ge identical to EU-blind on the clean channel (well-specified model).
H4b           Jt(EU-ge@bursty15) - Jt(EU-blind) on clean (pooled D): upper 95% bound <= +0.02.
H5            Jt(INFO-ge) - Jt(INFO-blind), pooled impaired, < 0; recovery share vs clairvoyant.
H6            Jt(EU-ge) - Jt(B0), pooled over all 8 cells, < 0.
Secondary tests H3, H4b, H5, H6: Holm adjustment, one-sided alpha 0.05.
Usage: python scripts/analyze_direction_a.py <tag>
"""
import json, sys
import numpy as np

IMPAIRED = [(D, ch) for D in (8, 12) for ch in ("bursty15", "bursty30", "indep30")]
ALLCELLS = [(D, ch) for D in (8, 12) for ch in ("clean", "bursty15", "bursty30", "indep30")]
B = 10_000


def load(tag):
    recs = json.load(open(f"results/direction_a_{tag}.json"))["records"]
    J = {(r["arm"], r["D"], r["ch"], r["i"]): r["Jt"] for r in recs}
    A = {(r["arm"], r["D"], r["ch"], r["i"]): r["agree"] for r in recs}
    n = max(r["i"] for r in recs) + 1
    return J, A, n


def diff_matrix(J, n, a1, a0, cells):
    """(n seeds, n cells) matrix of paired differences."""
    return np.array([[J[(a1, D, ch, i)] - J[(a0, D, ch, i)] for (D, ch) in cells] for i in range(n)])


def boot(M, stat=np.mean, seed=0):
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    return np.array([stat(M[rng.integers(n, size=n)]) for _ in range(B)])


def report_diff(name, M, alt="less", margin=0.0):
    point = float(M.mean())
    bs = boot(M, lambda X: X.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if alt == "less":
        p = float(np.mean(bs >= margin))
    else:
        p = float(np.mean(bs <= margin))
    print(f"{name:58s} {point:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  one-sided p {p:.4f}")
    return dict(point=point, ci=(float(lo), float(hi)), p=p)


def main():
    tag = sys.argv[1]
    J, A, n = load(tag)
    arms = sorted({k[0] for k in J})
    print(f"pilot '{tag}': {n} seeds per cell, arms: {', '.join(arms)}\n")
    # ---- descriptive table ----
    print(f"{'D':>3s} {'channel':9s} " + " ".join(f"{a:>15s}" for a in arms) + "   Jt (agreement)")
    for D, ch in ALLCELLS:
        print(f"{D:3d} {ch:9s} " + " ".join(
            f"{np.mean([J[(a, D, ch, i)] for i in range(n)]):7.3f} ({np.mean([A[(a, D, ch, i)] for i in range(n)]):.2f})"
            for a in arms))
    print()
    out = {}
    # ---- H1 / H2 ----
    M1 = diff_matrix(J, n, "EU-ge", "EU-blind", IMPAIRED)
    out["H1"] = report_diff("H1  EU-ge - EU-blind, pooled impaired", M1)
    out["H1"]["GO"] = bool(out["H1"]["point"] <= -0.01 and out["H1"]["ci"][1] < 0)
    cell_pts = M1.mean(0)
    out["H2"] = dict(cells=[(f"D{D}-{ch}", round(float(v), 4)) for (D, ch), v in zip(IMPAIRED, cell_pts)],
                     n_le0=int(np.sum(cell_pts <= 0)))
    print(f"H2  per-cell points: {out['H2']['cells']}  -> {out['H2']['n_le0']}/6 <= 0")
    # ---- secondary ----
    sec = {}
    sec["H3"] = report_diff("H3  EU-ge - EU-heur, pooled impaired", diff_matrix(J, n, "EU-ge", "EU-heur", IMPAIRED))
    clean = [(8, "clean"), (12, "clean")]
    M4a = diff_matrix(J, n, "EU-ge", "EU-blind", clean)
    out["H4a"] = dict(nonidentical=int(np.sum(M4a != 0)))
    print(f"H4a EU-ge vs EU-blind on clean: {out['H4a']['nonidentical']} non-identical negotiations")
    sec["H4b"] = report_diff("H4b EU-ge@bursty15 - EU-blind on clean (non-inferiority 0.02)",
                             diff_matrix(J, n, "EU-ge@bursty15", "EU-blind", clean), alt="less", margin=0.02)
    sec["H5"] = report_diff("H5  INFO-ge - INFO-blind, pooled impaired",
                            diff_matrix(J, n, "INFO-ge", "INFO-blind", IMPAIRED))
    sec["H6"] = report_diff("H6  EU-ge - B0, pooled over all 8 cells", diff_matrix(J, n, "EU-ge", "B0", ALLCELLS))
    # recovery share vs clairvoyant (oracle family)
    gain = diff_matrix(J, n, "INFO-blind", "INFO-ge", IMPAIRED)
    best = diff_matrix(J, n, "INFO-blind", "INFO-clairv", IMPAIRED)
    rng = np.random.default_rng(1)
    shares = []
    for _ in range(B):
        idx = rng.integers(n, size=n)
        shares.append(gain[idx].sum() / max(best[idx].sum(), 1e-12))
    share = gain.sum() / best.sum()
    lo, hi = np.percentile(shares, [2.5, 97.5])
    out["H5_share"] = dict(point=float(share), ci=(float(lo), float(hi)))
    print(f"H5  share of the clairvoyant's gain achieved by INFO-ge: {share:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    # Holm over secondary one-sided tests
    names = sorted(sec, key=lambda k: sec[k]["p"])
    m = len(names)
    print("\nHolm-adjusted secondary tests (alpha 0.05):")
    stop = False
    for r, k in enumerate(names):
        thr = 0.05 / (m - r)
        ok = (not stop) and sec[k]["p"] <= thr
        stop = stop or not ok
        sec[k]["holm_reject"] = bool(ok)
        print(f"  {k}: p {sec[k]['p']:.4f} vs {thr:.4f} -> {'supported' if ok else 'not supported'}")
    out.update(sec)
    # agreement effect for the primary comparison
    Ag = np.array([[A[("EU-ge", D, ch, i)] - A[("EU-blind", D, ch, i)] for (D, ch) in IMPAIRED] for i in range(n)])
    print(f"\nagreement change EU-ge vs EU-blind (impaired, pooled): {Ag.mean():+.4f}")
    print(f"\nPRIMARY DECISION (H1): {'GO' if out['H1']['GO'] else 'NO-GO'}")
    json.dump(out, open(f"results/analysis_direction_a_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
