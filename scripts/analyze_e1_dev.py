"""E1 development analysis (NOT confirmatory): does the filter's gain change when the provider
speaks through the real-LLM bank and cues come from the real extractor?

Inputs: results/direction_a_<tag_template>.json and <tag_bank>.json, same seeds (common random
numbers), arms EU-blind and EU-ge. Reuses the pilot's frozen functions (cluster bootstrap over
seeds, 10,000 resamples). Per source: H1 (pooled impaired gain), H2 (cells <= 0), H4a (clean
identity). Across runs: the gain difference B - A, and per-arm Jt difference. Also used for
E4 (A = no urgency, B = urgency); any two runs with the same seeds and arms work.

Usage: py -3.12 scripts/analyze_e1_dev.py devE1_template devE1_bank
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import load, diff_matrix, report_diff, boot, IMPAIRED, ALLCELLS


def two_sided(name, M):
    """Point, 95% bootstrap CI and two-sided bootstrap p for a mean paired difference."""
    bs = boot(M, lambda X: X.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(bs >= 0), np.mean(bs <= 0)))
    print(f"{name:58s} {M.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  two-sided p {p:.4f}")


def main():
    tt, tb = sys.argv[1], sys.argv[2]
    (Jt, At, nt), (Jb, Ab, nb) = load(tt), load(tb)
    assert nt == nb, "both runs need the same seeds"
    n = nt
    print(f"{n} seeds per cell; A = {tt}, B = {tb}\n")
    print(f"{'D':>3s} {'channel':9s} {'EU-blind A':>14s} {'EU-blind B':>14s} {'EU-ge A':>11s} {'EU-ge B':>11s}")
    for D, ch in ALLCELLS:
        m = lambda J, a: np.mean([J[(a, D, ch, i)] for i in range(n)])
        print(f"{D:3d} {ch:9s} {m(Jt, 'EU-blind'):14.4f} {m(Jb, 'EU-blind'):14.4f} {m(Jt, 'EU-ge'):11.4f} {m(Jb, 'EU-ge'):11.4f}")
    print()
    G = {}
    for name, J in (("A", Jt), ("B", Jb)):
        G[name] = diff_matrix(J, n, "EU-ge", "EU-blind", IMPAIRED)
        report_diff(f"H1 [{name}] EU-ge - EU-blind, pooled impaired", G[name])
        cells = G[name].mean(0)
        print(f"   H2 [{name}] {int(np.sum(cells <= 0))}/6 cells <= 0: "
              + ", ".join(f"D{D}-{ch} {v:+.4f}" for (D, ch), v in zip(IMPAIRED, cells)))
        clean = diff_matrix(J, n, "EU-ge", "EU-blind", [(8, "clean"), (12, "clean")])
        print(f"   H4a [{name}] clean-channel identity: {int(np.sum(clean != 0))} non-identical negotiations")
    print()
    two_sided("gain(B) - gain(A), pooled impaired", G["B"] - G["A"])
    for arm in ("EU-blind", "EU-ge"):
        M = np.array([[Jb[(arm, D, ch, i)] - Jt[(arm, D, ch, i)] for (D, ch) in ALLCELLS] for i in range(n)])
        two_sided(f"Jt B - A, {arm}, all 8 cells", M)
        print(f"   negotiations with a different Jt: {int(np.sum(M != 0))} of {M.size}")


if __name__ == "__main__":
    main()
