"""E3 development analysis (NOT confirmatory): cost of a wrong channel assumption (H-A4).

For every (assumed, true) channel pair: mean paired difference Jt(EU-ge@assumed) - Jt(EU-blind),
pooled over D, with a 95% cluster-bootstrap CI over seeds (the pilot's frozen functions).
Negative = the filter still helps. Also the cost against the correctly specified filter,
Jt(EU-ge@assumed) - Jt(EU-ge), and two identity checks.

Usage: py -3.12 scripts/analyze_e3.py devE3
  -> stdout table, results/e3_analysis_<tag>.json, results/fig_e3_heatmap_<tag>.png
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import load, diff_matrix, boot

ASSUMED = ["clean", "indep15", "indep30", "bursty15", "bursty30"]
TRUE = ["clean", "bursty15", "bursty30", "indep30"]
DS = (8, 12)
LABEL = {"clean": "clean", "indep15": "indep 15%", "indep30": "indep 30%",
         "bursty15": "bursty 15%", "bursty30": "bursty 30%"}


def ci(M):
    bs = boot(M, lambda X: X.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(point=float(M.mean()), lo=float(lo), hi=float(hi))


def analyse(J, n):
    out = {}
    for a in ASSUMED:
        for t in TRUE:
            cells = [(D, t) for D in DS]
            out[f"{a}|{t}"] = dict(
                vs_blind=ci(diff_matrix(J, n, f"EU-ge@{a}", "EU-blind", cells)),
                vs_true=ci(diff_matrix(J, n, f"EU-ge@{a}", "EU-ge", cells)))
    # identities: a correct assumption == assumed "true"; assuming clean == blind
    out["check_diag_nonidentical"] = int(sum(
        np.sum(diff_matrix(J, n, f"EU-ge@{t}", "EU-ge", [(D, t) for D in DS]) != 0)
        for t in TRUE if t in ASSUMED))
    out["check_clean_vs_blind_nonidentical"] = int(np.sum(diff_matrix(
        J, n, "EU-ge@clean", "EU-blind", [(D, t) for D in DS for t in TRUE]) != 0))
    return out


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])  # blue-gray-red
    V = np.array([[out[f"{a}|{t}"]["vs_blind"]["point"] for t in TRUE] for a in ASSUMED])
    m = max(np.abs(V).max(), 1e-6)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(V, cmap=cmap, norm=TwoSlopeNorm(0.0, -m, m), aspect="auto")
    for i, a in enumerate(ASSUMED):
        for j, t in enumerate(TRUE):
            r = out[f"{a}|{t}"]["vs_blind"]
            sig = r["hi"] < 0 or r["lo"] > 0
            dark = abs(r["point"]) > 0.6 * m
            ax.text(j, i, f"{r['point']:+.3f}\n[{r['lo']:+.3f}, {r['hi']:+.3f}]", ha="center", va="center",
                    fontsize=8, color=SURFACE if dark else INK, fontweight="bold" if sig else "normal")
            if a == t:                                     # correctly specified cell
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.5))
    ax.set_xticks(range(len(TRUE)), [LABEL[t] for t in TRUE], color=INK2)
    ax.set_yticks(range(len(ASSUMED)), [LABEL[a] for a in ASSUMED], color=INK2)
    ax.set_xlabel("True channel", color=INK2)
    ax.set_ylabel("Channel the filter assumes", color=INK2)
    ax.set_title("Jt(EU-ge@assumed) − Jt(EU-blind), pooled D = 8, 12\n"
                 "blue = filter lowers cost; bold = 95% CI excludes 0; box = correct assumption",
                 fontsize=9, color=INK, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, length=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor=SURFACE)


def main():
    tag = sys.argv[1]
    J, _, n = load(tag)
    out = analyse(J, n)
    print(f"E3 '{tag}': {n} seeds, pooled over D = {DS}. Jt differences, 95% CI over seeds.\n")
    for key, name in (("vs_blind", "EU-ge@assumed - EU-blind (negative = filter helps)"),
                      ("vs_true", "EU-ge@assumed - EU-ge correct (positive = cost of the wrong model)")):
        print(name)
        print(f"  {'assumed':11s}" + "".join(f"{LABEL[t]:>27s}" for t in TRUE))
        for a in ASSUMED:
            row = "".join(f"  {r['point']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]".rjust(27)
                          for r in (out[f"{a}|{t}"][key] for t in TRUE))
            print(f"  {LABEL[a]:11s}{row}")
        print()
    print(f"check: correct assumption vs EU-ge, non-identical negotiations: {out['check_diag_nonidentical']}")
    print(f"check: EU-ge@clean vs EU-blind, non-identical negotiations: {out['check_clean_vs_blind_nonidentical']}")
    json.dump(out, open(f"results/e3_analysis_{tag}.json", "w"), indent=1)
    figure(out, f"results/fig_e3_heatmap_{tag}.png")


if __name__ == "__main__":
    main()
