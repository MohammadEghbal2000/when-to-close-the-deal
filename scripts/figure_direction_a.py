"""Figure (descriptive, not part of the frozen analysis): effect of the channel filter.

Forest plot of the paired difference Jt(filter) - Jt(blind) per impaired condition and
pooled, for the learned opponent model (EU) and the perfect one (INFO), with 95%
cluster-bootstrap CIs over seeds. Negative = the filter lowers operator cost.
Sized for one IEEE column (3.5 in), so the labels print at 7-8 pt; the run and the intervals are named in
the caption, not in the figure.
Usage: python scripts/figure_direction_a.py main ["label, ignored"]  -> results/fig_direction_a_<tag>.png
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
SERIES = {"EU": ("#2a78d6", "Learned model (EU)"),
          "INFO": ("#eb6834", "Exact model (INFO)")}
CELLS = [(8, "bursty15"), (8, "bursty30"), (8, "indep30"),
         (12, "bursty15"), (12, "bursty30"), (12, "indep30")]
LABEL = {"bursty15": "bursty 15%", "bursty30": "bursty 30%", "indep30": "indep. 30%"}


def main():
    tag = sys.argv[1]
    recs = json.load(open(f"results/direction_a_{tag}.json"))["records"]
    J = {(r["arm"], r["D"], r["ch"], r["i"]): r["Jt"] for r in recs}
    n = max(r["i"] for r in recs) + 1
    rng = np.random.default_rng(7)
    boots = rng.integers(n, size=(2000, n))
    rows = [f"D={D}, {LABEL[ch]}" for D, ch in CELLS] + ["Pooled"]
    est = {}
    for fam in SERIES:
        M = np.array([[J[(f"{fam}-ge", D, ch, i)] - J[(f"{fam}-blind", D, ch, i)] for D, ch in CELLS]
                      for i in range(n)])
        cols = [M[:, k] for k in range(len(CELLS))] + [M.mean(1)]
        est[fam] = [(c.mean(), *np.percentile(c[boots].mean(1), [2.5, 97.5])) for c in cols]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=400)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.0
    for k, (fam, (col, lab)) in enumerate(SERIES.items()):
        off = 0.14 if k == 0 else -0.14
        for yy, (m, lo, hi) in zip(y, est[fam]):
            ax.plot([lo, hi], [yy + off] * 2, color=col, lw=1.5, solid_capstyle="round", zorder=3)
            ax.plot(m, yy + off, "o", ms=4.5, color=col, mec=SURFACE, mew=1.5, zorder=4)
        m, lo, hi = est[fam][-1]
        ax.annotate(f"{m:+.3f}", (lo, y[-1] + off), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", color=INK, fontsize=7)
    ax.axvline(0, color=INK2, lw=1, zorder=2)
    ax.axhline(y[-1] + 0.5, color=GRID, lw=1, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(rows, color=INK)
    ax.set_xlabel("Change in cost Jt (filter − blind; < 0 is better)", color=INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Line2D([], [], color=c, marker="o", lw=2, ms=4.5, mec=SURFACE, mew=1.5, label=l)
               for c, l in SERIES.values()]
    ax.legend(handles=handles, loc="upper left", ncol=1, frameon=False,
              fontsize=7, labelcolor=INK, borderaxespad=0.2, handlelength=1.4, columnspacing=1.0)
    ax.set_xticks(np.arange(-0.15, 0.001, 0.05))
    ax.set_xticklabels([f"{v:.2f}" if abs(v) > 1e-9 else "0" for v in np.arange(-0.15, 0.001, 0.05)])
    fig.tight_layout()
    out = f"results/fig_direction_a_{tag}.png"
    fig.savefig(out, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
