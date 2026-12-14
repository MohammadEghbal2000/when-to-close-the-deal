"""Window manifest of the measured-trace replays (devTrace, devTraceDec), for replication.

For every seed and deadline: the link (series = node and modulation), the segment, the negotiation window, the
fitting prefix (300 messages, one every 2 minutes, in the 600 minutes before the window), and the second window that
devTraceDec uses for the operator's direction, with overlap flags. In round t the provider's message (offer, accept or
ACK) uses minute start + 2(t-1) and the operator's minute start + 2(t-1) + 1 (devTraceDec: minute
start2 + 2(t-1) of the second window). Needs bank/traces_uoc.npz (scripts/build_traces.py).

Usage: py -3.12 scripts/trace_windows.py 580000 400   (writes results/trace_windows.csv)
"""
import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from commneg.traces import HISTORY, STEP, load_traces, span_for, window
from commneg.traces_dec import second_window

N_FIT = 300


def place(seed, span, stream, name=None):
    """(series, segment index, start) by the rule of traces.window (stream 7201) or traces_dec.second_window (7202)."""
    series = load_traces()
    rng = np.random.default_rng([seed, stream])
    if name is None:
        name, segs = series[int(rng.integers(len(series)))]
    else:
        segs = dict(series)[name]
    room = np.array([max(0, len(s) - HISTORY - span) for s in segs])
    u = int(rng.integers(room.sum()))
    i = int(np.searchsorted(np.cumsum(room), u, side="right"))
    return name, i, HISTORY + u - int(np.cumsum(room)[i - 1] if i else 0)


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def main():
    seed0, n = int(sys.argv[1]), int(sys.argv[2])
    rows = []
    for D in (8, 12):
        span = span_for(D)
        for seed in range(seed0, seed0 + n):
            name, i, start = place(seed, span, 7_201)
            nm, x, st = window(seed, span)                                 # self-check against the simulator
            assert (nm, st) == (name, start) and x is dict(load_traces())[name][i]
            j, start2 = place(seed, span, 7_202, name)[1:]
            x2, st2 = second_window(seed, name, span)
            assert st2 == start2 and x2 is dict(load_traces())[name][j]
            win, fit, rev = (start, start + span), (start - STEP * N_FIT, start), (start2, start2 + span)
            rows.append(dict(seed=seed, D=D, series=name, segment=i, start=win[0], end=win[1], fit_start=fit[0],
                             fit_end=fit[1], rev_segment=j, rev_start=rev[0], rev_end=rev[1],
                             rev_overlaps_window=int(i == j and overlap(rev, win)),
                             rev_overlaps_fit=int(i == j and overlap(rev, fit))))
    for r in rows:                                   # does this window overlap another instance's fitting prefix?
        r["window_overlaps_other_fit"] = int(any(
            s is not r and s["D"] == r["D"] and s["series"] == r["series"] and s["segment"] == r["segment"]
            and overlap((r["start"], r["end"]), (s["fit_start"], s["fit_end"])) for s in rows))
    with open("results/trace_windows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for D in (8, 12):
        rs = [r for r in rows if r["D"] == D]
        print(f"D={D}: {len(rs)} windows on {len({r['series'] for r in rs})} links; second window overlaps the "
              f"negotiation window in {sum(r['rev_overlaps_window'] for r in rs)}, the fitting prefix in "
              f"{sum(r['rev_overlaps_fit'] for r in rs)}; window overlaps another instance's fitting prefix in "
              f"{sum(r['window_overlaps_other_fit'] for r in rs)}")


if __name__ == "__main__":
    main()
