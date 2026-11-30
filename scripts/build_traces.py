"""Convert the public IEEE 802.15.4g SUN dataset into delivery traces for the replay channel.

Source: https://github.com/wine-uoc/wisun_traces (files data_<node>.csv; described in
P. Tuset-Peiro et al., Data 5(3):64, 2020). Clone it anywhere and pass the folder with --src.
Writes bank/traces_uoc.npz (one on-time / late / lost code per minute for each node and
modulation, see commneg/traces.py) and results/traces_report.txt (loss rates and burstiness).
The raw files are not part of this repository.

Usage: py -3.12 scripts/build_traces.py --src ../datasets/ieee802154g_sun_uoc
"""
import argparse, glob, hashlib, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.traces import MODS, TRACE_FILE, read_node, save_traces


def stats(segs):
    """(messages, on, late, lost, P(miss | previous miss), mean length of a run of misses)."""
    x = np.concatenate(segs)
    pairs = [(s[:-1] > 0, s[1:] > 0) for s in segs if len(s) > 1]
    prev = np.concatenate([a for a, _ in pairs]); both = np.concatenate([a & b for a, b in pairs])
    runs = []
    for s in segs:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], (s > 0).astype(int), [0]])))
        runs += list(edges[1::2] - edges[::2])
    return len(x), np.mean(x == 0), np.mean(x == 1), np.mean(x == 2), both.sum() / max(prev.sum(), 1), np.mean(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with data_<node>.csv")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, "data_*.csv")))
    if not files:
        sys.exit(f"no data_*.csv in {a.src}")
    series, lines = {}, [f"{'series':11s} {'messages':>8s} {'segments':>8s} {'on time':>8s} {'late':>6s} {'lost':>6s} "
                         f"{'miss':>6s} {'P(miss|miss)':>12s} {'mean burst':>10s}"]
    for path in files:
        node = os.path.basename(path)[len("data_"):-len(".csv")]
        segs = read_node(path)
        for m in MODS:
            series[f"{node}_{m}"] = segs[m]
            n, on, late, lost, pmm, burst = stats(segs[m])
            lines.append(f"{node + '_' + m:11s} {n:8d} {len(segs[m]):8d} {on:8.3f} {late:6.3f} {lost:6.3f} "
                         f"{1 - on:6.3f} {pmm:12.3f} {burst:10.2f}")
    save_traces(TRACE_FILE, series)
    with open(TRACE_FILE, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    lines.append(f"{len(series)} series from {len(files)} nodes; one code per minute (0 on time, 1 late, 2 lost)")
    lines.append(f"bank/traces_uoc.npz sha256 {digest}")
    with open(os.path.join(os.path.dirname(TRACE_FILE), "..", "results", "traces_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
