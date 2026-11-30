"""Measured delivery traces from a public IEEE 802.15.4g SUN deployment.

Source: P. Tuset-Peiro et al., "A dataset to evaluate IEEE 802.15.4g SUN for dependable low-power
wireless communications in industrial scenarios," Data, vol. 5, no. 3, 64, 2020; files
data_<node>.csv from https://github.com/wine-uoc/wisun_traces (11 nodes, one message per minute
for 103 days, every message sent three times on each of three modulations).

A file has one row per (pkt_number, pkt_retry) in which the gateway received at least one
modulation; an empty <mod>_rssi field means that copy was not received. For a message and a
modulation, the first copy received plays the role of the ARQ attempt that got through:
  copy 0 or 1 -> on time (two attempts fit in the budget, as in channel.n_attempts_in_budget),
  copy 2      -> late,   no copy -> lost.
Packet numbers count minutes. A missing number is a message of which no copy arrived on any
modulation. A jump of more than max_gap minutes, or a counter reset, starts a new segment
(gateway or backhaul outage, not the radio link).
"""
import csv
import os

import numpy as np

from .channel import LATE as _LATE, LOST as _LOST, ON_TIME as _ON_TIME

MODS = ("fsk", "oqpsk", "ofdm")
ON, LATE, LOST = 0, 1, 2
MAX_GAP = 30


def outcome(first_copy, n_in=2):
    """Outcome code of a message whose first received copy is first_copy (None = no copy)."""
    return LOST if first_copy is None else ON if first_copy < n_in else LATE


def read_node(path, max_gap=MAX_GAP, n_in=2):
    """{modulation: [segment, ...]}; a segment is a uint8 array of outcomes, one per minute."""
    blocks = []                                            # (pkt_number, [first copy per modulation])
    with open(path, newline="") as f:
        rows = csv.reader(f)
        head = next(rows)
        ip, ik = head.index("pkt_number"), head.index("pkt_retry")
        im = [head.index(m + "_rssi") for m in MODS]
        for row in rows:
            p, k = int(float(row[ip])), int(float(row[ik]))
            if not blocks or blocks[-1][0] != p:
                blocks.append((p, [None] * len(MODS)))
            first = blocks[-1][1]
            for j, i in enumerate(im):
                if row[i] != "" and (first[j] is None or k < first[j]):
                    first[j] = k
    segs = {m: [] for m in MODS}
    cur, prev = [[] for _ in MODS], None
    for p, first in blocks:
        step = None if prev is None else p - prev
        if step is not None and not 1 <= step <= max_gap:  # reset or long outage: new segment
            for j, m in enumerate(MODS):
                segs[m].append(np.array(cur[j], dtype=np.uint8))
            cur = [[] for _ in MODS]
            step = 1
        for j in range(len(MODS)):
            cur[j] += [LOST] * ((step or 1) - 1) + [outcome(first[j], n_in)]
        prev = p
    for j, m in enumerate(MODS):
        segs[m].append(np.array(cur[j], dtype=np.uint8))
    return segs


# --------------------------------------------------------------------------- replay
TRACE_FILE = os.path.join(os.path.dirname(__file__), "..", "bank", "traces_uoc.npz")
HISTORY = 2000        # minutes of the same link before a negotiation (room for the delivery log)
STEP = 2              # minutes per round: one sample for each direction
_STORE = {}


def save_traces(path, series):
    """series: {name: [segment, ...]} -> one npz with arrays '<name>|<segment index>'."""
    np.savez_compressed(path, **{f"{name}|{i}": s for name, segs in series.items() for i, s in enumerate(segs)})


def load_traces(path=None):
    """[(name, [segment, ...])], sorted by name. Built by scripts/build_traces.py."""
    p = os.path.abspath(path or TRACE_FILE)
    if p not in _STORE:
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found: run scripts/build_traces.py --src <folder with data_*.csv>")
        out = {}
        with np.load(p) as z:
            for key in sorted(z.files, key=lambda k: (k.split("|")[0], int(k.split("|")[1]))):
                out.setdefault(key.split("|")[0], []).append(z[key])
        _STORE[p] = sorted(out.items())
    return _STORE[p]


def window(seed, span, path=None):
    """A negotiation's place in the traces: (series name, segment array, start index).
    Series uniform, start uniform over the positions that leave HISTORY minutes before and
    span minutes after. Depends on the seed only, so all arms see the same window."""
    series = load_traces(path)
    rng = np.random.default_rng([seed, 7_201])
    name, segs = series[int(rng.integers(len(series)))]
    room = np.array([max(0, len(s) - HISTORY - span) for s in segs])
    if room.sum() == 0:
        raise ValueError(f"series {name} has no segment of {HISTORY + span} minutes")
    u = int(rng.integers(room.sum()))
    i = int(np.searchsorted(np.cumsum(room), u, side="right"))
    return name, segs[i], HISTORY + u - int(np.cumsum(room)[i - 1] if i else 0)


def span_for(horizon):
    return STEP * (horizon + 4) + 2


def trace_log(seed, n, horizon, path=None):
    """Delivery log for the learned filter: the n samples of the same link before the
    negotiation, one per round interval (every STEP minutes)."""
    if STEP * n > HISTORY:
        raise ValueError(f"log of {n} messages needs more than {HISTORY} minutes of history")
    _, x, start = window(seed, span_for(horizon), path)
    return x[start - STEP * n:start:STEP]


class TraceChannel:
    """Channel that replays a measured trace. Round t uses two consecutive minutes of one link:
    the first for the provider's message (direction 0), the second for the operator's
    (direction 1). One packet per message (wide link)."""

    def __init__(self, cfg, seed, horizon, path=None):
        self.cfg, self.seed = cfg, seed
        self.name, self.x, self.start = window(seed, span_for(horizon), path)
        self.state = np.zeros(horizon + 4, dtype=int)      # no hidden state is known for a trace

    def n_packets(self, n_bytes):
        return 1

    def transmit(self, direction, t, n_bytes):
        """Outcome of the message sent in round t >= 1. Returns (status, rounds_late, k)."""
        code = int(self.x[self.start + STEP * (t - 1) + direction])
        return (_ON_TIME, 0, 1) if code == ON else (_LATE, 1, 1) if code == LATE else (_LOST, 0, 1)
