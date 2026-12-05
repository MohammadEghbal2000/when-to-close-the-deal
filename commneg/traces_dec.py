"""Measured traces with decorrelated directions (development; reviewer question on the shared state).

TraceChannel (traces.py) takes both directions of a round from two consecutive minutes of one link, so they
share the link's state. The dataset has no reverse path. Here the operator's direction is replayed from a
second window of the same series (same node and modulation, so the same loss level), drawn independently
of the first: the two directions share the link quality but not the current burst. The provider's
direction, and with it the delivery log that the filter is fitted to, is unchanged.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import ChannelCfg
from .channel import LATE as _LATE, LOST as _LOST, ON_TIME as _ON_TIME
from .traces import HISTORY, LATE, ON, STEP, TraceChannel, load_traces, span_for


@dataclass(frozen=True)
class TraceCfg(ChannelCfg):
    dirs: str = "shared"                # shared (TraceChannel) | independent (TraceDecChannel)


def with_dirs(cfg, dirs):
    return replace(cfg, channel=TraceCfg(**{**asdict(cfg.channel), "dirs": dirs}))


def second_window(seed, name, span, path=None):
    """Independent start in series `name` (stream [seed, 7_202]); same rule as traces.window."""
    segs = dict(load_traces(path))[name]
    rng = np.random.default_rng([seed, 7_202])
    room = np.array([max(0, len(s) - HISTORY - span) for s in segs])
    u = int(rng.integers(room.sum()))
    i = int(np.searchsorted(np.cumsum(room), u, side="right"))
    return segs[i], HISTORY + u - int(np.cumsum(room)[i - 1] if i else 0)


class TraceDecChannel(TraceChannel):
    def __init__(self, cfg, seed, horizon, path=None):
        super().__init__(cfg, seed, horizon, path)
        self.x1, self.start1 = second_window(seed, self.name, span_for(horizon), path)

    def transmit(self, direction, t, n_bytes):
        if direction == 0:
            return super().transmit(0, t, n_bytes)
        code = int(self.x1[self.start1 + STEP * (t - 1)])      # same mapping as TraceChannel
        return (_ON_TIME, 0, 1) if code == ON else (_LATE, 1, 1) if code == LATE else (_LOST, 0, 1)
