"""commneg/traces_dec.py: the provider's direction is unchanged; the operator's comes from the same link."""
import json, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from commneg.traces import TRACE_FILE

pytestmark = pytest.mark.skipif(not os.path.exists(TRACE_FILE), reason="traces not built")


def test_directions():
    import run_ext
    from commneg.traces import TraceChannel
    from commneg.traces_dec import TraceDecChannel
    cfg = run_ext.arm_cfg("EU-blind", 8, "tracedec", "linear", (0.0, 1.0), "true", "tactic", "bank", "wide", 0.0, "")
    assert cfg.channel.name == "trace" and cfg.channel.dirs == "independent"
    same = [0, 0]
    for seed in range(580000, 580040):
        a, b = TraceChannel(cfg.channel, seed, 8), TraceDecChannel(cfg.channel, seed, 8)
        assert b.name == a.name                                   # same node and modulation
        for t in range(1, 9):
            assert a.transmit(0, t, 100) == b.transmit(0, t, 100)  # provider's direction unchanged
            same[0] += a.transmit(1, t, 100) == b.transmit(1, t, 100)
            same[1] += 1
        assert b.transmit(1, 1, 100) == TraceChannel.transmit(  # operator's direction: second window, by hand
            type("C", (), dict(x=b.x1, start=b.start1 - 1))(), 1, 1, 100)
    assert same[0] < same[1]                                     # not a silent copy


def test_shared_trace_replay_unchanged():
    import run_ext
    from commneg.protocol import run_negotiation
    from run_direction_a import TAC
    recs = json.load(open("results/direction_a_devTrace.json"))["records"]
    for r in [r for r in recs if r["arm"] == "EU-ge@bw300" and r["i"] < 3]:
        cfg = run_ext.arm_cfg(r["arm"], r["D"], "trace", TAC[r["i"] % 4], (0.0, 1.0), "true", "tactic", "bank",
                              "wide", 0.0, "")
        assert run_negotiation(cfg, r["seed"], keep_rows=False)[0]["Jt"] == r["Jt"]
