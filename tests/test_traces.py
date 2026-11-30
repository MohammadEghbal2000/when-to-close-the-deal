"""Measured-trace replay: conversion by hand, window placement, channel mapping, and the
identities 'trace without misses == clean channel' and 'log without misses == blind planner'."""
import json

import numpy as np
import pytest

import commneg.protocol as protocol
from commneg import ge_learn as GL
from commneg import traces as TR
from commneg.channel import Channel, LATE, LOST, ON_TIME
from commneg.config import SimCfg, with_
from commneg.llm_proposer import ProposerDSO

HEAD = ",day,hour,pkt_number,pkt_retry,fsk_rssi,fsk_cca_rssi,fsk_cca_retries,oqpsk_rssi,oqpsk_cca_rssi," \
       "oqpsk_cca_retries,ofdm_rssi,ofdm_cca_rssi,ofdm_cca_retries"
SEEDS = range(520800, 520806)                     # development range


def row(pkt, retry, fsk, oqpsk, ofdm):
    f = lambda got: "-90.0,-120.0,1.0" if got else ",,"
    return f"0,2019-07-31,00:00:20,{pkt},{retry},{f(fsk)},{f(oqpsk)},{f(ofdm)}"


def test_conversion_by_hand(tmp_path):
    p = tmp_path / "data_test.csv"
    p.write_text("\n".join([HEAD,
                            row(10, 0, 1, 1, 1), row(10, 1, 1, 1, 1), row(10, 2, 1, 1, 1),   # all on time
                            row(11, 1, 1, 0, 0), row(11, 2, 1, 1, 0),      # fsk copy 1, oqpsk copy 2, ofdm none
                            row(14, 0, 1, 0, 0),                           # 12 and 13: nothing arrived
                            row(100, 2, 0, 0, 1),                          # jump of 86 minutes: new segment
                            row(5, 0, 1, 1, 1)]) + "\n")                   # counter reset: new segment
    s = TR.read_node(str(p))
    on, late, lost = TR.ON, TR.LATE, TR.LOST
    assert [x.tolist() for x in s["fsk"]] == [[on, on, lost, lost, on], [lost], [on]]
    assert [x.tolist() for x in s["oqpsk"]] == [[on, late, lost, lost, lost], [lost], [on]]
    assert [x.tolist() for x in s["ofdm"]] == [[on, lost, lost, lost, lost], [late], [on]]
    assert TR.outcome(1) == on and TR.outcome(2) == late and TR.outcome(None) == lost


@pytest.fixture
def trace_file(tmp_path, monkeypatch):
    """Two synthetic series: one without a miss, one bursty."""
    rng = np.random.default_rng(1)
    bad, x = False, []
    for _ in range(6000):
        bad = (rng.random() < 0.7) if bad else (rng.random() < 0.1)
        x.append(int(rng.choice(3, p=[0.3, 0.2, 0.5])) if bad else 0)
    path = str(tmp_path / "traces.npz")
    monkeypatch.setattr(TR, "TRACE_FILE", path)
    monkeypatch.setattr(protocol, "DSOAgent", ProposerDSO)
    monkeypatch.setattr(protocol, "Channel", lambda cfg, seed, horizon:
                        (TR.TraceChannel if cfg.name == "trace" else Channel)(cfg, seed, horizon))
    GL.learned_params.cache_clear(); TR._STORE.clear()

    def write(series):
        TR.save_traces(path, series); TR._STORE.clear(); GL.learned_params.cache_clear()
    write(dict(bursty=[np.array(x, dtype=np.uint8)]))
    yield write
    GL.learned_params.cache_clear(); TR._STORE.clear()


def test_window_log_and_channel_mapping(trace_file):
    for seed in SEEDS:
        name, x, start = TR.window(seed, TR.span_for(8))
        assert (name, start) == TR.window(seed, TR.span_for(8))[::2] and name == "bursty"
        assert TR.HISTORY <= start and start + TR.span_for(8) <= len(x)
        log = TR.trace_log(seed, 300, 8)
        assert log.tolist() == [int(x[start - 600 + 2 * i]) for i in range(300)]      # all before the window
        ch = TR.TraceChannel(SimCfg().channel, seed, 8)
        status = {TR.ON: (ON_TIME, 0, 1), TR.LATE: (LATE, 1, 1), TR.LOST: (LOST, 0, 1)}
        for t in range(1, 9):
            assert ch.transmit(0, t, 500) == status[int(x[start + 2 * (t - 1)])]
            assert ch.transmit(1, t, 500) == status[int(x[start + 2 * (t - 1) + 1])]
    with pytest.raises(ValueError):
        TR.trace_log(520800, 1001, 8)                     # needs more history than is kept


def cfg(cm, assumed, channel):
    return with_(SimCfg(), channel=dict(name=channel),
                 agent=dict(policy="eu", method="EU", channel_model=cm, assumed_channel=assumed,
                            use_llm_proposer=False, hold_rule="tactic", deadline=8))


def run(c, seed):
    res, rows = protocol.run_negotiation(c, seed)
    return res["Jt"], json.dumps(rows, default=str)


def test_trace_without_misses_is_the_clean_channel(trace_file):
    trace_file(dict(quiet=[np.zeros(6000, dtype=np.uint8)]))
    for seed in SEEDS:
        clean = run(cfg("blind", "true", "clean"), seed)
        assert run(cfg("blind", "true", "trace"), seed) == clean
        assert run(cfg("ge", "bw300", "trace"), seed) == clean          # log without misses: blind planner


def test_fitted_filter_runs_on_a_bursty_trace_and_the_true_class_is_unknown(trace_file):
    prm = GL.learned_params(cfg("ge", "bw300", "trace").channel, 520800, 300, 8)
    assert prm["on"][0] > prm["on"][1] and np.allclose(prm["T"].sum(1), 1.0)
    differs = sum(run(cfg("ge", "bw300", "trace"), s) != run(cfg("blind", "true", "trace"), s) for s in SEEDS)
    assert differs > 0                                    # the filter changes decisions under loss
    with pytest.raises(ValueError):
        run(cfg("ge", "true", "trace"), 520800)           # no channel class to assume on a trace


def test_prior_from_the_log_follows_the_last_messages(trace_file):
    """A link that was down two minutes ago starts the filter nearer 'bad' than the long-run
    average; five clean messages in a row start it nearer 'good'. The fit itself is the same."""
    trace_file(dict(link=[np.array(([0] * 40 + [2] * 20) * 110, dtype=np.uint8)]))   # 40 min good, 20 min bad
    ccfg, seen = cfg("ge", "bwc300", "trace").channel, set()
    for seed in range(520800, 520830):
        prm_c = GL.learned_params(ccfg, seed, 300, 8, True)
        prm_s = GL.learned_params(ccfg, seed, 300, 8, False)
        assert np.array_equal(prm_c["T"], prm_s["T"]) and np.array_equal(prm_c["on"], prm_s["on"])
        assert prm_c["pi"].sum() == pytest.approx(1.0)
        log = TR.trace_log(seed, 300, 8)
        if log[-1] == TR.LOST:
            assert prm_c["pi"][1] > prm_s["pi"][1]
            seen.add("bad")
        elif not log[-5:].any():
            assert prm_c["pi"][1] < prm_s["pi"][1]
            seen.add("good")
    assert seen == {"bad", "good"}
    with pytest.raises(ValueError):                       # an independent log says nothing about now
        GL.learned_params(cfg("ge", "bwc300", "bursty").channel, 520800, 300, None, True)
