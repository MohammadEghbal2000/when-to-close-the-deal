"""scripts/analyze_gemma.py: run check and gain matrices by hand."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from analyze_gemma import check_runs, gain, cross, GEMMA

ARGS = dict(seed0=840000, n=2, arms="EU-blind,EU-ge", hold="tactic", source="bank", link="wide", procs=1)


def recs(seed0=840000):
    return [dict(arm=a, D=8, ch="bursty15", i=i, seed=seed0 + i) for a in ("EU-blind", "EU-ge") for i in range(2)]


def test_check_runs():
    ok_g = dict(ARGS, tag="g", extractor=GEMMA, procs=3)          # procs and tag may differ
    assert check_runs(dict(ARGS, tag="o", extractor=""), ok_g, recs(), recs()) == []
    bad = check_runs(dict(ARGS, extractor=""), dict(ARGS, extractor=GEMMA, hold="none"), recs(), recs(1))
    assert len(bad) == 2 and "hold" in bad[0] and "same" in bad[1]
    assert len(check_runs(dict(ARGS, extractor="x"), dict(ARGS, extractor=""), recs(), recs())) == 2


def test_gain_and_cross_by_hand():
    cells = [(8, "bursty15")]
    Jo = {("EU-blind", 8, "bursty15", 0): 0.50, ("EU-ge", 8, "bursty15", 0): 0.40,
          ("EU-blind", 8, "bursty15", 1): 0.30, ("EU-ge", 8, "bursty15", 1): 0.30}
    Jg = {k: v + (0.05 if k[0] == "EU-ge" else 0.0) for k, v in Jo.items()}
    assert np.allclose(gain(Jo, 2, cells), [[-0.10], [0.0]])
    assert np.allclose(gain(Jg, 2, cells) - gain(Jo, 2, cells), [[0.05], [0.05]])
    assert np.allclose(cross(Jg, Jo, 2, "EU-blind", cells), 0.0)
    assert np.allclose(cross(Jg, Jo, 2, "EU-ge", cells), 0.05)
