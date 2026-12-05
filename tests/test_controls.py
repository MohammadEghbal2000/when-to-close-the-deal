"""commneg/controls.py: hand examples and the clean-channel identity."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_ext                                              # installs ControlDSO
from commneg.controls import StationaryFilter, lead_horizon
from commneg.protocol import run_negotiation


def test_lead_horizon_by_hand():
    assert lead_horizon(8, 2) == 5                          # last offer round D-1 = 7, two earlier
    assert lead_horizon(8, 2, horizon=4) == 4               # an earlier horizon wins
    assert lead_horizon(3, 9) == 0                          # never before round 0


def test_stationary_filter_ignores_arrivals():
    prm = dict(pi=np.array([0.53, 0.47]))
    f = StationaryFilter(prm, L=1)
    assert f.belief(["lost", "lost"]) is prm["pi"] and f.belief(["on"]) is prm["pi"]


def _jt(arm, ch, seed, D=8):
    cfg = run_ext.arm_cfg(arm, D, ch, "linear", (0.0, 1.0), "true", "tactic", "template", "wide", 0.0, "")
    return run_negotiation(cfg, seed)[0]["Jt"]


def test_clean_channel_identity():
    for seed in range(595900, 595906):
        assert _jt("STAT-ge", "clean", seed) == _jt("EU-blind", "clean", seed)


def test_stationary_belief_changes_decisions_under_loss():
    diff = [_jt("STAT-ge", "bursty30", s) != _jt("EU-ge", "bursty30", s) for s in range(595900, 595920)]
    assert any(diff)                                        # the arm is not a silent copy of EU-ge

def _w_hat(arm, src, seed):
    cfg = run_ext.arm_cfg(arm, 8, "bursty30", "linear", (0.0, 1.0), "true", "tactic", src, "wide", 0.0, "")
    return [np.round(np.asarray(r["w_hat"]), 6).tolist() for r in run_negotiation(cfg, seed, keep_rows=True)[1]]


def test_nocue_ignores_the_text_but_cues_do_not():
    assert _w_hat("NOCUE-ge", "bank", 595950) == _w_hat("NOCUE-ge", "template", 595950)
    assert _w_hat("EU-ge", "bank", 595950) != _w_hat("EU-ge", "template", 595950)


def test_long_burst_channel_spec():
    cfg = run_ext.arm_cfg("EU-ge", 8, "bursty30b10", "linear", (0.0, 1.0), "true", "tactic", "template", "wide", 0.0, "")
    ref = run_ext.arm_cfg("EU-ge", 8, "bursty30", "linear", (0.0, 1.0), "true", "tactic", "template", "wide", 0.0, "")
    assert cfg.channel.name == "bursty" and cfg.channel.target_miss == 0.3 and cfg.channel.p_bg == 0.10
    assert ref.channel.p_bg == 0.30 and cfg.agent == ref.agent
