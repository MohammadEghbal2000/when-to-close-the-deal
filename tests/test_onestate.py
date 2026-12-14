"""commneg/onestate.py: the one-state control (review round 2, N1)."""
import numpy as np
from commneg import deadline as DL
from commneg.config import SimCfg, with_
from commneg.onestate import one_state


def _prm(name, miss=30):
    cfg = with_(SimCfg(), channel=dict(name=name, target_miss=miss / 100.0))
    return DL.ge_params(DL.parse_channel("true", cfg.channel))


def test_hand_example():
    prm = dict(T=np.array([[0.9, 0.1], [0.3, 0.7]]), pi=np.array([0.75, 0.25]),
               on=np.array([0.9, 0.5]), late=np.array([0.05, 0.2]), lost=np.array([0.05, 0.3]))
    o = one_state(prm)
    assert np.allclose(o["on"], 0.8) and np.allclose(o["late"], 0.0875) and np.allclose(o["lost"], 0.1125)
    assert np.allclose(o["on"] + o["late"] + o["lost"], 1.0)


def test_bursty_average_and_identities():
    b = _prm("bursty")
    o = one_state(b)
    assert np.isclose(o["on"][0], b["pi"] @ b["on"]) and o["on"][0] == o["on"][1]
    # independent link: both states already identical, so planning values do not change
    ind = _prm("indep")
    P = np.random.default_rng(0).uniform(size=(5, 7))
    U = np.linspace(0.1, 1.0, 7)
    for beta in (np.array([1.0, 0.0]), np.array([0.3, 0.7])):
        q0 = DL.plan_values(3, 8, P, U, ind["T"], ind["on"], ind["late"], ind["lost"], beta)
        q1 = DL.plan_values(3, 8, P, U, *(one_state(ind)[k] for k in ("T", "on", "late", "lost")), beta)
        assert np.allclose(q0[0], q1[0]) and np.isclose(q0[1], q1[1]) and np.isclose(q0[2], q1[2])
    # clean link: one state that never loses = the blind planner
    c = one_state(_prm("clean", 0))
    assert np.allclose(c["on"], 1.0) and np.allclose(c["lost"], 0.0)
