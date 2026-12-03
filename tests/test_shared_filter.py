"""scripts/check_shared_filter.py: hand example and Monte Carlo calibration."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from check_shared_filter import ON, LOST, predict_on, simulate


PRM = dict(T=np.array([[0.9, 0.1], [0.3, 0.7]]), pi=np.array([0.75, 0.25]),
           on=np.array([0.95, 0.2]), late=np.array([0.0, 0.0]), lost=np.array([0.05, 0.8]))


def test_one_lost_message_by_hand():
    # prior (0.75, 0.25); a loss: (0.75*0.05, 0.25*0.8) = (0.0375, 0.2) -> (0.15789, 0.84211)
    # one step on: (0.15789*0.9 + 0.84211*0.3, 0.15789*0.1 + 0.84211*0.7) = (0.39474, 0.60526)
    p = predict_on(PRM, np.array([[LOST]]))[0]
    assert abs(p - (0.39474 * 0.95 + 0.60526 * 0.2)) < 1e-4


def test_two_links_count_twice_the_evidence():
    two = predict_on(PRM, np.array([[LOST, LOST]]))[0]
    one = predict_on(PRM, np.array([[LOST]]))[0]
    assert two < one                                      # two losses in one round: more sure of B


def test_pooled_prediction_is_calibrated_on_a_shared_state():
    rng = np.random.default_rng(590999)
    p, y = [], []
    for _ in range(3000):
        obs = simulate(rng, PRM, 6, 3, shared=True)
        p.append(predict_on(PRM, obs[:-1]))
        y.append(obs[1:, 0] == ON)
    p, y = np.concatenate(p), np.concatenate(y)
    assert abs(p.mean() - y.mean()) < 0.01
    hi = p > 0.8
    assert abs(p[hi].mean() - y[hi].mean()) < 0.02
