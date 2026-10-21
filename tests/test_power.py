"""Power-analysis formulas (scripts/power_main.py): hand value and Monte Carlo check."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from power_main import n_h1, n_one_sided      # noqa: E402


def test_one_sided_sample_size_hand_value():
    # ((1.6449 + 1.2816) * 0.05 / 0.01)^2 = 214.1 -> next multiple of 4 = 216
    assert n_one_sided(-0.01, 0.05, 0.05) == 216
    assert n_one_sided(0.0, 0.05, 0.05) is None


def test_h1_rule_has_the_requested_power_by_monte_carlo():
    mu, sd = -0.02, 0.06
    n = n_h1(mu, sd)
    rng = np.random.default_rng(0)
    means = rng.normal(mu, sd / np.sqrt(n), 20_000)            # sampling distribution of the mean
    go = (means <= -0.01) & (means + 1.96 * sd / np.sqrt(n) < 0)
    assert 0.88 <= go.mean() <= 0.93
    assert n % 4 == 0 and n_h1(mu, sd * 2) > n
