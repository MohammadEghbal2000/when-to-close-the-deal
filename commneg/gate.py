"""Observable communication evidence, the calibrated gate, and mode selection
(Proposal v2, Sec. 4.6, 5.3, 5.4)."""
import numpy as np

SAFE, SHRINK, FULL = 0, 1, 2
MODE_NAME = {SAFE: "safe", SHRINK: "shrinkage", FULL: "full"}


def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def evidence(t, received_send_rounds, window, new_refers_back):
    """rho_t, A_t, g_t at the DSO decision of round t.

    received_send_rounds: send rounds of all opponent messages received by now.
    Opponent message m_t is sent before the DSO decides in round t, so the
    expected set is rounds max(1, t-W+1) .. t.
    """
    lo = max(1, t - window + 1)
    expected = set(range(lo, t + 1))
    got = expected & set(received_send_rounds)
    rho = len(got) / len(expected)
    A = t - max(received_send_rounds) if received_send_rounds else t
    known_gap = len(expected - got) > 0
    g = int(bool(new_refers_back) and known_gap)
    return rho, A, g


def gate_P(theta, c_model, rho, A, g, features=("rho", "age", "gap")):
    th0, th1, th2, th3, th4 = theta
    z = th0 + th1 * logit(c_model)
    if "rho" in features:
        z += th2 * rho
    if "age" in features:
        z -= th3 * A
    if "gap" in features:
        z -= th4 * g
    return float(sigmoid(z))


def gate_B2(ab, c_model):
    a, b = ab
    return float(sigmoid(a + b * logit(c_model)))


def raw_mode(C, tau_h, tau_l):
    return FULL if C >= tau_h else (SHRINK if C > tau_l else SAFE)


def select_mode(C, prev, tau_h, tau_l, eta, two_modes=False):
    """Hysteresis: up-moves need the threshold + eta; down-moves trigger below threshold - eta.
    eta is capped so that tau_h + eta stays reachable (< 1)."""
    eta = min(eta, max(0.0, (1 - tau_h) / 2))
    if two_modes:
        if prev == FULL:
            return FULL if C >= tau_h - eta else SAFE
        return FULL if C >= tau_h + eta else SAFE
    # candidate going up
    up = FULL if C >= tau_h + eta else (SHRINK if C > tau_l + eta else SAFE)
    if up > prev:
        return up
    # staying or going down
    if prev == FULL:
        if C >= tau_h - eta:
            return FULL
        return SHRINK if C > tau_l - eta else SAFE
    if prev == SHRINK:
        return SHRINK if C > tau_l - eta else SAFE
    return SAFE
