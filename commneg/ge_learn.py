"""Learned channel model: the burst filter's parameters are fitted to a delivery log instead of
being assumed (removes the limitation that the filter knows the channel class).

The operator's network keeps a log of past messages: on time, late or lost, one per round. A
two-state hidden Markov model is fitted to that log with the Baum-Welch algorithm (Rabiner 1989);
its transition matrix and per-state on-time / late / lost probabilities replace
deadline.ge_params. Nothing else changes: the filter and the planner are the frozen ones.

Use: arm "EU-ge@bw300" = fitted to a log of 300 messages (scripts/run_ext.py). On a measured
trace the log ends just before the negotiation, so "EU-ge@bwc300" also starts the filter from
what the log says about the channel now, not from the long-run average.
"""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from . import deadline as DL
from .channel import Channel, ON_TIME, LATE
from .dso import DSOAgent

ON, LATE_, LOST_ = 0, 1, 2


def delivery_log(ccfg, seed, n, horizon=None):
    """Outcomes (0 on time, 1 late, 2 lost) of n one-packet messages, one per round, on a
    realisation of the true channel that is independent of the negotiation's own. On a measured
    trace (channel "trace") it is the same link's record just before the negotiation."""
    if ccfg.name == "trace":
        from .traces import trace_log
        return trace_log(seed, n, horizon)
    log_seed = int(np.random.default_rng([seed, 9_001]).integers(2 ** 31))
    ch = Channel(ccfg, log_seed, n)
    code = {ON_TIME: ON, LATE: LATE_}
    return np.array([code.get(ch.transmit(0, t, 64)[0], LOST_) for t in range(n)])


def _forward_backward(obs, T, E, pi):
    """Scaled forward-backward for 2 states. Returns (log-likelihood, gamma (n, 2), xi sum (2, 2))."""
    # plain floats: for two states this is about ten times faster than small numpy arrays
    n, o = len(obs), [int(x) for x in obs]
    (t00, t01), (t10, t11) = T.tolist()
    e0, e1 = E[0].tolist(), E[1].tolist()
    a0s, a1s, cs = [0.0] * n, [0.0] * n, [0.0] * n
    a0, a1 = pi[0] * e0[o[0]], pi[1] * e1[o[0]]
    for t in range(n):
        if t:
            p0, p1 = a0s[t - 1], a1s[t - 1]
            a0, a1 = (p0 * t00 + p1 * t10) * e0[o[t]], (p0 * t01 + p1 * t11) * e1[o[t]]
        c = a0 + a1
        a0s[t], a1s[t], cs[t] = a0 / c, a1 / c, c
    gam = np.empty((n, 2))
    gam[n - 1] = a0s[n - 1], a1s[n - 1]
    b0 = b1 = 1.0
    x00 = x01 = x10 = x11 = 0.0
    for t in range(n - 2, -1, -1):
        w0, w1 = e0[o[t + 1]] * b0 / cs[t + 1], e1[o[t + 1]] * b1 / cs[t + 1]
        a0, a1 = a0s[t], a1s[t]
        x00 += a0 * t00 * w0; x01 += a0 * t01 * w1
        x10 += a1 * t10 * w0; x11 += a1 * t11 * w1
        b0, b1 = t00 * w0 + t01 * w1, t10 * w0 + t11 * w1
        gam[t] = a0 * b0, a1 * b1
    return float(np.log(cs).sum()), gam, np.array([[x00, x01], [x10, x11]])


def baum_welch(obs, iters=200, tol=1e-8):
    """Maximum-likelihood two-state HMM for a sequence of symbols 0..2.
    Returns (T, E, loglik); state 0 is the one with the higher on-time probability."""
    obs = np.asarray(obs)
    T = np.array([[0.9, 0.1], [0.3, 0.7]])
    E = np.array([[0.90, 0.05, 0.05], [0.30, 0.30, 0.40]])
    pi = np.array([0.5, 0.5])
    onehot = np.eye(3)[obs]                                # (n, 3)
    prev = -np.inf
    for _ in range(iters):
        ll, gam, xi = _forward_backward(obs, T, np.maximum(E, 1e-12), pi)
        rs, gs = xi.sum(1, keepdims=True), gam.sum(0)[:, None]
        T = np.where(rs > 1e-12, xi / np.maximum(rs, 1e-300), T)      # an unused state keeps its row
        E = np.where(gs > 1e-12, (gam.T @ onehot) / np.maximum(gs, 1e-300), E)
        pi = gam[0]
        if ll - prev < tol:
            break
        prev = ll
    if E[0, ON] < E[1, ON]:                                # label switching: state 0 = good
        T, E = T[::-1, ::-1], E[::-1]
    return T, E, ll


@lru_cache(maxsize=4096)
def learned_params(ccfg, seed, n, horizon=None, current=False):
    """Channel model fitted to a delivery log of n messages, in the format of deadline.ge_params.
    A log without a single late or lost message gives the clean-channel model.
    horizon: the deadline, needed only to place a negotiation in a measured trace.
    current: the filter's prior for round 1 is the state predicted from the log itself (only
    for a log that ends just before the negotiation); otherwise the stationary distribution."""
    obs = delivery_log(ccfg, seed, n, horizon)
    if not obs.any():
        return DL.ge_params(replace(ccfg, name="clean"))
    T, E, _ = baum_welch(obs)
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = pi / pi.sum()
    if current:
        if ccfg.name != "trace":
            raise ValueError("a prior from the log needs a log that ends just before the negotiation")
        pi = _forward_backward(obs, T, np.maximum(E, 1e-12), pi)[1][-1] @ T    # filtered, one step on
    return dict(T=T, pi=pi, on=E[:, ON], late=E[:, LATE_], lost=E[:, LOST_])


class LearnedDSO(DSOAgent):
    """DSOAgent whose burst filter is fitted to a delivery log when the assumed channel is
    'bw<n>' (n = log length) or 'bwc<n>' (the same, with the prior taken from the log).
    Any other assumption gives the unchanged agent."""

    def __init__(self, dom, cfg, llm, capacity, earliest_start, seed):
        spec = cfg.agent.assumed_channel
        if not spec.startswith("bw"):
            super().__init__(dom, cfg, llm, capacity, earliest_start, seed)
            return
        if cfg.agent.channel_model != "ge" or cfg.channel.link != "wide":
            raise NotImplementedError("learned channel model: channel_model 'ge' on the wide link only")
        base = replace(cfg, agent=replace(cfg.agent, assumed_channel="clean"))   # replaced just below
        super().__init__(dom, base, llm, capacity, earliest_start, seed)
        self.cfg, self.acfg = cfg, cfg.agent
        horizon = cfg.agent.deadline if cfg.channel.name == "trace" else None
        current = spec.startswith("bwc")
        self._ge = learned_params(cfg.channel, seed, int(spec[3 if current else 2:]), horizon, current)
        self._filter = DL.GEFilter(self._ge)
