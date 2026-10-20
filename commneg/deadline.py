"""Communication-aware deadline management (direction A, 20 Oct 2026).

Three parts:
1. GEFilter      - Gilbert-Elliott burst filter. Input: which provider messages arrived
                   on time, late, or not at all. Output: P(channel state at round t).
2. plan_values   - backward induction over the remaining rounds and the channel state
                   (QMDP: the DSO plans as if it will learn the state, then weights by its
                   current belief). Gives the expected value of sending each candidate
                   bid now, and the probability that an accept from us still reaches the
                   provider before the deadline.
3. plan_values_realized - the same with the future channel realisation known
                   (clairvoyant upper bound, reference only).

Protocol timing used throughout (see protocol.py):
  - DSO offer sent in round s is evaluated by the provider in round s+1 if on time.
  - The provider's accept is sent in round s+1 and re-sent every round until acked;
    the DSO processes it in round j if it arrives by j (on time at j, or late from j-1).
    The contract exists when the DSO (proposer) receives it.
  - A DSO offer sent in round D arrives after the deadline: worthless.
  - A DSO accept of a provider offer, sent in round j, counts if the provider receives
    it by round D (on time from j <= D-1, or late from j <= D-2); re-sent until acked.
"""
import numpy as np
from .channel import calibrate, n_attempts_in_budget
from .config import ChannelCfg

G, B = 0, 1


def per_message_probs(p_attempt, n_in, n_tot):
    """One-packet message: P(on time), P(late by one round), P(lost)."""
    on = 1.0 - p_attempt ** n_in
    lost = p_attempt ** n_tot
    return on, max(0.0, 1.0 - on - lost), lost


def parse_channel(spec, true_cfg):
    """'true' -> the real channel config; 'bursty15' / 'indep30' / 'clean' -> that model."""
    if spec == "true":
        return true_cfg
    for name in ("bursty", "indep", "clean"):
        if spec.startswith(name):
            miss = float(spec[len(name):] or 0) / 100.0
            return ChannelCfg(name=name, target_miss=miss, link=true_cfg.link,
                              latency_ms=true_cfg.latency_ms, rto_ms=true_cfg.rto_ms,
                              retries=true_cfg.retries, budget_ms=true_cfg.budget_ms,
                              p_bg=true_cfg.p_bg, p_loss_good=true_cfg.p_loss_good,
                              p_loss_bad=true_cfg.p_loss_bad)
    raise ValueError(spec)


def ge_params(ccfg):
    """Two-state model of a channel class: transition matrix T, stationary pi and the
    per-message on-time / late / lost probabilities in each state (wide link, 1 packet)."""
    n_in, n_tot = n_attempts_in_budget(ccfg), ccfg.retries + 1
    if ccfg.name == "bursty":
        p_gb = calibrate(ccfg)["p_gb"]
        T = np.array([[1 - p_gb, p_gb], [ccfg.p_bg, 1 - ccfg.p_bg]])
        pg, pb = ccfg.p_loss_good, ccfg.p_loss_bad
    elif ccfg.name == "indep":
        T = np.array([[0.5, 0.5], [0.5, 0.5]])
        pg = pb = calibrate(ccfg)["p_ind"]
    elif ccfg.name == "clean":
        T = np.eye(2)
        pg = pb = 0.0
    else:
        raise ValueError(f"no GE model for channel '{ccfg.name}'")
    w, v = np.linalg.eig(T.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi = pi / pi.sum()
    if ccfg.name == "clean":
        pi = np.array([1.0, 0.0])
    probs = np.array([per_message_probs(p, n_in, n_tot) for p in (pg, pb)])   # (2, 3)
    return dict(T=T, pi=pi, on=probs[:, 0], late=probs[:, 1], lost=probs[:, 2])


class GEFilter:
    """Forward filter over the burst state using provider-message arrivals."""
    EPS = 1e-9

    def __init__(self, prm):
        self.T, self.pi = prm["T"], prm["pi"]
        self.lik = {"on": prm["on"], "late": prm["late"], "lost": prm["lost"],
                    "notyet": 1.0 - prm["on"]}

    @staticmethod
    def observations(t, arrival):
        """arrival: provider seq -> first round in which the DSO had it."""
        obs = []
        for s in range(1, t + 1):
            if s in arrival:
                obs.append("on" if arrival[s] <= s else "late")
            elif s < t:
                obs.append("lost")
            else:
                obs.append("notyet")
        return obs

    def belief(self, obs):
        """P(x_t | o_1..o_t), t = len(obs)."""
        b = self.pi.astype(float).copy()
        for i, o in enumerate(obs):
            if i > 0:
                b = b @ self.T
            b = b * np.maximum(self.lik[o], self.EPS)
            b = b / b.sum()
        return b


def _return_probs(D, start, T, on, late, lost):
    """R[j](x) = P(a message re-sent every round from j to D, by the PROVIDER, is processed
    by the DSO by round D | x_j = x), for j = start..D. Late arrivals count if j+1 <= D."""
    R = {D: on.copy()}
    for j in range(D - 1, start - 1, -1):
        R[j] = (on + late) + lost * (T @ R[j + 1])
    return R


def _accept_reach_probs(D, t, T, on, late, lost):
    """RD(x) = P(our accept, sent in round t and re-sent until acked, reaches the provider
    by round D | x_t = x). Sent in j arrives j+1 (on time) or j+2 (late)."""
    if t >= D:
        return np.zeros(2)
    RD = {D - 1: on.copy()}
    for j in range(D - 2, t - 1, -1):
        RD[j] = (on + late) + lost * (T @ RD[j + 1])
    return RD[t]


def plan_values(t, D, P, U, T, on, late, lost, beta, horizon=None):
    """Backward induction for the DSO's offer in round t.

    P: (D - t, n) - P[i, c] = probability that the provider accepts candidate c if it
       arrives for its decision in round t+1+i (i.e. we send it in round t+i).
    U: (n,) operator utility of each candidate (0 = no deal).
    T, on, late, lost: channel model (2 states); beta: belief over x_t.
    horizon: last round in which a DSO offer may still close (default D-1; the heuristic
       arm passes an earlier effective deadline).
    Returns (Q, cont, RD): Q[c] = expected operator utility of sending c now,
    cont = value of sending nothing useful now, RD = P(our accept reaches provider in time).
    """
    last = D - 1 if horizon is None else min(D - 1, horizon)
    n = P.shape[1]
    if t > last:
        return np.zeros(n), 0.0, float(beta @ _accept_reach_probs(D, t, T, on, late, lost))
    R = _return_probs(D, t + 1, T, on, late, lost)
    W_next = np.zeros(2)                                   # W_{last+1} = 0
    for s in range(last, t, -1):                           # future offer rounds s = last..t+1
        cont = T @ W_next
        succ = (T @ R[s + 1]) if s + 1 <= D else np.zeros(2)
        p = on[:, None] * P[s - t][None, :]                # (2, n)
        A = p * (succ[:, None] * U[None, :]) + (1 - p) * cont[:, None]
        W_next = np.maximum(cont, A.max(1))
    cont_t = T @ W_next
    succ_t = T @ R[t + 1]
    p = on[:, None] * P[0][None, :]
    A = p * (succ_t[:, None] * U[None, :]) + (1 - p) * cont_t[:, None]
    Q = beta @ A
    RD = float(beta @ _accept_reach_probs(D, t, T, on, late, lost))
    return Q, float(beta @ cont_t), RD


def plan_values_realized(t, D, P, U, d_on, p_on, p_late):
    """Clairvoyant version: d_on[s] = our offer sent in s arrives on time;
    p_on[j], p_late[j] = provider message sent in j arrives on time / one round late.
    Dicts keyed by round. Returns (Q, cont, RD) like plan_values (deterministic)."""
    n = P.shape[1]
    R = {D: float(p_on[D])}
    for j in range(D - 1, t, -1):
        R[j] = 1.0 if (p_on[j] or p_late[j]) else R[j + 1]
    W = 0.0
    for s in range(D - 1, t, -1):
        val = d_on[s] * P[s - t] * R[s + 1] * U + (1 - d_on[s] * P[s - t]) * W
        W = max(W, float(val.max()))
    Q = d_on[t] * P[0] * R[t + 1] * U + (1 - d_on[t] * P[0]) * W
    RD = 0.0
    for j in range(t, D):
        if d_on[j] and j + 1 <= D:
            RD = 1.0
            break
    return Q, W, RD
