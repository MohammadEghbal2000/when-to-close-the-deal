"""Mechanistic field-network channel (Proposal v2, Sec. 4.5).

Three layers: (1) a Gilbert-Elliott burst state shared by both directions and
updated once per round, (2) ARQ retransmission inside a round, (3)
fragmentation of long utterances into k packets.

Common random numbers: every packet draw is keyed by (seed, direction, round),
so all methods see exactly the same channel realisation even if they send
messages of different length.
"""
import math
import numpy as np

ON_TIME, LATE, LOST = "on_time", "late", "lost"
MAX_PKTS = 8


def n_attempts_in_budget(cfg):
    """Attempts whose arrival time is <= budget (attempt i arrives at i*RTO + latency)."""
    n = 0
    for i in range(cfg.retries + 1):
        if i * cfg.rto_ms + cfg.latency_ms <= cfg.budget_ms:
            n += 1
    return n


def n_packets(cfg, n_bytes):
    """Packets per message: 1 on the wide link, ceil(bytes / payload) on the narrow one."""
    if cfg.link == "wide":
        return 1
    return max(1, min(MAX_PKTS, math.ceil(n_bytes / cfg.payload_bytes)))


def stationary_bad(p_gb, p_bg):
    return p_gb / (p_gb + p_bg)


def miss_rate_single_packet(cfg, p_gb=None, p_ind=None):
    """Message-level miss rate (late or lost) at decision time, one-packet message."""
    n = n_attempts_in_budget(cfg)
    if cfg.name == "indep":
        return p_ind ** n
    if cfg.name == "bursty":
        pib = stationary_bad(p_gb, cfg.p_bg)
        return pib * cfg.p_loss_bad ** n + (1 - pib) * cfg.p_loss_good ** n
    return 0.0


def calibrate(cfg):
    """Return packet-level parameters that hit cfg.target_miss on the wide link."""
    n = n_attempts_in_budget(cfg)
    if cfg.name == "indep":
        return dict(p_ind=cfg.target_miss ** (1.0 / n))
    if cfg.name == "bursty":
        a, b = cfg.p_loss_bad ** n, cfg.p_loss_good ** n
        if not (b < cfg.target_miss < a):
            raise ValueError("target miss rate not reachable with these G/B loss levels")
        pib = (cfg.target_miss - b) / (a - b)
        p_gb = cfg.p_bg * pib / (1 - pib)
        return dict(p_gb=p_gb, pi_b=pib)
    return {}


class Channel:
    def __init__(self, cfg, seed, horizon):
        self.cfg = cfg
        self.seed = seed
        self.params = calibrate(cfg)
        rng = np.random.default_rng([seed, 7_001])
        self.state = np.zeros(horizon + 4, dtype=int)  # 0 = G, 1 = B
        if cfg.name == "bursty":
            p_gb = self.params["p_gb"]
            s = int(rng.random() < self.params["pi_b"])     # start in stationarity
            for t in range(len(self.state)):
                self.state[t] = s
                u = rng.random()
                s = (1 if u < p_gb else 0) if s == 0 else (0 if u < cfg.p_bg else 1)

    def n_packets(self, n_bytes):
        return n_packets(self.cfg, n_bytes)

    def _p_loss(self, t):
        c = self.cfg
        if c.name == "indep":
            return self.params["p_ind"]
        if c.name == "bursty":
            return c.p_loss_bad if self.state[t] else c.p_loss_good
        return 0.0

    def transmit(self, direction, t, n_bytes):
        """Outcome of the message sent in round t. Returns (status, rounds_late, k)."""
        c = self.cfg
        k = self.n_packets(n_bytes)
        rng = np.random.default_rng([self.seed, 7_100 + direction, t])
        U = rng.random((MAX_PKTS, c.retries + 1))
        if c.name == "clean":
            return ON_TIME, 0, k
        if c.name == "delay":
            u2 = rng.random(2)
            if u2[0] < c.delay_frac:
                return LATE, 1 + int(u2[1] * c.delay_max_rounds), k
            return ON_TIME, 0, k
        p = self._p_loss(t)
        worst = ON_TIME
        for j in range(k):
            ok = np.nonzero(U[j] >= p)[0]
            if len(ok) == 0:
                return LOST, 0, k
            arrival = ok[0] * c.rto_ms + c.latency_ms
            if arrival > c.budget_ms:
                worst = LATE
        return worst, (1 if worst == LATE else 0), k
