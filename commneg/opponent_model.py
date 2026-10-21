"""Bayesian opponent model with LLM-extracted cues (Proposal v2, Sec. 5.1-5.2).

Hypotheses over weights: simplex grid (step 0.1 -> 286).
Offer likelihood: Gaussian around a concession level ubar(tau) at the SEND
timestamp tau, normalised over the provider's feasible bids for each
hypothesis (a proper likelihood).

concession = "fixed": v2 as written - one assumed curve 1 -> ubar_end.
concession = "joint": the concession curve is unknown; the model keeps a joint
    posterior over (weights, e, r) with time-dependent curves
    ubar = r + (Umax_h - r)(1 - (tau/D)^(1/e))  and reports the weight marginal
    (COMB-style, Chang & Fujita 2024).  Reactive (TFT) opponents stay outside
    this family on purpose: that is mechanism (b').

Cue likelihood: v2 "binary" form l^phi (1-l)^(1-phi), or "categorical",
where l is the probability that the speaker names the true issue.
"""
import hashlib
import itertools
import numpy as np

_LOGZ = {}     # normaliser cache: depends on (feasible set, tau, cfg) only
_HIST = {}     # per-hypothesis histogram of feasible-bid utilities (bin 0.0025)
BIN = 0.0025
TIE = 1e-9     # exact ties (common on the 0.1 weight grid) count as acceptance
CENTERS = np.arange(0, 1 + BIN / 2, BIN)


def simplex_grid(step):
    n = int(round(1 / step))
    H = [c for c in itertools.product(range(n + 1), repeat=4) if sum(c) == n]
    return np.array(H, float) / n


def cue_predicate(H, relation, issue):
    if relation == "top":
        return np.isclose(H[:, issue], H.max(1))
    return np.isclose(H[:, issue], H.min(1))


class OpponentModel:
    def __init__(self, dom, mcfg, deadline, feas=None, feas_at=None):
        """feas_at: round -> the provider's feasible set in that round (E4 urgency); None = the
        fixed set `feas` in every round (the pilot's model)."""
        self.dom, self.cfg, self.D = dom, mcfg, deadline
        self.H = simplex_grid(mcfg.weight_step)
        self.UH = dom.V @ self.H.T                         # (N bids, nH)
        self.feas = np.ones(dom.N, bool) if feas is None else feas
        self._fkey = hashlib.md5(self.feas.tobytes()).hexdigest()
        self.Umax = self.UH[self.feas].max(0)              # (nH,)
        self.feas_at, self._per_set = feas_at, {}
        if mcfg.concession == "joint":
            self.K = [(e, r) for e in mcfg.e_grid for r in mcfg.r_grid]
            if mcfg.reactive:
                self.K += [("tft", r) for r in mcfg.r_grid]
        else:
            self.K = [None]
        self.logp = np.zeros((len(self.H), len(self.K)))   # uniform prior
        self.own = {}                                      # DSO's own offers: round -> bid
        self.view = {}                                     # in-reply-to: tau -> (first, last) seqs
        self.n_offers = 0
        self.n_cues = 0

    def note_own_offer(self, t, bid):
        self.own[t] = bid

    def note_view(self, tau, first_seq, last_seq):
        self.view[tau] = (first_seq, last_seq)

    def _first_last(self, tau):
        """DSO offers the provider has seen when moving in round tau. With in-reply-to
        (cfg.reply_to) the provider's message says which; otherwise the model ASSUMES
        perfect delivery: the first DSO offer and the latest one sent before tau."""
        if self.cfg.reply_to and tau in self.view:
            f, l = self.view[tau]
            return (self.own.get(f) if f is not None else None,
                    self.own.get(l) if l is not None else None)
        prev = [s for s in self.own if s < tau]
        if not prev:
            return None, None
        return self.own[min(prev)], self.own[max(prev)]

    def _next_anchor(self, t_next):
        """The DSO offer a reactive provider will measure concessions from in round t_next."""
        if self.cfg.reply_to and self.view:
            tau = max(self.view)
            f = self.view[tau][0]
            if f is not None:
                return self.own.get(f)
            later = [s for s in self.own if s >= tau]   # sent after its last report
            return self.own[min(later)] if later else None
        first, _ = self._first_last(t_next + 1)
        return first

    def _set(self, t):
        """(feasible mask, cache key, Umax per hypothesis) in round t."""
        if self.feas_at is None:
            return self.feas, self._fkey, self.Umax
        m = self.feas_at(t)
        if id(m) not in self._per_set:                     # masks are cached objects (Domain)
            self._per_set[id(m)] = (m, hashlib.md5(m.tobytes()).hexdigest(), self.UH[m].max(0))
        return self._per_set[id(m)]

    def ubar(self, tau, k=None):
        """Concession level: scalar (fixed) or vector over h (joint, k index)."""
        x = min(1.0, tau / self.D)
        Umax = self._set(tau)[2]
        if self.K[0] is None:
            return 1 - (1 - self.cfg.ubar_end) * x
        e, r = self.K[k]
        if e == "tft":
            first, last = self._first_last(tau)
            if first is None:
                return Umax.copy()
            give = np.maximum(0.0, self.UH[last] - self.UH[first])
            return np.maximum(r, Umax - give)
        return r + (Umax - r) * (1 - x ** (1 / e))

    def _hist(self, tau):
        feas, fkey, _ = self._set(tau)
        key = (fkey, self.cfg.weight_step)
        if key not in _HIST:
            Uf = self.UH[feas]                                         # (nf, nH)
            ib = np.clip(np.rint(Uf / BIN).astype(int), 0, len(CENTERS) - 1)
            Hc = np.zeros((len(self.H), len(CENTERS)))
            for h in range(len(self.H)):
                Hc[h] = np.bincount(ib[:, h], minlength=len(CENTERS))
            _HIST[key] = np.log(np.maximum(Hc, 1e-300)), Hc > 0
        return _HIST[key]

    def _ztable(self, tau):
        """L[h, j] = log sum_b exp(-(U_h(b) - c_j)^2 / 2 sigma^2) for every grid level c_j.
        Built once per (feasible set, sigma); afterwards a normaliser is an O(nH) lookup."""
        key = (self._set(tau)[1], self.cfg.weight_step, self.cfg.sigma_o)
        if key not in _LOGZ:
            logc, nz = self._hist(tau)
            L = np.empty((len(self.H), len(CENTERS)))
            K = -0.5 * ((CENTERS[:, None] - CENTERS[None, :]) / self.cfg.sigma_o) ** 2  # (ub, bin)
            for h in range(len(self.H)):
                S = np.where(nz[h][None, :], K + logc[h][None, :], -np.inf)
                mx = S.max(1)
                L[h] = mx + np.log(np.exp(S - mx[:, None]).sum(1))
            _LOGZ[key] = L
        return _LOGZ[key]

    def _logZ_k(self, tau, k):
        """Normaliser of the offer likelihood, by linear interpolation in the table."""
        L = self._ztable(tau)
        ub = np.clip(np.broadcast_to(self.ubar(tau, k), (len(self.H),)), 0, 1)
        x = ub / BIN
        j = np.minimum(np.floor(x).astype(int), len(CENTERS) - 2)
        f = x - j
        rows = np.arange(len(self.H))
        return (1 - f) * L[rows, j] + f * L[rows, j + 1]

    def _logZ(self, tau):
        return np.stack([self._logZ_k(tau, k) for k in range(len(self.K))], axis=1)

    def offer_loglik(self, bid, tau):
        """log P(o | h, k, tau), shape (nH, nK)."""
        s = np.stack([-0.5 * ((self.UH[bid] - self.ubar(tau, k)) / self.cfg.sigma_o) ** 2
                      for k in range(len(self.K))], axis=1)
        if self.cfg.offer_norm:
            s = s - self._logZ(tau)
        return s

    def update_offer(self, bid, tau):
        self.logp += self.cfg.offer_temp * self.offer_loglik(bid, tau)
        self.n_offers += 1

    def update_cue(self, relation, issue, strength, tempered=False):
        ell = self.cfg.cue_ell[strength]
        if tempered:                    # B3: shrink toward the uninformative value under known gaps
            base = 0.5 if self.cfg.cue_form == "binary" else 0.25
            ell = base + 0.3 * (ell - base)
        phi = cue_predicate(self.H, relation, issue)
        if self.cfg.cue_form == "binary":
            lik = np.where(phi, ell, 1 - ell)
        else:
            lik = np.where(phi, ell, (1 - ell) / 3)
        self.logp += np.log(lik)[:, None]
        self.n_cues += 1

    @property
    def post(self):
        """Marginal posterior over weight hypotheses."""
        p = np.exp(self.logp - self.logp.max())
        p = p.sum(1)
        return p / p.sum()

    def mean(self):
        return self.post @ self.H

    def plug_in(self, t_next):
        """Point estimates used by full mode: w_hat and the predicted acceptance
        threshold T_hat(t_next) of the provider (posterior-mode concession curve)."""
        w = self.mean()
        umax = float((self.dom.V[self.feas] @ w).max())
        x = min(1.0, t_next / self.D)
        if self.K[0] is None:
            T = umax * (1 - (1 - self.cfg.ubar_end) * x)
        else:
            p = np.exp(self.logp - self.logp.max()).sum(0)
            td = [k for k in range(len(self.K)) if self.K[k][0] != "tft"]
            e, r = self.K[td[int(np.argmax(p[td]))]]
            T = r + (umax - r) * (1 - x ** (1 / e))
        return w, T

    def accept_prob(self, t_next, bids):
        """P_acc(b) = sum_{h,k} p(h,k) 1[U_h(b) >= T_{h,k}(t_next)] for the given bids:
        the model's own probability that the provider accepts b next round."""
        p = np.exp(self.logp - self.logp.max()); p /= p.sum()          # (nH, nK)
        out = np.zeros(len(bids))
        Ub = self.UH[bids]                                             # (nb, nH)
        feas, _, Umax = self._set(t_next)
        first = self._next_anchor(t_next)          # b itself would be the latest offer
        for k in range(len(self.K)):
            if self.K[k] is not None and self.K[k][0] == "tft":
                r = self.K[k][1]
                if first is None:
                    T = np.broadcast_to(Umax, Ub.shape)
                else:
                    T = np.maximum(r, Umax - np.maximum(0.0, Ub - self.UH[first]))
                out += (Ub >= T - TIE) @ p[:, k]
            else:
                T = np.broadcast_to(self.ubar(t_next, k), (len(self.H),))
                out += (Ub >= T[None, :] - TIE) @ p[:, k]
        if self.feas_at is not None:
            out = out * feas[bids]                 # E4: a bid that is no longer feasible is refused
        return out

    def accept_prob_rounds(self, rounds, bids):
        """P_acc for several provider decision rounds at once -> (len(rounds), len(bids)).

        Time-dependent hypothesis (e, r): b is accepted in round s iff
            U_h(b) >= r + (Umax_h - r) (1 - (s/D)^(1/e))  <=>  s >= D z^e,
        with z = (Umax_h - U_h(b)) / (Umax_h - r). So the first acceptable round is
        s* = ceil(D z^e) (0 if z <= 0, never if z > 1), and the curve over rounds is a
        cumulative histogram of posterior mass over s*. TFT hypotheses do not depend on s.
        Equal to calling accept_prob(s, bids) for each s (tested). Under E4 urgency Umax_h
        depends on s, so the closed form does not apply and we call accept_prob per round."""
        if self.feas_at is not None:
            return np.array([self.accept_prob(int(s), bids) for s in rounds]).reshape(len(rounds), len(bids))
        p = np.exp(self.logp - self.logp.max()); p /= p.sum()          # (nH, nK)
        rounds = np.asarray(rounds, int)
        Ub = self.UH[bids]                                             # (nb, nH)
        nb, D = len(bids), self.D
        out = np.zeros((len(rounds), nb))
        NEVER = D + 1
        td = [k for k in range(len(self.K)) if self.K[k] is not None and self.K[k][0] != "tft"]
        if td:
            hist = np.zeros(nb * (NEVER + 1))
            rows = np.repeat(np.arange(nb)[:, None], len(self.H), 1) * (NEVER + 1)
            for k in td:
                e, r = self.K[k]
                span = np.maximum(self.Umax - r, 1e-12)
                z = (self.Umax[None, :] - Ub - TIE) / span[None, :]     # same tie rule as accept_prob
                sstar = np.where(z <= 0, 0,
                                 np.where(z > 1, NEVER,
                                          np.ceil(D * np.clip(z, 0, 1) ** e))).astype(int)
                sstar = np.minimum(sstar, NEVER)
                hist += np.bincount((rows + sstar).ravel(),
                                    weights=np.broadcast_to(p[:, k], Ub.shape).ravel(),
                                    minlength=nb * (NEVER + 1))
            cum = np.cumsum(hist.reshape(nb, NEVER + 1), axis=1)
            out += cum[:, np.minimum(rounds, NEVER - 1)].T
        tft = [k for k in range(len(self.K)) if self.K[k] is not None and self.K[k][0] == "tft"]
        if tft:
            first = self._next_anchor(int(rounds.min()) if len(rounds) else 1)
            acc = np.zeros(nb)
            for k in tft:
                r = self.K[k][1]
                if first is None:
                    T = np.broadcast_to(self.Umax, Ub.shape)
                else:
                    T = np.maximum(r, self.Umax - np.maximum(0.0, Ub - self.UH[first]))
                acc += (Ub >= T - TIE) @ p[:, k]
            out += acc[None, :]
        return out

    def c_model(self):
        return c_model_from(self.H, self.post, self.cfg.eps)


def c_model_from(H, post, eps):
    w_hat = post @ H
    inside = np.abs(H - w_hat).sum(1) <= eps + 1e-12
    return float(post[inside].sum()), w_hat
