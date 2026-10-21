"""DSO negotiation agent at the fog node (Proposal v2, Algorithm 1)."""
import numpy as np
from .opponent_model import OpponentModel
from .gate import (evidence, gate_P, gate_B2, select_mode, SAFE, SHRINK, FULL, MODE_NAME)
from .validator import Validator
from .channel import ON_TIME, LATE
from .gate import logit as _logit, sigmoid as _sigmoid
from . import deadline as DL
from scipy.special import ndtr as _ndtr


_PARETO = {}


def pareto_bids(dom, mask):
    """Bids not weakly dominated in (Uop, V_q, V_s, V_d, V_c). A dominated bid is never
    preferred: its operator utility is no higher and its acceptance probability is no
    higher under ANY weight hypothesis. Cached per feasible set."""
    key = mask.tobytes()
    if key not in _PARETO:
        idx = np.nonzero(mask)[0]
        X = np.column_stack([dom.Uop[idx], dom.V[idx]])
        keep = np.ones(len(idx), bool)
        for s in range(0, len(idx), 512):
            blk = X[s:s + 512]
            ge = (X[None, :, :] >= blk[:, None, :] - 1e-12).all(2)
            gt = (X[None, :, :] > blk[:, None, :] + 1e-12).any(2)
            keep[s:s + 512] = ~(ge & gt).any(1)
        _PARETO[key] = idx[keep]
    return _PARETO[key]


def argmax_on(cand, scores, tiebreak):
    """Deterministic argmax: ties broken by operator utility, then index."""
    order = np.lexsort((cand, -tiebreak[cand], -scores))
    return int(cand[order[0]])


class DSOAgent:
    def __init__(self, dom, cfg, llm, capacity, earliest_start, seed):
        self.dom, self.cfg, self.acfg, self.llm = dom, cfg, cfg.agent, llm
        self.seed = seed
        self.val = Validator(dom, capacity, earliest_start)
        self.urgent = dom.cfg.urgency_min_per_round != 0
        if self.urgent and cfg.agent.policy != "eu":
            raise NotImplementedError("E4 urgency is implemented for policy 'eu' only")
        self.cap, self.e0 = capacity, earliest_start
        self.model = OpponentModel(dom, cfg.model, cfg.agent.deadline, feas=self.val.feas,
                                   feas_at=self.F if self.urgent else None)
        self.feas = self.val.feas
        self.u_max = float(dom.Uop[self.feas].max())
        self.mode = SAFE
        self.seen = set()                 # opponent send rounds already processed
        self.committed = None
        self.pending_accept = None
        self.rng = np.random.default_rng([seed, 31])   # RANDOM-mode exploration
        self.cue_log = []                 # (seq, fact, hallucinated)
        self.validator_log = []
        self.arrival = {}                 # provider seq -> first round the DSO had it
        if cfg.agent.policy == "eu" and cfg.agent.channel_model in ("ge", "gek"):
            ccfg = DL.parse_channel(cfg.agent.assumed_channel, cfg.channel)
            self._ge_acc = None
            if cfg.agent.channel_model == "gek":     # E2a: offers have k packets, accepts 64 bytes
                lo, hi = cfg.llm.utter_bytes
                # shortcut: provider accepts and short neutral offers also use the offer-size model
                self._ge = DL.ge_params(ccfg, DL.k_pmf(ccfg, range(lo + 32, hi + 32)))
                self._ge_acc = DL.ge_params(ccfg, DL.k_pmf(ccfg, [64]))
            else:
                self._ge = DL.ge_params(ccfg)
            self._filter = DL.GEFilter(self._ge)

    def F(self, t):
        """Feasible set in round t (E4 urgency; without it, the fixed set)."""
        return self.dom.feasible_at(self.cap, self.e0, t) if self.urgent else self.feas

    def u_star(self, t, q=1.0):
        """Operator tactic level. Channel-aware: concede on the EFFECTIVE deadline
        D_eff = t + (D - t) q, where q estimates the share of remaining rounds whose
        round trip gets through (q = 1 on a clean channel -> v2 tactic unchanged)."""
        a = self.acfg
        D_eff = t + (a.deadline - t) * q if a.channel_aware else a.deadline
        x = min(1.0, t / max(D_eff, 1e-9))
        u_max = float(self.dom.Uop[self.F(t + 1)].max()) if self.urgent else self.u_max
        return u_max - (u_max - a.u_min) * x ** (1 / a.beta)

    def closing(self, t, q=1.0):
        a = self.acfg
        if a.channel_aware:
            return (a.deadline - t) * q <= a.lead
        return t >= a.deadline - a.lead

    def band(self, u_star, feas=None):
        feas = self.feas if feas is None else feas
        cand = np.nonzero(feas & (np.abs(self.dom.Uop - u_star) <= self.acfg.band))[0]
        if len(cand) == 0:
            f = np.nonzero(feas)[0]
            cand = f[np.argsort(np.abs(self.dom.Uop[f] - u_star))[:5]]
        return cand

    def ingest(self, received):
        """Update the posterior with newly arrived opponent offers and cues."""
        recv_seqs = {m["seq"] for m in received}
        new_ref = False
        expected = set(range(max(1, max(recv_seqs, default=1) - self.acfg.window + 1),
                             max(recv_seqs, default=0) + 1))
        known_gap = len(expected - recv_seqs) > 0
        for m in sorted(received, key=lambda m: m["seq"]):
            if m["seq"] in self.seen:
                continue
            self.seen.add(m["seq"])
            if m["kind"] != "offer":
                continue
            self.model.note_view(m["seq"], m.get("seen_first"), m.get("seen_last"))
            self.model.update_offer(m["bid"], m["seq"])     # send timestamp, not arrival
            out = self.llm.extract(m["seq"], m["utter"], recv_seqs)
            new_ref |= out["refers_back"]
            if out["cue"] is not None:
                rel, k, s = out["cue"]
                temper = self.cfg.model.temper_gaps and known_gap
                self.model.update_cue(rel, k, s, tempered=temper)
                self.cue_log.append(dict(seq=m["seq"], fact=(rel, k),
                                         hallucinated=out["hallucinated"]))
        return new_ref

    def act(self, t, received, oracle=None):
        """received: all provider messages delivered by round t.
        oracle: dict(U=true provider utilities, acc=bids the provider would accept next
        round). Used ONLY for shadow labels and the ORACLE / INFO reference methods."""
        a = self.acfg
        for m in received:                               # arrival record for the channel filter
            self.arrival.setdefault(m["seq"], t)
        accepts = [m for m in received if m["kind"] == "accept" and m["seq"] not in self.seen]
        acks = [m for m in received if m["kind"] == "ack"]
        new_ref = self.ingest(received)
        if self.pending_accept is not None:
            if any(m["ref"] == self.pending_accept for m in acks):
                self.committed = self.pending_bid
                return dict(kind="noop", bytes=32), None
            return dict(kind="accept", bid=self.pending_bid, ref=self.pending_accept,
                        bytes=64), None
        if self.committed is not None:
            # provider may re-send its accept if our ack was lost: re-ack
            if accepts or any(m["kind"] == "accept" for m in received):
                return dict(kind="ack", bid=self.committed, ref=self.committed_ref, bytes=64), None
            return dict(kind="noop", bytes=32), None
        if accepts:
            acc = max(accepts, key=lambda m: m["seq"])
            self.committed, self.committed_ref = acc["bid"], acc["ref"]
            return dict(kind="ack", bid=acc["bid"], ref=acc["ref"], bytes=64), None

        if a.policy == "eu":
            return self._act_eu(t, received, oracle, new_ref)
        rho, A, g = evidence(t, [m["seq"] for m in received], a.window, new_ref)
        q = 1.0
        if a.channel_aware and rho < 1.0:                   # round-trip success estimate:
            k = min(t, a.window)                            # smoothed one-way rate, squared
            q = ((rho * k + 2.0) / (k + 2.0)) ** 2
        us = self.u_star(t, q)
        offers = [m for m in received if m["kind"] == "offer"]
        latest = max(offers, key=lambda m: m["seq"]) if offers else None
        U = oracle["U"] if oracle else None
        acc_true = oracle["acc"] if oracle else None
        if a.policy == "tactic" and latest is not None:
            if self.feas[latest["bid"]] and self.dom.Uop[latest["bid"]] >= us:
                self.pending_accept, self.pending_bid = latest["seq"], latest["bid"]
                return dict(kind="accept", bid=latest["bid"], ref=latest["seq"], bytes=64), None

        # ---- evidence and gates ----
        c_mod, w_hat = self.model.c_model()
        C_P = gate_P(a.theta, c_mod, rho, A, g, a.features)
        C_B2 = gate_B2(a.theta_b2, c_mod)
        uni = np.full(4, 0.25)
        band = self.band(us)
        b_safe = argmax_on(band, self.dom.V[band] @ uni, self.dom.Uop)

        if a.policy == "tactic":
            # ---- v2: the model only picks a bid inside the operator's tactic band ----
            w_sh_P = C_P * w_hat + (1 - C_P) * uni
            b_shrink = argmax_on(band, self.dom.V[band] @ w_sh_P, self.dom.Uop)
            if a.use_llm_proposer:
                prop = self.llm.propose(t, self.dom, band, self.dom.V[band] @ w_hat)
                b_full, vinfo = self.val.check(prop, band, us, a.band, fallback=b_shrink)
            else:
                b_full = argmax_on(band, self.dom.V[band] @ w_hat, self.dom.Uop)
                vinfo = dict(parsed=True, violations=[], repair_dist=0.0)
            b_info = argmax_on(band, U[band], self.dom.Uop) if U is not None else None
            Y = None if U is None else int(U[b_full] >= U[b_safe] - a.no_harm)
            T_hat = None
        else:
            # ---- option 1: the model sets the concession (target the acceptance point) ----
            closing = self.closing(t, q)
            okb = pareto_bids(self.dom, self.feas & (self.dom.Uop >= a.u_min))
            if a.full_rule == "bayes":
                pacc = np.zeros(self.dom.N)
                pacc[okb] = self.model.accept_prob(t + 1, okb)
                w_pl, T_hat = w_hat, None
            else:
                w_pl, T_hat = self.model.plug_in(t + 1)
                pacc = None
            b_full, vinfo, self._plan = self._target_bid(t, us, band, w_pl, T_hat, 0.0, closing,
                                                         llm=a.use_llm_proposer, pacc=pacc)
            # decision confidence: the model's own P(accept) of the bid it would send
            c_dec = float(pacc[b_full]) if (pacc is not None and self._plan != "band") else c_mod
            CS_raw = c_dec
            C_P = gate_P(a.theta, CS_raw, rho, A, g, a.features)
            C_B2 = gate_B2(a.theta_b2, CS_raw)
            CS = C_B2 if a.method == "B2" else C_P
            w_sh = CS * w_pl + (1 - CS) * uni
            b_shrink, _, _ = self._target_bid(t, us, band, w_sh, T_hat, a.kappa * (1 - CS),
                                              closing, llm=False, pacc=pacc,
                                              p_need=a.p_target + (1 - a.p_target) * (1 - CS))
            b_info = None
            if U is not None:
                ok = np.nonzero(acc_true & (self.dom.Uop >= a.u_min))[0]
                if len(ok) and (closing or self.dom.Uop[ok].max() >= us):
                    b_info = argmax_on(ok, self.dom.Uop[ok], U)
                else:
                    b_info = argmax_on(band, U[band], self.dom.Uop)
            diag = None
            if a.diag_samples and acc_true is not None and pacc is not None:
                rs = np.random.default_rng([self.seed, 41, t])
                pick = rs.choice(okb, size=min(a.diag_samples, len(okb)), replace=False)
                diag = [(float(pacc[b]), int(acc_true[b])) for b in pick]
            Y = None
            if acc_true is not None:
                af, as_ = bool(acc_true[b_full]), bool(acc_true[b_safe])
                if af and as_:
                    Y = int(self.dom.Uop[b_full] >= self.dom.Uop[b_safe] - a.no_harm)
                else:
                    Y = int(af or not as_)

        # ---- mode ----
        m = a.method
        if m == "B0":
            mode = SAFE
        elif m in ("B1", "INFO"):
            mode = FULL
        elif m == "ORACLE":
            mode = FULL if Y else SAFE
        elif m == "RANDOM":
            mode = int(self.rng.integers(3))
        else:
            C = C_P if m == "P" else C_B2
            mode = select_mode(C, self.mode, a.tau_h, a.tau_l, a.eta, a.two_modes)
        self.mode = mode
        if m == "INFO":
            b_exec = b_info
        elif mode == SHRINK and m == "B2" and a.policy == "tactic":
            w_sh = C_B2 * w_hat + (1 - C_B2) * uni
            b_exec = argmax_on(band, self.dom.V[band] @ w_sh, self.dom.Uop)
        else:
            b_exec = {SAFE: b_safe, SHRINK: b_shrink, FULL: b_full}[mode]

        # ---- acceptance (option 1): AC_next - accept if at least as good as my next offer
        if a.policy == "target" and latest is not None and self.feas[latest["bid"]]:
            if self.dom.Uop[latest["bid"]] >= min(us, self.dom.Uop[b_exec]) - 1e-12:
                self.pending_accept, self.pending_bid = latest["seq"], latest["bid"]
                return dict(kind="accept", bid=latest["bid"], ref=latest["seq"], bytes=64), None

        if mode == FULL and m != "INFO":
            self.validator_log.append(vinfo)
        n_bytes = 150 if mode == SAFE else self.llm.write(t, MODE_NAME[mode])
        self.model.note_own_offer(t, b_exec)
        row = dict(t=t, c_model=c_mod, c_dec=locals().get("c_dec", c_mod), w_hat=w_hat, rho=rho, A=A, g=g, C_P=C_P, C_B2=C_B2,
                   mode=mode, u_star=us, T_hat=T_hat, b_safe=b_safe, b_full=b_full,
                   b_shrink=b_shrink, b_exec=b_exec, b_info=b_info, Y=Y,
                   violations=vinfo["violations"], plan=getattr(self, "_plan", "band"),
                   diag=locals().get("diag"),
                   n_offers=self.model.n_offers, n_cues=self.model.n_cues)
        if acc_true is not None:
            row.update(acc_full=int(acc_true[b_full]), acc_safe=int(acc_true[b_safe]),
                       Uop_full=float(self.dom.Uop[b_full]), Uop_safe=float(self.dom.Uop[b_safe]))
        return dict(kind="offer", bid=b_exec, ref=None, bytes=n_bytes + 32), row

    def _target_bid(self, t, us, band, w, T, margin, closing, llm, pacc=None, p_need=None):
        """Best operator bid that the model predicts the provider accepts next round.
        Used only if it is at least as good as the tactic level u*(t), or when closing."""
        a = self.acfg
        Uop, pred = self.dom.Uop, self.dom.V @ w
        ok = self.feas & (Uop >= a.u_min)
        if pacc is not None:
            ok = ok & (pacc > 0) if closing is False else ok
            pred = pacc + 1e-3 * (self.dom.V @ w)        # tie-break by predicted utility
            need = a.p_target if p_need is None else p_need
            accset = np.nonzero(ok & (pacc >= need))[0]
        else:
            accset = np.nonzero(ok & (pred >= T + margin))[0]
        if len(accset) and (closing or Uop[accset].max() >= us):
            cand, score, lo = accset, Uop[accset] + 1e-3 * pred[accset], a.u_min
            plan = "target"
        elif closing:                                   # nothing predicted acceptable: most generous
            okc = np.nonzero(ok)[0]
            cand, score, lo = okc, pred[okc], a.u_min
            plan = "rescue"
        else:
            cand, score, lo = band, pred[band], None    # hold: tactic band, best for the provider
            plan = "band"
        best = int(cand[np.argmax(score)])
        if not llm:
            return best, dict(parsed=True, violations=[], repair_dist=0.0), plan
        prop = self.llm.propose(t, self.dom, cand, score)
        if lo is None:
            b, info = self.val.check(prop, cand, us, a.band, fallback=best)
        else:
            b, info = self.val.check(prop, cand, us, a.band, fallback=best, lo=lo, hi=1.0)
        return b, info, plan

    # ------------------------------------------------------------------ direction A
    _BLIND = dict(T=np.eye(2), on=np.ones(2), late=np.zeros(2), lost=np.zeros(2))

    def _act_eu(self, t, received, oracle, new_ref):
        """Expected-utility closing rule: send the bid with the highest expected operator
        utility over the remaining rounds, given (i) the acceptance curve over future rounds
        and (ii) the channel model; accept the provider's latest offer if that is worth more."""
        a, D = self.acfg, self.acfg.deadline
        rho, A, g = evidence(t, [m["seq"] for m in received], a.window, new_ref)
        us = self.u_star(t)
        feas = self.F(t + 1)                               # the provider decides next round
        band = self.band(us, feas)
        uni = np.full(4, 0.25)
        b_safe = argmax_on(band, self.dom.V[band] @ uni, self.dom.Uop)
        okb = pareto_bids(self.dom, feas & (self.dom.Uop >= a.u_min))
        cand = np.unique(np.append(okb, b_safe))
        rounds = np.arange(t + 1, D + 1)
        # ---- acceptance curve over the provider's decision rounds t+1..D ----
        if len(rounds) == 0:
            P = np.zeros((0, len(cand)))
        elif a.method == "INFO":
            P = np.stack([oracle["acc_fn"](int(s))[cand] for s in rounds]).astype(float)
        elif a.method == "NOISY":
            # calibrated noisy oracle: the agent knows the provider's acceptance rule but
            # sees its utilities with fixed Gaussian noise; P = Phi((U_hat - thr) / sigma)
            if not hasattr(self, "_u_hat"):
                eps = np.random.default_rng([self.seed, 51]).normal(size=self.dom.N)
                self._u_hat = oracle["U"] + a.oracle_noise * eps
            sig = max(a.oracle_noise, 1e-9)
            P = np.stack([_ndtr((self._u_hat[cand] - oracle["thr_fn"](int(s))[cand]) / sig)
                          for s in rounds])
        else:
            P = self.model.accept_prob_rounds(rounds, cand)
            if tuple(a.pacc_cal) != (0.0, 1.0):
                P = _sigmoid(a.pacc_cal[0] + a.pacc_cal[1] * _logit(P))
            if a.pacc_mix > 0:      # E5 (analysis only): move the model toward the truth
                P_true = np.stack([oracle["acc_fn"](int(s))[cand] for s in rounds]).astype(float)
                P = a.pacc_mix * P_true + (1 - a.pacc_mix) * P
        U = self.dom.Uop[cand]
        # ---- channel model and plan ----
        beta_B = 0.0
        cm = a.channel_model
        if t >= D:
            Q, cont, RD = np.zeros(len(cand)), 0.0, 0.0
        elif cm == "clairv":
            ch = oracle["chan"]
            st = {s: ch.transmit(1, s, 64) for s in range(t, D + 1)}
            sp = {s: ch.transmit(0, s, 64) for s in range(t, D + 1)}
            d_on = {s: float(st[s][0] == ON_TIME) for s in st}
            p_on = {s: float(sp[s][0] == ON_TIME) for s in sp}
            p_late = {s: float(sp[s][0] == LATE and sp[s][1] == 1) for s in sp}
            Q, cont, RD = DL.plan_values_realized(t, D, P, U, d_on, p_on, p_late)
        else:
            acc = None
            if cm in ("ge", "gek"):
                prm = self._ge
                beta = self._filter.belief(DL.GEFilter.observations(t, self.arrival, self._filter.L))
                beta_B = float(beta[1])
                if self._ge_acc is not None:
                    acc = (self._ge_acc["on"], self._ge_acc["late"], self._ge_acc["lost"])
            else:
                prm, beta = self._BLIND, np.array([1.0, 0.0])
            horizon = None
            if cm == "heur":                               # rho-based effective deadline
                q = 1.0
                if rho < 1.0:
                    k = min(t, a.window)
                    q = ((rho * k + 2.0) / (k + 2.0)) ** 2
                horizon = t + int(np.floor((D - 1 - t) * q))
            Q, cont, RD = DL.plan_values(t, D, P, U, prm["T"], prm["on"], prm["late"],
                                         prm["lost"], beta, horizon, acc)
        best = float(Q.max()) if len(Q) else 0.0
        # ---- accept the provider's latest offer if it is worth more than our best move ----
        offers = [m for m in received if m["kind"] == "offer"]
        latest = max(offers, key=lambda m: m["seq"]) if offers else None
        if latest is not None and feas[latest["bid"]]:
            v = float(self.dom.Uop[latest["bid"]])
            if v >= a.u_min and v * RD >= best - 1e-12 and RD > 0:
                self.pending_accept, self.pending_bid = latest["seq"], latest["bid"]
                return dict(kind="accept", bid=latest["bid"], ref=latest["seq"], bytes=64), None
        # ---- choose the bid: best Q; among exact ties (holding) stay close to the tactic ----
        tied = np.nonzero(Q >= best - 1e-9)[0]
        u_safe = self.dom.Uop[b_safe]
        j_safe = int(np.nonzero(cand == b_safe)[0][0])
        if len(tied) == 1:
            j = int(tied[0])
        else:
            above = tied[U[tied] >= u_safe - 1e-12]
            j = int(above[np.argmin(U[above])]) if len(above) else int(tied[np.argmax(U[tied])])
        holding = not (float(P[0, j]) > 0.01 and Q[j] > cont + 1e-9) if len(P) else True
        if a.hold_rule == "tactic" and holding and Q[j_safe] >= cont - 1e-9:
            j = j_safe       # keep conceding on the tactic path while waiting (elicits reciprocity)
        b_exec = int(cand[j])
        p_now = float(P[0, j]) if len(P) else 0.0
        attempt = bool(p_now > 0.01 and Q[j] > cont + 1e-9)
        n_bytes = self.llm.write(t, "full" if attempt else "safe")
        self.model.note_own_offer(t, b_exec)
        c_mod, w_hat = self.model.c_model()
        row = dict(t=t, c_model=c_mod, w_hat=w_hat, rho=rho, A=A, g=g, beta_B=beta_B,
                   plan="attempt" if attempt else "hold", mode=FULL if attempt else SAFE,
                   b_safe=b_safe, b_full=b_exec, b_exec=b_exec, b_shrink=b_exec, b_info=None,
                   P_exec=p_now, Q_best=best, Q_hold=cont, RD=RD, Uop_exec=float(U[j]),
                   u_star=us, Y=None, violations=[], diag=None, C_P=None, C_B2=None,
                   n_offers=self.model.n_offers, n_cues=self.model.n_cues)
        if oracle is not None:
            row["acc_exec"] = int(oracle["acc"][b_exec])
        return dict(kind="offer", bid=b_exec, ref=None, bytes=n_bytes + 32), row
