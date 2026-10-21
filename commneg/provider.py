"""Aggregator (provider) agent: known tactics + LLM-voiced utterances with hint facts.

Ground truth is exact: true weights, true hint facts, and which messages carry
which fact are all logged, so cue support and E_t can be labelled exactly.
"""
import numpy as np
from .domain import ISSUES
from .llm_bank import load_bank, pick_utterance

TACTIC_E = {"boulware": 0.2, "linear": 1.0, "conceder": 5.0}
RELATIONS = ("top", "flex")


def true_fact(w, relation):
    k = int(np.argmax(w)) if relation == "top" else int(np.argmin(w))
    return (relation, k)


def fact_text(fact):
    rel, k = fact
    name = {"q": "quantity", "s": "start time", "d": "duration", "c": "compensation"}[ISSUES[k]]
    return f"{name} is my main constraint" if rel == "top" else f"I am flexible on {name}"


class Provider:
    def __init__(self, dom, pcfg, lcfg, seed, deadline, capacity, earliest_start):
        self.dom, self.cfg, self.lcfg, self.D = dom, pcfg, lcfg, deadline
        rng = np.random.default_rng([seed, 11])
        self.w = rng.dirichlet(np.ones(4))
        self.r = rng.uniform(*pcfg.reservation_range)
        self.rng = np.random.default_rng([seed, 12])   # utterance / hint stream
        self.seed = seed
        self.bank = load_bank() if pcfg.utterance_source == "bank" else None
        self.U = dom.V @ self.w
        self.feas = dom.feasible_mask(capacity, earliest_start)
        self.Umax = self.U[self.feas].max()
        self.cap, self.e0, self._um = capacity, earliest_start, {}
        self.hint_msgs = {}            # seq -> fact actually stated (possibly wrong)
        self.first_dso_u = None
        self.first_dso_seq = None     # which DSO offer the provider anchors on (in-reply-to)
        self.committed = None          # flat bid index
        self.pending_accept = None     # seq of DSO offer we accepted

    # ---- feasibility in round t (E4 urgency; without it, the fixed set) ----
    def F(self, t):
        if self.dom.cfg.urgency_min_per_round == 0:
            return self.feas
        return self.dom.feasible_at(self.cap, self.e0, t)

    def UM(self, t):
        if self.dom.cfg.urgency_min_per_round == 0:
            return self.Umax
        m = self.F(t)
        if id(m) not in self._um:
            self._um[id(m)] = self.U[m].max()
        return self._um[id(m)]

    # ---- concession ----
    def target(self, t, latest_dso_u):
        c = self.cfg
        if c.tactic == "tft":
            if latest_dso_u is None or self.first_dso_u is None:
                return self.UM(t)
            give = max(0.0, latest_dso_u - self.first_dso_u)
            return max(self.r, self.UM(t) - give)
        e = TACTIC_E[c.tactic]
        return self.r + (self.UM(t) - self.r) * (1 - (t / self.D) ** (1 / e))

    def accept_mask(self, t_next):
        """Which DSO bids the provider WOULD accept if delivered in round t_next."""
        if self.cfg.tactic == "tft":
            if self.first_dso_u is None:
                tgt = np.full(self.dom.N, self.UM(t_next))
            else:
                tgt = np.maximum(self.r, self.UM(t_next) - np.maximum(0.0, self.U - self.first_dso_u))
        else:
            tgt = self.target(t_next, None)
        return self.F(t_next) & (self.U >= tgt)

    def threshold(self, t_next):
        """Acceptance threshold for every bid if it arrives for decision in round t_next
        (inf if infeasible). accept_mask(t) == (U >= threshold(t))."""
        if self.cfg.tactic == "tft":
            if self.first_dso_u is None:
                thr = np.full(self.dom.N, self.UM(t_next))
            else:
                thr = np.maximum(self.r, self.UM(t_next) - np.maximum(0.0, self.U - self.first_dso_u))
        else:
            thr = np.full(self.dom.N, self.target(t_next, None))
        return np.where(self.F(t_next), thr, np.inf)

    def choose_bid(self, tgt, ref_bid, t):
        feas = self.F(t)
        band = feas & (self.U >= tgt) & (self.U <= tgt + self.cfg.band)
        cand = np.nonzero(band)[0]
        if len(cand) == 0:
            above = np.nonzero(feas & (self.U >= tgt))[0]
            cand = above[[np.argmin(self.U[above])]] if len(above) else np.nonzero(feas)[0][[0]]
        if ref_bid is None:
            return int(cand[np.argmax(self.U[cand])])
        dist = np.abs(self.dom.V[cand] - self.dom.V[ref_bid]).sum(1)
        return int(cand[np.argmin(dist)])

    # ---- utterance with hint fact ----
    def make_utterance(self, t):
        """Draws are identical for both utterance sources; "bank" only swaps the text (E1)."""
        utt = self._make_utterance(t)
        if self.bank is not None:
            kind = "backref" if utt["ref"] is not None else "hint" if utt["hint"] is not None else "neutral"
            item = pick_utterance(self.bank, self.seed, t, kind, utt["hint"], utt["strength"])
            utt.update(text=item["text"], bank_id=item["id"])
        return utt

    def _make_utterance(self, t):
        c, rng = self.cfg, self.rng
        u = rng.random(5)
        strength = int(rng.choice(3, p=list(c.strength_probs)))
        n_bytes = int(rng.integers(*self.lcfg.utter_bytes))
        if self.hint_msgs and u[0] < c.p_ref:
            ref = int(rng.choice(sorted(self.hint_msgs)))
            return dict(hint=None, ref=ref, fact=self.hint_msgs[ref], strength=strength,
                        bytes=n_bytes, text="As I said before, that point is where I cannot move.")
        if u[1] < c.p_hint:
            rel = RELATIONS[int(u[2] < 0.5)]
            fact = true_fact(self.w, rel)
            wrong = u[3] < c.p_wrong_hint
            if wrong:
                others = [k for k in range(4) if k != fact[1]]
                fact = (rel, int(others[int(u[4] * 3)]))
            self.hint_msgs[t] = fact
            return dict(hint=fact, ref=None, fact=fact, wrong=wrong, strength=strength,
                        bytes=n_bytes, text=fact_text(fact).capitalize() + ".")
        return dict(hint=None, ref=None, fact=None, strength=strength,
                    bytes=n_bytes // 2, text="Let me make you a new offer.")

    # ---- one round ----
    def act(self, t, received):
        """received: list of DSO messages delivered by now (any order)."""
        offers = [m for m in received if m["kind"] == "offer"]
        accepts = [m for m in received if m["kind"] == "accept"]
        acks = [m for m in received if m["kind"] == "ack"]
        # DSO accepted one of our offers -> commit (all own offers are binding) and ack
        if accepts:
            a = max(accepts, key=lambda m: m["seq"])
            self.committed = a["bid"]
            return dict(kind="ack", bid=a["bid"], ref=a["ref"], utter=None, bytes=64)
        if self.pending_accept is not None and any(m["ref"] == self.pending_accept for m in acks):
            self.committed = self.pending_bid
            return dict(kind="noop", bid=None, ref=None, utter=None, bytes=32)
        if self.committed is not None:
            return dict(kind="noop", bid=None, ref=None, utter=None, bytes=32)
        latest = max(offers, key=lambda m: m["seq"]) if offers else None
        if latest is not None and self.first_dso_u is None:
            first = min(offers, key=lambda m: m["seq"])
            self.first_dso_u = self.U[first["bid"]]
            self.first_dso_seq = first["seq"]
        lu = self.U[latest["bid"]] if latest else None
        tgt = self.target(t, lu)
        if self.pending_accept is not None:                       # keep re-sending accept
            return dict(kind="accept", bid=self.pending_bid, ref=self.pending_accept,
                        utter=None, bytes=64)
        if latest is not None and lu >= tgt and self.F(t)[latest["bid"]]:
            self.pending_accept, self.pending_bid = latest["seq"], latest["bid"]
            return dict(kind="accept", bid=latest["bid"], ref=latest["seq"], utter=None, bytes=64)
        bid = self.choose_bid(tgt, latest["bid"] if latest else None, t)
        utt = self.make_utterance(t)
        # in-reply-to fields (FIPA-ACL style): which DSO offers this reply is based on
        return dict(kind="offer", bid=bid, ref=None, utter=utt, bytes=utt["bytes"] + 32,
                    target=tgt, seen_first=self.first_dso_seq,
                    seen_last=latest["seq"] if latest else None)
