"""LLM proposer: a real LLM writes the operator's offers; the closing rule decides when to send.

In every offer round the LLM reads the negotiation so far (the aggregator's offers and messages
that arrived, the operator's own offers) and proposes three offers: ambitious, balanced and
conceding. The validator drops offers that are infeasible or below the operator's reservation.
The closing rule then works on the offers that are left, with the frozen opponent model, burst
filter and planner (deadline.plan_values): accept the aggregator's latest offer, send the LLM
offer with the highest expected utility now, or hold by sending the most ambitious one. The
safe tactic bid is used only when the validator rejects all three offers. The LLM does not see
the channel; planning around the channel stays with the closing rule.

Cache: bank/proposals.jsonl, key = sha256(model + prompt_version + system + user). The
simulation only looks the cache up (KeyError on a miss). scripts/build_proposals.py fills it by
playing the negotiations once with a recording client, so later runs need no API access.

Prompt versions (agent.prompt): p2 = the prompt above. Variants that keep its text and add help:
  p3 levers   : says which terms are cheap to concede on (compensation) and which are not
                (quantity, start, duration cut the covered need, at the penalty rate).
  p4 costed   : the user message lists the DSO cost of every one-step move from the DSO's last
                offer (computed by the simulator, like a calculator tool).
  p5 targets  : the user message gives a target DSO cost for each of the three offers.
  p6 all      : p3 + p4 + p5.
Use: arms LLM-blind / LLM-ge, or LLMp<k>-<cm> for prompt p<k> (scripts/run_ext.py).
"""
import hashlib
import os

import numpy as np

from . import deadline as DL
from .config import LLM_MODEL_ID
from .domain import fmt_time
from .dso import argmax_on
from .gate import FULL, SAFE, evidence
from .ge_learn import LearnedDSO
from .llm_bank import BANK_DIR, read_jsonl

PROPOSALS = "proposals.jsonl"
PROPOSE_PROMPT_VERSION = "p2"                    # default; the cache key holds the version used
PROMPTS = ("p2", "p3", "p4", "p5", "p6")
LABELS = ("ambitious", "balanced", "conceding")


def propose_system(dom, version="p2"):
    c = dom.cfg
    need = c.R_kw / 1000 * (c.win_end_min - c.win_start_min) / 60
    win = f"{fmt_time(c.win_start_min)} to {fmt_time(c.win_end_min)}"
    ex = dom.flat((c.q_vals.index(350), c.s_vals.index(18 * 60 + 15), c.d_vals.index(105), c.c_vals.index(750)))
    d = dom.details(dom.phys[ex])
    return (
        "You negotiate for a distribution system operator (DSO) that needs emergency flexibility from "
        f"an aggregator: {int(c.R_kw)} kW from {win} ({need:g} MWh). "
        "An offer has four terms: quantity (kW), start time, duration (minutes) and compensation "
        "(EUR/MWh). The DSO's cost of an offer in EUR is payment plus penalty: "
        "payment = compensation x quantity/1000 x duration/60; "
        f"penalty = {int(c.voll)} x ({need:g} - covered), where covered = min(quantity, {int(c.R_kw)})/1000 "
        f"x the hours of the offer that lie inside {win}. "
        f"Example: {dom.describe(ex)} covers {d['delivered']:g} MWh, so the cost is "
        f"{d['paid']:.0f} + {c.voll * d['shortfall']:.0f} = {d['J']:.0f} EUR. "
        "An offer that covers little of the need is very expensive for the DSO, whatever its price. "
        "A lower cost is better for the DSO. The aggregator prefers less quantity, a later start, a "
        "shorter duration and a higher compensation. How much it cares about each term is private, but "
        "its messages may give hints. "
        "Propose three offers that the DSO could send now: 'ambitious' (low DSO cost; the aggregator "
        "may refuse), 'balanced', and 'conceding' (most likely to be accepted). Use the hints: give way "
        "on the terms the aggregator cares about most and ask for more on the terms where it is "
        "flexible. As the deadline comes closer, a deal matters more. Every offer must respect the "
        "limits in the user message; work out the cost of each offer before you answer. "
        "Reply with JSON only." + (_LEVERS(c) if version in ("p3", "p6") else ""))


def _LEVERS(c):
    win_h = (c.win_end_min - c.win_start_min) / 60
    return (f" How to concede cheaply: every MWh of the need that an offer does not cover costs {int(c.voll)} EUR, "
            f"while compensation is at most {int(c.c_cap)} EUR/MWh. So concede mainly by paying a higher "
            f"compensation. Lowering the quantity below the need, starting after {fmt_time(c.win_start_min)} or "
            f"lasting less than {win_h * 60:.0f} minutes inside the window leaves need uncovered and is the most "
            "expensive kind of concession; use it only in small steps, and check the cost limit.")


def propose_schema(dom):
    c = dom.cfg
    offer = {
        "type": "object",
        "properties": {
            "quantity_kw": {"type": "integer", "enum": [int(x) for x in c.q_vals]},
            "start": {"type": "string", "enum": [fmt_time(int(x)) for x in c.s_vals]},
            "duration_min": {"type": "integer", "enum": [int(x) for x in c.d_vals]},
            "compensation_eur_mwh": {"type": "integer", "enum": [int(x) for x in c.c_vals]},
        },
        "required": ["quantity_kw", "start", "duration_min", "compensation_eur_mwh"],
        "additionalProperties": False,
    }
    return {"type": "object", "properties": {k: offer for k in LABELS}, "required": list(LABELS),
            "additionalProperties": False}


def _offer_line(dom, t, bid):
    return f"- round {t}: {dom.describe(bid)} (DSO cost {dom.J[bid]:.0f} EUR)"


def propose_user(dom, t, D, capacity, earliest, u_min, prov_offers, own_offers, version="p2"):
    """prov_offers: [(round, bid, text)] that arrived; own_offers: [(round, bid)] sent so far."""
    c = dom.cfg
    lines = [f"Round {t} of {D}.",
             f"Limits for every offer: quantity at most {int(capacity)} kW; start at {fmt_time(int(earliest))} "
             f"or later; start plus duration must end by {fmt_time(c.latest_end_min)}; DSO cost at most "
             f"{(1 - u_min) * dom.J0:.0f} EUR.",
             "", "Aggregator's offers and messages received so far:"]
    lines += [_offer_line(dom, s, b) + f' "{txt}"' for s, b, txt in prov_offers] or ["(none yet)"]
    lines += ["", "DSO's offers so far:"]
    lines += [_offer_line(dom, s, b) for s, b in own_offers] or ["(none yet)"]
    limit = (1 - u_min) * dom.J0
    ref = own_offers[-1][1] if own_offers else _best_offer(dom, capacity, earliest)
    if version in ("p4", "p6"):
        lines += ["", f"Cost of one-step moves from {'your last offer' if own_offers else 'the cheapest offer'} "
                      f"({dom.describe(ref)}, DSO cost {dom.J[ref]:.0f} EUR), computed for you:"]
        lines += [f"- {name}: DSO cost {cost:.0f} EUR{'' if ok else ' (not allowed)'}"
                  for name, cost, ok in _moves(dom, ref, capacity, earliest, limit)]
    if version in ("p5", "p6"):
        lo = float(dom.J[ref])
        lines += ["", f"Target DSO cost: ambitious about {lo:.0f} EUR, balanced about {(lo + limit) / 2:.0f} EUR, "
                      f"conceding about {limit - 0.05 * (limit - lo):.0f} EUR (never above {limit:.0f} EUR)."]
    return "\n".join(lines)


def _best_offer(dom, capacity, earliest):
    """The DSO's cheapest feasible offer."""
    feas = dom.feasible_mask(capacity, earliest)
    return int(np.flatnonzero(feas)[np.argmin(dom.J[feas])])


def _moves(dom, ref, capacity, earliest, limit):
    """(description, DSO cost, allowed) of each one-step move in the aggregator's favour."""
    c, idx = dom.cfg, list(dom.idx[ref])
    names = (("quantity", -1, "kW", c.q_vals), ("start", +1, "", c.s_vals),
             ("duration", -1, "min", c.d_vals), ("compensation", +1, "EUR/MWh", c.c_vals))
    feas, out = dom.feasible_mask(capacity, earliest), []
    for k, (name, step, unit, vals) in enumerate(names):
        j = idx[k] + step
        if not 0 <= j < len(vals):
            continue
        b = dom.flat(idx[:k] + [j] + idx[k + 1:])
        new = fmt_time(int(vals[j])) if name == "start" else f"{int(vals[j])} {unit}"
        out.append((f"{name} to {new}", float(dom.J[b]), bool(feas[b] and dom.J[b] <= limit)))
    return out


def proposal_key(model, prompt_version, system, user):
    return hashlib.sha256("\x1f".join((model, prompt_version, system, user)).encode("utf-8")).hexdigest()


def parse_proposals(raw, dom):
    """Model JSON -> flat bid indices (ambitious, balanced, conceding). Schema-valid input only."""
    c = dom.cfg
    out = []
    for k in LABELS:
        o = raw[k]
        h, m = o["start"].split(":")
        out.append(dom.flat((c.q_vals.index(o["quantity_kw"]), c.s_vals.index(int(h) * 60 + int(m)),
                             c.d_vals.index(o["duration_min"]), c.c_vals.index(o["compensation_eur_mwh"]))))
    return out


_CACHES = {}


def load_proposals(bank_dir=BANK_DIR):
    d = os.path.abspath(bank_dir)
    if d not in _CACHES:
        _CACHES[d] = {r["key"]: r["raw"] for r in read_jsonl(os.path.join(d, PROPOSALS))}
    return _CACHES[d]


class ProposerDSO(LearnedDSO):
    """DSOAgent (policy "eu") whose offers are written by the LLM when use_llm_proposer is set.
    Without the flag it is the unchanged agent."""
    bank_dir = BANK_DIR
    llm_model = LLM_MODEL_ID
    fetch = None            # recording client: fetch(key, system, user, schema, version) -> raw JSON; None = cache only

    def proposals(self, t, received):
        """The LLM's three offers for this round as flat indices (cache lookup)."""
        dom, a = self.dom, self.acfg
        prov = sorted((m["seq"], m["bid"], m["utter"]["text"]) for m in received if m["kind"] == "offer")
        v = getattr(a, "prompt", PROPOSE_PROMPT_VERSION)
        if v not in PROMPTS:
            raise ValueError(f"unknown prompt version {v}")
        system = propose_system(dom, v)
        user = propose_user(dom, t, a.deadline, self.cap, self.e0, a.u_min, prov, sorted(self.model.own.items()), v)
        key = proposal_key(self.llm_model, v, system, user)
        cache = load_proposals(self.bank_dir)
        if key not in cache:
            if type(self).fetch is None:
                raise KeyError(f"no cached proposal for round {t} (seed {self.seed}); "
                               f"run scripts/build_proposals.py")
            cache[key] = type(self).fetch(key, system, user, propose_schema(dom), v)
        return parse_proposals(cache[key], dom)

    def _act_eu(self, t, received, oracle, new_ref):
        """The closing rule of DSOAgent._act_eu on LLM-written offers (learned opponent model;
        channel model blind or ge)."""
        a, D, dom = self.acfg, self.acfg.deadline, self.dom
        if not a.use_llm_proposer:
            return super()._act_eu(t, received, oracle, new_ref)
        if a.method != "EU" or a.channel_model not in ("blind", "ge") or a.pacc_mix or tuple(a.pacc_cal) != (0.0, 1.0):
            raise NotImplementedError("LLM proposer: method EU, channel model blind or ge, no P_acc options")
        rho, A, g = evidence(t, [m["seq"] for m in received], a.window, new_ref)
        us = self.u_star(t)
        feas = self.F(t + 1)                               # the provider decides next round
        band = self.band(us, feas)
        b_safe = argmax_on(band, dom.V[band] @ np.full(4, 0.25), dom.Uop)
        bids = self.proposals(t, received)
        ok = feas & (dom.Uop >= a.u_min)                   # validator: feasibility and reservation floor
        valid = [b for b in dict.fromkeys(bids) if ok[b]]
        cand = np.array(valid or [b_safe])                 # all three rejected: fall back to the tactic bid
        rounds = np.arange(t + 1, D + 1)
        P = self.model.accept_prob_rounds(rounds, cand) if len(rounds) else np.zeros((0, len(cand)))
        U = dom.Uop[cand]
        beta_B = 0.0
        if t >= D:
            Q, cont, RD = np.zeros(len(cand)), 0.0, 0.0
        else:
            if a.channel_model == "ge":
                prm = self._ge
                beta = self._filter.belief(DL.GEFilter.observations(t, self.arrival, self._filter.L))
                beta_B = float(beta[1])
            else:
                prm, beta = self._BLIND, np.array([1.0, 0.0])
            Q, cont, RD = DL.plan_values(t, D, P, U, prm["T"], prm["on"], prm["late"], prm["lost"], beta)
        best = float(Q.max())
        offers = [m for m in received if m["kind"] == "offer"]
        latest = max(offers, key=lambda m: m["seq"]) if offers else None
        if latest is not None and feas[latest["bid"]]:
            v = float(dom.Uop[latest["bid"]])
            if v >= a.u_min and v * RD >= best - 1e-12 and RD > 0:
                self.pending_accept, self.pending_bid = latest["seq"], latest["bid"]
                return dict(kind="accept", bid=latest["bid"], ref=latest["seq"], bytes=64), None
        j = int(np.argmax(Q))                              # ties: the more ambitious offer
        attempt = bool(len(P) and float(P[0, j]) > 0.01 and Q[j] > cont + 1e-9)
        if not attempt:
            j = 0                                          # hold: the most ambitious valid offer
        b_exec = int(cand[j])
        p_now = float(P[0, j]) if len(P) else 0.0
        n_bytes = self.llm.write(t, "full" if attempt else "safe")
        self.model.note_own_offer(t, b_exec)
        c_mod, w_hat = self.model.c_model()
        row = dict(t=t, c_model=c_mod, w_hat=w_hat, rho=rho, A=A, g=g, beta_B=beta_B,
                   plan="attempt" if attempt else "hold", mode=FULL if attempt else SAFE,
                   b_safe=b_safe, b_full=b_exec, b_exec=b_exec, b_shrink=b_exec, b_info=None,
                   P_exec=p_now, Q_best=best, Q_hold=cont, RD=RD, Uop_exec=float(U[j]),
                   u_star=us, Y=None, violations=[], diag=None, C_P=None, C_B2=None,
                   n_offers=self.model.n_offers, n_cues=self.model.n_cues,
                   llm_bids=[int(b) for b in bids], llm_valid=len(valid), llm_sent=int(bool(valid)))
        if oracle is not None:
            row["acc_exec"] = int(oracle["acc"][b_exec])
        return dict(kind="offer", bid=b_exec, ref=None, bytes=n_bytes + 32), row
