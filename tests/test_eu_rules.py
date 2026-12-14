"""Branches of the EU agent's round that the paper describes (review round 3, A3): a pending accept, round D
(zero return probability), a hold whose safe bid is worth less than waiting, and the floor. Frozen code, no change."""
import numpy as np
import pytest

from commneg import deadline as DL
from commneg.config import SimCfg, with_
from commneg.dso import DSOAgent, argmax_on, pareto_bids
from commneg.llm import MockLLM
from commneg.protocol import get_domain, seed_world

D, SEED = 8, 4242


def _agent(cm="blind"):
    cfg = with_(SimCfg(), agent=dict(policy="eu", method="EU", channel_model=cm, deadline=D, hold_rule="tactic",
                                     use_llm_proposer=False))
    dom = get_domain(cfg.domain)
    cap, e0 = seed_world(SEED, cfg.domain)
    return DSOAgent(dom, cfg, MockLLM(cfg.llm, SEED), cap, e0, SEED)


def _safe(a, t):
    band = a.band(a.u_star(t), a.F(t + 1))
    return argmax_on(band, a.dom.V[band] @ np.full(4, 0.25), a.dom.Uop)


def _offer(a, t, bid):
    return dict(kind="offer", seq=t, bid=int(bid), ref=None)


def test_pending_accept_ignores_received_accepts_and_commits_on_its_ack():
    a = _agent()
    own = int(np.nonzero(a.feas)[0][0])
    a.pending_accept, a.pending_bid = 3, own
    other = int(np.nonzero(a.feas)[0][1])
    out, _ = a.act(5, [dict(kind="accept", seq=5, bid=other, ref=4)])
    assert out["kind"] == "accept" and out["bid"] == own and a.committed is None     # re-sends its own
    out, _ = a.act(6, [dict(kind="accept", seq=5, bid=other, ref=4), dict(kind="ack", seq=6, bid=own, ref=3)])
    assert out["kind"] == "noop" and a.committed == own


def test_received_accept_commits_without_pending():
    a = _agent()
    b = int(np.nonzero(a.feas)[0][2])
    out, _ = a.act(4, [dict(kind="accept", seq=4, bid=b, ref=3)])
    assert out["kind"] == "ack" and a.committed == b


def test_no_accept_in_round_D_but_accept_one_round_earlier():
    a = _agent()
    best = int(np.nonzero(a.feas)[0][np.argmax(a.dom.Uop[a.feas])])     # the operator's best feasible bid
    out, _ = a._act_eu(D - 1, [_offer(a, D - 1, best)], None, False)
    assert out["kind"] == "accept" and out["bid"] == best                 # RD = 1 on the blind model
    a = _agent()
    out, _ = a._act_eu(D, [_offer(a, D, best)], None, False)
    assert out["kind"] == "offer"                                         # RD = 0: both sides of (1) are zero


def test_offer_below_the_floor_is_never_accepted():
    a = _agent()
    low = np.nonzero(a.feas & (a.dom.Uop < a.acfg.u_min) & (a.dom.Uop > 0.3))[0]
    out, _ = a._act_eu(D - 1, [_offer(a, D - 1, low[0])], None, False)
    assert out["kind"] == "offer"


def test_round_D_sends_the_safe_bid_within_the_band_of_the_floor():
    a = _agent()
    out, row = a._act_eu(D, [], None, False)
    assert out["kind"] == "offer" and out["bid"] == _safe(a, D)
    assert a.u_star(D) == pytest.approx(a.acfg.u_min)
    assert abs(a.dom.Uop[out["bid"]] - a.acfg.u_min) <= a.acfg.band + 1e-12   # may lie up to 0.03 below the floor


@pytest.mark.parametrize("q_safe, sends_safe", [(0.6, True), (0.5, False)])
def test_hold_sends_safe_bid_only_if_worth_waiting(monkeypatch, q_safe, sends_safe):
    t = 4
    a = _agent()
    b_safe = _safe(a, t)
    u_safe = float(a.dom.Uop[b_safe])
    cand = np.unique(np.append(pareto_bids(a.dom, a.feas & (a.dom.Uop >= a.acfg.u_min)), b_safe))
    top = int(cand[np.argmax(a.dom.Uop[cand])])
    assert top != b_safe
    # no bid has P_acc > 0.01 next round, so the round is a hold whatever the values
    monkeypatch.setattr(a.model, "accept_prob_rounds", lambda rounds, c: np.zeros((len(rounds), len(c))))

    def fake_plan(t_, D_, P, U, *args, **kw):     # waiting is worth 0.6; the maximizer (top) 0.7
        Q = np.full(len(U), 0.1)
        Q[int(np.argmax(U))] = 0.7
        Q[np.isclose(U, u_safe)] = q_safe
        return Q, 0.6, 0.9

    monkeypatch.setattr(DL, "plan_values", fake_plan)
    out, row = a._act_eu(t, [], None, False)
    assert row["plan"] == "hold"
    assert out["bid"] == (b_safe if sends_safe else top)     # the safe bid replaces b* only if worth waiting
