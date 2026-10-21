"""E4 tests: urgency (earliest start moves later each round). Per-round feasible sets, the
provider and the opponent model against brute force, the guard, and identities."""
import numpy as np
import pytest

from commneg.config import SimCfg, with_
from commneg.domain import Domain, earliest_at
from commneg.opponent_model import OpponentModel, TIE
from commneg.provider import Provider
from commneg.protocol import run_negotiation

E0, CAP = 17 * 60 + 30, 400
CFG = with_(SimCfg(), domain=dict(urgency_min_per_round=10.0))
DOM = Domain(CFG.domain)
SEEDS = range(520200, 520212)                     # development range


def test_earliest_start_and_nested_feasible_sets():
    assert earliest_at(CFG.domain, E0, 1) == E0
    assert earliest_at(CFG.domain, E0, 4) == E0 + 30                 # 18:00 in round 4
    s = DOM.phys[:, 1]
    F1, F2, F3 = (DOM.feasible_at(CAP, E0, t) for t in (1, 2, 3))
    assert F1[s == E0].any() and not F2[s == E0].any()            # 17:30 gone in round 2
    assert F2[s == E0 + 15].any() and not F3[s == E0 + 15].any()  # 17:45 gone in round 3
    for t in range(1, 9):
        assert not (DOM.feasible_at(CAP, E0, t + 1) & ~DOM.feasible_at(CAP, E0, t)).any()
    dom0 = Domain(SimCfg().domain)
    for t in range(1, 9):
        assert np.array_equal(dom0.feasible_at(CAP, E0, t), dom0.feasible_mask(CAP, E0))


def test_no_feasible_bid_raises():
    dom = Domain(with_(SimCfg(), domain=dict(urgency_min_per_round=30.0)).domain)
    with pytest.raises(ValueError):
        dom.feasible_at(CAP, E0, 5)                                  # 19:30 > last start 19:00


def test_provider_per_round_feasibility():
    p = Provider(DOM, CFG.provider, CFG.llm, 520200, 8, CAP, E0)
    um = [p.UM(t) for t in range(1, 10)]
    assert all(a >= b for a, b in zip(um, um[1:]))
    for t in range(1, 10):
        F = DOM.feasible_at(CAP, E0, t)
        assert not (p.accept_mask(t) & ~F).any()
        assert np.all(np.isinf(p.threshold(t)[~F]))


def test_model_accept_prob_matches_brute_force():
    """P_acc(b, s) = sum_{h,k} p(h,k) 1[U_h(b) >= T_hk(s)] 1[b feasible in s], with
    Umax_h(s) taken over the feasible set of round s (no own offers: TFT threshold = Umax)."""
    D = 8
    m = OpponentModel(DOM, CFG.model, D, feas=DOM.feasible_at(CAP, E0, 1),
                      feas_at=lambda t: DOM.feasible_at(CAP, E0, t))
    rng = np.random.default_rng(0)
    m.logp = rng.normal(size=m.logp.shape)
    p = np.exp(m.logp - m.logp.max()); p /= p.sum()
    bids = rng.choice(DOM.N, 60, replace=False)
    rounds = np.arange(1, D + 1)
    got = m.accept_prob_rounds(rounds, bids)
    for i, s in enumerate(rounds):
        F = DOM.feasible_at(CAP, E0, int(s))
        Umax = m.UH[F].max(0)
        x = min(1.0, s / D)
        exp = np.zeros(len(bids))
        for k, kk in enumerate(m.K):
            if kk[0] == "tft":
                T = Umax
            else:
                e, r = kk
                T = r + (Umax - r) * (1 - x ** (1 / e))
            exp += (m.UH[bids] >= T[None, :] - TIE) @ p[:, k]
        assert got[i] == pytest.approx(exp * F[bids], abs=1e-12)
    # offer-likelihood normaliser is built over each round's own feasible set
    assert m._set(1)[1] != m._set(4)[1]


def test_urgency_needs_policy_eu():
    with pytest.raises(NotImplementedError):
        run_negotiation(with_(CFG, agent=dict(policy="target")), 520200)


def test_clean_channel_identity_under_urgency():
    base = with_(CFG, domain=dict(urgency_min_per_round=5.0), channel=dict(name="clean"),
                 agent=dict(policy="eu", method="EU", use_llm_proposer=False, hold_rule="tactic",
                            deadline=8))
    for seed in SEEDS:
        a, _ = run_negotiation(with_(base, agent=dict(channel_model="blind")), seed)
        b, _ = run_negotiation(with_(base, agent=dict(channel_model="ge")), seed)
        assert a["Jt"] == b["Jt"]
