"""Tests for the option-1 machinery: Pareto filter, decision confidence P_acc,
reactive (TFT) hypotheses, histogram normaliser, hysteresis cap."""
import numpy as np
import pytest

from commneg.config import SimCfg
from commneg.domain import Domain
from commneg.validator import Validator
from commneg.opponent_model import OpponentModel
from commneg.dso import pareto_bids
from commneg.gate import select_mode, SAFE, FULL

CFG = SimCfg()
DOM = Domain(CFG.domain)
VAL = Validator(DOM, capacity=400, earliest_start=17 * 60 + 30)
OK = VAL.feas & (DOM.Uop >= CFG.agent.u_min)


def point_mass(m, h, k):
    m.logp[:] = -np.inf
    m.logp[h, k] = 0.0


def test_pareto_set_is_exactly_the_nondominated_set():
    P = pareto_bids(DOM, OK)
    idx = np.nonzero(OK)[0]
    X = np.column_stack([DOM.Uop, DOM.V])
    inP = np.isin(idx, P)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(idx), 150, replace=False):
        x = X[idx[i]]
        dominated = ((X[idx] >= x - 1e-12).all(1) & (X[idx] > x + 1e-12).any(1)).any()
        assert inP[i] == (not dominated)


def test_dominated_bid_never_has_higher_pacc():
    m = OpponentModel(DOM, CFG.model, 20, feas=VAL.feas)
    P = pareto_bids(DOM, OK)
    rng = np.random.default_rng(1)
    m.logp = rng.normal(size=m.logp.shape)          # arbitrary posterior
    others = np.setdiff1d(np.nonzero(OK)[0], P)
    pa_all = m.accept_prob(8, np.nonzero(OK)[0])
    best_pareto = {}
    lookup = dict(zip(np.nonzero(OK)[0], pa_all))
    X = np.column_stack([DOM.Uop, DOM.V])
    for b in rng.choice(others, 30, replace=False):
        dom_by = P[(X[P] >= X[b] - 1e-12).all(1)]
        assert len(dom_by) > 0
        assert max(lookup[d] for d in dom_by) >= lookup[b] - 1e-12


def test_pacc_point_mass_time_dependent():
    m = OpponentModel(DOM, CFG.model, 20, feas=VAL.feas)
    k = m.K.index((1.0, 0.40))
    h = 37
    point_mass(m, h, k)
    bids = np.nonzero(OK)[0]
    expect = (m.UH[bids, h] >= m.ubar(9, k)[h]).astype(float)
    assert np.array_equal(m.accept_prob(9, bids), expect)


def test_pacc_point_mass_tft_matches_rule():
    m = OpponentModel(DOM, CFG.model, 20, feas=VAL.feas)
    k = m.K.index(("tft", 0.35))
    h = 120
    point_mass(m, h, k)
    bids = np.nonzero(OK)[0]
    first = int(bids[0])
    m.note_own_offer(1, first)
    m.note_own_offer(2, int(bids[5]))
    U = m.UH[bids, h]
    T = np.maximum(0.35, m.Umax[h] - np.maximum(0.0, U - m.UH[first, h]))
    assert np.array_equal(m.accept_prob(3, bids), (U >= T).astype(float))


def test_tft_without_own_offers_needs_umax():
    m = OpponentModel(DOM, CFG.model, 20, feas=VAL.feas)
    k = m.K.index(("tft", 0.30))
    point_mass(m, 10, k)
    bids = np.nonzero(OK)[0]
    expect = (m.UH[bids, 10] >= m.Umax[10]).astype(float)
    assert np.array_equal(m.accept_prob(1, bids), expect)


def test_histogram_normaliser_is_accurate():
    m = OpponentModel(DOM, CFG.model, 20, feas=VAL.feas)
    bids = np.nonzero(OK)[0]
    m.note_own_offer(1, int(bids[3])); m.note_own_offer(2, int(bids[40]))
    for k in range(len(m.K)):
        S = -0.5 * ((m.UH[m.feas] - m.ubar(4, k)) / CFG.model.sigma_o) ** 2
        mx = S.max(0)
        exact = mx + np.log(np.exp(S - mx).sum(0))
        assert np.abs(exact - m._logZ_k(4, k)).max() < 0.03


def test_hysteresis_cap_keeps_full_reachable():
    assert select_mode(0.99, SAFE, 0.95, 0.4, 0.05) == FULL
    assert select_mode(0.96, SAFE, 0.95, 0.4, 0.05) != FULL      # needs 0.975


def test_reply_to_uses_the_providers_actual_anchor():
    from dataclasses import replace
    m = OpponentModel(DOM, replace(CFG.model, reply_to=True), 20, feas=VAL.feas)
    k = m.K.index(("tft", 0.35)); h = 120
    point_mass(m, h, k)
    bids = np.nonzero(OK)[0]
    m.note_own_offer(1, int(bids[0])); m.note_own_offer(2, int(bids[7])); m.note_own_offer(3, int(bids[9]))
    m.note_view(3, 2, 2)                     # provider never got offer 1: anchored on offer 2
    U = m.UH[bids, h]
    T = np.maximum(0.35, m.Umax[h] - np.maximum(0.0, U - m.UH[int(bids[7]), h]))
    assert np.array_equal(m.accept_prob(4, bids), (U >= T).astype(float))
    m2 = OpponentModel(DOM, CFG.model, 20, feas=VAL.feas)   # without reply-to: assumes offer 1
    point_mass(m2, h, k)
    for s, b in ((1, 0), (2, 7), (3, 9)):
        m2.note_own_offer(s, int(bids[b]))
    T2 = np.maximum(0.35, m2.Umax[h] - np.maximum(0.0, U - m2.UH[int(bids[0]), h]))
    assert np.array_equal(m2.accept_prob(4, bids), (U >= T2).astype(float))
