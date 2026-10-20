"""Every hand-traceable worked example in Proposal v2 is a unit test.
If a test fails, either the code or the proposal is wrong; both must agree."""
import math
import numpy as np
import pytest

from commneg.config import SimCfg, ChannelCfg, ModelCfg, with_
from commneg.domain import Domain
from commneg.channel import Channel, calibrate, n_attempts_in_budget, LOST, LATE, ON_TIME
from commneg.opponent_model import simplex_grid, c_model_from, OpponentModel
from commneg.gate import evidence, gate_P, select_mode, SAFE, SHRINK, FULL
from commneg.validator import Validator
from commneg.protocol import run_negotiation

DOM = Domain(SimCfg().domain)


# ---------- Sec. 4.2: bid grid and operator cost ----------
def test_bid_count():
    assert DOM.N == 10 * 7 * 7 * 17 == 8330


def test_operator_cost_table():
    a = DOM.details((300, 18 * 60, 90, 400))
    assert a["delivered"] == pytest.approx(0.45)
    assert a["paid"] == pytest.approx(180)
    assert a["shortfall"] == pytest.approx(0.35)
    assert a["J"] == pytest.approx(1930)
    assert a["Uop"] == pytest.approx(0.5175)          # v2 prints 0.52
    b = DOM.details((400, 18 * 60, 120, 600))
    assert b["J"] == pytest.approx(480) and b["Uop"] == pytest.approx(0.88)
    assert DOM.J0 == pytest.approx(4000)


# ---------- Sec. 4.5: channel examples ----------
def test_example1_arq_turns_loss_into_delay():
    cfg = ChannelCfg(name="indep", target_miss=0.15 ** 2)
    assert n_attempts_in_budget(cfg) == 2
    assert calibrate(cfg)["p_ind"] == pytest.approx(0.15)
    st = [Channel(cfg, s, 30).transmit(0, t, 100)[0] for s in range(400) for t in range(1, 26)]
    miss = np.mean([x != ON_TIME for x in st]); lost = np.mean([x == LOST for x in st])
    assert miss == pytest.approx(0.0225, abs=0.004)
    assert lost == pytest.approx(0.15 ** 3, abs=0.0015)


def test_example2_burst_state():
    p_gb, p_bg = 0.05, 0.30
    pib = p_gb / (p_gb + p_bg)
    assert pib == pytest.approx(0.143, abs=1e-3)
    assert (1 - pib) * 0.01 + pib * 0.80 == pytest.approx(0.123, abs=1e-3)
    assert 1 / p_bg == pytest.approx(3.33, abs=0.01)
    # three misses in a row: v2's approximation
    assert pib * 0.70 ** 2 * 0.80 ** 3 == pytest.approx(0.036, abs=1e-3)


def test_example3_arq_repairs_random_loss_not_outages():
    assert 0.123 ** 3 == pytest.approx(0.0019, abs=1e-4)
    assert 0.143 * 0.80 ** 3 == pytest.approx(0.073, abs=1e-3)


def _frag_miss(name, target):
    cfg = ChannelCfg(name=name, target_miss=target, link="narrow", retries=0, budget_ms=1e9)
    out = [Channel(cfg, s, 60).transmit(0, t, 600)[0] for s in range(600) for t in range(1, 50)]
    return np.mean([x == LOST for x in out]), cfg


def test_example4_fragmentation():
    # without retransmission, mean packet loss 12.3%, k = 3 packets
    target = (1 - 0.05 / 0.35) * 0.01 + (0.05 / 0.35) * 0.80
    ind, cfg = _frag_miss("indep", target)
    assert ind == pytest.approx(1 - (1 - target) ** 3, abs=0.01)     # v2: 32.5%
    bur, cfg = _frag_miss("bursty", target)
    assert calibrate(cfg)["p_gb"] == pytest.approx(0.05, abs=1e-6)
    assert bur == pytest.approx(0.167, abs=0.015)                      # v2: 16.7%


# ---------- Sec. 4.6: mini trace ----------
def test_mini_trace_evidence():
    rho, A, g = evidence(5, [1, 2], 6, new_refers_back=False)
    assert (rho, A, g) == (pytest.approx(0.4), 3, 0)
    rho, A, g = evidence(6, [1, 2, 4, 6], 6, new_refers_back=True)
    assert (rho, A, g) == (pytest.approx(4 / 6), 0, 1)


# ---------- Sec. 5.1-5.2 ----------
def test_hypothesis_count():
    assert len(simplex_grid(0.1)) == math.comb(13, 3) == 286
    assert len(simplex_grid(0.05)) == math.comb(23, 3) == 1771


def test_c_model_example():
    H = np.array([[.40, .30, .20, .10], [.35, .35, .20, .10],
                  [.10, .20, .30, .40], [.25, .25, .25, .25]])
    p = np.array([.5, .3, .15, .05])
    c, w_hat = c_model_from(H, p, 0.2)
    assert w_hat == pytest.approx([.3325, .2975, .2175, .1525])
    assert c == pytest.approx(0.80)


def test_lost_self_correction_odds():
    odds = 1 / 1 * (1 / 3)              # one wrong medium cue, LR 3
    assert odds / (1 + odds) == pytest.approx(0.25)     # P(true h1) = 0.25 -> 0.75 on h2
    odds *= 3 * 3
    assert odds == pytest.approx(3.0)


def test_feasible_but_harmful_offer():
    w, w_hat = np.array([.1, .2, .1, .6]), np.array([.1, .6, .1, .2])
    safe, full = np.array([.5, .5, .5, .6]), np.array([.5, .9, .5, .3])
    assert safe @ w_hat == pytest.approx(0.52) and safe @ w == pytest.approx(0.56)
    assert full @ w_hat == pytest.approx(0.70) and full @ w == pytest.approx(0.46)


# ---------- Sec. 5.3-5.4: gate on the mini trace ----------
def test_gate_example():
    th = (-0.5, 1.0, 2.0, 0.8, 0.6)
    assert gate_P(th, 0.8, 1.0, 0, 0) == pytest.approx(0.947, abs=1e-3)
    assert gate_P(th, 0.8, 0.40, 3, 0) == pytest.approx(0.329, abs=1e-3)
    c6 = gate_P(th, 0.8, 0.67, 0, 1)
    assert c6 == pytest.approx(0.835, abs=1e-3)
    assert select_mode(0.947, SAFE, 0.8, 0.4, 0.05) == FULL
    assert select_mode(0.329, FULL, 0.8, 0.4, 0.05) == SAFE
    assert select_mode(c6, SAFE, 0.8, 0.4, 0.05) == SHRINK       # hysteresis


def test_hysteresis_no_flapping():
    assert select_mode(0.79, FULL, 0.8, 0.4, 0.05) == FULL       # inside the margin
    assert select_mode(0.74, FULL, 0.8, 0.4, 0.05) == SHRINK
    assert select_mode(0.81, SHRINK, 0.8, 0.4, 0.05) == SHRINK


# ---------- Sec. 5.5: validator repair example ----------
def test_validator_repair_example():
    v = Validator(DOM, capacity=500, earliest_start=17 * 60 + 35)
    bad = (300, 17 * 60 + 30, 60, 1100)
    assert set(v.violations(bad, 0.5, 1.0)) >= {"cap", "notice", "off_grid"}
    i, info = v.check(bad, np.nonzero(v.feas)[0], 0.5, 1.0, fallback=0)
    q, s, d, c = DOM.phys[i]
    assert (q, s, d, c) == (300, 17 * 60 + 45, 60, 1000)


# ---------- engine correctness: a well-specified Bayesian model is calibrated ----------
def test_well_specified_model_is_calibrated():
    """Sample h from the prior, generate offers and cues from the model's OWN normalised
    likelihoods; then P(E_t) must match mean C_model. This checks the posterior code."""
    mcfg = ModelCfg(cue_form="categorical", offer_norm=True, concession="fixed")
    rng = np.random.default_rng(0)
    cs, es = [], []
    for _ in range(600):
        m = OpponentModel(DOM, mcfg, 20)
        h = m.H[rng.integers(len(m.H))]
        hi = int(np.argmin(np.abs(m.H - h).sum(1)))
        for tau in range(1, 4):
            S = -0.5 * ((m.UH[:, hi] - m.ubar(tau)) / mcfg.sigma_o) ** 2
            S[~m.feas] = -np.inf
            p = np.exp(S - S.max()); p /= p.sum()
            m.update_offer(int(rng.choice(DOM.N, p=p)), tau)
        for _ in range(2):
            rel = ("top", "flex")[rng.integers(2)]
            ell = mcfg.cue_ell[1]
            from commneg.opponent_model import cue_predicate
            truth = [k for k in range(4) if cue_predicate(m.H[[hi]], rel, k)[0]]
            if len(truth) != 1:
                continue
            k = truth[0] if rng.random() < ell else int(rng.choice([j for j in range(4) if j != truth[0]]))
            m.update_cue(rel, k, 1)
        c, w_hat = m.c_model()
        cs.append(c); es.append(np.abs(h - w_hat).sum() <= 0.2)
    gap = np.mean(cs) - np.mean(es)
    assert abs(gap) < 0.05, gap


# ---------- protocol ----------
def test_clean_channel_commits_consistently():
    cfg = SimCfg()
    for s in range(30):
        r, _ = run_negotiation(cfg, s)
        assert r["conflict"] == 0
        if r["in_doubt"]:                       # only possible when the deadline cuts the ack
            assert r["rounds"] == cfg.agent.deadline


def test_common_random_numbers_across_methods():
    cfg = with_(SimCfg(), channel=dict(name="bursty", target_miss=0.15))
    a, ra = run_negotiation(with_(cfg, agent=dict(method="B0")), 4)
    b, rb = run_negotiation(with_(cfg, agent=dict(method="B1")), 4)
    assert a["w_true"] == b["w_true"]
    ch1, ch2 = Channel(cfg.channel, 4, 20), Channel(cfg.channel, 4, 20)
    assert (ch1.state == ch2.state).all()
    assert ch1.transmit(0, 3, 100) == ch2.transmit(0, 3, 100)


def test_channel_matching_wide_link():
    for target in (0.05, 0.15):
        rates = {}
        for name in ("indep", "bursty"):
            cfg = ChannelCfg(name=name, target_miss=target)
            st = [Channel(cfg, s, 40).transmit(0, t, 100)[0] for s in range(500) for t in range(1, 30)]
            rates[name] = np.mean([x != ON_TIME for x in st])
        assert rates["indep"] == pytest.approx(target, abs=0.012)
        assert rates["bursty"] == pytest.approx(target, abs=0.02)
