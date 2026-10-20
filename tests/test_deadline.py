"""Direction A: channel filter and expected-utility closing rule."""
import itertools
import numpy as np
import pytest

from commneg.config import SimCfg, ChannelCfg, with_
from commneg.domain import Domain
from commneg.validator import Validator
from commneg.opponent_model import OpponentModel
from commneg.dso import pareto_bids
from commneg import deadline as DL
from commneg.protocol import run_negotiation

CFG = SimCfg()
PRM = DL.ge_params(ChannelCfg(name="bursty", target_miss=0.30))


def test_ge_params_reproduce_the_target_miss_rate():
    for miss in (0.15, 0.30):
        prm = DL.ge_params(ChannelCfg(name="bursty", target_miss=miss))
        assert prm["pi"] @ (1 - prm["on"]) == pytest.approx(miss, abs=1e-12)
    prm = DL.ge_params(ChannelCfg(name="indep", target_miss=0.30))
    assert 1 - prm["on"][0] == pytest.approx(0.30, abs=1e-12)


def brute_force_belief(prm, obs):
    lik = {"on": prm["on"], "late": prm["late"], "lost": prm["lost"], "notyet": 1 - prm["on"]}
    post = np.zeros(2)
    for xs in itertools.product((0, 1), repeat=len(obs)):
        w = prm["pi"][xs[0]]
        for i, (x, o) in enumerate(zip(xs, obs)):
            if i:
                w *= prm["T"][xs[i - 1], x]
            w *= lik[o][x]
        post[xs[-1]] += w
    return post / post.sum()


def test_filter_matches_brute_force_enumeration():
    rng = np.random.default_rng(0)
    f = DL.GEFilter(PRM)
    for _ in range(40):
        n = int(rng.integers(1, 8))
        obs = list(rng.choice(["on", "late", "lost"], size=n - 1)) + [str(rng.choice(["on", "notyet"]))]
        assert f.belief(obs) == pytest.approx(brute_force_belief(PRM, obs), abs=1e-9)


def test_filter_observations_from_arrival_record():
    # seq1 on time, seq2 late (arrived in round 3), seq3 lost, seq4 on time, seq5 not yet
    obs = DL.GEFilter.observations(5, {1: 1, 2: 3, 4: 4})
    assert obs == ["on", "late", "lost", "on", "notyet"]


def test_plan_values_hand_example():
    """D=3, t=1, one-state channel on=0.8, lost=0.2. Two candidates.
    Hand computation: R3=0.8, R2=0.96; W2=max(0, 0.8*1.0*0.8*0.6, 0.8*0.5*0.8*0.9)=0.384;
    Q(c0)=0.16*0.96*0.9+0.84*0.384=0.4608, Q(c1)=0.72*0.96*0.6+0.28*0.384=0.52224."""
    T, on, late, lost = np.eye(2), np.full(2, 0.8), np.zeros(2), np.full(2, 0.2)
    P = np.array([[0.2, 0.9],      # provider decides in round 2 (we send in round 1)
                  [0.5, 1.0]])     # provider decides in round 3 (we send in round 2)
    U = np.array([0.9, 0.6])
    Q, cont, RD = DL.plan_values(1, 3, P, U, T, on, late, lost, np.array([1.0, 0.0]))
    assert Q == pytest.approx([0.4608, 0.52224], abs=1e-12)
    assert cont == pytest.approx(0.384, abs=1e-12)
    assert RD == pytest.approx(0.96, abs=1e-12)


def simulate_always_attempt(prm, beta, t, D, p_acc, U, n, rng):
    """Monte Carlo of the protocol mechanics for 'send the same bid every round'."""
    T = prm["T"]
    wins = 0
    for _ in range(n):
        x = int(rng.random() < beta[1])
        s = t
        while s <= D - 1:
            if rng.random() < prm["on"][x] and rng.random() < p_acc:
                # provider accepts in s+1 and re-sends until the DSO has it (by round D)
                ok = False
                y = int(rng.random() < T[x, 1])
                for j in range(s + 1, D + 1):
                    u = rng.random()
                    if u < prm["on"][y] or (j < D and u < prm["on"][y] + prm["late"][y]):
                        ok = True
                        break
                    y = int(rng.random() < T[y, 1])
                wins += ok
                break
            x = int(rng.random() < T[x, 1])
            s += 1
    return U * wins / n


def test_plan_values_matches_monte_carlo_of_the_protocol():
    rng = np.random.default_rng(1)
    t, D, p_acc, U = 2, 8, 0.7, 1.0
    beta = np.array([0.6, 0.4])
    P = np.full((D - t, 1), p_acc)
    Q, cont, _ = DL.plan_values(t, D, P, np.array([U]), PRM["T"], PRM["on"], PRM["late"],
                                PRM["lost"], beta)
    mc = simulate_always_attempt(PRM, beta, t, D, p_acc, U, 60000, rng)
    assert Q[0] == pytest.approx(mc, abs=3 * np.sqrt(mc * (1 - mc) / 60000) + 1e-3)


def test_clairvoyant_equals_planner_on_a_perfect_channel():
    rng = np.random.default_rng(2)
    t, D = 3, 10
    P = rng.random((D - t, 6)); U = rng.random(6)
    Q1, c1, R1 = DL.plan_values(t, D, P, U, np.eye(2), np.ones(2), np.zeros(2), np.zeros(2),
                                np.array([1.0, 0.0]))
    ones = {s: 1.0 for s in range(t, D + 1)}
    zeros = {s: 0.0 for s in range(t, D + 1)}
    Q2, c2, R2 = DL.plan_values_realized(t, D, P, U, ones, ones, zeros)
    assert Q1 == pytest.approx(Q2, abs=1e-12) and c1 == pytest.approx(c2) and R1 == R2 == 1.0


def test_accept_prob_rounds_equals_direct_computation():
    dom = Domain(CFG.domain)
    val = Validator(dom, 400, 17 * 60 + 30)
    bids = pareto_bids(dom, val.feas & (dom.Uop >= 0.55))
    for seed in range(4):
        m = OpponentModel(dom, CFG.model, 20, feas=val.feas)
        m.logp = np.random.default_rng(seed).normal(size=m.logp.shape) * 2
        if seed % 2:
            m.note_own_offer(1, int(bids[2])); m.note_own_offer(2, int(bids[30]))
        rounds = np.arange(2, 21)
        fast = m.accept_prob_rounds(rounds, bids)
        direct = np.stack([m.accept_prob(int(s), bids) for s in rounds])
        assert np.abs(fast - direct).max() < 1e-12


@pytest.mark.parametrize("tactic", ["boulware", "linear", "conceder", "tft"])
def test_filter_arm_is_identical_to_blind_arm_on_a_clean_channel(tactic):
    base = with_(CFG, provider=dict(tactic=tactic),
                 agent=dict(policy="eu", method="EU", deadline=8, use_llm_proposer=False))
    for seed in range(3):
        a, _ = run_negotiation(with_(base, agent=dict(channel_model="blind")), 510_000 + seed)
        b, _ = run_negotiation(with_(base, agent=dict(channel_model="ge")), 510_000 + seed)
        assert (a["Jt"], a["rounds"], a["bid"]) == (b["Jt"], b["rounds"], b["bid"])
