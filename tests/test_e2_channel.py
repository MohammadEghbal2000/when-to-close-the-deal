"""E2 tests: narrow link (k packets per message) and delay-only channel in the channel model,
the filter and the planner. Hand examples, Monte Carlo against Channel.transmit, brute force
for the delay recursions, and clean-channel identities."""
import numpy as np
import pytest

from commneg.channel import Channel, ON_TIME, LATE, LOST
from commneg.config import SimCfg, ChannelCfg, with_
from commneg import deadline as DL
from commneg.protocol import run_negotiation

SEEDS = range(520100, 520112)                     # development range


def mc_status(cfg, n_bytes, n_seeds, rounds=range(1, 6)):
    """Empirical P(on time / late by d / lost) per channel state, from Channel.transmit."""
    counts = {0: {}, 1: {}}
    for seed in range(n_seeds):
        ch = Channel(cfg, seed, 8)
        for t in rounds:
            st, late, _ = ch.transmit(0, t, n_bytes)
            key = "lost" if st == LOST else late
            c = counts[int(ch.state[t])]
            c[key] = c.get(key, 0) + 1
    return {x: {k: v / sum(c.values()) for k, v in c.items()} for x, c in counts.items() if c}


# ---- E2a: narrow link ----
def test_k_pmf_hand_example():
    """Offers of 250..699 + 32 bytes on a 200-byte payload: 282..400 -> 2 packets (119 sizes),
    401..600 -> 3 (200), 601..731 -> 4 (131)."""
    ccfg = ChannelCfg(name="bursty", link="narrow")
    assert DL.k_pmf(ccfg, range(282, 732)) == {2: 119 / 450, 3: 200 / 450, 4: 131 / 450}
    assert DL.k_pmf(ccfg, [64]) == {1: 1.0}
    assert DL.k_pmf(ChannelCfg(name="bursty"), range(282, 732)) == {1: 1.0}     # wide link


def test_k_packets_hand_example():
    """indep 30%: one packet on time w.p. 0.7, so two packets are both on time w.p. 0.49."""
    ccfg = ChannelCfg(name="indep", target_miss=0.30, link="narrow")
    one, two = DL.ge_params(ccfg), DL.ge_params(ccfg, {2: 1.0})
    assert two["on"] == pytest.approx(0.49, abs=1e-12)
    assert two["lost"] == pytest.approx(1 - (1 - one["lost"]) ** 2, abs=1e-12)
    assert two["on"] + two["late"] + two["lost"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name,n_bytes,k", [("indep", 500, 3), ("bursty", 300, 2)])
def test_k_packet_model_matches_channel_monte_carlo(name, n_bytes, k):
    ccfg = ChannelCfg(name=name, target_miss=0.30, link="narrow")
    prm = DL.ge_params(ccfg, {k: 1.0})
    emp = mc_status(ccfg, n_bytes, 3000)
    for x, freq in emp.items():
        assert freq.get(0, 0) == pytest.approx(prm["on"][x], abs=0.03)
        assert freq.get(1, 0) == pytest.approx(prm["late"][x], abs=0.03)
        assert freq.get("lost", 0) == pytest.approx(prm["lost"][x], abs=0.03)


def test_gek_equals_ge_on_wide_link_and_blind_on_clean_narrow():
    base = with_(SimCfg(), agent=dict(policy="eu", method="EU", use_llm_proposer=False,
                                      hold_rule="tactic", deadline=8))
    wide = with_(base, channel=dict(name="bursty", target_miss=0.3))
    clean_narrow = with_(base, channel=dict(name="clean", link="narrow"))
    for seed in SEEDS:
        a, _ = run_negotiation(with_(wide, agent=dict(channel_model="ge")), seed)
        b, _ = run_negotiation(with_(wide, agent=dict(channel_model="gek")), seed)
        assert a["Jt"] == b["Jt"]
        c, _ = run_negotiation(with_(clean_narrow, agent=dict(channel_model="blind")), seed)
        d, _ = run_negotiation(with_(clean_narrow, agent=dict(channel_model="gek")), seed)
        assert c["Jt"] == d["Jt"]


# ---- E2b: delay-only channel ----
def test_delay_model_matches_channel_monte_carlo():
    ccfg = ChannelCfg(name="delay", delay_frac=0.3, delay_max_rounds=2)
    prm = DL.ge_params(ccfg)
    freq = mc_status(ccfg, 400, 4000)[0]
    assert freq.get(0, 0) == pytest.approx(prm["on"][0], abs=0.02)
    assert freq.get(1, 0) == pytest.approx(prm["late"][0, 0], abs=0.02)
    assert freq.get(2, 0) == pytest.approx(prm["late"][0, 1], abs=0.02)
    assert "lost" not in freq


def test_delay_recursions_match_brute_force():
    """Independent rounds (T = I): R[j] = 1 - prod_i P(message i not processed by D)."""
    on, lost = np.full(2, 0.6), np.full(2, 0.1)
    late = np.tile([0.2, 0.1], (2, 1))                # late by 1 round 0.2, by 2 rounds 0.1
    T, D = np.eye(2), 6
    by = lambda gap: on + late[:, :max(gap, 0)].sum(1)   # arrives within `gap` rounds of sending
    R = DL._return_probs(D, 1, T, on, late, lost)
    for j in range(1, D + 1):
        brute = 1 - np.prod([1 - by(D - i) for i in range(j, D + 1)], axis=0)
        assert R[j] == pytest.approx(brute, abs=1e-12)
    for t in range(1, D):
        brute = 1 - np.prod([1 - by(D - j - 1) for j in range(t, D)], axis=0)
        assert DL._accept_reach_probs(D, t, T, on, late, lost) == pytest.approx(brute, abs=1e-12)


def test_filter_observations_and_likelihoods_with_delays():
    # seq1 on time, seq2 and seq3 two rounds late, seq4 missing but may still come, seq5 not yet
    obs = DL.GEFilter.observations(5, {1: 1, 2: 4, 3: 5}, L=2)
    assert obs == ["on", ("late", 2), ("late", 2), ("wait", 1), "notyet"]
    assert DL.GEFilter.observations(5, {1: 1, 2: 3, 4: 4}) == ["on", "late", "lost", "on", "notyet"]
    prm = dict(T=np.eye(2), pi=np.array([0.5, 0.5]), on=np.array([0.7, 0.2]),
               late=np.array([[0.2, 0.05], [0.3, 0.1]]), lost=np.array([0.05, 0.4]))
    f = DL.GEFilter(prm)
    assert f._lik(("late", 2)) == pytest.approx([0.05, 0.1])
    assert f._lik(("wait", 1)) == pytest.approx([0.05 + 0.05, 0.4 + 0.1])
    b = f.belief(["on", ("late", 2)])                  # hand: 0.5*0.7*0.05 vs 0.5*0.2*0.1
    assert b == pytest.approx(np.array([0.035, 0.02]) / 0.055)


def test_zero_delay_channel_equals_blind():
    base = with_(SimCfg(), channel=dict(name="delay", delay_frac=0.0),
                 agent=dict(policy="eu", method="EU", use_llm_proposer=False,
                            hold_rule="tactic", deadline=8))
    for seed in SEEDS:
        a, _ = run_negotiation(with_(base, agent=dict(channel_model="blind")), seed)
        b, _ = run_negotiation(with_(base, agent=dict(channel_model="ge")), seed)
        assert a["Jt"] == b["Jt"]
