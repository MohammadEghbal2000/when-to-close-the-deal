"""Learned channel model: Baum-Welch against brute force and known parameters, and the
identities 'clean log == blind planner' and 'no bw assumption == unchanged agent'."""
import itertools
import json
from dataclasses import replace

import numpy as np
import pytest

import commneg.protocol as protocol
from commneg import deadline as DL
from commneg import ge_learn as GL
from commneg.config import ChannelCfg, SimCfg, with_
from commneg.dso import DSOAgent

T0 = np.array([[0.8, 0.2], [0.4, 0.6]])
E0 = np.array([[0.9, 0.07, 0.03], [0.2, 0.3, 0.5]])
PI0 = np.array([0.6, 0.4])
SEEDS = range(520600, 520606)                     # development range


def test_likelihood_matches_the_sum_over_all_state_paths():
    obs = np.array([0, 2, 2, 1, 0, 0, 2])
    brute = 0.0
    for path in itertools.product((0, 1), repeat=len(obs)):
        p = PI0[path[0]] * E0[path[0], obs[0]]
        for t in range(1, len(obs)):
            p *= T0[path[t - 1], path[t]] * E0[path[t], obs[t]]
        brute += p
    ll, gam, xi = GL._forward_backward(obs, T0, E0, PI0)
    assert ll == pytest.approx(np.log(brute), abs=1e-12)
    assert np.allclose(gam.sum(1), 1.0) and xi.sum() == pytest.approx(len(obs) - 1)


def test_a_log_without_misses_gives_the_clean_model():
    """Hand-traceable: nothing late or lost in the log -> on = 1 in both states, no loss."""
    prm = GL.learned_params(ChannelCfg(name="clean"), 520600, 50)
    assert prm["on"].tolist() == [1.0, 1.0] and prm["lost"].tolist() == [0.0, 0.0]
    assert np.array_equal(prm["T"], np.eye(2))


def sample(n, seed):
    rng = np.random.default_rng(seed)
    x, out = int(rng.random() < 0.5), []
    for _ in range(n):
        out.append(rng.choice(3, p=E0[x]))
        x = int(rng.random() < T0[x, 1])
    return np.array(out)


def test_baum_welch_recovers_known_parameters_and_never_lowers_the_likelihood():
    obs = sample(10_000, 1)
    T, E, ll = GL.baum_welch(obs)
    assert np.abs(T - T0).max() < 0.05 and np.abs(E - E0).max() < 0.03
    lls = [GL.baum_welch(obs[:2000], iters=k)[2] for k in (1, 2, 5, 20, 80)]
    assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:]))
    assert ll >= GL._forward_backward(obs, T0, E0, PI0)[0] - 1e-6     # at least as good as the truth


def test_fit_to_the_simulated_channel_is_close_to_its_true_model():
    ccfg = ChannelCfg(name="bursty", target_miss=0.3)
    true, fit = DL.ge_params(ccfg), GL.learned_params(ccfg, 520600, 5000)
    for k in ("T", "on", "late", "lost"):                 # sampling error of a 5,000-message log
        assert np.abs(fit[k] - true[k]).max() < 0.12, k
    assert fit["on"][0] > fit["on"][1]                    # state 0 is the good state


def run(cfg, seed):
    res, rows = protocol.run_negotiation(cfg, seed)
    return res["Jt"], json.dumps(rows, default=str)


def eu(assumed, cm, channel):
    return with_(SimCfg(), channel=channel,
                 agent=dict(policy="eu", method="EU", channel_model=cm, assumed_channel=assumed,
                            use_llm_proposer=False, hold_rule="tactic", deadline=8))


def test_clean_channel_identity_and_unchanged_agent_without_bw(monkeypatch):
    monkeypatch.setattr(protocol, "DSOAgent", GL.LearnedDSO)
    bursty = dict(name="bursty", target_miss=0.3)
    for seed in SEEDS:
        learned_clean = run(eu("bw300", "ge", dict(name="clean")), seed)
        learned_ge = run(eu("true", "ge", bursty), seed)
        monkeypatch.setattr(protocol, "DSOAgent", DSOAgent)
        assert learned_clean == run(eu("true", "blind", dict(name="clean")), seed)
        assert learned_ge == run(eu("true", "ge", bursty), seed)
        monkeypatch.setattr(protocol, "DSOAgent", GL.LearnedDSO)


def test_learned_agent_uses_the_fitted_model():
    cfg = eu("bw300", "ge", dict(name="bursty", target_miss=0.3))
    dom = protocol.get_domain(cfg.domain)
    agent = GL.LearnedDSO(dom, cfg, None, 400, 0, 520600)
    assert agent._ge is GL.learned_params(replace(cfg.channel), 520600, 300, None, False)
    assert agent.acfg.assumed_channel == "bw300"
