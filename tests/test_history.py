"""Opponent model with earlier emergencies: same aggregator, other messages and channel; no history
== unchanged agent; same prior in every arm; clean-channel identity; the model gets closer."""
import json

import numpy as np

import commneg.protocol as protocol
from commneg import history as HI
from commneg.config import SimCfg, with_
from commneg.dso import DSOAgent
from commneg.opponent_model import simplex_grid
from commneg.provider import Provider

SEEDS = range(520900, 520906)                     # development range
BURSTY = dict(name="bursty", target_miss=0.3)


def cfg(cm, channel, k):
    c = with_(SimCfg(), channel=channel,
              agent=dict(policy="eu", method="EU", channel_model=cm, use_llm_proposer=False,
                         hold_rule="tactic", deadline=8))
    return HI.with_history(c, k)


def run(c, seed, monkeypatch, agent=HI.HistoryDSO):
    monkeypatch.setattr(protocol, "DSOAgent", agent)
    res, rows = protocol.run_negotiation(c, seed)
    return res["Jt"], json.dumps(rows, default=str)


def test_past_provider_is_the_same_aggregator_with_other_messages():
    dom = protocol.get_domain(SimCfg().domain)
    P, _, _ = HI._past_world(1, None, [])
    args = (dom, SimCfg().provider, SimCfg().llm, 520900, 8, 400, 17 * 60 + 30)
    now, past = Provider(*args), P(*args)
    assert np.array_equal(now.w, past.w) and now.r == past.r
    assert [now.rng.random() for _ in range(5)] != [past.rng.random() for _ in range(5)]


def test_no_history_is_the_unchanged_agent(monkeypatch):
    for seed in SEEDS:
        assert run(cfg("ge", BURSTY, 0), seed, monkeypatch) == run(cfg("ge", BURSTY, 0), seed, monkeypatch, DSOAgent)


def test_same_prior_in_every_arm_and_clean_identity(monkeypatch):
    for seed in SEEDS:
        a = HI.history_logp(HI.reference_cfg(cfg("ge", BURSTY, 2)), seed, 2)
        b = HI.history_logp(HI.reference_cfg(cfg("blind", BURSTY, 2)), seed, 2)
        assert a is b                                   # one cached prior for both arms
        clean = dict(name="clean")
        assert run(cfg("ge", clean, 2), seed, monkeypatch) == run(cfg("blind", clean, 2), seed, monkeypatch)
    assert protocol.DSOAgent is HI.HistoryDSO           # the history run restored the classes


def test_history_moves_the_model_towards_the_true_weights():
    H = simplex_grid(SimCfg().model.weight_step)
    err = {0: [], 3: []}
    for seed in range(520900, 520940):
        w = np.random.default_rng([seed, 11]).dirichlet(np.ones(4))   # the provider's true weights
        for k in err:
            logp = HI.history_logp(HI.reference_cfg(cfg("blind", BURSTY, k)), seed, k) if k else np.zeros((len(H), 1))
            p = np.exp(logp - logp.max()).sum(1)
            err[k].append(np.abs(p / p.sum() @ H - w).sum())       # L1 error of the prior mean weights
    assert np.mean(err[3]) < np.mean(err[0]) - 0.05
