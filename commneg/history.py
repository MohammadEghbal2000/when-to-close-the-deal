"""Stronger opponent model: the operator has negotiated with the same aggregator before.

Before the negotiation, the operator plays k earlier emergencies with the same aggregator: same
weights, reservation, tactic and capacity, but other messages (utterance stream) and another
channel realization. Its opponent model keeps the posterior from one emergency to the next, and
the current negotiation starts from the posterior after the k-th. The earlier emergencies are
always played by the channel-blind planner, so every arm of a comparison starts from the same
prior and differs only in its own decisions.

Use: arm "HIST<k>-<cm>" in scripts/run_ext.py = EU-<cm> with k earlier emergencies.
"""
from dataclasses import replace
from functools import lru_cache

import numpy as np

from . import protocol
from .channel import Channel
from .ext_cfg import plain, with_ext
from .llm_proposer import ProposerDSO
from .provider import Provider


def with_history(cfg, k):
    return with_ext(cfg, history=k)


def _episode_seed(seed, stream, ep):
    return int(np.random.default_rng([seed, stream, ep]).integers(2 ** 31))


def _past_world(ep, prior, out):
    """Provider, channel and agent classes for earlier emergency ep."""

    class PastProvider(Provider):
        def __init__(self, dom, pcfg, lcfg, seed, *args):
            super().__init__(dom, pcfg, lcfg, seed, *args)               # same weights and reservation
            self.rng = np.random.default_rng([seed, 12, 1_000 + ep])     # other messages
            self.seed = _episode_seed(seed, 9_102, ep)                   # other bank texts

    def past_channel(ccfg, seed, horizon):
        if ccfg.name not in ("clean", "bursty", "indep", "delay"):
            raise NotImplementedError(f"history on channel '{ccfg.name}'")
        return Channel(ccfg, _episode_seed(seed, 9_103, ep), horizon)

    class PastAgent(ProposerDSO):
        def __init__(self, *args):
            super().__init__(*args)
            if prior is not None:
                self.model.logp = prior.copy()
            out.append(self)

    return PastProvider, past_channel, PastAgent


@lru_cache(maxsize=256)
def history_logp(cfg, seed, k):
    """Opponent-model log posterior after k earlier emergencies (cfg: the reference arm)."""
    prior = None
    saved = protocol.Provider, protocol.Channel, protocol.DSOAgent
    try:
        for ep in range(1, k + 1):
            out = []
            protocol.Provider, protocol.Channel, protocol.DSOAgent = _past_world(ep, prior, out)
            protocol.run_negotiation(cfg, seed, keep_rows=False)
            prior = out[0].model.logp.copy()
    finally:
        protocol.Provider, protocol.Channel, protocol.DSOAgent = saved
    return prior


def reference_cfg(cfg):
    """The arm that plays the earlier emergencies: the blind planner, nothing else changed."""
    return replace(cfg, agent=replace(plain(cfg.agent), channel_model="blind", assumed_channel="true",
                                      use_llm_proposer=False))


class HistoryDSO(ProposerDSO):
    """Agent that starts from the posterior of k earlier emergencies (agent.history = k)."""

    def __init__(self, dom, cfg, llm, capacity, earliest_start, seed):
        super().__init__(dom, cfg, llm, capacity, earliest_start, seed)
        k = getattr(cfg.agent, "history", 0)
        if k:
            self.model.logp = history_logp(reference_cfg(cfg), seed, k).copy()
