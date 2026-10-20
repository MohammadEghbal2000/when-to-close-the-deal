"""LLM roles behind one interface (Proposal v2, Sec. 5.5).

MockLLM is a deterministic stand-in for development and dry pilots. Its error
rates are parameters, NOT measurements. In particular p_gap_hallucination
directly creates mechanism (c); any pilot result that depends on it says
nothing about real LLMs. Replace MockLLM with a real backend (same methods,
temperature 0, response cache) before the real go/no-go pilot.
"""
import hashlib
import json
import numpy as np


def _key(*parts):
    h = hashlib.sha256(json.dumps(parts, default=str).encode()).digest()
    return int.from_bytes(h[:8], "little")


class MockLLM:
    def __init__(self, lcfg, seed):
        self.cfg, self.seed = lcfg, seed
        self.calls = {"extract": 0, "propose": 0, "write": 0}

    def _rng(self, *parts):
        return np.random.default_rng(_key(self.seed, *parts))

    # ---- role 1: cue extractor ----
    def extract(self, msg_seq, utter, received_seqs):
        """Return dict(cue=(rel, issue, strength) or None, refers_back=bool, hallucinated=bool)."""
        self.calls["extract"] += 1
        rng = self._rng("extract", msg_seq, sorted(received_seqs))
        u = rng.random(4)
        if utter.get("ref") is not None:
            if utter["ref"] in received_seqs:          # referent available: repetition, no new cue
                return dict(cue=None, refers_back=True, hallucinated=False)
            if u[0] < self.cfg.p_gap_hallucination:    # referent lost: guess
                rel = ("top", "flex")[int(u[1] < 0.5)]
                return dict(cue=(rel, int(u[2] * 4), self.cfg.halluc_strength), refers_back=True,
                            hallucinated=True)
            return dict(cue=None, refers_back=True, hallucinated=False)
        if utter.get("hint") is None:
            return dict(cue=None, refers_back=False, hallucinated=False)
        rel, k = utter["hint"]
        if u[0] < self.cfg.p_misread:
            k = [j for j in range(4) if j != k][int(u[1] * 3)]
        return dict(cue=(rel, k, utter["strength"]), refers_back=False, hallucinated=False)

    # ---- role 2: offer proposer (full mode) ----
    def propose(self, t, dom, cand, score):
        """cand: allowed flat indices; score: preference over cand (higher = better plan).
        The mock follows the plan with rank noise and occasional invalid output."""
        self.calls["propose"] += 1
        rng = self._rng("propose", t, int(cand.sum()), round(float(np.sum(score)), 4))
        u = rng.random(4)
        if u[0] < self.cfg.p_unparseable:
            return None
        order = cand[np.argsort(-np.asarray(score), kind="stable")]
        rank = 0
        if u[1] < self.cfg.p_proposal_noise:
            rank = min(len(order) - 1, 1 + int(u[2] * 4))
        phys = list(dom.phys[order[rank]])
        if u[3] < self.cfg.p_invalid:
            j = int(rng.integers(3))
            if j == 0:
                phys[3] += 150          # compensation over cap / out of grid
            elif j == 1:
                phys[1] -= 20           # earlier than allowed start, off-grid
            else:
                phys[0] += 120          # above capacity
        return tuple(phys)

    # ---- role 3: utterance writer ----
    def write(self, t, mode):
        self.calls["write"] += 1
        rng = self._rng("write", t, mode)
        return int(rng.integers(*self.cfg.utter_bytes))
