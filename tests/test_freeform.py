"""Free-form provider: plan invariance, cache lookups, and the identity
'free-form texts + perfect extractor == MockLLM with zero error rates'. No API calls."""
import json
import os

import pytest

import commneg.protocol as protocol
from commneg import freeform as FF
from commneg.config import SimCfg, with_, LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.llm import MockLLM
from commneg.llm_bank import ISSUE_WORDS, STRENGTH_WORDS, extraction_key, parse_result
from commneg.protocol import get_domain
from commneg.provider import Provider

DOM = get_domain(SimCfg().domain)
SEEDS = range(520500, 520508)                     # development range


def test_kth_message_content_does_not_depend_on_round_numbers():
    """The provider may skip rounds (accepts, acks); its k-th message must not change."""
    for seed in SEEDS:
        a = Provider(DOM, SimCfg().provider, SimCfg().llm, seed, 20, 400, 0)
        b = Provider(DOM, SimCfg().provider, SimCfg().llm, seed, 20, 400, 0)
        rounds_b = [1, 2, 4, 5, 7, 8, 9, 12, 13, 15, 16, 19]
        seq_a = [a._make_utterance(t) for t in range(1, 13)]
        seq_b = [b._make_utterance(t) for t in rounds_b]
        key = lambda u: (FF.kind_of(u), tuple(u["fact"]) if u["fact"] else None, u["strength"])
        assert [key(u) for u in seq_a] == [key(u) for u in seq_b] == FF.message_plan(seed, 12, DOM)


def make_cache(d, seeds, max_k=12):
    """Fake free-form texts and a perfect extractor for them."""
    os.makedirs(d, exist_ok=True)
    texts, ext = [], []
    for s in seeds:
        for k, (kind, fact, st) in enumerate(FF.message_plan(s, max_k, DOM), start=1):
            t = f"free-form text {s}:{k}"
            texts.append(dict(key=f"{s}:{k}", seed=s, k=k, kind=kind, fact=list(fact) if fact else None,
                              strength=st, text=t))
            for c in FF.contexts(kind, fact):
                cue = fact if (kind == "hint" or c.startswith("earlier")) else None
                raw = dict(issue=ISSUE_WORDS[cue[1]] if cue else "none", relation=cue[0] if cue else "none",
                           strength=STRENGTH_WORDS[st] if kind == "hint" else ("medium" if cue else "none"),
                           refers_back=kind == "backref")
                ext.append(dict(key=extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, c, t), context=c, text=t,
                                result=parse_result(raw)))
    for name, rows in ((FF.TEXTS, texts), (FF.FF_EXTRACTIONS, ext)):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = str(tmp_path / "bank")
    make_cache(d, SEEDS)
    monkeypatch.setattr(FF.FreeformProvider, "bank_dir", d)
    return d


def test_provider_uses_the_text_and_raises_when_missing(cache):
    p = FF.FreeformProvider(DOM, SimCfg().provider, SimCfg().llm, 520500, 20, 400, 0)
    assert all(p.make_utterance(t)["text"] == f"free-form text 520500:{t}" for t in range(1, 13))
    with pytest.raises(KeyError):
        p.make_utterance(13)                     # only 12 messages were generated


@pytest.mark.parametrize("channel", [dict(name="clean"), dict(name="bursty", target_miss=0.3)])
def test_perfect_freeform_extractor_matches_errorless_mock(cache, monkeypatch, channel):
    base = with_(SimCfg(), channel=channel, llm=dict(p_misread=0.0, p_gap_hallucination=0.0),
                 agent=dict(policy="eu", method="EU", use_llm_proposer=False, hold_rule="tactic", deadline=12))
    for seed in SEEDS:
        rm, rows_m = protocol.run_negotiation(base, seed, llm=MockLLM(base.llm, seed))
        monkeypatch.setattr(protocol, "Provider", FF.FreeformProvider)
        rf, rows_f = protocol.run_negotiation(base, seed, llm=FF.FreeformLLM(base.llm, seed, bank_dir=cache))
        monkeypatch.setattr(protocol, "Provider", Provider)
        assert rm["Jt"] == rf["Jt"]
        assert json.dumps(rows_m, default=str) == json.dumps(rows_f, default=str)
