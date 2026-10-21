"""E1 tests: BankLLM cache lookup, deterministic bank picks, and the identity
'bank texts + perfect extractor == MockLLM with zero error rates'. No API calls."""
import json
import os
import sys

import numpy as np
import pytest

from commneg import provider as provider_mod
from commneg.config import SimCfg, with_, LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.llm import MockLLM
from commneg.llm_bank import (BankLLM, RELATIONS, ISSUE_WORDS, STRENGTH_WORDS, UTTERANCES,
                              EXTRACTIONS, extraction_key, fact_sentence, load_bank,
                              pick_utterance, parse_result)
from commneg.protocol import run_negotiation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from extract_bank import jobs                     # noqa: E402
from report_extractor import report               # noqa: E402

SEEDS = range(520000, 520012)                     # development range


def _ext(ctx, text, issue, rel, st, rb):
    raw = dict(issue=ISSUE_WORDS[issue] if issue is not None else "none",
               relation=rel or "none", strength=STRENGTH_WORDS[st] if st is not None else "none",
               refers_back=rb)
    return dict(key=extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, ctx, text), model=LLM_MODEL_ID,
                prompt_version=LLM_PROMPT_VERSION, context=ctx, text=text, raw=raw,
                result=parse_result(raw))


def make_bank(d, n=2, n_back=3, gap_cue=False):
    """Fake bank with a perfect extractor. gap_cue=True: the extractor guesses
    ('top', quantity, medium) whenever a back-reference's referent is missing."""
    utt, ext = [], []
    for rel in RELATIONS:
        for k in range(4):
            for s in range(3):
                for j in range(n):
                    t = f"hint {rel} {k} {s} #{j}"
                    utt.append(dict(id=f"h-{rel}-{k}-{s}-{j:02d}", kind="hint", fact=[rel, k], strength=s, text=t))
                    ext.append(_ext("none", t, k, rel, s, False))
    for j in range(n_back):
        t = f"as I said before #{j}"
        utt.append(dict(id=f"b-{j:02d}", kind="backref", fact=None, strength=None, text=t))
        ext.append(_ext("missing", t, 0 if gap_cue else None, "top" if gap_cue else None,
                        1 if gap_cue else None, True))
        ext.append(_ext("bare", t, None, None, None, True))
        for rel in RELATIONS:
            for k in range(4):
                ext.append(_ext("earlier: " + fact_sentence((rel, k)), t, k, rel, 1, True))
    for j in range(n):
        t = f"new offer #{j}"
        utt.append(dict(id=f"n-{j:02d}", kind="neutral", fact=None, strength=None, text=t))
        ext.append(_ext("none", t, None, None, None, False))
    os.makedirs(d, exist_ok=True)
    for name, rows in ((UTTERANCES, utt), (EXTRACTIONS, ext)):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return utt, ext


@pytest.fixture
def bank(tmp_path, monkeypatch):
    d = str(tmp_path / "bank")
    make_bank(d)
    monkeypatch.setattr(provider_mod, "load_bank", lambda: load_bank(d))
    return d


# ---- hand-traceable lookups ----
def test_cache_hit_returns_stored_cue(bank):
    llm = BankLLM(SimCfg().llm, 1, bank_dir=bank)
    u = dict(hint=("flex", 2), ref=None, fact=("flex", 2), strength=0, text="hint flex 2 0 #1")
    assert llm.extract(5, u, {5}) == dict(cue=("flex", 2, 0), refers_back=False, hallucinated=False)
    n = dict(hint=None, ref=None, fact=None, strength=1, text="new offer #0")
    assert llm.extract(6, n, {6})["cue"] is None


def test_missing_key_raises(bank):
    llm = BankLLM(SimCfg().llm, 1, bank_dir=bank)
    with pytest.raises(KeyError):
        llm.extract(1, dict(hint=("top", 0), ref=None, fact=("top", 0), strength=1,
                            text="a text that is not in the bank"), {1})


def test_backref_received_is_repetition_missing_is_hallucination(tmp_path):
    d = str(tmp_path / "b")
    make_bank(d, gap_cue=True)
    llm = BankLLM(SimCfg().llm, 1, bank_dir=d)
    u = dict(hint=None, ref=3, fact=("top", 1), strength=2, text="as I said before #0")
    assert llm.extract(7, u, {3, 7}) == dict(cue=None, refers_back=True, hallucinated=False)
    assert llm.extract(7, u, {7}) == dict(cue=("top", 0, 1), refers_back=True, hallucinated=True)


# ---- deterministic, roughly uniform picks ----
def test_pick_is_deterministic_and_covers_items(bank):
    b = load_bank(bank)
    a1 = pick_utterance(b, 520000, 4, "hint", ("top", 1), 2)
    assert a1 == pick_utterance(b, 520000, 4, "hint", ("top", 1), 2)
    assert a1["fact"] == ["top", 1] and a1["strength"] == 2
    ids = [pick_utterance(b, s, 3, "backref")["id"] for s in range(600)]
    counts = np.array([ids.count(f"b-{j:02d}") for j in range(3)])
    assert np.all(np.abs(counts / 600 - 1 / 3) < 0.06)          # Monte Carlo: ~uniform


def test_bank_source_only_changes_text(bank):
    cfg = SimCfg()
    from commneg.protocol import get_domain
    dom = get_domain(cfg.domain)
    pt = provider_mod.Provider(dom, cfg.provider, cfg.llm, 520001, 12, 400, 17 * 60 + 30)
    pb = provider_mod.Provider(dom, with_(cfg, provider=dict(utterance_source="bank")).provider,
                               cfg.llm, 520001, 12, 400, 17 * 60 + 30)
    for t in range(1, 13):
        a, b = pt.make_utterance(t), pb.make_utterance(t)
        assert b.pop("text") != a.pop("text")
        assert b.pop("bank_id") and a == b                       # same draws: common random numbers


# ---- identity: perfect bank extractor == MockLLM with zero error rates ----
@pytest.mark.parametrize("channel", [dict(name="clean"), dict(name="bursty", target_miss=0.3)])
def test_perfect_bank_matches_errorless_mock(bank, channel):
    base = with_(SimCfg(), channel=channel, llm=dict(p_misread=0.0, p_gap_hallucination=0.0))
    cfgb = with_(base, provider=dict(utterance_source="bank"))
    for seed in SEEDS:
        rm, rows_m = run_negotiation(base, seed, llm=MockLLM(base.llm, seed))
        rb, rows_b = run_negotiation(cfgb, seed, llm=BankLLM(cfgb.llm, seed, bank_dir=bank))
        assert rm["Jt"] == rb["Jt"] and rm["agreement"] == rb["agreement"]
        assert json.dumps(rows_m, default=str) == json.dumps(rows_b, default=str)


# ---- scripts on the fake bank ----
def test_extraction_jobs_and_perfect_report(bank):
    utt, ext = make_bank(bank)
    assert len(jobs(utt)) == 24 * 2 + 3 * 10 + 2          # hints + backrefs x 10 contexts + neutral
    o = report(utt, ext)
    assert o["missing_keys"] == 0
    assert o["hint_both_acc"]["p"] == 1.0 and o["hint_strength_acc"]["p"] == 1.0
    assert o["gap_hallucination"]["k"] == 0 and o["neutral_false_cue"]["k"] == 0
    assert o["gap_hallucination_bare"]["n"] == 3 and o["gap_hallucination_bare"]["k"] == 0
    assert o["backref_received_refers_back"]["n"] == 3 * 8
