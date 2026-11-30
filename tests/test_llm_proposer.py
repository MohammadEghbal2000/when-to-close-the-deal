"""LLM proposer and extra extractors: cache-only lookups, the validator, and the identities
'no flag == unchanged agent' and 'clean channel: filter == blind'. No API calls."""
import json
import os

import pytest

import commneg.protocol as protocol
from commneg import llm_proposer as LP
from commneg.config import SimCfg, with_
from commneg.dso import DSOAgent
from commneg.llm_bank import BankLLM, EXTRACTIONS, extraction_key
from commneg.llm_extra import EXTRA_EXTRACTIONS, ExtraBankLLM

DOM = protocol.get_domain(SimCfg().domain)
SEEDS = range(520700, 520706)                     # development range
BURSTY = dict(name="bursty", target_miss=0.3)
OFFER = lambda q, s, d, c: dict(quantity_kw=q, start=s, duration_min=d, compensation_eur_mwh=c)
# ambitious and balanced are valid when the capacity allows 400 kW; "conceding" is always below
# the operator's reservation (it covers almost nothing of the need), so it must never be sent
FAKE = dict(ambitious=OFFER(400, "18:00", 120, 300), balanced=OFFER(350, "18:00", 120, 600),
            conceding=OFFER(50, "19:00", 30, 1000))
BAD = LP.parse_proposals(FAKE, DOM)[2]


def cfg(cm, channel, llm=True):
    return with_(SimCfg(), channel=channel,
                 agent=dict(policy="eu", method="EU", channel_model=cm, use_llm_proposer=llm,
                            hold_rule="tactic", deadline=8))


def run(c, seed):
    res, rows = protocol.run_negotiation(c, seed)
    return res["Jt"], rows


@pytest.fixture
def proposer(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(LP.ProposerDSO, "bank_dir", str(tmp_path))
    monkeypatch.setattr(LP.ProposerDSO, "fetch", lambda key, system, user, schema, v: calls.append(user) or FAKE)
    monkeypatch.setattr(protocol, "DSOAgent", LP.ProposerDSO)
    return calls


def test_prompt_and_parsing_by_hand():
    b = DOM.flat((7, 2, 6, 2))                    # 400 kW, 18:00, 120 min, 300 EUR/MWh
    assert LP.parse_proposals(FAKE, DOM)[0] == b and DOM.describe(b) == "400 kW, 18:00, 120 min, 300 EUR/MWh"
    user = LP.propose_user(DOM, 3, 8, 400, 17 * 60 + 30, 0.55, [(1, b, "Start time is my main constraint.")], [(1, b)])
    assert user.splitlines()[0] == "Round 3 of 8."
    assert "quantity at most 400 kW; start at 17:30 or later" in user and "DSO cost at most 1800 EUR" in user
    assert '- round 1: 400 kW, 18:00, 120 min, 300 EUR/MWh (DSO cost 240 EUR) "Start time is my main constraint."' in user
    assert user == LP.propose_user(DOM, 3, 8, 400, 17 * 60 + 30, 0.55, [(1, b, "Start time is my main constraint.")], [(1, b)])
    schema = LP.propose_schema(DOM)
    assert schema["required"] == list(LP.LABELS) and len(schema["properties"]["balanced"]["properties"]) == 4


def test_without_the_flag_the_agent_is_unchanged(proposer, monkeypatch):
    for seed in SEEDS:
        new = run(cfg("ge", BURSTY, llm=False), seed)
        monkeypatch.setattr(protocol, "DSOAgent", DSOAgent)
        old = run(cfg("ge", BURSTY, llm=False), seed)
        monkeypatch.setattr(protocol, "DSOAgent", LP.ProposerDSO)
        assert new[0] == old[0] and json.dumps(new[1], default=str) == json.dumps(old[1], default=str)
    assert proposer == []                         # the LLM is never asked without the flag


def test_agent_sends_only_valid_llm_offers(proposer):
    for seed in SEEDS:
        ok = DOM.feasible_mask(*protocol.seed_world(seed, DOM.cfg)) & (DOM.Uop >= 0.55)
        for cm in ("blind", "ge"):
            for row in run(cfg(cm, BURSTY), seed)[1]:
                valid = [b for b in row["llm_bids"] if ok[b]]
                assert row["llm_valid"] == len(valid) in (1, 2) and BAD not in valid and row["llm_sent"] == 1
                assert row["b_exec"] in valid
                if row["plan"] == "hold":                 # hold = the most ambitious valid offer
                    assert row["b_exec"] == valid[0]
    assert proposer                               # the LLM was asked


def test_tactic_bid_when_the_validator_rejects_every_offer(proposer, monkeypatch):
    monkeypatch.setattr(LP.ProposerDSO, "fetch", lambda *a: dict.fromkeys(LP.LABELS, FAKE["conceding"]))
    for seed in SEEDS:
        for row in run(cfg("ge", BURSTY), seed)[1]:
            assert row["llm_valid"] == 0 and row["llm_sent"] == 0 and row["b_exec"] == row["b_safe"] != BAD


def test_replay_from_the_cache_and_cache_miss(proposer, monkeypatch):
    first = [run(cfg("ge", BURSTY), s)[0] for s in SEEDS]
    n = len(proposer)
    monkeypatch.setattr(LP.ProposerDSO, "fetch", None)          # cache only
    assert [run(cfg("ge", BURSTY), s)[0] for s in SEEDS] == first and len(proposer) == n
    LP._CACHES.clear()                                          # empty cache directory
    with pytest.raises(KeyError):
        run(cfg("ge", BURSTY), 520700)


def test_clean_channel_identity_with_the_llm_proposer(proposer):
    for seed in SEEDS:
        a, b = run(cfg("ge", dict(name="clean")), seed), run(cfg("blind", dict(name="clean")), seed)
        assert a[0] == b[0] and json.dumps(a[1], default=str) == json.dumps(b[1], default=str)


def test_extra_extractor_file_is_read(tmp_path):
    text, utter = "Compensation is my main constraint.", dict(text="Compensation is my main constraint.")
    row = dict(key=extraction_key("other-model", "v1", "none", text), context="none", text=text,
               result=dict(issue=3, relation="top", strength=2, refers_back=False))
    open(os.path.join(tmp_path, EXTRACTIONS), "w").close()
    with open(os.path.join(tmp_path, EXTRA_EXTRACTIONS), "w", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    lcfg = with_(SimCfg(), llm=dict(bank_extractor="other-model")).llm
    out = ExtraBankLLM(lcfg, 1, bank_dir=str(tmp_path)).extract(1, utter, {1})
    assert out["cue"] == ("top", 3, 2) and not out["hallucinated"]
    with pytest.raises(KeyError):
        BankLLM(lcfg, 1, bank_dir=str(tmp_path)).extract(1, utter, {1})


def test_prompt_versions_by_hand():
    """p2 is unchanged; p4 lists the cost of one-step moves; p5 gives target costs; p3/p6 add levers."""
    b = DOM.flat((7, 2, 6, 2))                    # 400 kW, 18:00, 120 min, 300 EUR/MWh: cost 240 EUR
    args = (DOM, 2, 8, 400, 17 * 60 + 30, 0.55, [], [(1, b)])
    p2, p4, p5, p6 = (LP.propose_user(*args, v) for v in ("p2", "p4", "p5", "p6"))
    assert p2 == LP.propose_user(*args) and p2 in p4 and p2 in p5
    assert "- compensation to 350 EUR/MWh: DSO cost 280 EUR" in p4      # 350 x 0.4 MW x 2 h
    assert "- quantity to 350 kW: DSO cost 710 EUR" in p4               # 210 paid + 5000 x 0.1 MWh uncovered
    assert "Target DSO cost: ambitious about 240 EUR, balanced about 1020 EUR, conceding about 1722 EUR" in p5
    assert p4.split("\n")[-1] in p6 and p5.split("\n")[-1] in p6
    assert LP.propose_system(DOM) == LP.propose_system(DOM, "p2") in LP.propose_system(DOM, "p3")
    assert LP.propose_system(DOM, "p3") == LP.propose_system(DOM, "p6") != LP.propose_system(DOM, "p4")
    ref = LP._best_offer(DOM, 400, 17 * 60 + 30)
    assert DOM.J[ref] == DOM.J[DOM.feasible_mask(400, 17 * 60 + 30)].min()


def test_prompt_version_selects_its_own_cache(proposer):
    from commneg.ext_cfg import with_ext
    run(with_ext(cfg("ge", BURSTY), prompt="p6"), 520700)
    assert any("Cost of one-step moves" in u for u in proposer)
    with pytest.raises(ValueError):
        run(with_ext(cfg("ge", BURSTY), prompt="p9"), 520700)
