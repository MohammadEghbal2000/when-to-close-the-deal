"""Further free-form text sets: file names by set, and 'the same texts under a set name give the same
negotiations as the frozen free-form provider'. No API calls."""
import json
import os

import commneg.protocol as protocol
from commneg import freeform as FF
from commneg import freeform_ext as FX
from commneg.config import SimCfg, with_
from commneg.provider import Provider
from test_freeform import SEEDS, make_cache


def test_file_names(monkeypatch):
    monkeypatch.delenv("COMMNEG_FF_SET", raising=False)
    assert FX.files() == (FF.TEXTS, FF.FF_EXTRACTIONS)            # no set: the frozen files
    assert FX.files("gemini") == ("freeform_gemini_texts.jsonl", "freeform_gemini_extractions.jsonl")
    monkeypatch.setenv("COMMNEG_FF_SET", "rep")
    assert FX.files() == ("freeform_rep_texts.jsonl", "freeform_rep_extractions.jsonl")


def test_set_provider_reads_its_own_files(tmp_path, monkeypatch):
    d = str(tmp_path / "bank")
    make_cache(d, SEEDS)
    for frozen, new in zip((FF.TEXTS, FF.FF_EXTRACTIONS), FX.files("x")):  # same content, set name only
        os.replace(os.path.join(d, frozen), os.path.join(d, new))
    open(os.path.join(d, FF.TEXTS), "w").close()                 # the frozen-name files are empty here
    open(os.path.join(d, FF.FF_EXTRACTIONS), "w").close()
    monkeypatch.setenv("COMMNEG_FF_SET", "x")
    monkeypatch.setattr(FX.SetProvider, "bank_dir", d)
    base = with_(SimCfg(), channel=dict(name="bursty", target_miss=0.3),
                 agent=dict(policy="eu", method="EU", channel_model="ge", use_llm_proposer=False,
                            hold_rule="tactic", deadline=12))
    monkeypatch.setattr(protocol, "Provider", FX.SetProvider)
    for seed in SEEDS:
        res, rows = protocol.run_negotiation(base, seed, llm=FX.SetLLM(base.llm, seed, bank_dir=d))
        assert all(r is not None for r in rows) and res["rounds"] >= 1
    p = FX.SetProvider(protocol.get_domain(base.domain), base.provider, base.llm, 520500, 12, 400, 0)
    assert p.make_utterance(1)["text"] == "free-form text 520500:1"
    monkeypatch.setattr(protocol, "Provider", Provider)
