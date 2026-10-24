"""Main-study tools: the freeze hash reproduces the pilot's, and the extractor flag picks the
cache of the requested model."""
import os
import sys

import pytest

from commneg.config import SimCfg, with_, LLM_MODEL_ID
from commneg.llm_bank import BankLLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from freeze_hash import code_hash, MAIN_FILES      # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_freeze_hash_reproduces_the_pilot_hash():
    lines = open(os.path.join(ROOT, "results", "FROZEN_HASH.txt")).read().split()
    assert code_hash(lines[1:], "70980d5") == lines[0]
    assert "bank/extractions.jsonl" in MAIN_FILES and "scripts/analyze_main.py" in MAIN_FILES


def test_extractor_flag_selects_the_model():
    assert BankLLM(SimCfg().llm, 1).model == LLM_MODEL_ID
    cfg = with_(SimCfg(), llm=dict(bank_extractor="gpt-4o-mini-2024-07-18"))
    assert BankLLM(cfg.llm, 1).model == "gpt-4o-mini-2024-07-18"
    u = dict(hint=("top", 0), ref=None, fact=("top", 0), strength=1, text="not a bank text")
    with pytest.raises(KeyError):
        BankLLM(cfg.llm, 1).extract(1, u, {1})
