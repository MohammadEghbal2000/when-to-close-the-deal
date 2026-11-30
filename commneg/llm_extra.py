"""Cue extractors added after the main study was frozen.

bank/extractions.jsonl is part of the frozen hash, so extractions by further models go to
bank/extractions_extra.jsonl (same record format and key). ExtraBankLLM reads both files; the
extractor is chosen as before with llm.bank_extractor (runner option --extractor <model id>).
"""
import os

from .llm_bank import BANK_DIR, BankLLM, read_jsonl

EXTRA_EXTRACTIONS = "extractions_extra.jsonl"
# Pinned extra extractor (config.py is frozen): Google, through its OpenAI-compatible endpoint.
LLM_MODEL_ID_EXTRA = "gemini-3.5-flash-lite"
EXTRA_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EXTRA_KEY_ENV = "GEMINI_API_KEY"


class ExtraBankLLM(BankLLM):
    """BankLLM that also knows the cached extractions of the extra extractor models."""

    def __init__(self, lcfg, seed, bank_dir=BANK_DIR, **kw):
        super().__init__(lcfg, seed, bank_dir=bank_dir, **kw)
        self.cache.update({r["key"]: r["result"]
                           for r in read_jsonl(os.path.join(bank_dir, EXTRA_EXTRACTIONS))})
