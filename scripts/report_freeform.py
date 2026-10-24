"""Extractor quality on the free-form texts (no API calls): same measures as report_extractor.py.

Hints: issue and relation read correctly. Neutral texts: false cues. Back-references: a cue when the
referent is missing (gap hallucination) and the refers-back flag. 95% Wilson intervals.

Usage: py -3.12 scripts/report_freeform.py   (writes results/freeform_extractor.txt)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from commneg.config import LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.llm_bank import BANK_DIR, extraction_key, read_jsonl
from commneg.freeform import TEXTS, FF_EXTRACTIONS
from report_extractor import rate


def main():
    texts = read_jsonl(os.path.join(BANK_DIR, TEXTS))
    res = {r["key"]: r["result"] for r in read_jsonl(os.path.join(BANK_DIR, FF_EXTRACTIONS))}
    look = lambda c, t: res[extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, c, t)]
    cue = lambda r: r["issue"] is not None and r["relation"] is not None
    hint = [(t, look("none", t["text"])) for t in texts if t["kind"] == "hint"]
    neu = [look("none", t["text"]) for t in texts if t["kind"] == "neutral"]
    back = [t for t in texts if t["kind"] == "backref"]
    miss = [look("missing", t["text"]) for t in back]
    lines = [f"Free-form texts: {len(texts)} ({len(hint)} hints, {len(neu)} neutral, {len(back)} back-references)",
             f"  hint: issue correct        {rate(sum(r['issue'] == t['fact'][1] for t, r in hint), len(hint))['txt']}",
             f"  hint: relation correct     {rate(sum(r['relation'] == t['fact'][0] for t, r in hint), len(hint))['txt']}",
             f"  neutral: false cue         {rate(sum(cue(r) for r in neu), len(neu))['txt']}",
             f"  back-ref: refers_back      {rate(sum(r['refers_back'] for r in miss), len(miss))['txt']}",
             f"  back-ref, referent missing: cue (gap hallucination) {rate(sum(cue(r) for r in miss), len(miss))['txt']}"]
    print("\n".join(lines))
    open("results/freeform_extractor.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
