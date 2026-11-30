"""Extractor quality on a further set of free-form texts (no API calls); the measures of
scripts/report_freeform.py, for bank/freeform_<set>_*.jsonl and any cached extractor.

Usage: py -3.12 scripts/report_freeform_ext.py --set gemini [--extractor <model id>] [--seeds 576000-576099]
Writes results/freeform_<set>_extractor_<extractor>.txt.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from commneg.config import LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.freeform_ext import files
from commneg.llm_bank import BANK_DIR, extraction_key, read_jsonl
from report_extractor import rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--extractor", default=LLM_MODEL_ID)
    ap.add_argument("--seeds", default=None, help="first-last seed to include (default: all)")
    a = ap.parse_args()
    tname, ename = files(a.set)
    texts = read_jsonl(os.path.join(BANK_DIR, tname))
    if a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        texts = [t for t in texts if lo <= t["seed"] <= hi]
    res = {r["key"]: r["result"] for r in read_jsonl(os.path.join(BANK_DIR, ename))}
    look = lambda c, t: res[extraction_key(a.extractor, LLM_PROMPT_VERSION, c, t)]
    cue = lambda r: r["issue"] is not None and r["relation"] is not None
    hint = [(t, look("none", t["text"])) for t in texts if t["kind"] == "hint"]
    neu = [look("none", t["text"]) for t in texts if t["kind"] == "neutral"]
    back = [t for t in texts if t["kind"] == "backref"]
    miss = [look("missing", t["text"]) for t in back]
    writers = sorted({t["model"] for t in texts})
    lines = [f"Free-form set '{a.set}' (writer {', '.join(writers)}, extractor {a.extractor}): {len(texts)} texts "
             f"({len(hint)} hints, {len(neu)} neutral, {len(back)} back-references)",
             f"  hint: issue correct        {rate(sum(r['issue'] == t['fact'][1] for t, r in hint), len(hint))['txt']}",
             f"  hint: relation correct     {rate(sum(r['relation'] == t['fact'][0] for t, r in hint), len(hint))['txt']}",
             f"  neutral: false cue         {rate(sum(cue(r) for r in neu), len(neu))['txt']}",
             f"  back-ref: refers_back      {rate(sum(r['refers_back'] for r in miss), len(miss))['txt']}",
             f"  back-ref, referent missing: cue (gap hallucination) {rate(sum(cue(r) for r in miss), len(miss))['txt']}"]
    print("\n".join(lines))
    out = f"results/freeform_{a.set}_extractor_{a.extractor}.txt"
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
