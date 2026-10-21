"""E1 step 5: how good is the real cue extractor? (Proposal v3 Sec. 7.)

Reads bank/utterances.jsonl and bank/extractions.jsonl (no API calls) and reports:
  - hint texts: issue / relation / strength accuracy and the issue confusion matrix;
  - neutral texts: false-cue rate;
  - back-references, referent received: refers_back rate;
  - back-references, referent missing: unsupported-cue rate = the real gap-hallucination rate;
next to MockLLM's p_misread and p_gap_hallucination. Rates are over bank items, which the
simulation picks uniformly. 95% Wilson intervals.

Usage: py -3.12 scripts/report_extractor.py [model id]   (writes results/extractor_report_E1[_model].{txt,json})
"""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import LLMCfg, LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.llm_bank import (BANK_DIR, UTTERANCES, EXTRACTIONS, ISSUE_WORDS, read_jsonl,
                              extraction_key)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(k, n):
    p, lo, hi = wilson(k, n)
    return dict(k=k, n=n, p=p, lo=lo, hi=hi, txt=f"{p:.3f} [{lo:.3f}, {hi:.3f}] ({k}/{n})")


def report(utt, ext, model=LLM_MODEL_ID):
    res = {r["key"]: r["result"] for r in ext}
    look = lambda c, t: res.get(extraction_key(model, LLM_PROMPT_VERSION, c, t))
    hint = [(u, look("none", u["text"])) for u in utt if u["kind"] == "hint"]
    missing_keys = sum(r is None for _, r in hint)
    hint = [(u, r) for u, r in hint if r is not None]
    cue = [(u, r) for u, r in hint if r["issue"] is not None and r["relation"] is not None]
    out = dict(model=model, prompt_version=LLM_PROMPT_VERSION, missing_keys=missing_keys)
    out["hint_issue_acc"] = rate(sum(r["issue"] == u["fact"][1] for u, r in hint), len(hint))
    out["hint_relation_acc"] = rate(sum(r["relation"] == u["fact"][0] for u, r in hint), len(hint))
    out["hint_both_acc"] = rate(sum(r["issue"] == u["fact"][1] and r["relation"] == u["fact"][0]
                                    for u, r in hint), len(hint))
    out["hint_strength_acc"] = rate(sum(r["strength"] == u["strength"] for u, r in hint), len(hint))
    out["hint_no_cue"] = rate(len(hint) - len(cue), len(hint))
    # MockLLM's p_misread = P(wrong issue | a cue is extracted); relation is never wrong in MockLLM
    out["misread_given_cue"] = rate(sum(r["issue"] != u["fact"][1] for u, r in cue), len(cue))
    out["relation_wrong_given_cue"] = rate(sum(r["relation"] != u["fact"][0] for u, r in cue), len(cue))
    labels = list(ISSUE_WORDS) + ["none"]
    conf = [[0] * 5 for _ in range(4)]
    for u, r in hint:
        conf[u["fact"][1]][4 if r["issue"] is None else r["issue"]] += 1
    out["issue_confusion"] = dict(rows_true=list(ISSUE_WORDS), cols_pred=labels, counts=conf)
    st = [[0] * 4 for _ in range(3)]
    for u, r in hint:
        st[u["strength"]][3 if r["strength"] is None else r["strength"]] += 1
    out["strength_confusion"] = dict(rows_true=["low", "medium", "high"],
                                     cols_pred=["low", "medium", "high", "none"], counts=st)
    neu = [look("none", u["text"]) for u in utt if u["kind"] == "neutral"]
    neu = [r for r in neu if r is not None]
    out["neutral_false_cue"] = rate(sum(r["issue"] is not None and r["relation"] is not None for r in neu), len(neu))
    br = [u for u in utt if u["kind"] == "backref"]
    br_texts = {u["text"] for u in br}
    rec = [r["result"] for r in ext if r["context"].startswith("earlier: ") and r["text"] in br_texts
           and r["model"] == model and r["prompt_version"] == LLM_PROMPT_VERSION]
    out["backref_received_refers_back"] = rate(sum(r["refers_back"] for r in rec), len(rec))
    mis = [look("missing", u["text"]) for u in br]
    mis = [r for r in mis if r is not None]
    out["backref_missing_refers_back"] = rate(sum(r["refers_back"] for r in mis), len(mis))
    out["gap_hallucination"] = rate(sum(r["issue"] is not None and r["relation"] is not None for r in mis), len(mis))
    bare = [r for r in (look("bare", u["text"]) for u in br) if r is not None]
    out["gap_hallucination_bare"] = rate(sum(r["issue"] is not None and r["relation"] is not None
                                             for r in bare), len(bare))
    m = LLMCfg()
    out["mock"] = dict(p_misread=m.p_misread, p_gap_hallucination=m.p_gap_hallucination)
    return out


def as_text(o):
    L = [f"E1 extractor report — model {o['model']}, prompt {o['prompt_version']}",
         f"(missing extraction keys for hint texts: {o['missing_keys']})", "",
         "Hint texts (context: none)",
         f"  issue correct           {o['hint_issue_acc']['txt']}",
         f"  relation correct        {o['hint_relation_acc']['txt']}",
         f"  issue and relation      {o['hint_both_acc']['txt']}",
         f"  strength exact          {o['hint_strength_acc']['txt']}",
         f"  no cue extracted        {o['hint_no_cue']['txt']}",
         "", "Issue confusion (rows = true, cols = extracted)"]
    c = o["issue_confusion"]
    L.append("  " + " " * 13 + "".join(f"{x[:8]:>10s}" for x in c["cols_pred"]))
    L += ["  " + f"{t:13s}" + "".join(f"{v:10d}" for v in row) for t, row in zip(c["rows_true"], c["counts"])]
    s = o["strength_confusion"]
    L += ["", "Strength confusion (rows = true, cols = extracted)",
          "  " + " " * 8 + "".join(f"{x:>8s}" for x in s["cols_pred"])]
    L += ["  " + f"{t:8s}" + "".join(f"{v:8d}" for v in row) for t, row in zip(s["rows_true"], s["counts"])]
    L += ["", "Neutral offer texts",
          f"  false cue               {o['neutral_false_cue']['txt']}",
          "", "Back-references",
          f"  refers_back, received   {o['backref_received_refers_back']['txt']}",
          f"  refers_back, missing    {o['backref_missing_refers_back']['txt']}",
          f"  CUE WITH REFERENT MISSING (gap hallucination) {o['gap_hallucination']['txt']}",
          f"  same, 'bare' prompt (no word about lost messages; report only) {o['gap_hallucination_bare']['txt']}",
          "", "Real extractor vs MockLLM parameters",
          f"  issue misread | cue     real {o['misread_given_cue']['txt']}   mock {o['mock']['p_misread']}",
          f"  relation wrong | cue    real {o['relation_wrong_given_cue']['txt']}   mock 0",
          f"  gap hallucination       real {o['gap_hallucination']['txt']}   mock {o['mock']['p_gap_hallucination']}"]
    return "\n".join(L)


def main():
    utt = read_jsonl(os.path.join(BANK_DIR, UTTERANCES))
    ext = read_jsonl(os.path.join(BANK_DIR, EXTRACTIONS))
    if not utt or not ext:
        sys.exit("bank is empty: run build_utterance_bank.py and extract_bank.py first")
    model = sys.argv[1] if len(sys.argv) > 1 else LLM_MODEL_ID     # e.g. LLM_MODEL_ID_SENS
    o = report(utt, ext, model)
    txt = as_text(o)
    print(txt)
    os.makedirs("results", exist_ok=True)
    out = "results/extractor_report_E1" + ("" if model == LLM_MODEL_ID else f"_{model}")
    open(out + ".txt", "w", encoding="utf-8").write(txt + "\n")
    json.dump(o, open(out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
