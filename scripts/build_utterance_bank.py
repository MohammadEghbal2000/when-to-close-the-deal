"""E1 step 1: build the provider's utterance bank with a real LLM (Proposal v3 Sec. 7).

One call per cell: 8 facts x 3 strengths (hint paraphrases), plus 1 back-reference cell and
1 neutral-offer cell = 26 calls for the default n=20. Raw responses are cached in
bank/generation_raw.jsonl (key = sha256(model + prompt_version + system + user)), so a re-run
makes no calls. bank/utterances.jsonl is rebuilt from the cache every run.

Usage:
  py -3.12 scripts/build_utterance_bank.py --dry-run     # count the calls, call nothing
  py -3.12 scripts/build_utterance_bank.py [--n-backref 60]
"""
import argparse, hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.llm_bank import (BANK_DIR, UTTERANCES, RELATIONS, GEN_SYSTEM, gen_user_hint,
                              gen_user_backref, gen_user_backref_more, gen_user_neutral, read_jsonl)

RAW = os.path.join(BANK_DIR, "generation_raw.jsonl")
SCHEMA = {"type": "object", "properties": {"utterances": {"type": "array", "items": {"type": "string"}}},
          "required": ["utterances"], "additionalProperties": False}


def cells(n):
    """(id prefix, kind, fact, strength, user prompt) for every generation call."""
    out = [(f"h-{rel}-{k}-{s}", "hint", [rel, k], s, gen_user_hint((rel, k), s, n))
           for rel in RELATIONS for k in range(4) for s in range(3)]
    out.append(("b", "backref", None, None, gen_user_backref(n)))
    out.append(("n", "neutral", None, None, gen_user_neutral(n)))
    return out


def raw_key(user):
    return hashlib.sha256((LLM_MODEL_ID + LLM_PROMPT_VERSION + GEN_SYSTEM + user).encode()).hexdigest()


def texts_of(response, n):
    """Distinct, non-empty texts in order, at most n."""
    return list(dict.fromkeys(t.strip() for t in json.loads(response)["utterances"] if t.strip()))[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="paraphrases per cell")
    ap.add_argument("--n-backref", type=int, default=20,
                    help="back-references in total; above --n, one extra call adds the rest")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    raw = {r["key"]: r for r in read_jsonl(RAW)}
    extra = max(0, a.n_backref - a.n)
    todo = [c for c in cells(a.n) if raw_key(c[4]) not in raw]
    n_calls = len(todo) + (1 if extra else 0)        # the extra call is skipped below if cached
    print(f"model {LLM_MODEL_ID}, prompt {LLM_PROMPT_VERSION}: {len(cells(a.n))} cells"
          f"{' + 1 extra back-reference cell' if extra else ''}, at most {n_calls} API calls needed")
    if a.dry_run:
        return
    state = dict(cl=None, tok=[0, 0])

    def fetch(user, label):
        """Cached response text for one generation prompt; calls the API only on a miss."""
        k = raw_key(user)
        if k not in raw:
            from _openai_call import client, chat_json
            state["cl"] = state["cl"] or client()
            obj, text, use = chat_json(state["cl"], GEN_SYSTEM, user, SCHEMA, "utterances")
            rec = dict(key=k, model=LLM_MODEL_ID, prompt_version=LLM_PROMPT_VERSION,
                       system=GEN_SYSTEM, user=user, response=text, usage=use)
            os.makedirs(BANK_DIR, exist_ok=True)
            with open(RAW, "a", encoding="utf-8") as f:       # append per call: crash-safe
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            raw[k] = rec
            state["tok"][0] += use["prompt"]; state["tok"][1] += use["completion"]
            print(f"  {label}: {len(obj['utterances'])} items (API call)")
        return raw[k]["response"]

    rows, short = [], []
    for pre, kind, fact, s, user in cells(a.n):
        texts = texts_of(fetch(user, pre), a.n)
        if kind == "backref" and extra:
            more = [t for t in texts_of(fetch(gen_user_backref_more(extra, texts), "b+"), extra + 10)
                    if t not in texts][:extra]
            texts += more
        want = a.n_backref if kind == "backref" else a.n
        if len(texts) < want:
            short.append((pre, len(texts)))
        rows += [dict(id=f"{pre}-{j:02d}", kind=kind, fact=fact, strength=s, text=t,
                      model=LLM_MODEL_ID, prompt_version=LLM_PROMPT_VERSION)
                 for j, t in enumerate(texts)]
    if state["cl"]:
        print(f"tokens used: prompt {state['tok'][0]}, completion {state['tok'][1]}")
    with open(os.path.join(BANK_DIR, UTTERANCES), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} utterances to bank/{UTTERANCES}"
          + (f"; cells with fewer items than asked: {short}" if short else ""))


if __name__ == "__main__":
    main()
