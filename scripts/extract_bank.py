"""E1 step 2: run the real cue extractor once per bank text and context (Proposal v3 Sec. 7).

Contexts: hint and neutral texts -> "none"; back-references -> "missing", "bare" (report-only:
no word about lost messages) and one "earlier: <fact>" context for each of the 8 facts.
Results are appended to bank/extractions.jsonl, keyed by
sha256(model + prompt_version + context + text); keys already there are skipped.

Extractors added after the main freeze write to bank/extractions_extra.jsonl (--out), because
bank/extractions.jsonl is part of the frozen hash. A model of another provider is reached through
its OpenAI-compatible endpoint (--base-url) with the key in the variable named by --key-env.

Usage:
  py -3.12 scripts/extract_bank.py --dry-run
  py -3.12 scripts/extract_bank.py [--workers 8]
  py -3.12 scripts/extract_bank.py --model <id> --base-url <url> --key-env <VAR> --out extractions_extra.jsonl
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.llm_bank import (BANK_DIR, UTTERANCES, EXTRACTIONS, RELATIONS, EXTRACT_SYSTEM,
                              EXTRACT_SCHEMA, extract_user, extraction_key, fact_sentence,
                              parse_result, read_jsonl, append_jsonl)


def jobs(utterances):
    """(context, text) pairs the simulation can ask for."""
    out = []
    for u in utterances:
        if u["kind"] == "backref":
            out.append(("missing", u["text"]))
            out.append(("bare", u["text"]))         # report only: gap check without the 'lost' hint
            out += [("earlier: " + fact_sentence((rel, k)), u["text"]) for rel in RELATIONS for k in range(4)]
        else:
            out.append(("none", u["text"]))
    return list(dict.fromkeys(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=LLM_MODEL_ID, help="pinned id from config (sensitivity: LLM_MODEL_ID_SENS)")
    ap.add_argument("--out", default=EXTRACTIONS, help="file under bank/ (extra models: extractions_extra.jsonl)")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint of another provider")
    ap.add_argument("--key-env", default=None, help="environment variable that holds that provider's key")
    ap.add_argument("--rpm", type=float, default=0, help="at most this many calls per minute (free tiers); 0 = no limit")
    a = ap.parse_args()
    utt = read_jsonl(os.path.join(BANK_DIR, UTTERANCES))
    if not utt:
        sys.exit("bank/utterances.jsonl is empty: run scripts/build_utterance_bank.py first")
    path = os.path.join(BANK_DIR, a.out)
    done = {r["key"] for r in read_jsonl(path)}
    todo = [(c, t) for c, t in jobs(utt) if extraction_key(a.model, LLM_PROMPT_VERSION, c, t) not in done]
    print(f"model {a.model}, prompt {LLM_PROMPT_VERSION}: {len(jobs(utt))} extractions, "
          f"{len(todo)} API calls needed")
    if a.dry_run or not todo:
        return
    from _openai_call import client, chat_json
    cl = client(a.base_url, a.key_env)

    gate, next_t = threading.Lock(), [0.0]

    def one(job):
        c, t = job
        if a.rpm:                                          # spread the calls evenly
            with gate:
                wait = next_t[0] - time.monotonic()
                next_t[0] = max(next_t[0], time.monotonic()) + 60.0 / a.rpm
            if wait > 0:
                time.sleep(wait)
        obj, text, use = chat_json(cl, EXTRACT_SYSTEM, extract_user(c, t), EXTRACT_SCHEMA, "cue", a.model)
        return dict(key=extraction_key(a.model, LLM_PROMPT_VERSION, c, t), model=a.model,
                    prompt_version=LLM_PROMPT_VERSION, context=c, text=t, raw=obj,
                    result=parse_result(obj), usage=use)

    tok, n = [0, 0], 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(one, j) for j in todo]):
            rec = fut.result()
            append_jsonl(path, [rec])          # main thread only; one line per call: crash-safe
            tok[0] += rec["usage"]["prompt"]; tok[1] += rec["usage"]["completion"]
            n += 1
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}")
    print(f"done: {n} calls; tokens prompt {tok[0]}, completion {tok[1]}")


if __name__ == "__main__":
    main()
