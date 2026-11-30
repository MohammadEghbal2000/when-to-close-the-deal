"""Generate the free-form provider texts and their cue extractions, once, before any simulation.

For each seed and k = 1..max_k: one LLM-written message for the provider's k-th message (content from
commneg.freeform.message_plan), then the cue extractor once per context the simulation can ask for.
Everything is appended to bank/freeform_texts.jsonl and bank/freeform_extractions.jsonl; keys already
there are skipped, so a re-run makes no new calls. Same pinned model, temperature 0, and the same
extraction prompt as the bank.

Usage: py -3.12 scripts/build_freeform.py --seed0 820000 --n 300 [--dry-run] [--workers 8]

Further sets (commneg/freeform_ext.py) go to bank/freeform_<set>_*.jsonl:
  --set gemini --writer gemini-3.1-flash-lite --base-url <url> --key-env GEMINI_API_KEY --texts-only --rpm 12
  --set gemini --extract-only                       (extracts with the main extractor; needs OPENAI_API_KEY)
"""
import argparse, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.protocol import get_domain
from commneg.llm_bank import (BANK_DIR, GEN_SYSTEM, EXTRACT_SYSTEM, EXTRACT_SCHEMA, extract_user,
                              extraction_key, parse_result, read_jsonl, append_jsonl)
from commneg.freeform import FF_PROMPT_VERSION, message_plan, gen_user_freeform, contexts
from commneg.freeform_ext import files

SCHEMA = {"type": "object", "properties": {"message": {"type": "string"}},
          "required": ["message"], "additionalProperties": False}


def plan(seed0, n, max_k):
    dom = get_domain(SimCfg().domain)
    return [(s, k, kind, fact, st) for s in range(seed0, seed0 + n)
            for k, (kind, fact, st) in enumerate(message_plan(s, max_k, dom), start=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-k", type=int, default=12, help="longest deadline in rounds")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--set", default="", help="text set (commneg/freeform_ext.py); '' = the frozen files")
    ap.add_argument("--writer", default=LLM_MODEL_ID, help="model that writes the texts (pinned id)")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint of the writer's provider")
    ap.add_argument("--key-env", default=None, help="environment variable with that provider's key")
    ap.add_argument("--texts-only", action="store_true", help="write the texts, extract later")
    ap.add_argument("--extract-only", action="store_true", help="extract existing texts with the main extractor")
    ap.add_argument("--rpm", type=float, default=0, help="at most this many calls per minute; 0 = no limit")
    a = ap.parse_args()
    if a.set == "" and (a.writer != LLM_MODEL_ID or a.base_url):
        sys.exit("another writer needs its own --set (the frozen files stay as they are)")
    tname, ename = files(a.set)
    tpath, epath = os.path.join(BANK_DIR, tname), os.path.join(BANK_DIR, ename)
    texts = {r["key"]: r for r in read_jsonl(tpath)}
    done = {r["key"] for r in read_jsonl(epath)}
    items = plan(a.seed0, a.n, a.max_k)
    gen = [] if a.extract_only else [it for it in items if f"{it[0]}:{it[1]}" not in texts]
    n_ext = sum(len(contexts(kind, fact)) for s, k, kind, fact, st in items
                if f"{s}:{k}" not in texts or any(extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, c,
                                                  texts[f"{s}:{k}"]["text"]) not in done for c in contexts(kind, fact)))
    if a.texts_only:
        n_ext = 0
    print(f"set '{a.set}', writer {a.writer}, extractor {LLM_MODEL_ID}: {len(items)} messages planned; API calls "
          f"needed: {len(gen)} generation + at most {n_ext} extraction = {len(gen) + n_ext}")
    if a.dry_run:
        return
    from _openai_call import client, chat_json
    cl = client()
    wcl = client(a.base_url, a.key_env) if gen else None
    gate, next_t = threading.Lock(), [0.0]

    def pace():
        if a.rpm:                                          # spread the calls evenly (free tiers)
            with gate:
                wait = next_t[0] - time.monotonic()
                next_t[0] = max(next_t[0], time.monotonic()) + 60.0 / a.rpm
            if wait > 0:
                time.sleep(wait)

    def write(it):
        s, k, kind, fact, st = it
        user = gen_user_freeform(s, k, kind, fact, st)
        pace()
        obj, _, use = chat_json(wcl, GEN_SYSTEM, user, SCHEMA, "message", a.writer)
        return dict(key=f"{s}:{k}", seed=s, k=k, kind=kind, fact=list(fact) if fact else None, strength=st,
                    text=obj["message"].strip(), model=a.writer, prompt_version=FF_PROMPT_VERSION, usage=use)

    with ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(write, it) for it in gen]), 1):
            rec = fut.result()
            append_jsonl(tpath, [rec])                      # one line per call: crash-safe
            texts[rec["key"]] = rec
            if i % 500 == 0:
                print(f"  texts {i}/{len(gen)}")
    if a.texts_only:
        print(f"done: {len(gen)} texts (extraction left for --extract-only)")
        return
    jobs = [(c, texts[f"{s}:{k}"]["text"]) for s, k, kind, fact, st in items for c in contexts(kind, fact)]
    jobs = [j for j in dict.fromkeys(jobs) if extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, *j) not in done]

    def extract(job):
        c, t = job
        obj, _, use = chat_json(cl, EXTRACT_SYSTEM, extract_user(c, t), EXTRACT_SCHEMA, "cue")
        return dict(key=extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, c, t), model=LLM_MODEL_ID,
                    prompt_version=LLM_PROMPT_VERSION, context=c, text=t, raw=obj, result=parse_result(obj), usage=use)

    with ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(extract, j) for j in jobs]), 1):
            append_jsonl(epath, [fut.result()])
            if i % 500 == 0:
                print(f"  extractions {i}/{len(jobs)}")
    print(f"done: {len(gen)} texts, {len(jobs)} extractions")


if __name__ == "__main__":
    main()
