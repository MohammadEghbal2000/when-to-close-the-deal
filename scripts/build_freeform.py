"""Generate the free-form provider texts and their cue extractions, once, before any simulation.

For each seed and k = 1..max_k: one LLM-written message for the provider's k-th message (content from
commneg.freeform.message_plan), then the cue extractor once per context the simulation can ask for.
Everything is appended to bank/freeform_texts.jsonl and bank/freeform_extractions.jsonl; keys already
there are skipped, so a re-run makes no new calls. Same pinned model, temperature 0, and the same
extraction prompt as the bank.

Usage: py -3.12 scripts/build_freeform.py --seed0 820000 --n 300 [--dry-run] [--workers 8]
"""
import argparse, os, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, LLM_MODEL_ID, LLM_PROMPT_VERSION
from commneg.protocol import get_domain
from commneg.llm_bank import (BANK_DIR, GEN_SYSTEM, EXTRACT_SYSTEM, EXTRACT_SCHEMA, extract_user,
                              extraction_key, parse_result, read_jsonl, append_jsonl)
from commneg.freeform import TEXTS, FF_EXTRACTIONS, FF_PROMPT_VERSION, message_plan, gen_user_freeform, contexts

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
    a = ap.parse_args()
    tpath, epath = os.path.join(BANK_DIR, TEXTS), os.path.join(BANK_DIR, FF_EXTRACTIONS)
    texts = {r["key"]: r for r in read_jsonl(tpath)}
    done = {r["key"] for r in read_jsonl(epath)}
    items = plan(a.seed0, a.n, a.max_k)
    gen = [it for it in items if f"{it[0]}:{it[1]}" not in texts]
    n_ext = sum(len(contexts(kind, fact)) for s, k, kind, fact, st in items
                if f"{s}:{k}" not in texts or any(extraction_key(LLM_MODEL_ID, LLM_PROMPT_VERSION, c,
                                                  texts[f"{s}:{k}"]["text"]) not in done for c in contexts(kind, fact)))
    print(f"model {LLM_MODEL_ID}: {len(items)} messages planned; API calls needed: {len(gen)} generation "
          f"+ at most {n_ext} extraction = {len(gen) + n_ext}")
    if a.dry_run:
        return
    from _openai_call import client, chat_json
    cl = client()

    def write(it):
        s, k, kind, fact, st = it
        user = gen_user_freeform(s, k, kind, fact, st)
        obj, _, use = chat_json(cl, GEN_SYSTEM, user, SCHEMA, "message")
        return dict(key=f"{s}:{k}", seed=s, k=k, kind=kind, fact=list(fact) if fact else None, strength=st,
                    text=obj["message"].strip(), model=LLM_MODEL_ID, prompt_version=FF_PROMPT_VERSION, usage=use)

    with ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(write, it) for it in gen]), 1):
            rec = fut.result()
            append_jsonl(tpath, [rec])                      # one line per call: crash-safe
            texts[rec["key"]] = rec
            if i % 500 == 0:
                print(f"  texts {i}/{len(gen)}")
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
