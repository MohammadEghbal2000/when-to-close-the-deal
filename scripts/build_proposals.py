"""Fill the cache of LLM-written offers (bank/proposals.jsonl) for the LLM-proposer arms.

The offers depend on how each negotiation unfolds, so they cannot be listed in advance. This
script plays the requested negotiations once with a recording client: on a cache miss it calls
the API (pinned model, temperature 0) and appends the response to the cache. Afterwards
scripts/run_ext.py replays the same negotiations from the cache alone, without API access.

Usage:
  py -3.12 scripts/build_proposals.py --seed0 570000 --n 10 --max-calls 200
  py -3.12 scripts/build_proposals.py --seed0 571000 --n 10 --arms LLMp6-ge --max-calls 400 \
      --model gemma-4-31b-it --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --key-env GEMINI_API_KEY
  py -3.12 scripts/build_proposals.py --seed0 570000 --n 100 --max-calls 12000 [--workers 8]
Options --arms, --D, --channels, --source, --hold as in run_ext.py. Stops when --max-calls is
reached (the cache keeps what was fetched; run again to continue).
"""
import argparse, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import run_ext
from commneg.llm_bank import BANK_DIR, append_jsonl
from commneg.llm_proposer import PROPOSALS, ProposerDSO, load_proposals
from commneg.protocol import run_negotiation
from run_direction_a import TAC


class Budget(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-calls", type=int, required=True)
    ap.add_argument("--arms", default="LLM-blind,LLM-ge")
    ap.add_argument("--D", default="8,12")
    ap.add_argument("--channels", default="clean,bursty15,bursty30,indep30")
    ap.add_argument("--source", default="bank")
    ap.add_argument("--hold", default="tactic")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=ProposerDSO.llm_model, help="pinned model id")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint of another provider")
    ap.add_argument("--key-env", default=None, help="environment variable that holds that provider's key")
    a = ap.parse_args()
    from _openai_call import client, chat_json
    cl = client(a.base_url, a.key_env).with_options(max_retries=8)    # rate limits: wait and retry
    ProposerDSO.llm_model = a.model
    lock, n_calls, tok, errors = threading.Lock(), [0], [0, 0], []
    path = os.path.join(BANK_DIR, PROPOSALS)
    n_cached = len(load_proposals())

    cache, key_locks = load_proposals(), {}

    def fetch(key, system, user, schema, version):
        with lock:
            key_lock = key_locks.setdefault(key, threading.Lock())
        with key_lock:                                    # one call per prompt, also across threads
            if key in cache:
                return cache[key]
            with lock:
                if n_calls[0] >= a.max_calls:
                    raise Budget()
                n_calls[0] += 1
            raw, _, use = chat_json(cl, system, user, schema, "offers", ProposerDSO.llm_model)
            with lock:
                append_jsonl(path, [dict(key=key, model=ProposerDSO.llm_model,
                                         prompt_version=version, user=user, raw=raw, usage=use)])
                tok[0] += use["prompt"]; tok[1] += use["completion"]
                if n_calls[0] % 100 == 0:
                    print(f"  {n_calls[0]} calls", flush=True)
            cache[key] = raw
            return raw

    ProposerDSO.fetch = fetch

    def one(item):
        arm, D, ch, i = item
        cfg = run_ext.arm_cfg(arm, D, ch, TAC[i % 4], (0.0, 1.0), "true", a.hold, a.source)
        try:
            run_negotiation(cfg, a.seed0 + i, keep_rows=False)
            return True
        except Budget:
            return False
        except Exception as e:                            # API failure: keep the cache, report, go on
            errors.append(f"{arm} D={D} {ch} seed {a.seed0 + i}: {type(e).__name__}: {e}")
            return False

    items = [(arm, int(D), ch, i) for i in range(a.n) for D in a.D.split(",")
             for ch in a.channels.split(",") for arm in a.arms.split(",")]
    with ThreadPoolExecutor(a.workers) as ex:
        done = list(ex.map(one, items))
    print(f"model {ProposerDSO.llm_model}, arms {a.arms}: {sum(done)} of {len(items)} "
          f"negotiations complete; {n_calls[0]} API calls (cache had {n_cached}); "
          f"tokens prompt {tok[0]}, completion {tok[1]}")
    for e in errors[:10]:
        print("ERROR", e[:300])
    if not all(done):
        first = min(i for (arm, D, ch, i), ok in zip(items, done) if not ok)
        print(f"incomplete ({len(errors)} errors): seeds {a.seed0}..{a.seed0 + first - 1} are complete; "
              f"run again to finish (cached calls are not repeated)")


if __name__ == "__main__":
    main()
