"""Run negotiations with a further set of free-form provider texts (commneg/freeform_ext.py).

Same arms, cells and analysis as scripts/run_freeform.py; only the texts and their extractions come
from bank/freeform_<set>_*.jsonl. No API call: a missing text or extraction raises KeyError.

Usage: py -3.12 scripts/run_freeform_ext.py --set gemini --seed0 576000 --n 100 --tag ffGemini [--procs 2]
       [--extractor <model id>]
Writes results/direction_a_<tag>.json in the format of run_direction_a.py.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import commneg.protocol as protocol
from commneg.config import with_
from commneg.freeform_ext import SetLLM, SetProvider
from commneg.parallel import pmap
from run_direction_a import arm_cfg, summarize, TAC

protocol.Provider = SetProvider               # also runs in spawned workers, which import this module


def _one(args):
    arm, D, ch, i, seed, extractor = args
    cfg = with_(arm_cfg(arm, D, ch, TAC[i % 4], (0.0, 1.0), "true", "tactic"), llm=dict(bank_extractor=extractor))
    res, _ = protocol.run_negotiation(cfg, seed, llm=SetLLM(cfg.llm, seed), keep_rows=False)
    return dict(arm=arm, D=D, ch=ch, i=i, seed=seed, tactic=TAC[i % 4], Jt=res["Jt"], agree=res["agreement"],
                in_doubt=res["in_doubt"], rounds=res["rounds"], Uop=res["Uop"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--seed0", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extractor", default="", help="extractor model id ('' = LLM_MODEL_ID)")
    ap.add_argument("--arms", default="EU-blind,EU-ge")
    ap.add_argument("--D", default="8,12")
    ap.add_argument("--channels", default="clean,bursty15,bursty30,indep30")
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.environ["COMMNEG_FF_SET"] = a.set                 # before the workers are spawned
    arms, Ds, chans = a.arms.split(","), [int(x) for x in a.D.split(",")], a.channels.split(",")
    t0 = time.time()
    items = [(arm, D, ch, i, a.seed0 + i, a.extractor) for arm in arms for D in Ds for ch in chans for i in range(a.n)]
    recs = pmap(_one, items, a.procs)
    with open(f"results/direction_a_{a.tag}.json", "w") as f:
        json.dump(dict(args=vars(a), records=recs), f)
    print(f"[{a.tag}] {len(recs)} negotiations, seeds {a.seed0}..{a.seed0 + a.n - 1}, free-form set '{a.set}', "
          f"extractor {a.extractor or 'default'} ({time.time() - t0:.0f}s)")
    summarize(recs, arms, Ds, chans)


if __name__ == "__main__":
    main()
