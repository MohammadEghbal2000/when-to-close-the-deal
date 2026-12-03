"""How often the validator rejects LLM-written offers (development, no API calls).

Replays the LLM arms of a stored run from the proposal cache with per-round rows kept, and counts the
offers the LLM wrote, how many the validator rejected (below the operator's reservation floor, or
infeasible only), and the rounds in which all offers were rejected and the safe tactic bid was sent.

  py -3.12 scripts/count_validator.py devLLM100p236 [--procs 2]
"""
import argparse, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import run_ext                                         # installs the extension agent and channels
from run_direction_a import TAC
from commneg.parallel import pmap
from commneg.protocol import get_domain, run_negotiation


def count_rows(rows, Uop, u_min):
    """Counts for one negotiation from its DSO rows (rows without LLM offers are skipped)."""
    c = dict(rounds=0, offers=0, distinct=0, valid=0, below_floor=0, infeasible=0, all_rejected=0)
    for r in rows:
        if "llm_bids" not in r:
            continue
        bids = list(dict.fromkeys(r["llm_bids"]))        # the validator checks distinct offers
        n_bad = len(bids) - r["llm_valid"]
        n_floor = sum(Uop[b] < u_min for b in bids)        # a bid below the floor is always rejected
        c["rounds"] += 1
        c["offers"] += len(r["llm_bids"])
        c["distinct"] += len(bids)
        c["valid"] += r["llm_valid"]
        c["below_floor"] += n_floor
        c["infeasible"] += n_bad - n_floor               # rejected although above the floor
        c["all_rejected"] += int(r["llm_sent"] == 0)
    return c


def _one(item):
    arm, D, ch, i, seed, a = item
    cfg = run_ext.arm_cfg(arm, D, ch, TAC[i % 4], tuple(a["cal"]), a["assumed"], a["hold"], a["source"],
                          a["link"], a["urgency"], a["extractor"])
    res, rows = run_negotiation(cfg, seed, keep_rows=True)
    return (arm, D, ch, seed), res["Jt"], count_rows(rows, get_domain(cfg.domain).Uop, cfg.agent.u_min)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    run = json.load(open(f"results/direction_a_{a.tag}.json"))
    args = run["args"]
    stored = {(r["arm"], r["D"], r["ch"], r["seed"]): r["Jt"] for r in run["records"]}
    arms = [x for x in args["arms"].split(",") if x.startswith("LLM")]
    Ds = [int(d) for d in str(args["D"]).split(",")]
    items = [(arm, D, ch, i, args["seed0"] + i, args) for arm in arms for D in Ds
             for ch in args["channels"].split(",") for i in range(args["n"])]
    tot = defaultdict(lambda: defaultdict(int))
    mismatch = 0
    for key, Jt, c in pmap(_one, items, processes=a.procs):
        mismatch += abs(Jt - stored[key]) > 1e-12          # the replay must reproduce the stored run
        arm = key[0]
        for k, v in c.items():
            tot[arm][k] += v
    print(f"'{a.tag}': validator on LLM-written offers, {args['n']} seeds, D = {Ds}, "
          f"channels {args['channels']}; replay differs from the stored run in {mismatch} of {len(items)}")
    print(f"{'arm':12s} {'rounds':>7s} {'offers':>7s} {'distinct':>8s} {'rejected':>9s} {'share':>6s} "
          f"{'floor':>6s} {'infeas':>6s} {'all rej.':>8s}")
    for arm in arms:
        t = tot[arm]
        rej = t["distinct"] - t["valid"]
        print(f"{arm:12s} {t['rounds']:7d} {t['offers']:7d} {t['distinct']:8d} {rej:9d} "
              f"{rej / max(t['distinct'], 1):6.3f} {t['below_floor']:6d} {t['infeasible']:6d} {t['all_rejected']:8d}")
    print("rejected = distinct offers the validator dropped; floor = below the operator's reservation floor;"
          " infeas = above the floor but infeasible; all rej. = rounds in which the safe tactic bid was sent")


if __name__ == "__main__":
    main()
