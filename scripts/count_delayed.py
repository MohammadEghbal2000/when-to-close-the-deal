"""How many agreements come from an operator offer that reached the provider late (post-hoc, no API calls).

The planner credits an outgoing offer only if it arrives on time (Eq. (9)); a late offer can still be
accepted. This replays arms of a stored run on its first seeds, checks Jt against the stored value, and
counts agreements whose bid is an operator offer that the provider accepted after it arrived late.

  py -3.12 scripts/count_delayed.py main --n 300 --arms EU-blind,EU-ge,INFO-blind,INFO-ge
"""
import argparse, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from run_direction_a import TAC, arm_cfg
from commneg import protocol
from commneg.channel import Channel
from commneg.parallel import pmap

_LAST = {}


class LogChannel(Channel):        # the class itself: importing run_ext replaces protocol.Channel by a function
    def transmit(self, direction, t, n_bytes):
        st, late, k = super().transmit(direction, t, n_bytes)
        if direction == 1:
            _LAST["late_d2p"][t] = late
        return st, late, k


class LogProvider(protocol.Provider):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        _LAST["prov"] = self


def delayed_offer_deal(res, prov, late_d2p):
    """1 if the contract is an operator offer the provider accepted after it arrived late."""
    s = prov.pending_accept
    return int(bool(res["agreement"]) and s is not None and res["bid"] == prov.pending_bid
               and late_d2p.get(s, 0) > 0)


def _one(item):
    arm, D, ch, i, seed, a = item
    protocol.Channel, protocol.Provider = LogChannel, LogProvider
    _LAST.clear(); _LAST["late_d2p"] = {}
    cfg = arm_cfg(arm, D, ch, TAC[i % 4], tuple(a["cal"]), a["assumed"], a["hold"], a["source"], a["link"],
                  a["urgency"], a["extractor"])
    res, _ = protocol.run_negotiation(cfg, seed, keep_rows=False)
    return (arm, D, ch, seed), res["Jt"], res["agreement"], delayed_offer_deal(res, _LAST["prov"], _LAST["late_d2p"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--arms", default="EU-blind,EU-ge")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    run = json.load(open(f"results/direction_a_{a.tag}.json"))
    args = run["args"]
    stored = {(r["arm"], r["D"], r["ch"], r["seed"]): r["Jt"] for r in run["records"]}
    chans = [c for c in args["channels"].split(",") if c != "clean"]
    items = [(arm, D, ch, i, args["seed0"] + i, args) for arm in a.arms.split(",")
             for D in (8, 12) for ch in chans for i in range(a.n)]
    tot = defaultdict(lambda: [0, 0, 0])
    mismatch = 0
    for key, jt, agree, late in pmap(_one, items, processes=a.procs):
        mismatch += abs(jt - stored[key]) > 1e-12
        t = tot[key[0]]
        t[0] += 1; t[1] += agree; t[2] += late
    print(f"'{a.tag}', first {a.n} seeds, impaired cells; replay differs from stored Jt in {mismatch} negotiations")
    for arm, (n, agree, late) in tot.items():
        print(f"  {arm:11s} {n} negotiations, {agree} agreements, {late} through a late operator offer "
              f"({late / max(agree, 1):.1%} of agreements)")


if __name__ == "__main__":
    main()
