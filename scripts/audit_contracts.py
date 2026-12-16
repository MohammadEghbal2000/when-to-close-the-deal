"""Post-hoc audit of the main study (contract states, accept versus wait): replays EU-blind and EU-ge on the six impaired
cells with extra logging only, and checks that every replayed negotiation matches the stored record.

Contract states. Under the receipt rule (paper Sec. III-D) the proposer commits when it receives the accept,
the accepter when it receives the acknowledgment. Each negotiation ends in one state:
  none       no accept was sent
  lost       an accept was sent but never reached the proposer (no contract, cost 1)
  doubt      the proposer received the accept, no acknowledgment reached the accepter ("in doubt")
  confirmed  both sides committed
  crossed    both sides sent an accept (crossing accepts)
and the accepter is the DSO (it accepted the provider's offer) or the provider.

Accept versus wait. At each planning step the script records max_c Q(c) ("best") and the hold value ("cont").
It counts steps where waiting beats every bid (best < cont) and DSO accept decisions worth less than waiting
(Uop * RD < cont).

Usage: py -3.12 scripts/audit_contracts.py main 810000 1000   (writes results/audit_contracts_<tag>.json)
"""
import json, os, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import commneg.protocol as protocol
import commneg.deadline as DL
from commneg.dso import DSOAgent
from commneg.provider import Provider
import run_direction_a as R

ARMS = ["EU-blind", "EU-ge"]
IMPAIRED = [(D, ch) for D in (8, 12) for ch in ("bursty15", "bursty30", "indep30")]
EPS = 1e-12
LAST, CALLS = {}, []
_plan = DL.plan_values


def _rec_plan(*a, **k):
    Q, cont, RD = _plan(*a, **k)
    CALLS.append((float(Q.max()) if len(Q) else 0.0, cont, RD))
    return Q, cont, RD


class RecDSO(DSOAgent):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        LAST["dso"], self.accept_dec = self, None

    def act(self, t, received, oracle=None):
        n0 = len(CALLS)
        out, row = super().act(t, received, oracle)
        if out["kind"] == "accept" and len(CALLS) > n0 and self.accept_dec is None:
            best, cont, RD = CALLS[-1]
            self.accept_dec = dict(t=t, v_rd=float(self.dom.Uop[out["bid"]]) * RD, best=best, cont=cont)
        return out, row


class RecProv(Provider):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        LAST["prov"] = self


def classify(dso, prov):
    """(state, accepter) from the final commitments; see the module docstring."""
    d_acc, p_acc = dso.pending_accept is not None, prov.pending_accept is not None
    if d_acc and p_acc:
        return "crossed", "both"
    if not (d_acc or p_acc):
        return "none", "-"
    accepter, proposer = (dso, prov) if d_acc else (prov, dso)
    if proposer.committed is None:
        return "lost", "dso" if d_acc else "prov"
    return ("confirmed" if accepter.committed is not None else "doubt"), ("dso" if d_acc else "prov")


def replay(arm, D, ch, i, seed):
    cfg = R.arm_cfg(arm, D, ch, R.TAC[i % 4], (0.0, 1.0), "true", "tactic", "bank", "wide", 0.0, "")
    CALLS.clear()
    res, _ = protocol.run_negotiation(cfg, seed, keep_rows=False)
    dso, prov = LAST["dso"], LAST["prov"]
    state, accepter = classify(dso, prov)
    calls = list(CALLS)
    return dict(arm=arm, D=D, ch=ch, i=i, seed=seed, Jt=res["Jt"], agree=res["agreement"],
                in_doubt=res["in_doubt"], rounds=res["rounds"], state=state, accepter=accepter,
                n_plan=len(calls), n_wait_wins=sum(b < c - EPS for b, c, _ in calls),
                accept_dec=dso.accept_dec)


def main():
    tag, seed0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    stored = {(r["arm"], r["D"], r["ch"], r["i"]): r
              for r in json.load(open(f"results/direction_a_{tag}.json"))["records"] if r["arm"] in ARMS}
    DL.plan_values, protocol.DSOAgent, protocol.Provider = _rec_plan, RecDSO, RecProv
    t0, out, bad = time.time(), [], 0
    for arm in ARMS:
        for D, ch in IMPAIRED:
            for i in range(n):
                r = replay(arm, D, ch, i, seed0 + i)
                s = stored[(arm, D, ch, i)]
                same = (s["seed"] == r["seed"] and abs(s["Jt"] - r["Jt"]) < 1e-12 and s["agree"] == r["agree"]
                        and s["in_doubt"] == r["in_doubt"] and s["rounds"] == r["rounds"])
                bad += not same
                assert (r["state"] == "doubt") == bool(r["in_doubt"]) or r["state"] == "crossed", r
                out.append(r)
            print(f"{arm} D{D} {ch}: done ({time.time() - t0:.0f}s, mismatches so far {bad})", flush=True)
    json.dump(dict(tag=tag, seed0=seed0, n=n, mismatches=bad, records=out),
              open(f"results/audit_contracts_{tag}.json", "w"))
    print(f"\nreplayed {len(out)} negotiations, {bad} differ from the stored records\n")
    for arm in ARMS:
        rs = [r for r in out if r["arm"] == arm]
        c = Counter((r["state"], r["accepter"]) for r in rs)
        print(arm, dict(sorted(c.items())))
        dec = [r["accept_dec"] for r in rs if r["accept_dec"]]
        print(f"  planning steps {sum(r['n_plan'] for r in rs)}, steps where waiting beats every bid "
              f"{sum(r['n_wait_wins'] for r in rs)}; DSO accept decisions {len(dec)}, "
              f"worth less than waiting {sum(d['v_rd'] < d['cont'] - EPS for d in dec)}")


if __name__ == "__main__":
    main()
