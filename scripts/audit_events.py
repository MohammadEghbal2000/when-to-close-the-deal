"""Event-level replay of the main study's EU arms (review round 3, A1 and A3). Frozen files untouched.

Replays every negotiation of EU-blind and EU-ge in the six impaired cells of the main study with the frozen code and logs, for
both agents, every accept and acknowledgment sent and received, every commitment, and every operator offer below
the operator's floor. Each replay is checked against the stored record (cost, agreement, doubt flag, end round).

Derived per negotiation (results/audit_events_<tag>.json):
  crossing      both agents sent an accept at some point
  first_recv    first accept that reached the other side: round, recipient, bid. The provider moves first in a
                round, so its receipt comes before the operator's receipt of the same round.
  first_commit  first commitment: round, side, bid
  first_ack     first acknowledgment that reached an accepter: round, recipient, bid
  pc, dc        final commitments of the provider and the operator (bid index or None)
  ignored       accepts that reached the operator after it had sent its own accept (it then re-sends its own)
  cost_first    normalized cost if the first received accept had made the contract (1 if none arrived by D)
  low           operator offers below the floor, as (round, operator utility)
  events        the full accept/ack/commit log, kept for crossings and contracts in doubt

The frozen rule (commneg/protocol.py): the provider commits to every accept it receives, also with its own accept
pending; the operator commits to a received accept only if it has no accept of its own pending, and otherwise
re-sends its own accept until acknowledged. A contract exists if at least one side committed and the two
commitments do not differ.

Usage: py -3.12 -u scripts/audit_events.py main 810000 1000   (about 2 h, one process)
"""
import json, os, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import commneg.protocol as protocol
from commneg.dso import DSOAgent
from commneg.provider import Provider
import run_direction_a as R

ARMS = ["EU-blind", "EU-ge"]
# no crossing is possible on the clean link: an accept sent in round t is delivered before the other side acts again
CELLS = [(D, c) for D in (8, 12) for c in ("bursty15", "bursty30", "indep30")]
EV, LAST = [], {}


def _log_in(side, t, received, seen):
    for m in received:
        if m["kind"] in ("accept", "ack") and (m["seq"], m["kind"]) not in seen:
            seen.add((m["seq"], m["kind"]))
            EV.append(dict(t=t, side=side, ev="recv_" + m["kind"], bid=int(m["bid"]), sent=int(m["seq"])))


def _log_out(side, t, out, before, agent, floor=None):
    if out["kind"] in ("accept", "ack"):
        EV.append(dict(t=t, side=side, ev="send_" + out["kind"], bid=int(out["bid"])))
    elif out["kind"] == "offer" and floor is not None and agent.dom.Uop[out["bid"]] < floor - 1e-12:
        EV.append(dict(t=t, side=side, ev="low_offer", bid=int(out["bid"]), u=float(agent.dom.Uop[out["bid"]])))
    if agent.committed is not None and agent.committed != before:
        EV.append(dict(t=t, side=side, ev="commit", bid=int(agent.committed)))


class RecDSO(DSOAgent):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._ev_seen = set()
        LAST["dso"] = self

    def act(self, t, received, oracle=None):
        _log_in("dso", t, received, self._ev_seen)
        before = self.committed
        out, row = super().act(t, received, oracle)
        _log_out("dso", t, out, before, self, self.acfg.u_min)
        return out, row


class RecProv(Provider):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._ev_seen = set()
        LAST["prov"] = self

    def act(self, t, received):
        _log_in("prov", t, received, self._ev_seen)
        before = self.committed
        out = super().act(t, received)
        _log_out("prov", t, out, before, self)
        return out


def derive(ev, dom):
    """Summary fields of one negotiation from its event log (see the module docstring)."""
    sent = {s: [e for e in ev if e["ev"] == "send_accept" and e["side"] == s] for s in ("dso", "prov")}
    recv = [e for e in ev if e["ev"] == "recv_accept"]
    commits = [e for e in ev if e["ev"] == "commit"]
    acks = [e for e in ev if e["ev"] == "recv_ack"]
    d0 = sent["dso"][0]["t"] if sent["dso"] else None
    first = recv[0] if recv else None
    pick = lambda e, k: None if e is None else dict(t=e["t"], **{k: e["side"]}, bid=e["bid"])
    return dict(crossing=bool(sent["dso"] and sent["prov"]),
                sent_dso=d0, sent_prov=sent["prov"][0]["t"] if sent["prov"] else None,
                first_recv=pick(first, "to"), first_commit=pick(commits[0] if commits else None, "side"),
                first_ack=pick(acks[0] if acks else None, "to"),
                ignored=[dict(t=e["t"], bid=e["bid"]) for e in recv
                         if e["side"] == "dso" and d0 is not None and e["t"] > d0],
                cost_first=float(dom.J[first["bid"]] / dom.J0) if first else 1.0,
                low=[(e["t"], round(e["u"], 6)) for e in ev if e["ev"] == "low_offer"])


def replay(arm, D, ch, i, seed):
    cfg = R.arm_cfg(arm, D, ch, R.TAC[i % 4], (0.0, 1.0), "true", "tactic", "bank", "wide", 0.0, "")
    EV.clear()
    res, _ = protocol.run_negotiation(cfg, seed, keep_rows=False)
    dso, prov = LAST["dso"], LAST["prov"]
    ev = list(EV)
    rec = dict(arm=arm, D=D, ch=ch, i=i, seed=seed, Jt=res["Jt"], agree=res["agreement"],
               in_doubt=res["in_doubt"], rounds=res["rounds"], bid=None if res["bid"] is None else int(res["bid"]),
               pc=None if prov.committed is None else int(prov.committed),
               dc=None if dso.committed is None else int(dso.committed), **derive(ev, dso.dom))
    if rec["crossing"] or rec["in_doubt"]:
        rec["events"] = ev
    return rec


def main():
    tag, seed0, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    stored = {(r["arm"], r["D"], r["ch"], r["i"]): r
              for r in json.load(open(f"results/direction_a_{tag}.json"))["records"] if r["arm"] in ARMS}
    protocol.DSOAgent, protocol.Provider = RecDSO, RecProv
    t0, out, bad, nc_diff = time.time(), [], 0, 0
    for arm in ARMS:
        for D, ch in CELLS:
            for i in range(n):
                r = replay(arm, D, ch, i, seed0 + i)
                s = stored[(arm, D, ch, i)]
                bad += not (s["seed"] == r["seed"] and abs(s["Jt"] - r["Jt"]) < 1e-12 and s["agree"] == r["agree"]
                            and s["in_doubt"] == r["in_doubt"] and s["rounds"] == r["rounds"])
                # self-check: without a crossing the frozen rule is the first-receipt rule
                nc_diff += not r["crossing"] and abs(r["cost_first"] - r["Jt"]) > 1e-12
                out.append(r)
            print(f"{arm} D{D} {ch}: done ({time.time() - t0:.0f}s, mismatches so far {bad})", flush=True)
    json.dump(dict(tag=tag, seed0=seed0, n=n, mismatches=bad, noncrossing_rule_diff=nc_diff, records=out),
              open(f"results/audit_events_{tag}.json", "w"))
    print(f"\nreplayed {len(out)} negotiations, {bad} differ from the stored records; without a crossing the "
          f"first-receipt cost differs from the frozen cost in {nc_diff}")
    for arm in ARMS:
        rs = [r for r in out if r["arm"] == arm and r["ch"] != "clean"]
        cr = [r for r in rs if r["crossing"]]
        c = Counter(("doubt" if r["in_doubt"] else "confirmed") if r["agree"] else "no deal" for r in cr)
        print(f"{arm} impaired: crossings {len(cr)} {dict(c)}; no deal although the operator received an accept "
              f"{sum(not r['agree'] and bool(r['ignored']) for r in cr)}; deals whose first received accept names "
              f"another bid {sum(r['agree'] and r['first_recv'] is not None and r['first_recv']['bid'] != r['bid'] for r in cr)}")
        low = [x for r in out if r["arm"] == arm for x in [(r["D"], t) for t, _ in r["low"]]]
        print(f"   offers below the floor: {len(low)}, of them in round D {sum(t == D for D, t in low)}")


if __name__ == "__main__":
    main()
