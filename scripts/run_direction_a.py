"""Direction A runner: expected-utility closing rule with and without a channel model.

Arms (policy "eu", deterministic proposer):
  EU-blind / EU-heur / EU-ge      Bayesian opponent model (+ optional P_acc calibration)
  INFO-blind / INFO-heur / INFO-ge / INFO-clairv   true provider acceptance (reference)
  B0                              v2 safe tactic (reference)
Same seeds in every arm and condition (common random numbers).

Usage:
  python scripts/run_direction_a.py --seed0 500000 --n 120 --tag dev1 [--cal a b]
         [--arms EU-blind,EU-ge,...] [--D 8,12] [--channels clean,bursty15,bursty30,indep30]
         [--assumed true] [--source template|bank]
Writes results/direction_a_<tag>.json (one record per negotiation) and prints a summary.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, with_
from commneg.protocol import run_negotiation
from commneg.parallel import pmap

TAC = ["boulware", "linear", "conceder", "tft"]
ALL_ARMS = ["B0", "EU-blind", "EU-heur", "EU-ge", "INFO-blind", "INFO-heur", "INFO-ge", "INFO-clairv"]


def channel_kw(spec):
    if spec.startswith("delay"):                      # delay15 = 15% of messages 1-2 rounds late
        return dict(name="delay", delay_frac=float(spec[5:]) / 100.0)
    for name in ("bursty", "indep", "clean"):
        if spec.startswith(name):
            return dict(name=name, target_miss=float(spec[len(name):] or 0) / 100.0)
    raise ValueError(spec)


def arm_cfg(arm, D, ch, tactic, cal, assumed, hold="near", source="template", link="wide", urgency=0.0,
            extractor=""):
    """Arm names: B0 | EU-<cm> | INFO-<cm> | NOISY<sigma>-<cm> | MIX<lambda>-<cm>,
    cm in blind/heur/ge/gek/clairv. MIX<lambda> (E5) = EU with P = lambda P_true + (1-lambda) P_model.
    source: provider utterance source, "template" or "bank" (E1 real-LLM bank)."""
    cfg = with_(SimCfg(), channel=dict(channel_kw(ch), link=link),
                provider=dict(tactic=tactic, utterance_source=source),
                domain=dict(urgency_min_per_round=urgency), llm=dict(bank_extractor=extractor))
    if arm == "B0":
        return with_(cfg, agent=dict(policy="target", method="B0", deadline=D))
    if "@" in arm:                                    # per-arm channel assumption: EU-ge@bursty15
        arm, assumed = arm.split("@")
    meth, cm = arm.split("-")
    noise = 0.0
    mix = 0.0
    if meth.startswith("NOISY"):
        noise, meth = float(meth[5:]), "NOISY"
    elif meth.startswith("MIX"):
        mix, meth = float(meth[3:]), "EU"
    return with_(cfg, agent=dict(policy="eu", method=meth, channel_model=cm, deadline=D,
                                 use_llm_proposer=False, assumed_channel=assumed,
                                 oracle_noise=noise, hold_rule=hold, pacc_mix=mix,
                                 pacc_cal=tuple(cal) if meth == "EU" else (0.0, 1.0)))


def _one(args):
    arm, D, ch, i, seed, cal, assumed, keep, hold, source, link, urgency, extractor = args
    cfg = arm_cfg(arm, D, ch, TAC[i % 4], cal, assumed, hold, source, link, urgency, extractor)
    res, rows = run_negotiation(cfg, seed, keep_rows=keep)
    rec = dict(arm=arm, D=D, ch=ch, i=i, seed=seed, tactic=TAC[i % 4], Jt=res["Jt"],
               agree=res["agreement"], in_doubt=res["in_doubt"], rounds=res["rounds"],
               Uop=res["Uop"])
    if keep and rows and arm.startswith("EU"):
        rec["attempts"] = [(r["t"], r["P_exec"], r.get("acc_exec")) for r in rows
                           if r["plan"] == "attempt"]
    return rec


def summarize(recs, arms, Ds, chans):
    R = {(r["arm"], r["D"], r["ch"], r["i"]): r for r in recs}
    n = max(r["i"] for r in recs) + 1
    print(f"{'D':>3s} {'channel':10s} " + " ".join(f"{a:>13s}" for a in arms) + "   Jt (agreement)")
    for D in Ds:
        for ch in chans:
            cells = []
            for a in arms:
                J = [R[(a, D, ch, i)]["Jt"] for i in range(n) if (a, D, ch, i) in R]
                A = [R[(a, D, ch, i)]["agree"] for i in range(n) if (a, D, ch, i) in R]
                cells.append(f"{np.mean(J):6.3f} ({np.mean(A):.2f})" if J else " " * 13)
            print(f"{D:3d} {ch:10s} " + " ".join(cells))


def paired(recs, a1, a0, D, ch):
    R = {(r["arm"], r["D"], r["ch"], r["i"]): r["Jt"] for r in recs}
    idx = sorted(i for (a, d, c, i) in R if a == a1 and d == D and c == ch and (a0, D, ch, i) in R)
    d = np.array([R[(a1, D, ch, i)] - R[(a0, D, ch, i)] for i in idx])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=500_000)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--D", default="8,12")
    ap.add_argument("--channels", default="clean,bursty15,bursty30,indep30")
    ap.add_argument("--cal", type=float, nargs=2, default=(0.0, 1.0))
    ap.add_argument("--assumed", default="true")
    ap.add_argument("--keep", action="store_true", help="keep per-round attempt records (EU arms)")
    ap.add_argument("--hold", default="near", help="hold rule for eu arms: near | tactic")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--source", default="template", help="provider utterances: template | bank (E1)")
    ap.add_argument("--link", default="wide", help="wide | narrow (E2a: messages split into packets)")
    ap.add_argument("--urgency", type=float, default=0.0,
                    help="E4: earliest start moves this many minutes later each round")
    ap.add_argument("--extractor", default="", help="source bank: extractor model id ('' = LLM_MODEL_ID)")
    a = ap.parse_args()
    arms, Ds, chans = a.arms.split(","), [int(x) for x in a.D.split(",")], a.channels.split(",")
    t0 = time.time()
    items = [(arm, D, ch, i, a.seed0 + i, tuple(a.cal), a.assumed, a.keep, a.hold, a.source, a.link,
              a.urgency, a.extractor)
             for arm in arms for D in Ds for ch in chans for i in range(a.n)]
    recs = pmap(_one, items, a.procs)
    os.makedirs("results", exist_ok=True)
    with open(f"results/direction_a_{a.tag}.json", "w") as f:
        json.dump(dict(args=vars(a), records=recs), f)
    print(f"[{a.tag}] {len(recs)} negotiations, seeds {a.seed0}..{a.seed0 + a.n - 1}, "
          f"cal={tuple(a.cal)}, assumed={a.assumed}, hold={a.hold}, source={a.source}, link={a.link}, "
          f"urgency={a.urgency}, extractor={a.extractor or 'default'} "
          f"({time.time() - t0:.0f}s)")
    summarize(recs, arms, Ds, chans)


if __name__ == "__main__":
    main()
