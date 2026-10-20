"""Decision-event pilot for option 1 (replaces the E_t pilot as the go/no-go test).

Executed policy: B0 (safe only), so the dialogue does not depend on the beliefs being
measured. Every round, in shadow: the full-mode bid, its decision confidence P_acc, and
whether the provider WOULD accept it if delivered (exact ground truth).

'target' rounds = rounds where the model claims "the provider accepts this bid", i.e. the
only rounds where trusting the model changes the concession.

G1': after recalibrating P_acc on clean seeds (first half), the held-out overconfidence on
     target rounds is >= 0.10 in at least one impaired condition and its 95% CI excludes 0.
G2': (rho, A, g) improve prediction of acceptance failure on target rounds beyond logit P_acc:
     held-out dAUC >= 0.03 (pooled impaired conditions, negotiations split 50/50).
Also reported: random-bid reliability of P_acc, by-tactic gaps, and the common-ground
mismatch (provider's first-seen DSO offer differs from the model's assumption).

Usage: python scripts/run_pilot_decision.py --n 300 --tag v3
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, with_
from commneg.protocol import run_negotiation
from commneg.gate import logit
from commneg.metrics import ece_equal_mass, auc, cluster_bootstrap, fit_logistic
from commneg.parallel import pmap

CONDITIONS = [("clean", 0.0, "wide"), ("indep", 0.15, "wide"), ("bursty", 0.15, "wide"),
              ("delay", 0.15, "wide"), ("bursty", 0.15, "narrow")]
TACTICS = ["boulware", "linear", "conceder", "tft"]
KEEP = ["t", "plan", "c_dec", "acc_full", "acc_safe", "rho", "A", "g", "diag", "tactic",
        "cg_first_ok", "cg_lost", "c_model", "E", "Y"]


def _one(args):
    cfg, seed = args
    res, rows = run_negotiation(cfg, seed)
    return dict(res={k: res[k] for k in ("agreement", "Jt", "miss_rate", "lost_rate", "tactic")},
                rows=[{k: r.get(k) for k in KEEP} for r in rows])


def target_rows(neg):
    return [r for r in neg["rows"] if r["plan"] == "target"]


def sig(z):
    return 1 / (1 + np.exp(-z))


def recal_fit(negs):
    rr = [r for g in negs for r in target_rows(g)]
    X = np.array([[1.0, logit(r["c_dec"])] for r in rr])
    return fit_logistic(X, np.array([r["acc_full"] for r in rr], float))


def groups_of(negs, ab=None):
    out = []
    for g in negs:
        rr = target_rows(g)
        if not rr:
            continue
        p = np.array([r["c_dec"] for r in rr])
        if ab is not None:
            p = sig(ab[0] + ab[1] * logit(p))
        out.append((p, np.array([r["acc_full"] for r in rr], float)))
    return out


def gap(gs):
    return float(np.concatenate([a for a, _ in gs]).mean() - np.concatenate([b for _, b in gs]).mean())


def g2_delta_auc(negs, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(negs))
    tr = [negs[i] for i in idx[: len(negs) // 2]]
    te = [negs[i] for i in idx[len(negs) // 2:]]

    def XY(gs):
        rr = [r for g in gs for r in target_rows(g)]
        X = np.array([[1.0, logit(r["c_dec"]), r["rho"], r["A"], r["g"]] for r in rr])
        return X, np.array([1 - r["acc_full"] for r in rr], float)

    Xtr, ytr = XY(tr)
    b0 = fit_logistic(Xtr[:, :2], ytr)
    b1 = fit_logistic(Xtr, ytr)
    groups = []
    for g in te:
        X, y = XY([g])
        if len(y):
            groups.append((X[:, :2] @ b0, X @ b1, y))

    def d(gs):
        y = np.concatenate([c for *_, c in gs])
        return auc(np.concatenate([b for _, b, _ in gs]), y) - auc(np.concatenate([a for a, _, _ in gs]), y)

    return dict(dauc=d(groups), ci=cluster_bootstrap(groups, d, n_boot=500),
                coef=b1.round(3).tolist(), n_train=len(ytr))


def summarize(negs, name, link, ab):
    rr = [r for g in negs for r in target_rows(g)]
    P = np.array([r["c_dec"] for r in rr]); Acc = np.array([r["acc_full"] for r in rr], float)
    held = negs[len(negs) // 2:]
    g_raw, g_rec = groups_of(held), groups_of(held, ab)
    out = dict(condition=name, link=link, negotiations=len(negs), target_rounds=len(rr),
               target_share=len(rr) / max(1, sum(len(g["rows"]) for g in negs)),
               mean_Pacc=float(P.mean()), accept=float(Acc.mean()), gap_raw=float(P.mean() - Acc.mean()),
               auc=auc(P, Acc), gap_recal=gap(g_rec), gap_recal_ci=cluster_bootstrap(g_rec, gap, 1000),
               gap_raw_held=gap(g_raw))
    out["by_tactic"] = {}
    for tac in TACTICS:
        s = [r for r in rr if r["tactic"] == tac]
        if s:
            out["by_tactic"][tac] = (len(s), round(float(np.mean([r["c_dec"] for r in s])), 3),
                                     round(float(np.mean([r["acc_full"] for r in s])), 3))
    # random-bid reliability (all Pareto bids, not only the chosen one)
    pairs = np.array([p for g in negs for r in g["rows"] if r["diag"] for p in r["diag"]])
    sel = pairs[:, 0] >= 0.05
    out["random_ece"] = ece_equal_mass(pairs[sel, 0], pairs[sel, 1]) if sel.sum() > 50 else None
    out["random_bins"] = []
    for lo, hi in [(0.05, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        m = (pairs[:, 0] >= lo) & (pairs[:, 0] < hi)
        if m.sum():
            out["random_bins"].append((lo, hi, int(m.sum()), round(float(pairs[m, 0].mean()), 3),
                                       round(float(pairs[m, 1].mean()), 3)))
    # common ground (TFT only)
    tft_rows = [r for g in negs for r in g["rows"] if r["tactic"] == "tft" and r["t"] >= 2]
    out["cg_mismatch_tft"] = float(np.mean([1 - r["cg_first_ok"] for r in tft_rows])) if tft_rows else None
    tt = [r for r in rr if r["tactic"] == "tft"]
    for k in (0, 1):
        s = [r for r in tt if r["cg_first_ok"] == k]
        out[f"tft_accept_cg{k}"] = (len(s), float(np.mean([r["acc_full"] for r in s])) if s else None)
    res = [g["res"] for g in negs]
    out.update(miss_rate=float(np.mean([r["miss_rate"] for r in res])),
               agreement=float(np.mean([r["agreement"] for r in res])),
               Jt=float(np.mean([r["Jt"] for r in res])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--reply_to", action="store_true", help="provider offers carry in-reply-to")
    ap.add_argument("--reactive", type=int, default=1, help="0 = no TFT hypotheses in the model")
    a = ap.parse_args()
    base = with_(SimCfg(), agent=dict(method="B0", diag_samples=8),
                 model=dict(reply_to=a.reply_to, reactive=bool(a.reactive)))
    t0 = time.time()
    negs = {}
    for name, miss, link in CONDITIONS:
        items = [(with_(base, channel=dict(name=name, target_miss=miss, link=link),
                        provider=dict(tactic=TACTICS[i % 4])), 100_000 + i) for i in range(a.n)]
        negs[(name, link)] = pmap(_one, items, a.procs)          # same seeds everywhere (CRN)
        print(f"  ran {name}/{link} ({time.time() - t0:.0f}s)", flush=True)
    ab = recal_fit(negs[("clean", "wide")][: a.n // 2])
    report = [summarize(negs[(n, l)], n, l, ab) for n, _, l in CONDITIONS]
    g2 = g2_delta_auc([g for n, _, l in CONDITIONS[1:] for g in negs[(n, l)]])
    g1 = any(r["gap_recal"] >= 0.10 and r["gap_recal_ci"][0] > 0 for r in report[1:])
    out = dict(tag=a.tag, recal_ab=ab.tolist(), conditions=report, G2=g2, G1_pass=bool(g1),
               G2_pass=bool(g2["dauc"] >= 0.03), G2_strict=bool(g2["ci"][0] > 0),
               seconds=time.time() - t0, config=base.to_dict())
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"pilot_decision_{a.tag}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"\n== decision-event pilot [{a.tag}] ({out['seconds']:.0f}s), recalibration on clean: "
          f"a={ab[0]:+.2f} b={ab[1]:.2f}")
    print(f"{'condition':15s} {'n_tgt':>5s} {'P_acc':>6s} {'acc':>6s} {'gap':>7s} {'AUC':>6s} "
          f"{'recal gap [95% CI]':>24s} {'rand ECE':>8s} {'CG-miss':>7s} {'miss':>5s} {'agree':>5s} {'Jt':>5s}")
    for r in report:
        ece = f"{r['random_ece']:.3f}" if r["random_ece"] is not None else "  -  "
        cg = f"{r['cg_mismatch_tft']:.3f}" if r["cg_mismatch_tft"] is not None else "  -  "
        print(f"{r['condition'] + '/' + r['link']:15s} {r['target_rounds']:5d} {r['mean_Pacc']:6.3f} "
              f"{r['accept']:6.3f} {r['gap_raw']:+7.3f} {r['auc']:6.3f} "
              f"{r['gap_recal']:+7.3f} [{r['gap_recal_ci'][0]:+.3f},{r['gap_recal_ci'][1]:+.3f}] "
              f"{ece:>8s} {cg:>7s} {r['miss_rate']:5.3f} {r['agreement']:5.2f} {r['Jt']:5.3f}")
        print(f"{'':15s} by tactic (n, P_acc, accept): {r['by_tactic']}   "
              f"TFT accept | CG ok: {r['tft_accept_cg1']}, | CG broken: {r['tft_accept_cg0']}")
        print(f"{'':15s} random-bid reliability (lo, hi, n, pred, actual): {r['random_bins']}")
    print(f"G2' dAUC = {g2['dauc']:+.4f}  95% CI [{g2['ci'][0]:+.4f},{g2['ci'][1]:+.4f}]  "
          f"coef(1, logitP, rho, A, g) for FAILURE = {g2['coef']}  (n_train {g2['n_train']})")
    print(f"G1' pass: {out['G1_pass']}   G2' pass (point >= 0.03): {out['G2_pass']}   "
          f"G2' strict (CI > 0): {out['G2_strict']}   -> "
          f"{'GO' if out['G1_pass'] and out['G2_pass'] else 'NO-GO'} (dry run, mock LLM)")


if __name__ == "__main__":
    main()
