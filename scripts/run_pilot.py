"""Pre-declared pilot (Proposal v2, Sec. 3.3) - DRY RUN with the mock LLM.

Four conditions: clean, independent 15%, bursty 15%, delay only.
Per round: C_model and E_t.  GO only if
  G1: OG >= 0.10 in at least one impaired condition, 95% CI excludes 0
  G2: comm features improve prediction of estimation error (1 - E_t) beyond
      logit C_model, held-out dAUC >= 0.03 (seeds split 50/50).
The executed policy is B0 (safe only), so the dialogue does not depend on the
beliefs being measured.

Usage: python scripts/run_pilot.py --n 200 --tag default [--halluc 0.5] [--cue binary]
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
from commneg.metrics import (ece_equal_mass, overconfidence_gap, auc, cluster_bootstrap,
                             fit_logistic)

CONDITIONS = [("clean", 0.0), ("indep", 0.15), ("bursty", 0.15), ("delay", 0.15)]
TACTICS = ["boulware", "linear", "conceder", "tft"]


def collect(cfg, n, seed0):
    negs = []
    for i in range(n):
        seed = seed0 + i
        c = with_(cfg, provider=dict(tactic=TACTICS[i % 4]), agent=dict(method="B0"))
        res, rows = run_negotiation(c, seed)
        if rows:
            negs.append(dict(res=res, rows=rows))
    return negs


def arr(negs, key):
    return np.concatenate([[r[key] for r in g["rows"]] for g in negs]).astype(float)


def design(rows_list):
    X = np.array([[1.0, logit(r["c_model"]), r["rho"], r["A"], r["g"]] for r in rows_list])
    return X


def g2_delta_auc(negs, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(negs))
    tr, te = [negs[i] for i in idx[: len(negs) // 2]], [negs[i] for i in idx[len(negs) // 2:]]
    rtr = [r for g in tr for r in g["rows"]]
    Xtr, ytr = design(rtr), np.array([1 - r["E"] for r in rtr])
    b_base = fit_logistic(Xtr[:, :2], ytr)
    b_full = fit_logistic(Xtr, ytr)
    groups = []
    for g in te:
        X = design(g["rows"]); y = np.array([1 - r["E"] for r in g["rows"]])
        groups.append((X @ np.r_[b_base, 0, 0, 0], X @ b_full, y))

    def d_auc(gs):
        s0 = np.concatenate([a for a, _, _ in gs]); s1 = np.concatenate([b for _, b, _ in gs])
        y = np.concatenate([c for _, _, c in gs])
        return auc(s1, y) - auc(s0, y)

    point = d_auc(groups)
    lo, hi = cluster_bootstrap(groups, d_auc, n_boot=500)
    return dict(dauc=point, ci=(lo, hi), coef_full=b_full.round(3).tolist(),
                auc_base=d_auc.__defaults__ if False else None)


def recal_fit(negs):
    """B2-style recalibration C' = sigmoid(a + b logit C_model), fitted on clean seeds."""
    rows = [r for g in negs for r in g["rows"]]
    X = np.array([[1.0, logit(r["c_model"])] for r in rows])
    return fit_logistic(X, np.array([r["E"] for r in rows]))


def recal_og(negs, ab):
    def conf(g):
        return 1 / (1 + np.exp(-(ab[0] + ab[1] * logit(np.array([r["c_model"] for r in g["rows"]])))))
    groups = [(conf(g), np.array([r["E"] for r in g["rows"]], float)) for g in negs]
    f = lambda gs: overconfidence_gap(np.concatenate([a for a, _ in gs]), np.concatenate([b for _, b in gs]))
    return f(groups), cluster_bootstrap(groups, f, n_boot=1000), ece_equal_mass(
        np.concatenate([a for a, _ in groups]), np.concatenate([b for _, b in groups]))


def summarize(negs, name):
    C, E = arr(negs, "c_model"), arr(negs, "E")
    groups = [(np.array([r["c_model"] for r in g["rows"]]), np.array([r["E"] for r in g["rows"]]))
              for g in negs]
    og = overconfidence_gap(C, E)
    lo, hi = cluster_bootstrap(groups, lambda gs: overconfidence_gap(
        np.concatenate([a for a, _ in gs]), np.concatenate([b for _, b in gs])), n_boot=1000)
    res = [g["res"] for g in negs]
    n_cues = sum(r["n_cues"] for r in res)
    out = dict(condition=name, negotiations=len(negs), rounds=len(C),
               mean_C=float(C.mean()), P_E=float(E.mean()), OG=og, OG_ci=(lo, hi),
               ECE=ece_equal_mass(C, E), l1_err=float(arr(negs, "l1").mean()),
               top_issue_acc=float(arr(negs, "top_ok").mean()),
               miss_rate=float(np.mean([r["miss_rate"] for r in res])),
               lost_rate=float(np.mean([r["lost_rate"] for r in res])),
               unsupported_cue_rate=float(sum(r["n_unsupported"] for r in res) / max(n_cues, 1)),
               halluc_per_neg=float(np.mean([r["n_halluc"] for r in res])),
               agreement=float(np.mean([r["agreement"] for r in res])),
               Jt=float(np.mean([r["Jt"] for r in res])),
               in_doubt=float(np.mean([r["in_doubt"] for r in res])))
    # by-tactic OG (mechanism (b') should show up for tft under delay)
    out["OG_by_tactic"] = {}
    for tac in TACTICS:
        sub = [g for g in negs if g["res"]["tactic"] == tac]
        out["OG_by_tactic"][tac] = overconfidence_gap(arr(sub, "c_model"), arr(sub, "E"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tag", default="default")
    ap.add_argument("--halluc", type=float, default=None)
    ap.add_argument("--cue", default=None)
    ap.add_argument("--wrong", type=float, default=None)
    ap.add_argument("--link", default="wide")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cfg = SimCfg()
    if a.halluc is not None:
        cfg = with_(cfg, llm=dict(p_gap_hallucination=a.halluc))
    if a.cue is not None:
        cfg = with_(cfg, model=dict(cue_form=a.cue))
    if a.wrong is not None:
        cfg = with_(cfg, provider=dict(p_wrong_hint=a.wrong))
    t0 = time.time()
    report, all_negs = [], {}
    for k, (name, miss) in enumerate(CONDITIONS):
        c = with_(cfg, channel=dict(name=name, target_miss=miss, link=a.link))
        negs = collect(c, a.n, seed0=100_000)          # same seeds in every condition (CRN)
        all_negs[name] = negs
        report.append(summarize(negs, name))
    clean_og = report[0]["OG"]
    for r in report:
        r["OG_minus_clean"] = r["OG"] - clean_og
    # recalibrated diagnosis: fit on clean seeds (first half), evaluate held-out seeds
    half = a.n // 2
    ab = recal_fit(all_negs["clean"][:half])
    for r in report:
        og, ci, ece = recal_og(all_negs[r["condition"]][half:], ab)
        r.update(OG_recal=og, OG_recal_ci=ci, ECE_recal=ece)
    impaired = [n for n, _ in CONDITIONS[1:]]
    pooled = [g for n in impaired for g in all_negs[n]]
    g2 = g2_delta_auc(pooled)
    g1 = any(r["OG"] >= 0.10 and r["OG_ci"][0] > 0 for r in report[1:])          # v2 literal
    g1_recal = any(r["OG_recal"] >= 0.10 and r["OG_recal_ci"][0] > 0 for r in report[1:])
    out = dict(tag=a.tag, config=cfg.to_dict(), conditions=report, G2=g2,
               G1_pass=bool(g1), G1_recal_pass=bool(g1_recal), G2_pass=bool(g2["dauc"] >= 0.03),
               seconds=time.time() - t0)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"pilot_{a.tag}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"== pilot [{a.tag}]  ({out['seconds']:.0f}s)")
    print(f"{'cond':8s} {'meanC':>6s} {'P(E)':>6s} {'OG':>7s} {'95% CI':>17s} {'OG-cl':>6s} "
          f"{'ECE':>6s} {'L1':>5s} {'miss':>5s} {'unsup':>6s} {'agree':>5s} {'Jt':>5s}")
    for r in report:
        print(f"{r['condition']:8s} {r['mean_C']:6.3f} {r['P_E']:6.3f} {r['OG']:+7.3f} "
              f"[{r['OG_ci'][0]:+.3f},{r['OG_ci'][1]:+.3f}] {r['OG_minus_clean']:+6.3f} "
              f"{r['ECE']:6.3f} {r['l1_err']:5.3f} {r['miss_rate']:5.3f} "
              f"{r['unsupported_cue_rate']:6.3f} {r['agreement']:5.2f} {r['Jt']:5.3f}")
        print(f"          recalibrated OG {r['OG_recal']:+.3f} [{r['OG_recal_ci'][0]:+.3f},{r['OG_recal_ci'][1]:+.3f}]  ECE {r['ECE_recal']:.3f}"
              "   raw OG by tactic:", {k: round(v, 3) for k, v in r["OG_by_tactic"].items()})
    print(f"G2 dAUC = {g2['dauc']:+.4f}  CI [{g2['ci'][0]:+.4f},{g2['ci'][1]:+.4f}]  coef(1,logitC,rho,A,g) = {g2['coef_full']}")
    print(f"G1 (v2 literal) pass: {out['G1_pass']}   G1 (recalibrated on clean) pass: {out['G1_recal_pass']}   G2 pass: {out['G2_pass']}   -> literal rule: {'GO' if g1 and out['G2_pass'] else 'NO-GO'};  corrected rule: {'GO' if g1_recal and out['G2_pass'] else 'NO-GO'}  (dry run, mock LLM)")


if __name__ == "__main__":
    main()
