"""Validation phase (Proposal v2, Sec. 5.3-5.4, 6.2) + a small dry test run.

1. Validation runs with the executed mode drawn at random each round
   (method RANDOM), all bids computed in shadow mode, label Y_t.
2. Fit P: Y ~ logit C_model + rho - A - g  (sign-constrained), and
   B2: Y ~ logit C_model (same treatment: fairness rule).
3. Held-out AUC (H2 on the decision event).
4. tau_H risk-controlled (upper 95% bound of full-mode error <= 10%);
   tau_L by grid search on validation cost.
5. Dry test: B0, B1, B2, P on fresh seeds; paired comparison of Jt.

Usage: python scripts/fit_gate.py [n_val_per_cell] [n_test_per_cell]
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, with_
from commneg.protocol import run_negotiation
from commneg.gate import logit
from commneg.metrics import fit_logistic, auc, cluster_bootstrap, risk_controlled_threshold

CH = [("clean", 0.0, "wide"), ("indep", 0.15, "wide"), ("bursty", 0.15, "wide"), ("delay", 0.15, "wide"),
      ("bursty", 0.15, "narrow")]
TAC = ["boulware", "linear", "conceder", "tft"]


def cells(cfg):
    for name, miss, link in CH:
        for tac in TAC:
            yield (name, link, tac), with_(cfg, channel=dict(name=name, target_miss=miss, link=link),
                                          provider=dict(tactic=tac))


def X_of(rows, cols):
    f = {"1": lambda r: 1.0, "lc": lambda r: logit(r["c_dec"]), "rho": lambda r: r["rho"],
         "negA": lambda r: -r["A"], "negg": lambda r: -r["g"]}
    return np.array([[f[c](r) for c in cols] for r in rows])


def main():
    nv = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    nt = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    base = SimCfg()
    t0 = time.time()
    # ---- 1. validation data ----
    val = []
    for key, c in cells(base):
        for s in range(nv):
            res, rows = run_negotiation(with_(c, agent=dict(method="RANDOM")), 200_000 + s)
            for r in rows:
                r["cell"] = key; r["neg"] = (key, s)
            val.append(rows)
    # ---- decision-confidence calibration on rounds where the model claims acceptance ----
    print("P_acc calibration on 'target' rounds (model says: provider accepts this bid):")
    for name, _, link in CH:
        rr = [r for g in val for r in g if r["cell"][0] == name and r["cell"][1] == link and r["plan"] == "target"]
        if rr:
            cd = np.array([r["c_dec"] for r in rr]); ac = np.array([r["acc_full"] for r in rr])
            print(f"  {name:7s} {link:6s} n={len(rr):4d}  mean P_acc {cd.mean():.3f}  actual accept {ac.mean():.3f}  "
                  f"gap {cd.mean() - ac.mean():+.3f}  AUC {auc(cd, ac):.3f}   by tactic (pred/actual): "
                  + " ".join(f"{tc[:4]} {np.mean([r['c_dec'] for r in rr if r['cell'][2] == tc]):.2f}/"
                             f"{np.mean([r['acc_full'] for r in rr if r['cell'][2] == tc]):.2f}"
                             for tc in TAC if any(r['cell'][2] == tc for r in rr)))
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(val))
    fit_set = [r for i in idx[: len(val) // 2] for r in val[i]]
    hold = [val[i] for i in idx[len(val) // 2:]]
    yf = np.array([r["Y"] for r in fit_set])
    P_cols, B_cols = ["1", "lc", "rho", "negA", "negg"], ["1", "lc"]
    thP = fit_logistic(X_of(fit_set, P_cols), yf, nonneg=[False, True, True, True, True])
    thB = fit_logistic(X_of(fit_set, B_cols), yf, nonneg=[False, True])
    # ---- 3. held-out AUC ----
    groups = [(X_of(g, P_cols) @ thP, X_of(g, B_cols) @ thB, np.array([r["Y"] for r in g])) for g in hold if g]

    def d_auc(gs):
        y = np.concatenate([c for *_, c in gs])
        return auc(np.concatenate([a for a, _, _ in gs]), y) - auc(np.concatenate([b for _, b, _ in gs]), y)
    yh = np.concatenate([c for *_, c in groups])
    aP = auc(np.concatenate([a for a, _, _ in groups]), yh); aB = auc(np.concatenate([b for _, b, _ in groups]), yh)
    ci = cluster_bootstrap(groups, d_auc, n_boot=500)
    print(f"validation rounds: {len(fit_set)} fit / {len(yh)} held-out; base rate P(Y=1) = {yf.mean():.3f}")
    yh_all = np.array([r["Y"] for r in fit_set])
    print(f"AUC of raw decision confidence for Y (fit half): {auc([r['c_dec'] for r in fit_set], yh_all):.4f}")
    print(f"theta_P (th0, th1 logitC, th2 rho, th3 A, th4 g) = {np.round(thP, 3).tolist()}")
    print(f"theta_B2 (a, b) = {np.round(thB, 3).tolist()}")
    print(f"held-out AUC: P {aP:.4f}  B2 {aB:.4f}  dAUC {aP - aB:+.4f}  95% CI [{ci[0]:+.4f},{ci[1]:+.4f}]")
    # ---- 4. thresholds ----
    allr = [r for g in val for r in g]
    sig = lambda z: 1 / (1 + np.exp(-z))
    CP = sig(X_of(allr, P_cols) @ thP); CB = sig(X_of(allr, B_cols) @ thB)
    err = 1 - np.array([r["Y"] for r in allr])
    tauP, tauB = risk_controlled_threshold(CP, err), risk_controlled_threshold(CB, err)
    print(f"risk-controlled tau_H: P {tauP:.3f} (coverage {np.mean(CP >= tauP):.2f})   "
          f"B2 {tauB:.3f} (coverage {np.mean(CB >= tauB):.2f})")
    # tau_L grid search on validation seeds (mean Jt)
    def mean_Jt(method, theta, tau_h, tau_l, seeds):
        kw = dict(method=method, tau_h=tau_h, tau_l=tau_l)
        kw["theta" if method == "P" else "theta_b2"] = tuple(theta)
        return np.mean([run_negotiation(with_(c, agent=kw), 200_000 + s, keep_rows=False)[0]["Jt"]
                        for _, c in cells(base) for s in seeds])
    taus = {}
    for m, th, th_h in (("P", thP, tauP), ("B2", thB, tauB)):
        grid = [g for g in (0.2, 0.3, 0.4, 0.5, 0.6) if g < th_h]
        scores = {g: mean_Jt(m, th, th_h, g, range(min(nv, 12))) for g in grid}
        taus[m] = (th_h, min(scores, key=scores.get))
        print(f"tau_L {m}: " + " ".join(f"{g}:{v:.4f}" for g, v in scores.items()) + f" -> {taus[m][1]}")
    # ---- 5. dry test ----
    methods = {"B0": dict(method="B0"), "B1": dict(method="B1"),
               "B2": dict(method="B2", theta_b2=tuple(thB), tau_h=taus["B2"][0], tau_l=taus["B2"][1]),
               "P": dict(method="P", theta=tuple(thP), tau_h=taus["P"][0], tau_l=taus["P"][1]),
               "ORACLE": dict(method="ORACLE"), "INFO": dict(method="INFO")}
    table = {}
    for key, c in cells(base):
        for s in range(nt):
            for m, kw in methods.items():
                res, rows = run_negotiation(with_(c, agent=kw), 300_000 + s, keep_rows=True)
                full = [r for r in rows if r["mode"] == 2]
                table.setdefault(m, []).append(dict(cell=key, seed=s, Jt=res["Jt"], agr=res["agreement"],
                                                    Upr=res["Upr"], full=len(full), rounds=len(rows),
                                                    full_err=sum(1 - r["Y"] for r in full)))
    print(f"\n{'method':7s} {'Jt clean':>9s} {'Jt impaired':>12s} {'agree':>6s} {'full share':>10s} {'full err':>9s}")
    for m, rows in table.items():
        cl = [r["Jt"] for r in rows if r["cell"][0] == "clean"]
        im = [r["Jt"] for r in rows if r["cell"][0] != "clean"]
        fs = sum(r["full"] for r in rows) / max(1, sum(r["rounds"] for r in rows))
        fe = sum(r["full_err"] for r in rows) / max(1, sum(r["full"] for r in rows))
        print(f"{m:7s} {np.mean(cl):9.4f} {np.mean(im):12.4f} {np.mean([r['agr'] for r in rows]):6.3f} "
              f"{fs:10.3f} {fe:9.3f}")
    dP = np.array([p["Jt"] - b["Jt"] for p, b in zip(table["P"], table["B2"]) if p["cell"][0] != "clean"])
    dz = dP.mean() / dP.std(ddof=1) if dP.std() > 0 else 0
    print(f"\nH-P (impaired, paired): mean(P - B2) Jt = {dP.mean():+.5f}, sd {dP.std(ddof=1):.4f}, d_z = {dz:+.3f}, "
          f"P better in {np.mean(dP < 0):.2f}, tied {np.mean(dP == 0):.2f}")
    dC = np.array([p["Jt"] - b["Jt"] for p, b in zip(table["P"], table["B2"]) if p["cell"][0] == "clean"])
    print(f"H3 (clean): mean(P - B2) = {dC.mean():+.5f}, sd_d = {dC.std(ddof=1):.4f}")
    os.makedirs("results", exist_ok=True)
    json.dump(dict(thP=thP.tolist(), thB=thB.tolist(), aucP=aP, aucB=aB, dauc_ci=ci, taus=taus,
                   table={m: v for m, v in table.items()}), open("results/fit_gate.json", "w"), default=str)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
