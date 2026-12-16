"""Post-hoc reporting: the exploratory and descriptive numbers of the paper. Reads stored results only; no new test.

 1. Ledger of the registered tests: estimate, 95% CI, Monte Carlo SE (seed SD / sqrt(n)), bootstrap tail count,
    raw and Holm-adjusted one-sided p, H4b one-sided bound. Uses the frozen bootstrap (B = 10,000, seed 0), so
    estimates and intervals equal the frozen logs. One-sided p = share of resamples on the null side.
 2. Radio and filter arithmetic of the main paper (Sec. III-E, V-B).
 3. INFO-blind against B0 under 30% loss (main study).
 4. Controls: cue contrasts per arm and cell (descriptive).
 5. Long bursts (devLongBurst): pooling sets (development).
 6. Measured traces: paired model-by-policy contrast (development).
 7. One-state planner ONE-ge (ctlE) against EU-blind, EU-ge and STAT-ge (ctl), exploratory, post hoc.
 8. Contract audit (audit_contracts_main.json, audit_events_main.json), post hoc: states, four scorings of the
    fixed histories, crossings (writes results/audit_crossings_main.csv), dispatch counts, binding rounds.
 9. When agreements close (main study), descriptive.
Sections whose inputs are missing are skipped.

Usage: py -3.12 scripts/report_posthoc.py   (prints; writes results/posthoc_report.json)
"""
import csv, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from analyze_direction_a import boot, diff_matrix, B

IMP = [(D, c) for D in (8, 12) for c in ("bursty15", "bursty30", "indep30")]
BUR = [(D, c) for D in (8, 12) for c in ("bursty15", "bursty30")]
IND = [(8, "indep30"), (12, "indep30")]
CLEAN = [(8, "clean"), (12, "clean")]
ALL = sorted(IMP + CLEAN)
OUT = {}


def load(tag):
    p = f"results/direction_a_{tag}.json"
    if not os.path.exists(p):
        return None, 0
    recs = json.load(open(p))["records"]
    return {(r["arm"], r["D"], r["ch"], r["i"]): r for r in recs}, max(r["i"] for r in recs) + 1


def Jof(R):
    return {k: r["Jt"] for k, r in R.items()}


def stats(M, alt="less", margin=0.0):
    """M: (seeds, cells). Pooled mean, CI, MCSE, bootstrap tail count and one-sided p."""
    bs = boot(M, lambda X: X.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    x = M.mean(1)
    k = int(np.sum(bs >= margin)) if alt == "less" else int(np.sum(bs <= margin))
    return dict(est=float(M.mean()), lo=float(lo), hi=float(hi), mcse=float(x.std(ddof=1) / np.sqrt(len(x))),
                boot_sd=float(bs.std(ddof=1)), k=k, p=k / B, q05=float(np.percentile(bs, 5)),
                q95=float(np.percentile(bs, 95)), n=len(x))


def holm(ps):
    """Holm-adjusted p-values (dict name -> p)."""
    names = sorted(ps, key=ps.get)
    m, run, adj = len(names), 0.0, {}
    for j, nm in enumerate(names):
        run = max(run, min(1.0, (m - j) * ps[nm]))
        adj[nm] = run
    return adj


def fmt_p(k):
    return f"< 1e-4 (0/{B})" if k == 0 else f"{k / B:.4f} ({k}/{B})"


def line(name, s, extra=""):
    print(f"  {name:46s} {s['est']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]  MCSE {s['mcse']:.4f}  {extra}")


def ledger():
    print("1. Registered tests (one-sided p = share of 10,000 resamples on the null side)")
    res = {}
    R, n = load("main")
    if R:
        J = Jof(R)
        d = lambda a, b, cells: diff_matrix(J, n, a, b, cells)
        res["H1"] = stats(d("EU-ge", "EU-blind", IMP))
        res["H3"] = stats(d("EU-ge", "EU-heur", IMP))
        res["H4b"] = stats(d("EU-ge@bursty15", "EU-blind", CLEAN), margin=0.02)
        res["H5"] = stats(d("INFO-ge", "INFO-blind", IMP))
        res["H6"] = stats(d("EU-ge", "B0", ALL))
        adj = holm({h: res[h]["p"] for h in ("H3", "H4b", "H5", "H6")})
        print(" main (H1 alone at one-sided 0.025; Holm over H3, H4b, H5, H6 at one-sided 0.05)")
        line("H1 EU-ge - EU-blind, impaired", res["H1"], f"p {fmt_p(res['H1']['k'])}")
        for h, nm in [("H3", "EU-ge - EU-heur, impaired"), ("H4b", "EU-ge@b15 - EU-blind, clean, margin +0.02"),
                      ("H5", "INFO-ge - INFO-blind, impaired"), ("H6", "EU-ge - B0, all cells")]:
            line(f"{h} {nm}", res[h], f"p {fmt_p(res[h]['k'])}, Holm {adj[h]:.4f}")
            res[h]["holm"] = adj[h]
        print(f"  H4b one-sided 95% upper bound {res['H4b']['q95']:+.4f} (margin +0.02)")
        R2, n2 = load("mainSens")
        if R2:
            line("H1 with the second extractor", stats(diff_matrix(Jof(R2), n2, "EU-ge", "EU-blind", IMP)))
    for tag, name in [("ffFree", "F1"), ("ffRep", "R1")]:
        R, n = load(tag)
        if R:
            res[name] = stats(diff_matrix(Jof(R), n, "EU-ge", "EU-blind", IMP))
            line(f"{name} EU-ge - EU-blind, impaired ({tag})", res[name], f"p {fmt_p(res[name]['k'])}")
    for a, b, name in [("ffFree", "ffBank", "F2"), ("ffRep", "ffRepBank", "R2")]:
        (Ra, n), (Rb, _) = load(a), load(b)
        if Ra and Rb:
            M = diff_matrix(Jof(Ra), n, "EU-ge", "EU-blind", IMP) - diff_matrix(Jof(Rb), n, "EU-ge", "EU-blind", IMP)
            s, bs = stats(M), boot(M, lambda X: X.mean())
            s["p2"] = float(min(1.0, 2 * min(np.mean(bs >= 0), np.mean(bs <= 0))))   # as in analyze_e1_dev.py
            res[name] = s
            line(f"{name} gain({a}) - gain({b}), descriptive", s, f"two-sided p {s['p2']:.4f}")
    (Ra, na), (Rb, nb) = load("ffFree"), load("ffRep")
    if Ra and Rb:
        M = np.vstack([diff_matrix(Jof(Ra), na, "EU-ge", "EU-blind", IMP),
                       diff_matrix(Jof(Rb), nb, "EU-ge", "EU-blind", IMP)])
        res["R5"] = stats(M)
        line("R5 pooled F + R seeds (1,300), descriptive", res["R5"])
    R, n = load("ctl")
    if R:
        J = Jof(R)
        d = lambda a, b, cells: diff_matrix(J, n, a, b, cells)
        M1 = d("EU-ge", "STAT-ge", BUR)
        lo_, hi_ = stats(M1, alt="greater", margin=-0.01), stats(M1, alt="less", margin=0.01)
        res["K1"] = dict(hi_, k=max(lo_["k"], hi_["k"]), p=max(lo_["p"], hi_["p"]), k_lo=lo_["k"], k_hi=hi_["k"])
        res["K2"] = stats(d("EU-ge", "LEAD1-blind", IMP))
        res["K3"] = stats(d("NOCUE-ge", "NOCUE-blind", IMP))
        adj = holm({h: res[h]["p"] for h in ("K1", "K2", "K3")})
        print(" controls (Holm over K1-K3 at one-sided 0.025)")
        line("K1 EU-ge - STAT-ge, bursty, within +-0.01", res["K1"],
             f"p {fmt_p(res['K1']['k'])} (tails {res['K1']['k_lo']}, {res['K1']['k_hi']}), Holm {adj['K1']:.4f}")
        line("K2 EU-ge - LEAD1-blind, impaired", res["K2"], f"p {fmt_p(res['K2']['k'])}, Holm {adj['K2']:.4f}")
        line("K3 NOCUE-ge - NOCUE-blind, impaired", res["K3"], f"p {fmt_p(res['K3']['k'])}, Holm {adj['K3']:.4f}")
        for h in ("K1", "K2", "K3"):
            res[h]["holm"] = adj[h]
    Rd, nd = load("devCtl")
    if Rd:
        x = diff_matrix(Jof(Rd), nd, "NOCUE-ge", "NOCUE-blind", IMP).mean(1)
        print(f"  K3 development (devCtl): seed SD {x.std(ddof=1):.4f}, SE {x.std(ddof=1) / np.sqrt(nd):.4f} "
              f"(the frozen plan printed 0.0017)")
    (Ro, n), (Rg, _) = load("gemO"), load("gemG")
    if Ro and Rg:
        res["G1"] = stats(diff_matrix(Jof(Rg), n, "EU-ge", "EU-blind", IMP))
        M = diff_matrix(Jof(Rg), n, "EU-ge", "EU-blind", IMP) - diff_matrix(Jof(Ro), n, "EU-ge", "EU-blind", IMP)
        lo_, hi_ = stats(M, alt="greater", margin=-0.01), stats(M, alt="less", margin=0.01)
        res["G2"] = dict(hi_, k=max(lo_["k"], hi_["k"]), p=max(lo_["p"], hi_["p"]), k_lo=lo_["k"], k_hi=hi_["k"])
        adj = holm({h: res[h]["p"] for h in ("G1", "G2")})
        print(" open-weight extractor (Holm over G1, G2 at one-sided 0.025)")
        line("G1 EU-ge - EU-blind, impaired (open-weight)", res["G1"], f"p {fmt_p(res['G1']['k'])}, Holm {adj['G1']:.4f}")
        line("G2 gain(open-weight) - gain(main), +-0.01", res["G2"],
             f"p {fmt_p(res['G2']['k'])} (tails {res['G2']['k_lo']}, {res['G2']['k_hi']}), Holm {adj['G2']:.4f}")
        print(f"  G2 upper end, unrounded: {res['G2']['hi']:+.6f}")
        for h in ("G1", "G2"):
            res[h]["holm"] = adj[h]
        for arm in ("EU-blind", "EU-ge"):
            Mx = np.array([[Rg[(arm, D, c, i)]["Jt"] - Ro[(arm, D, c, i)]["Jt"] for D, c in ALL] for i in range(n)])
            line(f"{arm}: open-weight - main reader, 8 cells", stats(Mx))
    OUT["ledger"] = res


def radio_filter():
    from commneg import deadline as DL
    from commneg.config import SimCfg, with_
    print("\n2. Radio and filter arithmetic")
    ccfg = DL.parse_channel("true", with_(SimCfg(), channel=dict(name="bursty", target_miss=0.30)).channel)
    n_in, n_tot = DL.n_attempts_in_budget(ccfg), ccfg.retries + 1
    arrive = [i * ccfg.rto_ms + ccfg.latency_ms for i in range(n_tot)]
    print(f"  attempts arrive at {arrive} ms; budget {ccfg.budget_ms} ms -> {n_in} in time of {n_tot}")
    pg, pb, m = ccfg.p_loss_good, ccfg.p_loss_bad, 0.12
    piB = (m - pg) / (pb - pg)
    ind = DL.per_message_probs(m, n_in, n_tot)
    bur = [(1 - piB) * a + piB * b for a, b in zip(DL.per_message_probs(pg, n_in, n_tot), DL.per_message_probs(pb, n_in, n_tot))]
    out = {}
    for name, (on, late, lost) in [("independent", ind), ("bursty", bur)]:
        print(f"  {name:11s} at 12% packet loss: miss the round {100 * (1 - on):.2f}%, late only {100 * late:.2f}%, "
              f"lost {100 * lost:.3f}%")
        out[name] = dict(miss=1 - on, late=late, lost=lost)
    out["pi_B_bursty12"] = piB
    prm = DL.ge_params(ccfg)
    f = DL.GEFilter(prm)
    T = prm["T"]
    on1 = f.belief(["on"])
    lost1 = f.belief(["lost"])
    print(f"  bursty 30%: T = {np.round(T, 4).tolist()}, stationary P(B) {prm['pi'][1]:.3f}")
    print(f"  after one on-time message: filtered P(B) {on1[1]:.3f}, next-round forecast {(on1 @ T)[1]:.3f}")
    print(f"  after one lost message:    filtered P(B) {lost1[1]:.4f}, next-round forecast {(lost1 @ T)[1]:.3f}")
    out.update(T=T.tolist(), pi=prm["pi"].tolist(), on_filt=on1[1], on_fore=(on1 @ T)[1], lost_filt=lost1[1],
               lost_fore=(lost1 @ T)[1])
    OUT["radio_filter"] = out


def info_b0():
    R, n = load("main")
    if not R:
        return
    print("\n3. INFO-blind and B0 under 30% loss (main, mean Jt)")
    for D, c in [(8, "bursty30"), (8, "indep30"), (12, "bursty30"), (12, "indep30")]:
        a = np.mean([R[("INFO-blind", D, c, i)]["Jt"] for i in range(n)])
        b = np.mean([R[("B0", D, c, i)]["Jt"] for i in range(n)])
        print(f"  D={D:2d} {c:9s} INFO-blind {a:.3f}  B0 {b:.3f}  -> {'INFO-blind worse' if a > b else 'INFO-blind better'}")


def cues():
    R, n = load("ctl")
    if not R:
        return
    J = Jof(R)
    print("\n4. Controls: removing or replacing the LLM's cues, per arm and cell (descriptive)")
    out = {}
    for a, b in [("NOCUE-ge", "EU-ge"), ("NOCUE-blind", "EU-blind"), ("TRUECUE-ge", "EU-ge"),
                 ("TRUECUE-blind", "EU-blind")]:
        cells = [stats(diff_matrix(J, n, a, b, [c])) for c in ALL]
        pos = sum(s["est"] > 0 for s in cells)
        excl = sum(s["lo"] > 0 for s in cells)
        neg_ex = sum(s["hi"] < 0 for s in cells)
        pooled = stats(diff_matrix(J, n, a, b, ALL))
        line(f"{a} - {b}, all cells", pooled, f"cells > 0: {pos}/8, CI above 0: {excl}/8, CI below 0: {neg_ex}/8")
        out[f"{a}-{b}"] = dict(pooled=pooled, cells={f"{D}-{c}": s for (D, c), s in zip(ALL, cells)})
    OUT["cues"] = out


def long_bursts():
    R, n = load("devLongBurst")
    if not R:
        return
    J = Jof(R)
    print("\n5. Long bursts (devLongBurst, development): EU-ge - STAT-ge")
    sets = {"3.3, 10 and 20 rounds": [(D, c) for D in (8, 12) for c in ("bursty30", "bursty30b10", "bursty30b05")],
            "10 and 20 rounds": [(D, c) for D in (8, 12) for c in ("bursty30b10", "bursty30b05")],
            "3.3 rounds": [(8, "bursty30"), (12, "bursty30")]}
    OUT["long_bursts"] = {}
    for nm, cells in sets.items():
        s = stats(diff_matrix(J, n, "EU-ge", "STAT-ge", cells))
        line(f"mean bad period {nm}", s)
        OUT["long_bursts"][nm] = s


def traces():
    try:
        from analyze_trace_blocks import place, node_boot
    except Exception as e:                       # the trace file is not in the repository
        print(f"\n6. Measured traces skipped ({e})")
        return
    print("\n6. Measured traces: (INFO-ge - INFO-blind) - (EU-ge - EU-blind), fitted filter n = 300 (development)")
    OUT["traces"] = {}
    for tag in ("devTrace", "devTraceDec"):
        run = json.load(open(f"results/direction_a_{tag}.json"))
        recs, seed0 = run["records"], run["args"]["seed0"]
        J = {(r["arm"], r["D"], r["i"]): r["Jt"] for r in recs}
        n, Ds = max(r["i"] for r in recs) + 1, sorted({r["D"] for r in recs})
        keys = [(D, i) for i in range(n) for D in Ds]
        dd = lambda a, b: np.array([J[(a, D, i)] - J[(b, D, i)] for D, i in keys])
        d = (dd("INFO-ge@bw300", "INFO-blind") - dd("EU-ge@bw300", "EU-blind"))
        s = stats(d.reshape(n, len(Ds)))
        nodes = np.array([place(seed0 + i, D)[0] for D, i in keys])
        nlo, nhi = np.percentile(node_boot(d, nodes), [2.5, 97.5])
        line(f"{tag}, seeds as clusters", s, f"nodes as clusters [{nlo:+.4f}, {nhi:+.4f}]")
        OUT["traces"][tag] = dict(s, node_lo=float(nlo), node_hi=float(nhi))


def one_state():
    (R, n), (E, ne) = load("ctl"), load("ctlE")
    if not (R and E):
        print("\n7. One-state planner skipped (ctlE missing)")
        return
    assert n == ne
    J = Jof(R)
    J.update(Jof(E))
    print("\n7. One-state planner ONE-ge, seeds 830000-830999 (exploratory, post hoc)")
    out = {}
    for a, b in [("ONE-ge", "EU-blind"), ("EU-ge", "ONE-ge"), ("STAT-ge", "ONE-ge"), ("EU-ge", "EU-blind"),
                 ("STAT-ge", "EU-blind")]:
        out[f"{a}-{b}"] = {}
        for nm, cells in [("impaired", IMP), ("bursty", BUR), ("independent", IND)] + [(f"{D}-{c}", [(D, c)]) for D, c in IMP]:
            s = stats(diff_matrix(J, n, a, b, cells))
            out[f"{a}-{b}"][nm] = s
            if nm in ("impaired", "bursty", "independent") or a == "EU-ge" and b == "ONE-ge" or a == "ONE-ge":
                line(f"{a} - {b}, {nm}", s)
    for a, b, cells in [("ONE-ge", "EU-blind", CLEAN), ("ONE-ge", "EU-ge", IND), ("ONE-ge", "STAT-ge", IND)]:
        k = sum(abs(J[(a, D, c, i)] - J[(b, D, c, i)]) > 1e-12 for D, c in cells for i in range(n))
        print(f"  {a} vs {b} on {'clean' if cells == CLEAN else 'independent'} cells: {k} of {len(cells) * n} differ")
        out[f"ident {a} {b}"] = int(k)
    OUT["one_state"] = out


def audit():
    p = "results/audit_contracts_main.json"
    if not os.path.exists(p):
        print("\n8. Contract audit skipped (no replay yet)")
        return
    A = json.load(open(p))
    recs = A["records"]
    n = A["n"]
    print(f"\n8. Contract audit, main study, impaired cells (replay of {len(recs)} negotiations, "
          f"{A['mismatches']} differ from the stored records)")
    out = dict(mismatches=A["mismatches"], states={})
    names = {("none", "-"): "no accept sent", ("lost", "dso"): "DSO's accept never received",
             ("lost", "prov"): "provider's accept never received", ("doubt", "dso"): "DSO's accept received, no ACK",
             ("doubt", "prov"): "provider's accept received, no ACK", ("confirmed", "dso"): "DSO accepted, confirmed",
             ("confirmed", "prov"): "provider accepted, confirmed", ("crossed", "both"): "both accepted (crossing)"}
    for arm in ("EU-blind", "EU-ge"):
        rs = [r for r in recs if r["arm"] == arm]
        c = Counter((r["state"], r["accepter"]) for r in rs)
        print(f"  {arm}: " + "; ".join(f"{names.get(k, k)} {v}" for k, v in sorted(c.items())))
        for k in sorted(c):
            js = [r["Jt"] for r in rs if (r["state"], r["accepter"]) == k]
            ag = np.mean([r["agree"] for r in rs if (r["state"], r["accepter"]) == k])
            print(f"     {names.get(k, k):38s} n {c[k]:5d}  mean Jt {np.mean(js):.3f}  agreement {ag:.3f}")
        out["states"][arm] = {f"{k[0]}/{k[1]}": v for k, v in c.items()}
        dec = [r["accept_dec"] for r in rs if r["accept_dec"]]
        steps, wins = sum(r["n_plan"] for r in rs), sum(r["n_wait_wins"] for r in rs)
        below = sum(d["v_rd"] < d["cont"] - 1e-12 for d in dec)
        print(f"     planning steps {steps}; waiting worth more than every bid in {wins}; "
              f"DSO accepts {len(dec)}, worth less than waiting {below}")
        out[f"accept vs wait {arm}"] = dict(steps=steps, wait_wins=wins, dso_accepts=len(dec), below=below)
    p = "results/audit_events_main.json"
    if not os.path.exists(p):
        OUT["audit"] = out
        return
    Ev = json.load(open(p))
    key = {(r["arm"], r["D"], r["ch"], r["i"]): r for r in Ev["records"]}
    print(f"  event replay: {len(key)} negotiations, {Ev['mismatches']} differ from the stored records; without a "
          f"crossing the first-receipt cost differs from the frozen cost in {Ev['noncrossing_rule_diff']}")
    # scoring of the fixed histories: (cost, agreement) per negotiation
    rules = {"receipt (frozen)": (lambda r: r["Jt"], lambda r: r["agree"]),
             "first receipt": (lambda r: r["cost_first"], lambda r: r["first_recv"] is not None),
             "crossings fail": (lambda r: 1.0 if r["crossing"] else r["Jt"], lambda r: r["agree"] and not r["crossing"]),
             "confirmation": (lambda r: 1.0 if r["in_doubt"] else r["Jt"], lambda r: r["agree"] and not r["in_doubt"])}
    for rule, (f, g) in rules.items():
        M = np.array([[f(key[("EU-ge", D, c, i)]) - f(key[("EU-blind", D, c, i)]) for D, c in IMP] for i in range(n)])
        Ag = np.array([[g(key[("EU-ge", D, c, i)]) - g(key[("EU-blind", D, c, i)]) for D, c in IMP] for i in range(n)],
                      dtype=float)
        s, sa = stats(M), stats(Ag)
        mb, me = (float(np.mean([f(key[(a, D, c, i)]) for D, c in IMP for i in range(n)])) for a in ("EU-blind", "EU-ge"))
        ab, ae = (float(np.mean([g(key[(a, D, c, i)]) for D, c in IMP for i in range(n)])) for a in ("EU-blind", "EU-ge"))
        line(f"rule {rule}: EU-ge - EU-blind", s, f"(Jt {mb:.3f} -> {me:.3f})")
        line(f"rule {rule}: agreement change", sa, f"({ab:.3f} -> {ae:.3f})")
        out[rule] = dict(gain=s, agree=sa, Jt_blind=mb, Jt_ge=me, ag_blind=ab, ag_ge=ae)
    state = lambda r: ("in doubt" if r["in_doubt"] else "confirmed") if r["agree"] else "no deal"
    sent = lambda r, side: [e for e in r["events"] if e["ev"] == "send_accept" and e["side"] == side]
    rows, out["crossings"], out["dispatch"], out["doubt_rounds"] = [], {}, {}, {}
    for arm in ("EU-blind", "EU-ge"):
        rs = [r for r in key.values() if r["arm"] == arm]
        cr = [r for r in rs if r["crossing"]]
        c = Counter(state(r) for r in cr)
        ign = sum(not r["agree"] and bool(r["ignored"]) for r in cr)
        other = sum(r["agree"] and r["first_recv"]["bid"] != r["bid"] for r in cr)
        new_deal = sum(not r["agree"] and r["first_recv"] is not None for r in cr)
        conflict = sum(r["agree"] and sent(r, "prov")[0]["bid"] != r["bid"] for r in cr)
        print(f"  {arm}: crossings {len(cr)} {dict(sorted(c.items()))}; no deal although the DSO received the "
              f"provider's accept {ign}; first receipt would add {new_deal} deals; deals whose first received accept "
              f"names another bid {other} of {len(cr) - c['no deal']}; deals on a bid other than the provider's accept "
              f"{conflict}")
        out["crossings"][arm] = dict(n=len(cr), states=dict(c), ignored=ign, new_deal=new_deal, other_bid=other,
                                     deal_not_prov_bid=conflict)
        uni = sum(r["sent_prov"] is not None and r["sent_dso"] is None and not r["agree"] for r in rs)
        lit = sum(r["sent_prov"] is not None and not r["agree"] for r in rs)
        print(f"     provider accepted and no contract: unilateral accepts {uni}, all accepts {lit}")
        out["dispatch"][arm] = dict(unilateral=uni, literal=lit)
        doubt = [r for r in rs if r["in_doubt"]]
        kind = lambda r: "crossing" if r["crossing"] else ("provider accepted" if r["sent_prov"] is not None
                                                           else "DSO accepted")
        cnt = Counter((kind(r), "round D" if r["first_commit"]["t"] == r["D"] else "earlier") for r in doubt)
        print(f"     contracts in doubt {len(doubt)}, round in which the contract became binding: "
              f"{dict(sorted(cnt.items()))}")
        out["doubt_rounds"][arm] = {f"{a}/{b}": v for (a, b), v in cnt.items()}
        for r in cr:
            d0, p0 = sent(r, "dso")[0], sent(r, "prov")[0]
            fr, fc, fa = r["first_recv"], r["first_commit"], r["first_ack"]
            rows.append([arm, r["seed"], r["D"], r["ch"], state(r), "" if r["bid"] is None else r["bid"],
                         round(r["Jt"], 6), d0["t"], d0["bid"], p0["t"], p0["bid"],
                         *(("", "", "") if fr is None else (fr["t"], fr["to"], fr["bid"])),
                         *(("", "", "") if fc is None else (fc["t"], fc["side"], fc["bid"])),
                         *(("", "", "") if fa is None else (fa["t"], fa["to"], fa["bid"])),
                         "" if r["pc"] is None else r["pc"], "" if r["dc"] is None else r["dc"],
                         round(r["cost_first"], 6), "frozen: the recorded commitments; none recorded = cost 1"])
    with open("results/audit_crossings_main.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arm", "seed", "D", "channel", "frozen_state", "frozen_bid", "frozen_cost", "dso_accept_round",
                    "dso_accept_bid", "prov_accept_round", "prov_accept_bid", "first_receipt_round", "first_recipient",
                    "first_receipt_bid", "first_commit_round", "first_commit_side", "first_commit_bid",
                    "first_ack_round", "first_ack_recipient", "first_ack_bid", "final_commit_prov", "final_commit_dso",
                    "first_receipt_cost", "cost_rule"])
        w.writerows(rows)
    print(f"  wrote results/audit_crossings_main.csv ({len(rows)} crossings)")
    q1 = key[("EU-ge", 8, "bursty30", 353)]
    print(f"  example EU-ge seed {q1['seed']} D8 bursty30: state {state(q1)}, frozen cost {q1['Jt']:.3f}, "
          f"first-receipt cost {q1['cost_first']:.3f}; events " + "; ".join(
              f"t{e['t']} {e['side']} {e['ev']} {e['bid']}" for e in q1["events"]))
    OUT["audit"] = out


def closing():
    R, n = load("main")
    if not R:
        return
    print("\n9. When agreements close (main, descriptive). End round = round in which both sides had committed; "
          "D if the deadline came first")
    out = {}
    for grp, cells in [("impaired", IMP), ("clean", CLEAN)]:
        for arm in ("B0", "EU-blind", "EU-ge", "INFO-blind", "INFO-ge", "INFO-clairv"):
            rs = [R[(arm, D, c, i)] for D, c in cells for i in range(n)]
            ag = [r for r in rs if r["agree"]]
            n_early = sum(r["rounds"] < r["D"] for r in ag)
            early = n_early / len(ag)
            mean_end = float(np.mean([r["rounds"] / r["D"] for r in ag]))
            print(f"  {grp:8s} {arm:11s} agreement {len(ag) / len(rs):.3f}  confirmed before round D {n_early}/{len(ag)} = {early:.3f}  "
                  f"mean end round / D {mean_end:.3f}")
            out[f"{grp} {arm}"] = dict(agree=len(ag) / len(rs), early=early, mean_end=mean_end)
    OUT["closing"] = out


def main():
    ledger()
    radio_filter()
    info_b0()
    cues()
    long_bursts()
    traces()
    one_state()
    audit()
    closing()
    json.dump(OUT, open("results/posthoc_report.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
