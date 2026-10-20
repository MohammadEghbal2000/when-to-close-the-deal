"""How strong must LLM gap-hallucination be before communication evidence matters?
Sweeps the mock LLM's gap behaviour and reports the clean-recalibrated overconfidence
gap in each impaired condition plus G2 dAUC. Output: results/sweep_c.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg, with_
from run_pilot import collect, recal_fit, recal_og, g2_delta_auc, CONDITIONS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 160
out = []
for halluc, p_ref, strength, link in [(0.0, 0.3, 1, "wide"), (0.5, 0.3, 1, "wide"), (1.0, 0.3, 2, "wide"),
                                      (1.0, 0.6, 2, "wide"), (1.0, 0.6, 2, "narrow")]:
    cfg = with_(SimCfg(), llm=dict(p_gap_hallucination=halluc, halluc_strength=strength),
                provider=dict(p_ref=p_ref))
    negs = {n: collect(with_(cfg, channel=dict(name=n, target_miss=m, link=link)), N, 100_000)
            for n, m in CONDITIONS}
    ab = recal_fit(negs["clean"][: N // 2])
    row = dict(halluc=halluc, p_ref=p_ref, strength=strength, link=link)
    for n, _ in CONDITIONS:
        og, ci, _ = recal_og(negs[n][N // 2:], ab)
        res = [g["res"] for g in negs[n]]
        row[n] = dict(OG_recal=round(og, 3), ci=[round(c, 3) for c in ci],
                      unsup=round(sum(r["n_unsupported"] for r in res) / max(1, sum(r["n_cues"] for r in res)), 3))
    g2 = g2_delta_auc([g for n, _ in CONDITIONS[1:] for g in negs[n]])
    row["G2_dAUC"] = round(g2["dauc"], 4); row["G2_ci"] = [round(c, 4) for c in g2["ci"]]
    out.append(row)
    print(f"halluc={halluc} p_ref={p_ref} strength={strength} link={link}:  "
          + "  ".join(f"{n}: {row[n]['OG_recal']:+.3f}{row[n]['ci']} unsup {row[n]['unsup']}" for n, _ in CONDITIONS[1:])
          + f"  | dAUC {row['G2_dAUC']:+.4f} {row['G2_ci']}", flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/sweep_c.json", "w"), indent=1)
