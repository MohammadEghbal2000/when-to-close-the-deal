"""Quality of the LLM-written offers in bank/proposals.jsonl against the validator.

For every cached response: which of the three offers (ambitious, balanced, conceding) is
feasible and within the operator's reservation, and why the others fail. One table per model
and prompt version. Reads the limits from the prompt itself, so it needs no simulation.
Writes results/proposer_report.txt.

Usage: py -3.12 scripts/report_proposer.py
"""
import os, re, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from commneg.config import SimCfg
from commneg.llm_bank import BANK_DIR, read_jsonl
from commneg.llm_proposer import LABELS, PROPOSALS, parse_proposals
from commneg.protocol import get_domain

LIMITS = re.compile(r"Round (\d+) of (\d+)\.\nLimits for every offer: quantity at most (\d+) kW; start at (\d\d):(\d\d) or later")


def report(rows, dom, u_min):
    ok, feas, cheap, late = [], [], [], []
    for r in rows:
        t, D, cap, h, m = map(int, LIMITS.match(r["user"]).groups())
        f = dom.feasible_mask(cap, h * 60 + m)
        bids = parse_proposals(r["raw"], dom)
        feas.append([bool(f[b]) for b in bids]); cheap.append([bool(dom.Uop[b] >= u_min) for b in bids])
        ok.append([bool(f[b] and dom.Uop[b] >= u_min) for b in bids]); late.append(t > D / 2)
    ok, feas, cheap, late = map(np.array, (ok, feas, cheap, late))
    out = [f"model {rows[0]['model']}, prompt {rows[0]['prompt_version']}: {len(rows)} responses",
           f"{'offer':10s} {'valid':>6s} {'infeasible':>10s} {'over cost limit':>15s}"]
    for j, k in enumerate(LABELS):
        out.append(f"{k:10s} {ok[:, j].mean():6.3f} {1 - feas[:, j].mean():10.3f} {1 - cheap[:, j].mean():15.3f}")
    out += [f"valid offers per response: mean {ok.sum(1).mean():.2f} of 3; "
            f"none valid {np.mean(ok.sum(1) == 0):.3f}; all three valid {np.mean(ok.sum(1) == 3):.3f}",
            f"valid share in the first half of a negotiation {ok[~late].mean():.3f}, in the second half {ok[late].mean():.3f}",
            f"tokens: prompt {sum(r['usage']['prompt'] for r in rows)}, completion {sum(r['usage']['completion'] for r in rows)}"]
    return out


def main():
    cfg = SimCfg()
    dom, u_min = get_domain(cfg.domain), cfg.agent.u_min
    rows = read_jsonl(os.path.join(BANK_DIR, PROPOSALS))
    out = ["LLM-written offers against the validator", ""]
    for group in sorted({(r["model"], r["prompt_version"]) for r in rows}):
        out += report([r for r in rows if (r["model"], r["prompt_version"]) == group], dom, u_min) + [""]
    with open(os.path.join(BANK_DIR, "..", "results", "proposer_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
