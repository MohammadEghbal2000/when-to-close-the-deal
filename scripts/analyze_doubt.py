"""Post-hoc analyses of the stored main study: contracts in doubt and agreements (exploratory; no new runs).

  py -3.12 scripts/analyze_doubt.py [main]

1. Monte Carlo standard error of H1 (sd of the seed means / sqrt(n)).
2. Paired change in agreement rate, EU-ge - EU-blind, pooled impaired, with a cluster-bootstrap CI.
3. Contracts "in doubt" (one side does not know that the contract exists) per arm in the impaired cells,
   and H1 when every in-doubt contract is scored as no agreement (Jt = 1).
"""
import json, sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from analyze_direction_a import IMPAIRED, boot


def matrix(recs, arm, key, n, f=lambda r: r):
    """(n seeds, 6 impaired cells) matrix of f(record)[key]."""
    R = {(r["arm"], r["D"], r["ch"], r["i"]): r for r in recs}
    return np.array([[f(R[(arm, D, ch, i)])[key] for (D, ch) in IMPAIRED] for i in range(n)], dtype=float)


def ci(M):
    lo, hi = np.percentile(boot(M, lambda X: X.mean()), [2.5, 97.5])
    return f"{M.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


def no_deal_if_in_doubt(r):
    return dict(r, Jt=1.0 if r["in_doubt"] else r["Jt"])


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    recs = json.load(open(f"results/direction_a_{tag}.json"))["records"]
    n = 1 + max(r["i"] for r in recs)
    d = matrix(recs, "EU-ge", "Jt", n) - matrix(recs, "EU-blind", "Jt", n)
    print(f"'{tag}': {n} seeds, six impaired cells, EU-ge - EU-blind (exploratory, post hoc)")
    print(f"H1 {d.mean():+.5f}; Monte Carlo SE {d.mean(1).std(ddof=1) / np.sqrt(n):.5f}")
    a = matrix(recs, "EU-ge", "agree", n) - matrix(recs, "EU-blind", "agree", n)
    print(f"agreement rate                      {ci(a)}")
    for arm in ("EU-blind", "EU-ge"):
        doubt = matrix(recs, arm, "in_doubt", n)
        agree = matrix(recs, arm, "agree", n)
        print(f"{arm:8s} in doubt {int(doubt.sum()):5d} of {doubt.size}; of these counted as agreement "
              f"{int((doubt * agree).sum())}")
    d2 = matrix(recs, "EU-ge", "Jt", n, no_deal_if_in_doubt) - matrix(recs, "EU-blind", "Jt", n, no_deal_if_in_doubt)
    print(f"H1, in-doubt contract = no agreement {ci(d2)}")


if __name__ == "__main__":
    main()
