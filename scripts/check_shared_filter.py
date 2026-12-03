"""Can one burst filter serve several providers on one field network? (development, no API calls)

K provider links deliver one message per round each. Either all links share one Gilbert-Elliott burst state
(one network) or every link has its own chain (separate networks). Two filters predict whether link 1's next
message arrives on time: one that sees only link 1's arrivals, and one that pools the arrivals of all K links
(the likelihood of a round is the product over links, given the state). Scores: Brier score and log loss of
P(next message on time) over all rounds of all runs; lower is better. The model parameters are the
simulator's own (deadline.ge_params), so the filter is correctly specified except for the sharing assumption.

  py -3.12 scripts/check_shared_filter.py [--seed0 590000 --runs 2000 --rounds 12 --K 1,2,4,8]
"""
import argparse, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from commneg.config import SimCfg, with_
from commneg.deadline import ge_params
from run_direction_a import channel_kw

ON, LATE, LOST = 0, 1, 2


def outcome_probs(prm):
    """(2, 3): P(on, late, lost | state)."""
    late = np.asarray(prm["late"], dtype=float).reshape(2, -1).sum(1)
    P = np.stack([prm["on"], late, prm["lost"]], axis=1)
    return P / P.sum(1, keepdims=True)


def simulate(rng, prm, rounds, K, shared):
    """Outcome codes (rounds, K)."""
    T, P = prm["T"], outcome_probs(prm)
    n_chains = 1 if shared else K
    x = np.array([rng.choice(2, p=prm["pi"]) for _ in range(n_chains)])
    out = np.zeros((rounds, K), dtype=int)
    for t in range(rounds):
        if t:
            x = np.array([rng.choice(2, p=T[s]) for s in x])
        states = np.repeat(x, K) if shared else x
        out[t] = [rng.choice(3, p=P[s]) for s in states]
    return out


def predict_on(prm, obs):
    """P(next message on time) after each round, from the outcome codes obs (rounds, k) of the
    links the filter sees; the k links are assumed to share one state."""
    T, P = prm["T"], outcome_probs(prm)
    b = np.asarray(prm["pi"], dtype=float)
    pred = []
    for row in obs:
        b = b * np.prod(P[:, row], axis=1)               # all links of this round, given the state
        b = b / b.sum()
        pred.append(float((b @ T) @ P[:, ON]))
        b = b @ T
    return np.array(pred)


def scores(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean((p - y) ** 2)), float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0", type=int, default=590000)
    ap.add_argument("--runs", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--K", default="1,2,4,8")
    ap.add_argument("--channels", default="bursty15,bursty30")
    a = ap.parse_args()
    print(f"seeds {a.seed0}..{a.seed0 + a.runs - 1}, {a.rounds} rounds per run; prediction of link 1's next "
          f"message; Brier / log loss (lower is better)")
    print(f"{'channel':10s} {'network':9s} {'K':>2s} {'link 1 only':>17s} {'all K pooled':>17s} {'pooled - own':>14s}")
    for ch in a.channels.split(","):
        prm = ge_params(with_(SimCfg(), channel=channel_kw(ch)).channel)
        for shared in (True, False):
            for K in [int(k) for k in a.K.split(",")]:
                own, pool, y, d_run = [], [], [], []
                for r in range(a.runs):
                    rng = np.random.default_rng([a.seed0 + r, K, int(shared)])
                    obs = simulate(rng, prm, a.rounds, K, shared)
                    own.append(predict_on(prm, obs[:-1, :1]))
                    pool.append(predict_on(prm, obs[:-1]))
                    y.append(obs[1:, 0] == ON)
                    d_run.append(np.mean((pool[-1] - y[-1]) ** 2 - (own[-1] - y[-1]) ** 2))
                own, pool, y = np.concatenate(own), np.concatenate(pool), np.concatenate(y).astype(float)
                so, sp = scores(own, y), scores(pool, y)
                d = np.array(d_run)                      # Brier difference per run (runs are independent)
                se = d.std(ddof=1) / np.sqrt(len(d))
                print(f"{ch:10s} {'one' if shared else 'separate':9s} {K:2d} {so[0]:8.4f} {so[1]:8.4f} "
                      f"{sp[0]:8.4f} {sp[1]:8.4f} {d.mean():+8.4f} Â+/-{1.96 * se:.4f}")


if __name__ == "__main__":
    main()
