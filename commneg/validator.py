"""Deterministic validator outside the LLM (Proposal v2, Sec. 5.5).

Two hard checks: feasibility F and tactic compliance |Uop(b) - u*| <= delta.
Invalid proposals are repaired by projection to the nearest valid bid in the
band (normalised issue distance); unparseable output falls back to the
shrinkage-mode bid.
"""
import numpy as np


class Validator:
    def __init__(self, dom, capacity, earliest_start):
        self.dom = dom
        self.capacity, self.earliest = capacity, earliest_start
        self.feas = dom.feasible_mask(capacity, earliest_start)
        lo = np.array([v[0] for v in dom.vals], float)
        hi = np.array([v[-1] for v in dom.vals], float)
        self.lo, self.span = lo, hi - lo

    def violations(self, phys, u_star, delta, lo=None, hi=None):
        c = self.dom.cfg
        q, s, d, comp = phys
        v = []
        if comp > c.c_cap:
            v.append("cap")
        if q > self.capacity:
            v.append("capacity")
        if s < self.earliest:
            v.append("notice")
        if s + d > c.latest_end_min:
            v.append("latest_end")
        if not (q in c.q_vals and s in c.s_vals and d in c.d_vals and comp in c.c_vals):
            v.append("off_grid")
        if not v:
            i = self.dom.nearest_index(phys)
            lo = u_star - delta if lo is None else lo
            hi = u_star + delta if hi is None else hi
            if not (lo - 1e-12 <= self.dom.Uop[i] <= hi + 1e-12):
                v.append("band" if hi < 1 else "floor")
        return v

    def check(self, phys, cand, u_star, delta, fallback, lo=None, hi=None):
        """Return (flat index, info dict)."""
        if phys is None:
            return fallback, dict(parsed=False, violations=["unparseable"], repair_dist=None)
        v = self.violations(phys, u_star, delta, lo, hi)
        if not v:
            return self.dom.nearest_index(phys), dict(parsed=True, violations=[], repair_dist=0.0)
        x = (np.asarray(phys, float) - self.lo) / self.span
        dist = np.abs((self.dom.phys[cand] - self.lo) / self.span - x).sum(1)
        j = int(np.argmin(dist))
        return int(cand[j]), dict(parsed=True, violations=v, repair_dist=float(dist[j]))
