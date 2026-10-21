"""Emergency flexibility domain (Proposal v2, Sec. 4.2).

All 8,330 bids are enumerated once. Bids are stored as integer index tuples
(iq, is, id, ic) and as physical values. Provider issue values v_k in [0,1]
follow the public directions: less q, later s, shorter d, higher c are better.
"""
import numpy as np

ISSUES = ("q", "s", "d", "c")


def earliest_at(cfg, earliest0, t):
    """Earliest start in round t (E4, Proposal v3 Sec. 7): Delta minutes later every round,
    so the feasible set shrinks as the talk goes on. Delta = 0 keeps it fixed."""
    return earliest0 + cfg.urgency_min_per_round * max(t - 1, 0)


def fmt_time(m):
    return f"{m // 60:02d}:{m % 60:02d}"


class Domain:
    def __init__(self, cfg):
        self.cfg = cfg
        self.vals = [np.array(cfg.q_vals), np.array(cfg.s_vals),
                     np.array(cfg.d_vals), np.array(cfg.c_vals)]
        self.sizes = tuple(len(v) for v in self.vals)
        grids = np.meshgrid(*[np.arange(n) for n in self.sizes], indexing="ij")
        self.idx = np.stack([g.ravel() for g in grids], axis=1)          # (N,4) ints
        self.phys = np.stack([self.vals[k][self.idx[:, k]] for k in range(4)], 1).astype(float)
        self.N = len(self.idx)
        # provider issue values in [0,1]
        n = np.array(self.sizes) - 1
        v = self.idx / n
        self.V = np.stack([1 - v[:, 0], v[:, 1], 1 - v[:, 2], v[:, 3]], axis=1)
        self.J = self.cost_phys(self.phys)
        self.J0 = cfg.voll * cfg.R_kw / 1000 * (cfg.win_end_min - cfg.win_start_min) / 60
        self.Uop = 1 - self.J / self.J0
        self._feas = {}                          # (capacity, earliest) -> mask, shared by all agents

    # ---- operator cost, Eq. (2)-(4) ----
    def cost_phys(self, phys):
        c = self.cfg
        phys = np.atleast_2d(phys)
        q, s, d, comp = phys[:, 0], phys[:, 1], phys[:, 2], phys[:, 3]
        ov_min = np.clip(np.minimum(s + d, c.win_end_min) - np.maximum(s, c.win_start_min), 0, None)
        Tw = (c.win_end_min - c.win_start_min) / 60
        shortfall = c.R_kw / 1000 * Tw - np.minimum(q, c.R_kw) / 1000 * ov_min / 60   # MWh
        energy = q / 1000 * d / 60                                                    # MWh
        return comp * energy + c.voll * shortfall

    def details(self, phys):
        c = self.cfg
        q, s, d, comp = phys
        ov = max(0, min(s + d, c.win_end_min) - max(s, c.win_start_min)) / 60
        delivered = min(q, c.R_kw) / 1000 * ov
        paid = comp * q / 1000 * d / 60
        short = c.R_kw / 1000 * (c.win_end_min - c.win_start_min) / 60 - delivered
        J = paid + c.voll * short
        return dict(delivered=delivered, paid=paid, shortfall=short, J=J, Uop=1 - J / self.J0)

    # ---- index helpers ----
    def flat(self, ix):
        iq, is_, id_, ic = ix
        a, b, cc, dd = self.sizes
        return ((iq * b + is_) * cc + id_) * dd + ic

    def phys_of(self, i):
        return tuple(self.phys[i])

    def describe(self, i):
        q, s, d, c = self.phys[i]
        return f"{int(q)} kW, {fmt_time(int(s))}, {int(d)} min, {int(c)} EUR/MWh"

    def nearest_index(self, phys):
        """Snap physical values to grid (clipping to domain bounds)."""
        out = []
        for k in range(4):
            out.append(int(np.argmin(np.abs(self.vals[k] - phys[k]))))
        return self.flat(out)

    # ---- feasibility set F (validator, Sec. 5.5) ----
    def feasible_mask(self, capacity_kw, earliest_start_min):
        c = self.cfg
        q, s, d, comp = self.phys.T
        return ((q <= capacity_kw) & (s >= earliest_start_min) &
                (s + d <= c.latest_end_min) & (comp <= c.c_cap))

    def feasible_at(self, capacity_kw, earliest0, t):
        """Feasible set in round t under urgency (E4). Cached; the same mask object is
        returned for the same earliest start, so agents can key caches on it."""
        key = (capacity_kw, earliest_at(self.cfg, earliest0, t))
        if key not in self._feas:
            m = self.feasible_mask(*key)
            if not m.any():
                raise ValueError(f"E4: no feasible bid in round {t}; lower urgency_min_per_round")
            self._feas[key] = m
        return self._feas[key]

    def is_feasible_phys(self, phys, capacity_kw, earliest_start_min):
        c = self.cfg
        q, s, d, comp = phys
        in_dom = (c.q_vals[0] <= q <= c.q_vals[-1] and c.s_vals[0] <= s <= c.s_vals[-1]
                  and c.d_vals[0] <= d <= c.d_vals[-1] and c.c_vals[0] <= comp <= c.c_vals[-1])
        on_grid = (q in c.q_vals and s in c.s_vals and d in c.d_vals and comp in c.c_vals)
        return bool(in_dom and on_grid and q <= capacity_kw and s >= earliest_start_min
                    and s + d <= c.latest_end_min and comp <= c.c_cap)


def provider_utility(V, w):
    return V @ np.asarray(w, float)
