"""Control arms asked for in review (added after the freeform2 freeze; frozen files untouched).

STAT-ge     the planner of EU-ge with the same channel model, but its belief about the burst state is held at
            the stationary distribution: it knows the average risk, not the current state.
LEAD<L>-cm  the planner of EU-<cm> with a fixed closing lead: no offer may close later than round D-1-L.

Arms are built in scripts/run_ext.py; ControlDSO replaces the agent there.
"""
from dataclasses import asdict, dataclass

from . import deadline as DL
from .ext_cfg import ExtAgentCfg
from .history import HistoryDSO


@dataclass(frozen=True)
class CtlAgentCfg(ExtAgentCfg):
    belief: str = "filter"              # "filter" | "stationary"
    close_lead: int = 0                 # rounds before the last offer round that may still close


def with_ctl(cfg, **kw):
    from dataclasses import replace
    return replace(cfg, agent=CtlAgentCfg(**{**asdict(cfg.agent), **kw}))


class StationaryFilter:
    """Burst filter that ignores the arrival record: the belief is always the stationary distribution."""

    def __init__(self, prm, L=1):
        self.pi, self.L = prm["pi"], L

    def belief(self, obs):
        return self.pi


def lead_horizon(D, lead, horizon=None):
    """Last round in which an offer may close with a fixed lead (never before round 0)."""
    h = max(0, D - 1 - lead)
    return h if horizon is None else min(horizon, h)


class ControlDSO(HistoryDSO):
    def __init__(self, dom, cfg, llm, capacity, earliest_start, seed):
        super().__init__(dom, cfg, llm, capacity, earliest_start, seed)
        if getattr(cfg.agent, "belief", "filter") == "stationary":
            if cfg.agent.channel_model != "ge":
                raise ValueError("a stationary belief needs channel model 'ge'")
            self._filter = StationaryFilter(self._ge, self._filter.L)

    def _act_eu(self, t, received, oracle, new_ref):
        lead = getattr(self.acfg, "close_lead", 0)
        if not lead:
            return super()._act_eu(t, received, oracle, new_ref)
        orig = DL.plan_values

        def plan_values(t_, D, P, U, T, on, late, lost, beta, horizon=None, acc=None):
            return orig(t_, D, P, U, T, on, late, lost, beta, lead_horizon(D, lead, horizon), acc)

        # shortcut: swaps the module function for this call only; fine in single-threaded worker processes
        DL.plan_values = plan_values
        try:
            return super()._act_eu(t, received, oracle, new_ref)
        finally:
            DL.plan_values = orig
