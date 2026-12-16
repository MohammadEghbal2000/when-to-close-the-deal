"""One-state control (post hoc): one channel state with the stationary delivery probabilities; frozen files untouched.

ONE-ge   the planner of EU-ge given only the link's average behaviour: one state whose on-time, late and lost
         probabilities are the stationary averages of the two-state model. It knows the average loss and nothing
         about bursts. On a clean link it equals EU-blind; on an independent link it equals EU-ge.

Arms are built in scripts/run_onestate.py; OneStateDSO replaces the agent there.
"""
import numpy as np

from .controls import ControlDSO, StationaryFilter


def one_state(prm):
    """Collapse a two-state channel model to its stationary average (both states identical, belief fixed)."""
    pi = prm["pi"]
    avg = lambda x: np.broadcast_to(np.tensordot(pi, x, axes=1), np.shape(x)).astype(float).copy()
    return dict(T=np.eye(2), pi=np.array([1.0, 0.0]), on=avg(prm["on"]), late=avg(prm["late"]),
                lost=avg(prm["lost"]))


class OneStateDSO(ControlDSO):
    def __init__(self, dom, cfg, llm, capacity, earliest_start, seed):
        super().__init__(dom, cfg, llm, capacity, earliest_start, seed)
        if getattr(cfg.agent, "belief", "filter") == "onestate":
            if cfg.agent.channel_model != "ge":
                raise ValueError("a one-state model needs channel model 'ge'")
            self._ge = one_state(self._ge)
            self._filter = StationaryFilter(self._ge, self._filter.L)
