"""E5 tests: the opponent-model quality mix P = lambda P_true + (1 - lambda) P_model.
Endpoints are identities: MIX0 == EU (learned model) and MIX1 == INFO (true acceptance)."""
import os
import sys

from commneg.protocol import run_negotiation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from run_direction_a import arm_cfg, TAC        # noqa: E402

SEEDS = range(520300, 520316)                   # development range


def jt(arm, i, seed):
    return run_negotiation(arm_cfg(arm, 8, "bursty30", TAC[i % 4], (0.0, 1.0), "true", "tactic"),
                           seed, keep_rows=False)[0]["Jt"]


def test_mix_endpoints_are_the_learned_and_the_true_model():
    differs = 0
    for i, seed in enumerate(SEEDS):
        for cm in ("blind", "ge"):
            assert jt(f"MIX0-{cm}", i, seed) == jt(f"EU-{cm}", i, seed)
            assert jt(f"MIX1-{cm}", i, seed) == jt(f"INFO-{cm}", i, seed)
        differs += jt("MIX0.5-ge", i, seed) not in (jt("EU-ge", i, seed), jt("INFO-ge", i, seed))
    assert differs > 0                          # the midpoint is a real third model
