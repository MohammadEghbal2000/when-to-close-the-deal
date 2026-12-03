"""Hand example for scripts/count_validator.count_rows."""
import os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from count_validator import count_rows


def test_count_rows_hand_example():
    Uop = np.array([0.9, 0.7, 0.5, 0.4])                  # floor 0.55: bids 2 and 3 are below it
    rows = [dict(t=1),                                     # a row without LLM offers is skipped
            dict(llm_bids=[0, 1, 2], llm_valid=1, llm_sent=1),   # 2 is below the floor, 1 infeasible
            dict(llm_bids=[3, 3, 2], llm_valid=0, llm_sent=0)]   # duplicates checked once; all rejected
    c = count_rows(rows, Uop, 0.55)
    assert c == dict(rounds=2, offers=6, distinct=5, valid=1, below_floor=3, infeasible=1, all_rejected=1)
