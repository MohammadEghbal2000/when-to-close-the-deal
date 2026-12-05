"""scripts/merge_arms.py: same seeds merge; different seeds or a repeated arm are refused."""
import os, sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from merge_arms import merge

def run(arm, seed0=1, procs=1):
    return dict(args=dict(seed0=seed0, n=2, arms=arm, tag=arm, procs=procs), records=[dict(arm=arm, i=0, Jt=0.5)])

def test_merge():
    m = merge([run("A"), run("B", procs=2)])
    assert [r["arm"] for r in m["records"]] == ["A", "B"]
    with pytest.raises(AssertionError):
        merge([run("A"), run("B", seed0=2)])
    with pytest.raises(AssertionError):
        merge([run("A"), run("A")])
