"""scripts/analyze_controls.py: Holm step-down by hand."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from analyze_controls import holm


def test_holm_by_hand():
    # thresholds 0.025/3 = 0.00833, 0.025/2 = 0.0125, 0.025
    assert holm({"a": 0.001, "b": 0.01, "c": 0.5}) == {"a": True, "b": True, "c": False}
    assert holm({"a": 0.001, "b": 0.02, "c": 0.02}) == {"a": True, "b": False, "c": False}   # step-down stops
    assert holm({"a": 0.01, "b": 0.011, "c": 0.012}) == {"a": False, "b": False, "c": False}
