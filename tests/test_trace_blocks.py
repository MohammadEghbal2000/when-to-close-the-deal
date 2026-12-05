"""scripts/analyze_trace_blocks.py: the node bootstrap by hand."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from analyze_trace_blocks import node_boot


def test_node_boot():
    nodes = np.array(["a", "a", "b", "b"])
    assert np.allclose(node_boot(np.array([1.0, 1.0, 1.0, 1.0]), nodes, B=50), 1.0)   # constant stays constant
    bs = node_boot(np.array([0.0, 0.0, 2.0, 2.0]), nodes, B=2000)
    assert set(np.round(bs, 9)) <= {0.0, 1.0, 2.0}           # means of two whole nodes only
    assert abs(bs.mean() - 1.0) < 0.05
