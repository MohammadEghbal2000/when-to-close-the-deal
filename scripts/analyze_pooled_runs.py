"""Filter gain (Jt EU-ge - EU-blind, six impaired cells) pooled over the seeds of several runs.

Used for R5 of PREREGISTRATION_freeform2.md: the per-seed differences of the runs are concatenated
and bootstrapped over all seeds with the pilot's frozen functions. The runs must use different seeds.

Usage: py -3.12 scripts/analyze_pooled_runs.py ffFree ffRep
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyze_direction_a import load, diff_matrix, report_diff, IMPAIRED


def main():
    Ms = []
    for tag in sys.argv[1:]:
        J, _, n = load(tag)
        Ms.append(diff_matrix(J, n, "EU-ge", "EU-blind", IMPAIRED))
        report_diff(f"{tag}: EU-ge - EU-blind, pooled impaired ({n} seeds)", Ms[-1])
    M = np.vstack(Ms)
    report_diff(f"pooled over {len(Ms)} runs ({len(M)} seeds)", M)


if __name__ == "__main__":
    main()
