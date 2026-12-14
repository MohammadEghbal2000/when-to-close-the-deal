"""Runner for the review-round-2 control (exploratory): run_ext.py plus the arm

  ONE-ge   EU-ge planning with one state: the stationary average on-time / late / lost probabilities
           (commneg/onestate.py).

Usage: py -3.12 scripts/run_review2.py --seed0 830000 --n 1000 --tag ctlE --hold tactic --source bank \\
           --arms ONE-ge --procs 1
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import commneg.protocol as protocol
import run_direction_a as R
import run_ext as X
from commneg.controls import with_ctl
from commneg.onestate import OneStateDSO


def arm_cfg(arm, D, ch, *args, **kw):
    if arm.startswith("ONE-"):
        return with_ctl(X.arm_cfg("EU-" + arm[4:], D, ch, *args, **kw), belief="onestate")
    return X.arm_cfg(arm, D, ch, *args, **kw)


def install():
    """Also runs in spawned workers, which import this module."""
    X.install()
    protocol.DSOAgent = OneStateDSO
    R.arm_cfg = arm_cfg


install()

if __name__ == "__main__":
    R.main()
