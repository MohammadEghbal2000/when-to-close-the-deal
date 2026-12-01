"""scripts/analyze_pooled_runs.py (R5 of PREREGISTRATION_freeform2.md) on two small hand-made runs: the pooled
gain is the mean over all seeds, not the mean of the two runs' gains."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import analyze_pooled_runs as P
from analyze_direction_a import ALLCELLS


def write_run(tag, diffs):
    """Jt is 0.5 for EU-blind and 0.5 + diffs[i] for EU-ge, in the impaired cells; on the clean channel EU-ge is
    far off, so a clean cell in the pool would show."""
    recs = [dict(arm=arm, D=D, ch=ch, i=i, agree=True,
                 Jt=0.5 + (0.0 if arm == "EU-blind" else 9.0 if ch == "clean" else d))
            for arm in ("EU-blind", "EU-ge") for D, ch in ALLCELLS for i, d in enumerate(diffs)]
    with open(f"results/direction_a_{tag}.json", "w") as f:
        json.dump(dict(records=recs), f)


def test_pooled_over_seeds_not_over_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    os.mkdir("results")
    write_run("a", [-0.1, -0.3])                                 # mean -0.2 over 2 seeds
    write_run("b", [0.1, 0.0, 0.0, 0.0, 0.0, 0.0])               # mean +0.0167 over 6 seeds
    monkeypatch.setattr(sys, "argv", ["analyze_pooled_runs.py", "a", "b"])
    P.main()
    a, b, pooled = capsys.readouterr().out.splitlines()
    assert "(2 seeds)" in a and "-0.2000" in a
    assert "(6 seeds)" in b and "+0.0167" in b
    assert "(8 seeds)" in pooled and "-0.0375" in pooled         # -0.3 / 8, not (-0.2 + 0.0167) / 2 = -0.0917
