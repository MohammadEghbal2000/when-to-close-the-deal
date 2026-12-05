"""Merge runs that used the same seeds but different arms into one results file (development only).

Usage: py -3.12 scripts/merge_arms.py devCtl devCtlA devCtlB devCtlC devCtlD
Writes results/direction_a_devCtl.json; then use scripts/analyze_pairs.py devCtl A:B ...
"""
import json, sys


def merge(parts):
    """Concatenate records; refuse runs with different seeds or the same arm twice."""
    out, args0, seen = [], None, set()
    for p in parts:
        a = {k: v for k, v in p["args"].items() if k not in ("arms", "tag", "procs")}
        assert args0 is None or a == args0, f"runs differ: {a} vs {args0}"
        args0 = a
        arms = {r["arm"] for r in p["records"]}
        assert not arms & seen, f"arm twice: {arms & seen}"
        seen |= arms
        out += p["records"]
    return dict(args=args0, records=out)


if __name__ == "__main__":
    name, tags = sys.argv[1], sys.argv[2:]
    m = merge([json.load(open(f"results/direction_a_{t}.json")) for t in tags])
    json.dump(m, open(f"results/direction_a_{name}.json", "w"))
    print(f"{name}: {len(m['records'])} records from {', '.join(tags)}")
