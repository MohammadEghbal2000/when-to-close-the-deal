"""Manifest of the stored inputs: the LLM caches in bank/ and the measured traces (review round 3, A5). No API call.

For every bank/*.jsonl it lists the rows, the distinct cache keys, the SHA-256 of the file and, as content digest,
a SHA-256 of the sorted keys. With --traces-src (a clone of https://github.com/wine-uoc/wisun_traces, commit
66c350d88d28fa39516fbc90722bdd3d9930d991) it also lists every data_<node>.csv with the SHA-256 of its content with
LF line endings and its Git blob id (which `git ls-files -s` shows in that clone), converts the files again in
memory and checks that the result equals bank/traces_uoc.npz array by array. The npz is not in the repository. Its
file digest is reproducible (numpy writes fixed zip dates; the offline rebuild got the same file), and its content
digest covers the arrays in case another numpy version compresses them differently.

Usage: py -3.12 scripts/input_manifest.py [--traces-src ../datasets/ieee802154g_sun_uoc]
Writes results/input_manifest.csv.
"""
import argparse, csv, glob, hashlib, json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from commneg.traces import MODS, TRACE_FILE, load_traces, read_node


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_arrays(series):
    """Digest of [(name, [segment, ...])]: names, dtypes, shapes and bytes, in order."""
    h = hashlib.sha256()
    for name, segs in series:
        for i, s in enumerate(segs):
            h.update(f"{name}|{i}|{s.dtype.str}|{s.shape}".encode())
            h.update(np.ascontiguousarray(s).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces-src")
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "bank", "*.jsonl"))):
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        keys = sorted({str(r.get("key", r.get("id"))) for r in recs})
        models = sorted({r["model"] for r in recs if "model" in r})
        pv = sorted({str(r["prompt_version"]) for r in recs if "prompt_version" in r})
        rows.append(dict(path=f"bank/{os.path.basename(path)}", role="LLM cache", rows=len(recs), distinct_keys=len(keys),
                         sha256=sha_file(path), content_digest=hashlib.sha256("\n".join(keys).encode()).hexdigest(),
                         note=f"models {' '.join(models) or '-'}; prompt versions {' '.join(pv) or '-'}"))
    series = load_traces() if os.path.exists(TRACE_FILE) else None
    if series:
        rows.append(dict(path="bank/traces_uoc.npz", role="trace arrays (local, not in the repository)",
                         rows=sum(len(s) for _, s in series), distinct_keys=len(series), sha256=sha_file(TRACE_FILE),
                         content_digest=sha_arrays(series), note="rows: segments; distinct_keys: series; content "
                         "digest: names, dtypes, shapes and bytes of the arrays"))
    if a.traces_src:
        files = sorted(glob.glob(os.path.join(a.traces_src, "data_*.csv")))
        rebuilt = {}
        for path in files:
            node = os.path.basename(path)[len("data_"):-len(".csv")]
            segs = read_node(path)
            rebuilt.update({f"{node}_{m}": segs[m] for m in MODS})
            lf = open(path, "rb").read().replace(b"\r\n", b"\n")      # a Windows checkout may add CR
            rows.append(dict(path=f"data_{node}.csv", role="trace input (wine-uoc/wisun_traces)",
                             rows=lf.count(b"\n") - 1, distinct_keys="", sha256=hashlib.sha256(lf).hexdigest(),
                             content_digest=hashlib.sha1(b"blob %d\0" % len(lf) + lf).hexdigest(),
                             note="sha256 of the content with LF line endings; content digest: Git blob id"))
        rebuilt = sorted(rebuilt.items())
        assert series is not None, "bank/traces_uoc.npz missing: run scripts/build_traces.py first"
        assert [n for n, _ in rebuilt] == [n for n, _ in series], "series names differ"
        for (n, s1), (_, s2) in zip(rebuilt, series):
            assert len(s1) == len(s2) and all(np.array_equal(x, y) for x, y in zip(s1, s2)), f"{n} differs"
        assert sha_arrays(rebuilt) == sha_arrays(series)
        print(f"conversion of {len(files)} files reproduces bank/traces_uoc.npz array by array ({len(series)} series)")
    out = os.path.join(ROOT, "results", "input_manifest.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['path']:42s} {r['rows']:>8} {str(r['distinct_keys']):>6} {r['sha256'][:16]} {r['content_digest'][:16]}")
    print(f"wrote {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
