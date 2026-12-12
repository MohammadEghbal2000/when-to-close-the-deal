"""Code hash for a pre-registration.

sha256 over (file name + committed content) of each file, in the listed order. This is the
pilot's method: it reproduces results/FROZEN_HASH.txt at commit 70980d5 (tested). Hashing the
committed blobs, not the working copy, keeps line endings out of it.

MAIN_FILES and FREEFORM_FILES are the lists frozen in results/FROZEN_HASH_main.txt and
results/FROZEN_HASH_freeform.txt (the globs are only used before those files exist).
FREEFORM2_FILES is the set for the free-form replication (PREREGISTRATION_freeform2.md).

Usage: py -3.12 scripts/freeze_hash.py results/FROZEN_HASH_<name>.txt [main|freeform|freeform2|controls|gemma]   (tree must be clean)
"""
import glob, hashlib, os, subprocess, sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
_FROZEN_MAIN = os.path.join(ROOT, "results", "FROZEN_HASH_main.txt")
MAIN_FILES = (open(_FROZEN_MAIN).read().split()[1:] if os.path.exists(_FROZEN_MAIN) else
              sorted(f.replace("\\", "/") for f in glob.glob("commneg/*.py", root_dir=ROOT))
              + ["scripts/run_direction_a.py", "scripts/analyze_direction_a.py", "scripts/analyze_main.py",
                 "bank/utterances.jsonl", "bank/extractions.jsonl"])
_FROZEN_FF = os.path.join(ROOT, "results", "FROZEN_HASH_freeform.txt")
FREEFORM_FILES = (open(_FROZEN_FF).read().split()[1:] if os.path.exists(_FROZEN_FF) else
                  sorted(f.replace("\\", "/") for f in glob.glob("commneg/*.py", root_dir=ROOT))
                  + ["scripts/run_direction_a.py", "scripts/run_freeform.py", "scripts/analyze_pairs.py",
                     "scripts/analyze_e1_dev.py", "scripts/analyze_direction_a.py", "scripts/report_freeform.py",
                     "scripts/report_extractor.py",
                     "bank/utterances.jsonl", "bank/extractions.jsonl",
                     "bank/freeform_texts.jsonl", "bank/freeform_extractions.jsonl"])
_FROZEN_FF2 = os.path.join(ROOT, "results", "FROZEN_HASH_freeform2.txt")
FREEFORM2_FILES = (open(_FROZEN_FF2).read().split()[1:] if os.path.exists(_FROZEN_FF2) else
                   sorted(f.replace("\\", "/") for f in glob.glob("commneg/*.py", root_dir=ROOT))
                   + ["scripts/run_direction_a.py", "scripts/run_freeform_ext.py", "scripts/analyze_pairs.py",
                      "scripts/analyze_e1_dev.py", "scripts/analyze_direction_a.py", "scripts/report_freeform_ext.py",
                      "scripts/analyze_pooled_runs.py", "scripts/report_extractor.py",
                      "bank/utterances.jsonl", "bank/extractions.jsonl",
                      "bank/freeform_rep_texts.jsonl", "bank/freeform_rep_extractions.jsonl"])

_FROZEN_CTL = os.path.join(ROOT, "results", "FROZEN_HASH_controls.txt")
CONTROLS_FILES = (open(_FROZEN_CTL).read().split()[1:] if os.path.exists(_FROZEN_CTL) else
                  sorted(f.replace("\\", "/") for f in glob.glob("commneg/*.py", root_dir=ROOT))
                  + ["scripts/run_direction_a.py", "scripts/run_ext.py", "scripts/merge_arms.py",
                     "scripts/analyze_controls.py", "scripts/analyze_direction_a.py",
                     "bank/utterances.jsonl", "bank/extractions.jsonl"])

_FROZEN_GEM = os.path.join(ROOT, "results", "FROZEN_HASH_gemma.txt")
GEMMA_FILES = (open(_FROZEN_GEM).read().split()[1:] if os.path.exists(_FROZEN_GEM) else
               sorted(f.replace("\\", "/") for f in glob.glob("commneg/*.py", root_dir=ROOT))
               + ["scripts/run_direction_a.py", "scripts/run_ext.py", "scripts/analyze_gemma.py",
                  "scripts/analyze_controls.py", "scripts/analyze_direction_a.py",
                  "bank/utterances.jsonl", "bank/extractions.jsonl", "bank/extractions_extra.jsonl"])


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def code_hash(files, commit="HEAD"):
    return hashlib.sha256(b"".join(f.encode() + git("show", f"{commit}:{f}") for f in files)).hexdigest()


def main():
    out = sys.argv[1]
    files = {"freeform": FREEFORM_FILES, "freeform2": FREEFORM2_FILES, "controls": CONTROLS_FILES, "gemma": GEMMA_FILES}.get((sys.argv[2:] or ["main"])[0], MAIN_FILES)
    if git("status", "--porcelain", "--", *files).strip():
        sys.exit("uncommitted changes in frozen files: commit first")
    h = code_hash(files)
    with open(os.path.join(ROOT, out), "w", encoding="utf-8") as f:
        f.write("\n".join([h, *files]) + "\n")
    print(h, f"({len(files)} files, commit {git('rev-parse', '--short', 'HEAD').decode().strip()})")


if __name__ == "__main__":
    main()
