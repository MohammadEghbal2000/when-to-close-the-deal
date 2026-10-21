"""Code hash for a pre-registration.

sha256 over (file name + committed content) of each file, in the listed order. This is the
pilot's method: it reproduces results/FROZEN_HASH.txt at commit 68cc8e6 (tested). Hashing the
committed blobs, not the working copy, keeps line endings out of it.

Usage: py -3.12 scripts/freeze_hash.py results/FROZEN_HASH_main.txt   (tree must be clean)
"""
import glob, hashlib, os, subprocess, sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
MAIN_FILES = (sorted(f.replace("\\", "/") for f in glob.glob("commneg/*.py", root_dir=ROOT))
              + ["scripts/run_direction_a.py", "scripts/analyze_direction_a.py", "scripts/analyze_main.py",
                 "bank/utterances.jsonl", "bank/extractions.jsonl"])


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def code_hash(files, commit="HEAD"):
    return hashlib.sha256(b"".join(f.encode() + git("show", f"{commit}:{f}") for f in files)).hexdigest()


def main():
    out = sys.argv[1]
    if git("status", "--porcelain", "--", *MAIN_FILES).strip():
        sys.exit("uncommitted changes in frozen files: commit first")
    h = code_hash(MAIN_FILES)
    with open(os.path.join(ROOT, out), "w", encoding="utf-8") as f:
        f.write("\n".join([h, *MAIN_FILES]) + "\n")
    print(h, f"({len(MAIN_FILES)} files, commit {git('rev-parse', '--short', 'HEAD').decode().strip()})")


if __name__ == "__main__":
    main()
