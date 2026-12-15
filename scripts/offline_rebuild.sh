#!/usr/bin/env bash
# Offline rebuild check (review round 3, A5). Run it in a fresh clone that holds only the tracked files.
# It blocks every network connection of Python, unsets the API key variables, rebuilds the trace arrays from the
# public dataset, checks the input manifest and the pilot replay, re-runs scripts/rebuild_all.py and prints what
# changed against Git. Exhibits that re-run simulations or replays are not covered; docs/EXHIBITS.md gives their
# commands. Takes hours on a laptop (about 10.5 h on 15 Dec 2026, one process).
#
# Usage: bash scripts/offline_rebuild.sh <clone of https://github.com/wine-uoc/wisun_traces> > offline.log 2>&1
set -u
DATA=${1:?usage: bash scripts/offline_rebuild.sh <folder with data_*.csv>}
PY=${PY:-py -3.12}
cd "$(dirname "$0")/.." || exit 1
NONET=$(mktemp -d)
cat > "$NONET/sitecustomize.py" <<'EOF'
import socket
def _blocked(*a, **k):
    raise OSError("network disabled for the offline rebuild")
socket.socket.connect = socket.socket.connect_ex = socket.create_connection = socket.getaddrinfo = _blocked
EOF
unset OPENAI_API_KEY GEMINI_API_KEY GOOGLE_API_KEY
export PYTHONPATH="$NONET" PYTHONIOENCODING=utf-8
step() { echo; echo "=== $* ($(date '+%Y-%m-%d %H:%M:%S %z'))"; }
step "repository"; git log -1 --format='commit %H %ci'; echo "tracked files: $(git ls-files | wc -l)"; git status --short
echo "network: $($PY -c "import urllib.request as u
try: u.urlopen('https://example.com', timeout=5); print('OPEN')
except Exception as e: print('blocked:', e)")"
echo "API keys in environment: $(env | grep -c -E '^(OPENAI|GEMINI|GOOGLE)_API_KEY=')"
step "trace dataset"; git -C "$DATA" log -1 --format='wine-uoc/wisun_traces commit %H %ci'
step "build_traces.py"; $PY scripts/build_traces.py --src "$DATA" | tail -3
step "input_manifest.py"; $PY scripts/input_manifest.py --traces-src "$DATA" | grep -v "^bank\|^data_"
step "check_pilot_replay.py"; $PY scripts/check_pilot_replay.py | tail -1
step "rebuild_all.py"; $PY -u scripts/rebuild_all.py; echo "exit $?"
step "git status after the rebuild"; git status --short
step "diff of changed tracked files (stat)"; git diff --stat
step "done"
