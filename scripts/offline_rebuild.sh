#!/usr/bin/env bash
# Offline rebuild check. Run it in a fresh clone that holds only the tracked files.
# It blocks every network connection of Python, unsets the API key variables, rebuilds the trace arrays from the
# public dataset, checks the input manifest and the pilot replay, re-runs scripts/rebuild_all.py and prints what
# changed against Git. Exhibits that re-run simulations or replays are not covered; docs/EXHIBITS.md gives their
# commands. Takes hours on a laptop (about 10.5 h on 15 Dec 2026, one process). The exit status is non-zero if any
# step failed, piped steps included, if the network was reachable or if an API key was set.
#
# Usage: bash scripts/offline_rebuild.sh <clone of https://github.com/wine-uoc/wisun_traces> > offline.log 2>&1
set -uo pipefail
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
FAIL=0
step() { echo; echo "=== $* ($(date '+%Y-%m-%d %H:%M:%S %z'))"; }
check() { local s=$?; if [ "$s" -ne 0 ]; then echo "FAILED (exit $s)"; FAIL=1; fi; }
step "repository"; git log -1 --format='commit %H %ci'; check
echo "tracked files: $(git ls-files | wc -l)"; git status --short
NET=$($PY -c "import urllib.request as u
try: u.urlopen('https://example.com', timeout=5); print('OPEN')
except Exception as e: print('blocked:', e)")
echo "network: $NET"; case $NET in blocked*) ;; *) echo "FAILED: network reachable"; FAIL=1 ;; esac
KEYS=$(env | grep -c -E '^(OPENAI|GEMINI|GOOGLE)_API_KEY=')
echo "API keys in environment: $KEYS"; [ "$KEYS" = 0 ] || { echo "FAILED: API key set"; FAIL=1; }
step "trace dataset"; git -C "$DATA" log -1 --format='wine-uoc/wisun_traces commit %H %ci'; check
step "build_traces.py"; $PY scripts/build_traces.py --src "$DATA" | tail -3; check
step "input_manifest.py"; $PY scripts/input_manifest.py --traces-src "$DATA" > "$NONET/manifest.out"; check
grep -v "^bank\|^data_" "$NONET/manifest.out"
step "check_pilot_replay.py"; $PY scripts/check_pilot_replay.py | tail -1; check
step "rebuild_all.py"; $PY -u scripts/rebuild_all.py; check
step "git status after the rebuild"; git status --short
step "diff of changed tracked files (stat)"; git diff --stat
step "done"; if [ "$FAIL" -eq 0 ]; then echo "all steps succeeded"; else echo "at least one step FAILED"; fi
exit "$FAIL"
