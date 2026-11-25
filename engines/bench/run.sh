#!/usr/bin/env bash
# Benchmark one server: ENGINE=<engine>-<model> engines/bench/run.sh
#
# Starts `just serve-<engine>-<model>`, waits for /health, runs bench.py (four prompts, 3 runs each,
# 1,024-token answers), stops the container, prints the medians and the amdgpu kernel messages of
# the run. Results: ~/.local/state/clanker-bench/<time>-<label>.jsonl; the server's output beside it.
set -euo pipefail
BENCH="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$BENCH/../.." && pwd)"
STATE="${XDG_STATE_HOME:-$HOME/.local/state}/clanker-bench"
ENGINE="${ENGINE:?set ENGINE to <engine>-<model>, as in just serve-<engine>-<model>}"
LABEL="${LABEL:-$ENGINE}"
OUT="$STATE/$(date +%Y%m%d-%H%M%S)-$LABEL.jsonl"
LOG="$STATE/$LABEL.log"
since="$(date '+%Y-%m-%d %H:%M:%S')"
mkdir -p "$STATE"

cd "$REPO"
just "serve-$ENGINE" >"$LOG" 2>&1 &
server=$!
stop() {
  podman stop -t 120 "clanker-$ENGINE" >/dev/null 2>&1 || true
  wait "$server" 2>/dev/null || true
  echo "--- amdgpu kernel messages since $since:"
  journalctl -k --since "$since" --no-pager | grep -i 'amdgpu' | grep -iv 'ip block\|CP_MES_CNTL' || echo "none"
}
trap stop EXIT

start=$(date +%s)
until curl -fs http://127.0.0.1:8100/health >/dev/null 2>&1; do
  kill -0 "$server" 2>/dev/null || { echo "server exited"; tr '\r' '\n' <"$LOG" | tail -40; exit 1; }
  sleep 5
done
echo "healthy after $(( $(date +%s) - start )) s"
echo "vram $(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 )) MiB"

# Strata requires the key; the other engines ignore it.
python3 -I "$BENCH/bench.py" --url http://127.0.0.1:8100 --label "$LABEL" --out "$OUT" \
  --key-file <(just --evaluate CLANKER_API_KEY)
python3 -I "$BENCH/report.py" "$OUT"
