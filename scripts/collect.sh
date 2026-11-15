#!/bin/bash
# Run N headless Borg instances that record demonstration traces.
# Each instance restarts automatically if the game exits.
#
# Usage: collect.sh [-n instances] [-t hours] [-o output-dir]
#   -n  number of parallel games (default: number of CPU cores)
#   -t  stop after this many hours (default: run until Ctrl-C)
#   -o  output directory (default: ../data/<timestamp>)
#
# Output per instance: <out>/run<i>/trace-<start>.btr.zst plus a
# .progress file that scripts/status.sh reads.
set -uo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
ANGBAND_DIR=$(cd "${ANGBAND_DIR:-$HERE/../angband}" && pwd)
BIN=$ANGBAND_DIR/angband

N=$(sysctl -n hw.ncpu 2>/dev/null || nproc)
HOURS=""
OUT=$HERE/data/$(date +%Y%m%d-%H%M%S)

while getopts "n:t:o:" opt; do
  case $opt in
    n) N=$OPTARG ;;
    t) HOURS=$OPTARG ;;
    o) OUT=$OPTARG ;;
    *) sed -n '2,11p' "$0"; exit 2 ;;
  esac
done

[ -x "$BIN" ] || { echo "No $BIN; run scripts/build-angband.sh first" >&2; exit 1; }
command -v zstd >/dev/null || { echo "zstd is required (brew install zstd)" >&2; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

# Run one instance forever, starting a fresh game and trace file each time.
supervise() {
  local i=$1 R=$OUT/run$1
  mkdir -p "$R"/{user,save,panic,scores,archive}
  cat "$ANGBAND_DIR/src/borg/borg.txt" "$HERE/config/borg-overrides.txt" > "$R/user/borg.txt"
  trap 'kill -TERM $child 2>/dev/null; wait $child; exit 0' TERM INT
  while true; do
    BORG_TRACE="$R/trace-$(date +%s).btr.zst" \
      "$BIN" -mheadless -n -uborg"$i" -duser="$R/user" -dsave="$R/save" \
      -dpanic="$R/panic" -dscores="$R/scores" -darchive="$R/archive" \
      -- -borg >/dev/null 2>>"$R/stderr.log" &
    child=$!
    wait $child
    rc=$?
    echo "$(date) instance $i exited with $rc; restarting" >> "$R/stderr.log"
    sleep 1
  done
}

pids=()
stop() {
  echo "Stopping ${#pids[@]} instances..."
  kill -TERM "${pids[@]}" 2>/dev/null
  wait
  echo "Done. Data in $OUT"
  exit 0
}
trap stop INT TERM

cd "$ANGBAND_DIR"
for i in $(seq 0 $((N - 1))); do
  supervise "$i" &
  pids+=($!)
done
echo "Started $N Borg instances, writing to $OUT"
echo "Check progress with: $HERE/scripts/status.sh $OUT"

if [ -n "$HOURS" ]; then
  sleep "$(echo "$HOURS * 3600" | bc | cut -d. -f1)"
  stop
fi
wait
