#!/bin/bash
# Summarise a collection run: decisions so far, current rate, disk use.
#
# Usage: status.sh <output-dir> [sample-seconds]
set -uo pipefail

OUT=${1:?usage: status.sh <output-dir> [sample-seconds]}
SAMPLE=${2:-10}

total() {
  cat "$OUT"/run*/*.progress 2>/dev/null |
    sed -n 's/.*decisions=\([0-9]*\).*/\1/p' | awk '{s += $1} END {print s + 0}'
}

a=$(total)
sleep "$SAMPLE"
b=$(total)
rate=$(( (b - a) / SAMPLE ))

printf "%-8s %12s %6s %6s %9s %5s\n" instance decisions lives depth max_depth clvl
for p in "$OUT"/run*; do
  f=$(ls -t "$p"/*.progress 2>/dev/null | head -1)
  [ -n "$f" ] || continue
  sed -n 's/.*decisions=\([0-9]*\) life=\([0-9]*\) depth=\([0-9-]*\) max_depth=\([0-9-]*\) clvl=\([0-9-]*\).*/\1 \2 \3 \4 \5/p' "$f" |
    awk -v n="$(basename "$p")" '{printf "%-8s %12d %6d %6d %9d %5d\n", n, $1, $2, $3, $4, $5}'
done
echo
echo "total decisions: $b   rate: ${rate}/s   disk: $(du -sh "$OUT" | cut -f1)"
deaths=$(cat "$OUT"/run*/archive/borg-log.txt 2>/dev/null | grep -c "^Killed on level")
echo "deaths logged: $deaths"
if [ "$rate" -gt 0 ]; then
  for target in 10000000 100000000 1000000000; do
    left=$(( target - b ))
    [ "$left" -gt 0 ] && printf "time to %'d: %.1f h\n" "$target" "$(echo "$left / $rate / 3600" | bc -l)"
  done
fi
