#!/bin/bash
# Run one of the Java tools, building first if needed.
# Usage: java/run.sh <ClassName> [args...]   e.g. java/run.sh TraceStats data/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
[ -d "$HERE/out" ] || "$HERE/build.sh" >/dev/null
CLASS=$1
shift
exec java -Dangband.dir="${ANGBAND_DIR:-$HERE/../../angband}" -cp "$HERE/out" "angband.training.$CLASS" "$@"
