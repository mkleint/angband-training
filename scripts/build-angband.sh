#!/bin/bash
# Build Angband with the Borg, the curses front end and the headless front end.
# Uses src/Makefile.std, so no autotools or cmake are needed.
#
# Usage: build-angband.sh [angband-source-dir]
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
SRC=${1:-${ANGBAND_DIR:-$HERE/../angband}}
SRC=$(cd "$SRC" && pwd)
JOBS=$(sysctl -n hw.ncpu 2>/dev/null || nproc)

# Makefile.std's CFLAGS is replaced when given on the command line, so the
# front end defines have to be repeated here.
CFLAGS="-O2 -W -Wall -Wno-unused-parameter -Wno-missing-field-initializers \
 -DALLOW_BORG -DUSE_GCU -DUSE_NCURSES -DUSE_HEADLESS -D_XOPEN_SOURCE_EXTENDED -I."

cd "$SRC/src"
make -f Makefile.std -j"$JOBS" CC="${CC:-clang}" CFLAGS="$CFLAGS" \
  SYS_gcu="-DUSE_GCU -DUSE_NCURSES -lncurses" \
  SYS_headless="-DUSE_HEADLESS" SYS_headless_objs='$(HEADLESSMAINFILES)'

# The Makefile copies src/angband over ../angband in place; macOS then kills the
# copy (stale code signature cache for that file). A fresh file avoids that.
rm -f "$SRC/angband"
cp "$SRC/src/angband" "$SRC/angband"

echo "Built $SRC/angband"
