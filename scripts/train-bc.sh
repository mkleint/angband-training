#!/usr/bin/env bash
# Train the behavior-cloning policy (angband.training.bc.BcTrain) on collected Borg traces.
#
# usage: scripts/train-bc.sh [BcTrain options] [trace files or dirs...]
#   With no trace paths, uses data/. Without --out, writes to runs/bc-<timestamp>/.
#   The run directory gets train.log, metrics.csv, run.txt and bc-NNNN.params checkpoints.
#   Options are passed through to BcTrain; run with --help to list them.
#
# examples:
#   scripts/train-bc.sh                                  # 10M decisions from data/ on the GPU
#   scripts/train-bc.sh --decisions 50000000 data/20261116-095644
#   scripts/train-bc.sh --resume runs/bc-20261116-150000 --out runs/bc-continued
#
# env: MVN (maven binary), JAVA_OPTS (default -Xmx8g)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx8g}

# Find --out and whether any trace path was given (options below take a value).
value_opts=" --out --device --decisions --lanes --steps --lr --log-every --val-every --val-batches --val-percent --save-every --resume --seed "
out="" paths=0 prev=""
for a in "$@"; do
    if [[ "$prev" == "--out" ]]; then out=$a; fi
    if [[ "$a" != --* && "$a" != -h && ( -z "$prev" || "$value_opts" != *" $prev "* ) ]]; then paths=$((paths + 1)); fi
    if [[ "$a" == --* ]]; then prev=$a; else prev=""; fi
done
args=("$@")
if [[ $paths -eq 0 ]]; then args+=(data); fi
if [[ -z "$out" ]]; then
    out="runs/bc-$(date +%Y%m%d-%H%M%S)"
    args=(--out "$out" "${args[@]}")
fi
mkdir -p "$out"

echo "building..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt

# caffeinate keeps the Mac from sleeping during a long run.
keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

echo "training, log: $out/train.log"
"${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.BcTrain "${args[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch" | tee "$out/train.log"
