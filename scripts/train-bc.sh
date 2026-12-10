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
# The run is split into chunks of CHUNK decisions. Each chunk is a fresh java process that
# resumes from the newest checkpoint in the run directory, so native (MPS/libtorch) memory
# that the JVM does not give back is released between chunks. Adam's moments and the data
# position are not carried over; each chunk reshuffles its data with a different seed.
#
# env: MVN (maven binary), JAVA_OPTS (default -Xmx8g), CHUNK (decisions per java process,
#      default 50000000, about 9-10 hours on M4 Pro MPS)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx8g}
CHUNK=${CHUNK:-50000000}

# Find --out, --decisions, --total-decisions, --resume and whether any trace path was given (options below take a value).
value_opts=" --out --device --decisions --total-decisions --lanes --steps --lr --min-lr --warmup-batches --death-tail --early-frac --early-max-lev --early-min-depth --ema-decay --ema-every --non-move-weight --danger-mult --log-every --val-every --val-batches --val-percent --save-every --resume --seed "
out="" decisions=10000000 total_decisions="" resume="" paths=0 prev=""
args=()
for a in "$@"; do
    case "$prev" in
        --out) out=$a ;;
        --decisions) decisions=${a//_/} ;;
        --total-decisions) total_decisions=${a//_/} ;;
        --resume) resume=$a ;;
    esac
    if [[ "$prev" != --decisions && "$prev" != --resume && "$a" != --decisions && "$a" != --resume ]]; then args+=("$a"); fi
    if [[ "$a" != --* && "$a" != -h && ( -z "$prev" || "$value_opts" != *" $prev "* ) ]]; then paths=$((paths + 1)); fi
    if [[ "$a" == --* ]]; then prev=$a; else prev=""; fi
done
if [[ $paths -eq 0 ]]; then args+=(data); fi
if [[ -z "$total_decisions" && -z "$resume" ]]; then
    args+=(--total-decisions "$decisions")
fi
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

echo "training $decisions decisions in chunks of $CHUNK, log: $out/train.log"
remaining=$decisions
while (( remaining > 0 )); do
    n=$(( remaining < CHUNK ? remaining : CHUNK ))
    chunk_args=("${args[@]}" --decisions "$n")
    if [[ -n "$resume" ]]; then chunk_args+=(--resume "$resume"); fi
    "${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
        -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.BcTrain "${chunk_args[@]}" 2>&1 \
        | grep --line-buffered -v "LegacyTypeDispatch" | tee -a "$out/train.log"
    remaining=$(( remaining - n ))
    # BcTrain always saves a checkpoint when it finishes; the next chunk continues from it.
    resume=$out
done
