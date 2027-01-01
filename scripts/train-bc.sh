#!/usr/bin/env bash
# Train the behavior-cloning policy (angband.training.bc.BcTrain) on collected Borg traces.
#
# usage: scripts/train-bc.sh [BcTrain options] [trace files or dirs...]
#   With no trace paths, uses data/. Without --out, writes to runs/bc-<timestamp>/.
#   The run directory gets train.log, metrics.csv, run.txt and bc-NNNN.params checkpoints.
#   Options are passed through to BcTrain; run with --help to list them.
#
# examples:
#   scripts/train-bc.sh                                  # 250M decisions (~1 epoch) in 50M chunks from data/ on MPS
#   scripts/train-bc.sh --decisions 50000000 data/20261116-095644
#   scripts/train-bc.sh --resume runs/bc-20261116-150000 --out runs/bc-continued
#
# The run is split into chunks of CHUNK decisions. Each chunk is a fresh java process that
# resumes from the newest checkpoint in the run directory, so native (MPS/libtorch) memory
# that the JVM does not give back is released between chunks. Adam's moments and the data
# position are not carried over; each chunk reshuffles its data with a different seed.
#
# env: MVN (maven binary), JAVA_OPTS (default -Xmx8g), CHUNK (decisions per java process,
#      default 25000000, about 4.5-5 hours on M4 Pro MPS),
#      PYTORCH_MPS_LOW_WATERMARK_RATIO (default 0.20), PYTORCH_MPS_HIGH_WATERMARK_RATIO (default 0.40)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx8g}
CHUNK=${CHUNK:-25000000}
CHUNK=${CHUNK//_/}

# Cap PyTorch MPS allocator cache (defaults on 64 GB Apple Silicon are 1.4x/1.7x of
# recommendedMaxWorkingSetSize = 72.6/88.1 GiB, so cached 1 GB MTLHeaps are never reclaimed).
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.20}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.40}"

# Find --out, --decisions, --total-decisions, --lanes, --steps, --resume, --init-from and whether any trace path was given (options below take a value).
value_opts=" --out --device --decisions --total-decisions --lanes --steps --lr --min-lr --warmup-batches --death-tail --early-frac --early-max-lev --early-min-depth --ema-decay --ema-every --non-move-weight --danger-mult --log-every --val-every --val-batches --val-percent --val-dir --extra-val-dir --extra-val-percent --save-every --resume --init-from --dagger-dir --dagger-frac --dagger-val-percent --seed "
default_decisions=250000000
out="" decisions="" total_decisions="" lanes=32 steps=64 resume="" init_from="" paths=0 help=0 prev=""
args=()
for a in "$@"; do
    case "$prev" in
        --out) out=$a ;;
        --decisions) decisions=${a//_/} ;;
        --total-decisions) total_decisions=${a//_/} ;;
        --lanes) lanes=${a//_/} ;;
        --steps) steps=${a//_/} ;;
        --resume) resume=$a ;;
        --init-from) init_from=$a ;;
    esac
    if [[ "$a" == -h || "$a" == --help ]]; then help=1; fi
    if [[ "$prev" != --decisions && "$prev" != --resume && "$prev" != --init-from \
       && "$a" != --decisions && "$a" != --resume && "$a" != --init-from ]]; then
        args+=("$a")
    fi
    if [[ "$a" != --* && "$a" != -h && ( -z "$prev" || "$value_opts" != *" $prev "* ) ]]; then paths=$((paths + 1)); fi
    if [[ "$a" == --* ]]; then prev=$a; else prev=""; fi
done
if [[ "$help" -eq 1 ]]; then
    echo "building..."
    "$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt
    exec java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
        -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.BcTrain --help
fi
if [[ $paths -eq 0 ]]; then args+=(data); fi
resumed_decisions=0
if [[ -n "$resume" && -d "$resume" ]]; then
    latest_batch=$(for f in "$resume"/bc-[0-9]*.params; do [[ -e "$f" ]] || continue; basename "$f"; done | sed -nE 's/^bc-([0-9]+)\.params$/\1/p' | sort -n | tail -1)
    if [[ -n "$latest_batch" ]]; then
        resumed_decisions=$(( latest_batch * lanes * steps ))
    fi
fi
if [[ -z "$decisions" ]]; then
    if [[ -n "$total_decisions" && "$total_decisions" -gt "$resumed_decisions" ]]; then
        decisions=$(( total_decisions - resumed_decisions ))
    else
        decisions=$default_decisions
    fi
fi
if [[ -z "$total_decisions" ]]; then
    total_decisions=$(( resumed_decisions + decisions ))
    args+=(--total-decisions "$total_decisions")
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

if [[ "$resumed_decisions" -gt 0 ]]; then
    echo "training $decisions decisions in chunks of $CHUNK (resumed ~$resumed_decisions, total-decisions $total_decisions), log: $out/train.log"
else
    echo "training $decisions decisions in chunks of $CHUNK (total-decisions $total_decisions), log: $out/train.log"
fi
remaining=$decisions
while (( remaining > 0 )); do
    n=$(( remaining < CHUNK ? remaining : CHUNK ))
    chunk_args=("${args[@]}" --decisions "$n")
    if [[ -n "$resume" ]]; then
        chunk_args+=(--resume "$resume")
    elif [[ -n "$init_from" ]]; then
        chunk_args+=(--init-from "$init_from")
    fi
    ${keepawake[@]+"${keepawake[@]}"} java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
        -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.BcTrain "${chunk_args[@]}" 2>&1 \
        | grep --line-buffered -v "LegacyTypeDispatch" | tee -a "$out/train.log"
    remaining=$(( remaining - n ))
    # BcTrain always saves a checkpoint when it finishes; the next chunk continues from it.
    resume=$out
    init_from=""
done
