#!/usr/bin/env bash
# Extract the offline tactical corpus (tactical-specialist plan, Component 2 / Phase 4.2)
# from the raw Borg corpus into runs/tactical-data-v1/{train,val}/worker-*.btr.zst.
#
# usage: scripts/extract-tactical.sh [options] [trace dirs...]
#   --out DIR          output dir (default runs/tactical-data-v1)
#   --val-percent P    trace files held out for validation, unweighted (default 10)
#   --threads T        parallel worker threads (default 6)
#   --shards N         output shards per split (default 12)
#   --seed S           deterministic upsampling-hash seed (default 1)
#   --death-tail N     DeathTailFilter tail on raw lives (default 50)
#   --files N          limit trace files scanned (default all)
#
# Train afterwards with (filters were already applied at extraction time):
#   BcTrain --val-dir runs/tactical-data-v1/val --extra-val-dir data/20261119-213357 \
#           --death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0 \
#           --lr 2e-5 --min-lr 2e-6 runs/tactical-data-v1/train
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx12g}

out_dir="runs/tactical-data-v1"
extract_args=()
roots=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out_dir=$2; shift 2 ;;
        --val-percent|--threads|--shards|--seed|--death-tail|--files)
            extract_args+=("$1" "$2"); shift 2 ;;
        -h|--help) head -17 "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) roots+=("$1"); shift ;;
    esac
done
[[ ${#roots[@]} -eq 0 ]] && roots=(data/20261119-213357)

echo "building..."
"$MVN" -q package -DskipTests dependency:build-classpath -Dmdep.outputFile=target/cp.txt
cp="target/classes:$(cat target/cp.txt)"

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

echo "extracting tactical clips into $out_dir..."
"${keepawake[@]}" java $JAVA_OPTS \
    -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "$cp" angband.training.bc.TacticalTraceExtractor \
    --out "$out_dir" "${extract_args[@]}" "${roots[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch"
