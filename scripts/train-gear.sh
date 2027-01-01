#!/usr/bin/env bash
# Extract pairwise gear-comparison data from Borg traces and train GearScorer (Module A).
#
# usage: scripts/train-gear.sh [options] [trace dirs...]
#   --data DIR       extracted dataset dir (default runs/gear-data-v2); skips extraction if train.gpair.gz exists
#   --reextract      force re-extraction even if --data already has train.gpair.gz
#   --out DIR        output model dir (default runs/gear-<timestamp>)
#   --files N        limit trace files scanned during extraction (default all)
#   --threads T      extraction threads (default 8)
#   --epochs N       training epochs (default 25)
#   --batch B        minibatch size (default 512)
#   --lr X           initial learning rate (default 1e-3)
#   --device mps|cpu (default mps)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx4g}
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.15}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.30}"

data_dir="runs/gear-data-v2"
out_dir=""
reextract=0
extract_args=()
train_args=()
roots=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data) data_dir=$2; shift 2 ;;
        --out) out_dir=$2; shift 2 ;;
        --reextract) reextract=1; shift ;;
        --files|--threads|--val-percent|--drop-keep-pct) extract_args+=("$1" "$2"); shift 2 ;;
        --epochs|--batch|--lr|--device|--seed) train_args+=("$1" "$2"); shift 2 ;;
        -h|--help) head -14 "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) roots+=("$1"); shift ;;
    esac
done
if [[ ${#roots[@]} -eq 0 ]]; then roots=(data); fi
if [[ -z "$out_dir" ]]; then out_dir="runs/gear-$(date +%Y%m%d-%H%M%S)"; fi

echo "building..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt
cp="target/classes:$(cat target/cp.txt)"

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

if [[ "$reextract" -eq 1 || ! -f "$data_dir/train.gpair.gz" ]]; then
    echo "extracting gear pairs into $data_dir..."
    "${keepawake[@]}" java $JAVA_OPTS -cp "$cp" angband.training.gear.GearPairExtractor \
        --out "$data_dir" "${extract_args[@]}" "${roots[@]}"
fi

mkdir -p "$out_dir"
echo "training GearScorer -> $out_dir (log: $out_dir/train.log)"
"${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "$cp" angband.training.gear.GearTrain \
    --data "$data_dir" --out "$out_dir" "${train_args[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch" | tee "$out_dir/train.log"
