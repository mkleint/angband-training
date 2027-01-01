#!/usr/bin/env bash
# Extract store decision examples from Borg traces and train StorePolicy (Module B).
#
# usage: scripts/train-store.sh [options] [trace dirs...]
#   --data DIR         extracted dataset dir (default runs/store-data-v2); skips extraction if train.sdec.gz exists
#   --reextract        force re-extraction
#   --gear-model PATH  optional Module A GearScorer dir/params to precompute gear upgrade scores
#   --inven-model PATH optional Module C InvenScorer dir/params to precompute inven marginal scores
#   --out DIR          output model dir (default runs/store-<timestamp>)
#   --files N          limit trace files scanned during extraction (default all)
#   --threads T        extraction threads (default 8)
#   --buy-cap N        max repeated buys of same item per shop visit (default 4)
#   --epochs N         training epochs (default 20)
#   --batch B          minibatch size (default 256)
#   --buffer N         in-memory / streaming shuffle buffer size (default 100000)
#   --lr X             initial learning rate (default 1e-3)
#   --device mps|cpu   (default mps)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx4g}
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.15}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.30}"

data_dir="runs/store-data-v2"
out_dir=""
gear_model=""
inven_model=""
extract_device="cpu"
reextract=0
extract_args=()
train_args=()
roots=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data) data_dir=$2; shift 2 ;;
        --out) out_dir=$2; shift 2 ;;
        --gear-model) gear_model=$2; shift 2 ;;
        --inven-model) inven_model=$2; shift 2 ;;
        --extract-device) extract_device=$2; shift 2 ;;
        --reextract) reextract=1; shift ;;
        --files|--threads|--val-percent|--buy-cap) extract_args+=("$1" "$2"); shift 2 ;;
        --device) train_args+=("$1" "$2"); shift 2 ;;
        --epochs|--batch|--buffer|--lr|--seed) train_args+=("$1" "$2"); shift 2 ;;
        -h|--help) head -17 "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) roots+=("$1"); shift ;;
    esac
done
if [[ ${#roots[@]} -eq 0 ]]; then roots=(data); fi
if [[ -z "$out_dir" ]]; then out_dir="runs/store-$(date +%Y%m%d-%H%M%S)"; fi
if [[ -n "$gear_model" ]]; then
    extract_args+=(--gear-model "$gear_model")
    train_args+=(--gear-model "$gear_model")
fi
if [[ -n "$inven_model" ]]; then
    extract_args+=(--inven-model "$inven_model")
    train_args+=(--inven-model "$inven_model")
fi

echo "building..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt
cp="target/classes:$(cat target/cp.txt)"

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

if [[ "$reextract" -eq 1 || ! -f "$data_dir/train.sdec.gz" || ! -f "$data_dir/val.sdec.gz" ]]; then
    echo "extracting store examples into $data_dir (device=$extract_device)..."
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${keepawake[@]}" java $JAVA_OPTS \
        -Dorg.slf4j.simpleLogger.defaultLogLevel=warn -Dai.djl.pytorch.num_interop_threads=1 -Dai.djl.pytorch.num_threads=1 \
        -cp "$cp" angband.training.store.StoreExampleExtractor \
        --out "$data_dir" --device "$extract_device" "${extract_args[@]}" "${roots[@]}" 2>&1 \
        | grep --line-buffered -v "LegacyTypeDispatch"
fi

mkdir -p "$out_dir"
echo "training StorePolicy -> $out_dir (log: $out_dir/train.log)"
"${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "$cp" angband.training.store.StoreTrain \
    --data "$data_dir" --out "$out_dir" "${train_args[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch" | tee "$out_dir/train.log"
