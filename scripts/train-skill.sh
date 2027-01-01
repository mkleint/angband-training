#!/usr/bin/env bash
# Extract hindsight navigation skill examples from Borg traces and train SkillPolicy (Phase 3).
#
# usage: scripts/train-skill.sh [options] [trace dirs...]
#   --data DIR              extracted dataset dir (default runs/skill-data-v1); skips extraction if train.skil.gz exists
#   --reextract             force re-extraction
#   --out DIR               output model dir (default runs/skill-<timestamp>)
#   --min-life-depth D      minimum life maxDepth during extraction (default 5)
#   --death-tail N          trailing records trimmed from each life (default 50)
#   --horizon H             max hindsight lookahead steps along chain (default 200)
#   --stride S              waypoint stride inside long chains (default 8)
#   --files N               limit trace files scanned during extraction (default all)
#   --threads T             extraction threads (default 8)
#   --val-percent P         validation split percentage by trace file (default 10)
#   --epochs N              training epochs (default 25)
#   --batch B               minibatch size (default 512)
#   --lr X                  initial learning rate (default 1e-3)
#   --class-weight-power P  dampened inverse-frequency class weight power (default 0.0)
#   --class-weight-cap C    max per-class weight multiplier (default 4.0)
#   --rest-weight W         multiplier for 1-shot SAFE_REST loss weight (default 3.5)
#   --seed S                RNG seed (default 1)
#   --device mps|cpu        training device (default mps)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx12g}
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.15}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.30}"

data_dir="runs/skill-data-v1"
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
        --min-life-depth|--death-tail|--horizon|--stride|--files|--threads|--val-percent)
            extract_args+=("$1" "$2"); shift 2 ;;
        --device|--epochs|--batch|--lr|--class-weight-power|--class-weight-cap|--rest-weight|--seed)
            train_args+=("$1" "$2"); shift 2 ;;
        -h|--help) head -21 "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) roots+=("$1"); shift ;;
    esac
done
if [[ ${#roots[@]} -eq 0 ]]; then roots=(data/20261119-213357); fi
if [[ -z "$out_dir" ]]; then out_dir="runs/skill-$(date +%Y%m%d-%H%M%S)"; fi

echo "building..."
"$MVN" -q package -DskipTests dependency:build-classpath -Dmdep.outputFile=target/cp.txt
cp="target/classes:$(cat target/cp.txt)"

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

if [[ "$reextract" -eq 1 || ! -f "$data_dir/train.skil.gz" || ! -f "$data_dir/val.skil.gz" ]]; then
    echo "extracting hindsight skill examples into $data_dir..."
    "${keepawake[@]}" java $JAVA_OPTS \
        -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
        -cp "$cp" angband.training.skill.SkillExampleExtractor \
        --out "$data_dir" "${extract_args[@]}" "${roots[@]}" 2>&1 \
        | grep --line-buffered -v "LegacyTypeDispatch"
fi

mkdir -p "$out_dir"
echo "training SkillPolicy -> $out_dir (log: $out_dir/train.log)"
"${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "$cp" angband.training.skill.SkillTrain \
    --data "$data_dir" --out "$out_dir" "${train_args[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch" | tee "$out_dir/train.log"
