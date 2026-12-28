#!/usr/bin/env bash
# Collect On-Policy Expert-Recovery Burst DAgger rollouts using 100 parallel games
# and the latest trained BC, GearScorer, and StorePolicy models.
#
# usage: scripts/collect-dagger-100.sh [options] [extra DaggerCollect options...]
#   Auto-resolves the newest checkpoints under runs/{bc,gear,store}-* (falling back to
#   runs/baselines/bc-v2.1-250m-20261212/{bc,gear,store} if needed):
#     --model PATH        BC run dir or bc-*.params (default: newest runs/bc-*)
#     --gear-model PATH   GearScorer run dir or gear-*.params (default: newest runs/gear-*, enables --auto-wield)
#     --store-model PATH  StorePolicy run dir or store-*.params (default: newest runs/store-*)
#     --parallel P        parallel Angband games / worker trace files (default: 100)
#     --decisions N       stop once N labeled burst decisions are written (default: 1500000)
#     --out DIR           output directory (default: data-dagger/iter-<timestamp>)
#     --dry-run           print resolved models and command without running
#
#   Any additional DaggerCollect flags (e.g. --burst-len, --context-steps, --temps, --seed,
#   --max-games, --fixed, --device) are passed through to angband.training.bc.DaggerCollect.
#
# examples:
#   scripts/collect-dagger-100.sh
#   scripts/collect-dagger-100.sh --decisions 2000000 --out data-dagger/iter-03-100p
#   scripts/collect-dagger-100.sh --model runs/dagger-iter-01 --decisions 2000000
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx8g}

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit "${1:-0}"
}

latest_model_dir() {
    local prefix=$1 newest=""
    newest=$(ls -t runs/"${prefix}"-[0-9]*/"${prefix}"-*.params 2>/dev/null | head -1 || true)
    if [[ -z "$newest" ]]; then
        newest=$(ls -t runs/"${prefix}"-*/"${prefix}"-*.params 2>/dev/null | head -1 || true)
    fi
    if [[ -n "$newest" ]]; then
        dirname "$newest"
    fi
}

model=""
gear_model=""
inven_model="auto"
store_model=""
parallel=100
decisions=1500000
out=""
angband="../angband"
dry_run=0
has_auto_wield=0
has_auto_inven=0
extra_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) model=$2; shift 2 ;;
        --gear-model) gear_model=$2; shift 2 ;;
        --inven-model) inven_model=$2; shift 2 ;;
        --store-model) store_model=$2; shift 2 ;;
        --parallel) parallel=$2; shift 2 ;;
        --decisions) decisions=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --angband) angband=$2; shift 2 ;;
        --auto-wield|--no-auto-wield) has_auto_wield=1; extra_args+=("$1"); shift ;;
        --auto-inven|--no-auto-inven) has_auto_inven=1; extra_args+=("$1"); shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage 0 ;;
        *) extra_args+=("$1"); shift ;;
    esac
done

if [[ -z "$model" ]]; then
    model=$(latest_model_dir bc)
    if [[ -z "$model" && -d runs/baselines/bc-v2.1-250m-20261212/bc ]]; then
        model="runs/baselines/bc-v2.1-250m-20261212/bc"
    fi
    if [[ -z "$model" ]]; then
        echo "error: no --model specified and no runs/bc-* checkpoint found" >&2
        exit 2
    fi
fi

if [[ -z "$gear_model" ]]; then
    gear_model=$(latest_model_dir gear)
    if [[ -z "$gear_model" && -d runs/baselines/bc-v2.1-250m-20261212/gear ]]; then
        gear_model="runs/baselines/bc-v2.1-250m-20261212/gear"
    fi
    if [[ -z "$gear_model" ]]; then
        echo "error: no --gear-model specified and no runs/gear-* checkpoint found" >&2
        exit 2
    fi
fi

if [[ -z "$store_model" ]]; then
    store_model=$(latest_model_dir store)
    if [[ -z "$store_model" && -d runs/baselines/bc-v2.1-250m-20261212/store ]]; then
        store_model="runs/baselines/bc-v2.1-250m-20261212/store"
    fi
    if [[ -z "$store_model" ]]; then
        echo "error: no --store-model specified and no runs/store-* checkpoint found" >&2
        exit 2
    fi
fi

if [[ "$inven_model" == "auto" ]]; then
    inven_model=$(latest_model_dir inven)
    [[ -z "$inven_model" ]] && inven_model="none"
fi

if [[ -z "$out" ]]; then
    out="data-dagger/iter-$(date +%Y%m%d-%H%M%S)"
fi

cmd_args=(
    --model "$model"
    --gear-model "$gear_model"
    --store-model "$store_model"
    --parallel "$parallel"
    --decisions "$decisions"
    --angband "$angband"
    --out "$out"
)
if [[ "$inven_model" != "none" ]]; then
    cmd_args+=(--inven-model "$inven_model")
    if [[ "$has_auto_inven" -eq 0 ]]; then
        cmd_args+=(--auto-inven)
    fi
fi
if [[ "$has_auto_wield" -eq 0 ]]; then
    cmd_args+=(--auto-wield)
fi
if [[ ${#extra_args[@]} -gt 0 ]]; then
    cmd_args+=("${extra_args[@]}")
fi

echo "output       : $out"
echo "bc model     : $model"
echo "gear model   : $gear_model"
echo "inven model  : $inven_model"
echo "store model  : $store_model"
echo "parallel     : $parallel"
echo "decisions    : $decisions"

if [[ "$dry_run" -eq 1 ]]; then
    echo "command      : java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn -cp target/classes:... angband.training.bc.DaggerCollect ${cmd_args[*]}"
    exit 0
fi

[[ -x "$angband/angband" ]] || { echo "error: $angband/angband not found/executable; run scripts/build-angband.sh first" >&2; exit 1; }
command -v zstd >/dev/null || { echo "error: zstd is required (brew install zstd)" >&2; exit 1; }

echo "building..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt

mkdir -p "$out"

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

echo "collecting DAgger data ($parallel parallel games -> $out), log: $out/collect.log"
${keepawake[@]+"${keepawake[@]}"} java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.DaggerCollect "${cmd_args[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch" | tee "$out/collect.log"
