#!/usr/bin/env bash
# Collect On-Policy Expert-Recovery Burst DAgger rollouts using BcPolicyV2 + mandatory gear/store helpers.
#
# usage: scripts/collect-dagger.sh [DaggerCollect options]
#   Defaults (auto-resolved from runs/baselines/bc-v2.1-250m-20261212/ if present):
#     --model       runs/baselines/bc-v2.1-250m-20261212/bc
#     --gear-model  runs/baselines/bc-v2.1-250m-20261212/gear  (--auto-wield enabled by default)
#     --store-model runs/baselines/bc-v2.1-250m-20261212/store
#   Both --gear-model and --store-model are MANDATORY unless --allow-no-helpers is explicitly passed.
#
# examples:
#   scripts/collect-dagger.sh --decisions 1500000 --out data-dagger/iter-01-burst
#   scripts/collect-dagger.sh --model runs/dagger-iter-01-burst --decisions 1500000 --out data-dagger/iter-02-burst
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx8g}
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.15}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.30}"

has_model=0 has_gear=0 has_store=0 has_help=0 allow_no_helpers=0
for a in "$@"; do
    case "$a" in
        --model) has_model=1 ;;
        --gear-model) has_gear=1 ;;
        --store-model) has_store=1 ;;
        --allow-no-helpers) allow_no_helpers=1 ;;
        -h|--help) has_help=1 ;;
    esac
done

echo "building..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt

defaults=()
if [[ "$has_help" -eq 0 ]]; then
    if [[ "$has_model" -eq 0 ]]; then
        if [[ -d runs/baselines/bc-v2.1-250m-20261212/bc ]]; then
            defaults+=(--model runs/baselines/bc-v2.1-250m-20261212/bc)
        else
            newest=$(ls -t runs/bc-*/bc-*.params 2>/dev/null | head -1 || true)
            if [[ -z "$newest" ]]; then
                echo "error: no --model specified and no runs/bc-* checkpoint found" >&2
                exit 2
            fi
            defaults+=(--model "$(dirname "$newest")")
        fi
    fi
    if [[ "$allow_no_helpers" -eq 0 ]]; then
        if [[ "$has_gear" -eq 0 ]]; then
            if [[ -d runs/baselines/bc-v2.1-250m-20261212/gear ]]; then
                defaults+=(--gear-model runs/baselines/bc-v2.1-250m-20261212/gear --auto-wield)
            else
                newest=$(ls -t runs/gear-*/gear-*.params 2>/dev/null | head -1 || true)
                if [[ -z "$newest" ]]; then
                    echo "error: --gear-model is mandatory and no runs/gear-* checkpoint found" >&2
                    exit 2
                fi
                defaults+=(--gear-model "$(dirname "$newest")" --auto-wield)
            fi
        fi
        if [[ "$has_store" -eq 0 ]]; then
            if [[ -d runs/baselines/bc-v2.1-250m-20261212/store ]]; then
                defaults+=(--store-model runs/baselines/bc-v2.1-250m-20261212/store)
            else
                newest=$(ls -t runs/store-*/store-*.params 2>/dev/null | head -1 || true)
                if [[ -z "$newest" ]]; then
                    echo "error: --store-model is mandatory and no runs/store-* checkpoint found" >&2
                    exit 2
                fi
                defaults+=(--store-model "$(dirname "$newest")")
            fi
        fi
    fi
fi

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

exec ${keepawake[@]+"${keepawake[@]}"} java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.DaggerCollect "${defaults[@]}" "$@"
