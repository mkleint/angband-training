#!/usr/bin/env bash
# Collect Phase 4B outcome-weighted self-play (ReST / AWR) rollouts using BcPolicyV2 + latest helpers.
#
# usage: scripts/collect-selfplay.sh [SelfPlayCollect options]
#   Defaults (auto-resolved if omitted):
#     --model       runs/baselines/bc-v2.1-250m-20261212/bc (or newest runs/bc-*)
#     --gear-model  newest runs/gear-* (--auto-wield enabled by default)
#     --store-model newest runs/store-*
#
# examples:
#   scripts/collect-selfplay.sh --decisions 2000000 --out data-rl/iter-01
#   scripts/collect-selfplay.sh --model runs/rl-iter-01 --decisions 2000000 --seed 5001 --out data-rl/iter-02
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx8g}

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

has_model=0 has_gear=0 has_store=0 has_help=0
for a in "$@"; do
    case "$a" in
        --model) has_model=1 ;;
        --gear-model) has_gear=1 ;;
        --store-model) has_store=1 ;;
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
            m=$(latest_model_dir bc)
            if [[ -z "$m" ]]; then
                echo "error: no --model specified and no runs/bc-* checkpoint found" >&2
                exit 2
            fi
            defaults+=(--model "$m")
        fi
    fi
    if [[ "$has_gear" -eq 0 ]]; then
        g=$(latest_model_dir gear)
        if [[ -n "$g" ]]; then
            defaults+=(--gear-model "$g" --auto-wield)
        fi
    fi
    if [[ "$has_store" -eq 0 ]]; then
        st=$(latest_model_dir store)
        if [[ -n "$st" ]]; then
            defaults+=(--store-model "$st")
        fi
    fi
fi

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

exec ${keepawake[@]+"${keepawake[@]}"} java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "target/classes:$(cat target/cp.txt)" angband.training.rl.SelfPlayCollect "${defaults[@]}" "$@"
