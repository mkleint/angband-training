#!/usr/bin/env bash
# Play Angband with a trained behavior-cloning policy (angband.training.bc.BcPlay) and report
# depth, character level and causes of death per game.
#
# usage: scripts/play-bc.sh [BcPlay options] [run dir | bc-NNNN.params]
#   Without a model, uses the run with the newest checkpoint (its latest bc-*.params). Without --out, writes to
#   runs/play-<timestamp>/: play.log, games.csv, summary.txt and logs of the first games.
#   Options are passed through to BcPlay; run with --help to list them.
#
# examples:
#   scripts/play-bc.sh                                        # 24 games with the newest model
#   scripts/play-bc.sh --games 100 runs/bc-20261117-183223
#   scripts/play-bc.sh --temperature 0 runs/bc-20261117-183223/bc-8000.params
#
# env: MVN (maven binary), JAVA_OPTS (default -Xmx4g)
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx4g}
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.15}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.30}"

value_opts=" --games --parallel --max-actions --stuck --escape-after --temperature --device --angband --out --record --record-screens --seed --model --gear-model --wield-margin --store-model --leave-bias --inven-model --pickup-margin "
out="" model="" prev=""
args=()
for a in "$@"; do
    if [[ "$prev" == "--out" ]]; then out=$a; fi
    if [[ "$prev" == "--model" ]]; then model=$a; fi
    if [[ "$a" != --* && "$a" != -h && ( -z "$prev" || "$value_opts" != *" $prev "* ) ]]; then
        model=$a
    else
        args+=("$a")
    fi
    if [[ "$a" == --* ]]; then prev=$a; else prev=""; fi
done
if [[ -z "$model" ]]; then
    newest=$(ls -t runs/bc-*/bc-*.params 2>/dev/null | head -1 || true)
    if [[ -z "$newest" ]]; then echo "no model given and no runs/bc-*/bc-*.params checkpoint" >&2; exit 2; fi
    model=$(dirname "$newest")
fi
if [[ " ${args[*]-} " != *" --model "* ]]; then args+=(--model "$model"); fi
if [[ -z "$out" ]]; then
    out="runs/play-$(date +%Y%m%d-%H%M%S)"
    args=(--out "$out" "${args[@]}")
fi
mkdir -p "$out"

echo "building..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

echo "playing with $model, log: $out/play.log"
"${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
    -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.BcPlay "${args[@]}" 2>&1 \
    | grep --line-buffered -v "LegacyTypeDispatch" | tee "$out/play.log"
