#!/usr/bin/env bash
# End-to-end Phase 4B Self-Play RL Iteration (ReST or AWR):
#   1. Collect autonomous self-play rollouts (with latest gear & store helpers + C telemetry).
#   2. Fine-tune BcPolicyV2 from clean 250M base on weighted self-play + offline replay anchor.
#   3. Paired evaluation gate against the same gear/store helpers.
#
# env overrides:
#   ITER=01                  iteration tag (default: 01)
#   MODE=rest                rest | awr (default: rest)
#   SKIP_COLLECT=0           set to 1 to reuse existing data-rl/iter-$ITER without re-collecting
#   COLLECT_STEPS=2000000    self-play steps to collect (~3h at ~165 steps/s)
#   TRAIN_DECISIONS=10000000 mixed training decisions (~2h on MPS)
#   SELFPLAY_FRAC=0.25       fraction of training lanes from self-play (rest = offline Borg anchor)
#   GAMES=50                 eval games per config (pass GAMES=100 for higher statistical power)
#   POLICY_MODEL=...         starting policy for rollouts (default: BASE_BC)
#   GEAR_MODEL=...           gear model (default: newest runs/gear-*)
#   STORE_MODEL=...          store model (default: newest runs/store-*)
set -euo pipefail
cd "$(dirname "$0")/.."

latest_model_dir() {
    local prefix=$1 newest=""
    newest=$(ls -t runs/"${prefix}"-[0-9]*/"${prefix}"-*.params 2>/dev/null | head -1 || true)
    if [[ -z "$newest" ]]; then
        newest=$(ls -t runs/"${prefix}"-*/"${prefix}"-*.params 2>/dev/null | head -1 || true)
    fi
    [[ -n "$newest" ]] && dirname "$newest"
}

ITER="${ITER:-01}"
MODE="${MODE:-rest}"
SKIP_COLLECT="${SKIP_COLLECT:-0}"
COLLECT_STEPS="${COLLECT_STEPS:-2000000}"
TRAIN_DECISIONS="${TRAIN_DECISIONS:-10000000}"
SELFPLAY_FRAC="${SELFPLAY_FRAC:-0.15}"
GAMES="${GAMES:-50}"
BASE_BC="runs/baselines/bc-v2.1-250m-20261212/bc"
POLICY_MODEL="${POLICY_MODEL:-$BASE_BC}"
GEAR_MODEL="${GEAR_MODEL:-$(latest_model_dir gear)}"
STORE_MODEL="${STORE_MODEL:-$(latest_model_dir store)}"
SEED=$(( 4000 + 10#$ITER ))

SP_DATA="data-rl/iter-${ITER}"
RL_RUN="runs/rl-iter-${ITER}-${MODE}"
SWEEP_OUT="runs/sweep-rl-iter-${ITER}-${MODE}"

echo "=== Phase 4B Iteration ${ITER} (mode=${MODE}) ==="
echo "  rollout policy : $POLICY_MODEL"
echo "  init-from base : $BASE_BC"
echo "  gear model     : ${GEAR_MODEL:-none}"
echo "  store model    : ${STORE_MODEL:-none}"
echo "  self-play out  : $SP_DATA ($COLLECT_STEPS steps)"
echo "  train out      : $RL_RUN ($TRAIN_DECISIONS decisions, selfplay_frac=$SELFPLAY_FRAC)"
echo "  eval out       : $SWEEP_OUT ($GAMES games/config)"

# 1. Collect self-play rollouts + aligned .rlw sidecars (skip if SKIP_COLLECT=1)
if [[ "$SKIP_COLLECT" -eq 0 ]]; then
  scripts/collect-selfplay.sh \
    --model "$POLICY_MODEL" \
    --gear-model "${GEAR_MODEL:-none}" \
    --auto-wield \
    --store-model "${STORE_MODEL:-none}" \
    --decisions "$COLLECT_STEPS" \
    --parallel 12 \
    --temps 1.0,1.0,0.85,0.7 \
    --seed "$SEED" \
    --out "$SP_DATA"
else
  echo "Skipping collection (SKIP_COLLECT=1), reusing existing $SP_DATA"
fi

# 2. Fine-tune from clean 250M base (with offline Borg anchor lanes)
scripts/train-rl.sh \
  --init-from "$BASE_BC" \
  --selfplay-dir "$SP_DATA" \
  --selfplay-frac "$SELFPLAY_FRAC" \
  --rl-mode "$MODE" \
  --decisions "$TRAIN_DECISIONS" \
  --lr 1e-5 \
  --min-lr 1e-6 \
  --warmup-batches 500 \
  --ema-decay 0.999 \
  --seed "$((10#$ITER))" \
  --out "$RL_RUN"

# 3. Paired evaluation sweep
scripts/eval-sweep.sh \
  --model "$RL_RUN" \
  --gear-model "${GEAR_MODEL:-none}" \
  --store-model "${STORE_MODEL:-none}" \
  --out "$SWEEP_OUT" \
  --games "$GAMES" --seed 1 \
  --spec "bc-only:--temperature 1.0" \
  --spec "full-t1.0:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 1.0" \
  --spec "full-t0.7:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.7" \
  --spec "full-t0.5:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.5"
