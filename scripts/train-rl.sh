#!/usr/bin/env bash
# Fine-tune BcPolicyV2 via Phase 4B Outcome-Weighted Self-Play (ReST or Step-Level AWR + ValueHead)
# mixed with offline Borg replay anchor lanes.
#
# usage: scripts/train-rl.sh [BcTrain options] [offline trace dirs...]
#   Defaults:
#     --init-from runs/baselines/bc-v2.1-250m-20261212/bc (or newest runs/bc-*)
#     --selfplay-dir data-rl
#     --selfplay-frac 0.25
#     --rl-mode awr
#     --awr-beta 1.5 --awr-max-weight 5.0
#     --value-lr 3e-4 --value-warmup-batches 500
#     --decisions 10000000
#     --lr 1e-5 --min-lr 1e-6 --warmup-batches 500 --ema-decay 0.999
#     --out runs/rl-<timestamp>
#     offline replay root: data
#
# examples:
#   scripts/train-rl.sh --selfplay-dir data-rl/iter-01 --rl-mode awr --out runs/rl-iter-01
#   scripts/train-rl.sh --selfplay-dir data-rl/iter-01 --rl-mode rest --out runs/rl-iter-01-rest
set -euo pipefail
cd "$(dirname "$0")/.."

has_init=0 has_resume=0 has_sp=0 has_out=0 has_decisions=0 has_lr=0 has_min_lr=0
has_warmup=0 has_ema=0 has_frac=0 has_mode=0 has_beta=0 has_maxw=0 has_vlr=0 has_vwarm=0
for a in "$@"; do
    case "$a" in
        --init-from) has_init=1 ;;
        --resume) has_resume=1 ;;
        --selfplay-dir) has_sp=1 ;;
        --out) has_out=1 ;;
        --decisions) has_decisions=1 ;;
        --lr) has_lr=1 ;;
        --min-lr) has_min_lr=1 ;;
        --warmup-batches) has_warmup=1 ;;
        --ema-decay) has_ema=1 ;;
        --selfplay-frac) has_frac=1 ;;
        --rl-mode) has_mode=1 ;;
        --awr-beta) has_beta=1 ;;
        --awr-max-weight) has_maxw=1 ;;
        --value-lr) has_vlr=1 ;;
        --value-warmup-batches) has_vwarm=1 ;;
    esac
done

defaults=()
if [[ "$has_init" -eq 0 && "$has_resume" -eq 0 ]]; then
    if [[ -d runs/baselines/bc-v2.1-250m-20261212/bc ]]; then
        defaults+=(--init-from runs/baselines/bc-v2.1-250m-20261212/bc)
    else
        newest=$(ls -t runs/bc-*/bc-*.params 2>/dev/null | head -1 || true)
        if [[ -z "$newest" ]]; then
            echo "no --init-from specified and no runs/bc-* checkpoint found" >&2
            exit 2
        fi
        defaults+=(--init-from "$(dirname "$newest")")
    fi
fi
[[ "$has_sp" -eq 0 ]] && defaults+=(--selfplay-dir data-rl)
[[ "$has_frac" -eq 0 ]] && defaults+=(--selfplay-frac 0.15)
[[ "$has_mode" -eq 0 ]] && defaults+=(--rl-mode rest)
[[ "$has_beta" -eq 0 ]] && defaults+=(--awr-beta 1.5)
[[ "$has_maxw" -eq 0 ]] && defaults+=(--awr-max-weight 5.0)
[[ "$has_vlr" -eq 0 ]] && defaults+=(--value-lr 3e-4)
[[ "$has_vwarm" -eq 0 ]] && defaults+=(--value-warmup-batches 500)
[[ "$has_decisions" -eq 0 ]] && defaults+=(--decisions 10000000)
[[ "$has_lr" -eq 0 ]] && defaults+=(--lr 1e-5)
[[ "$has_min_lr" -eq 0 ]] && defaults+=(--min-lr 1e-6)
[[ "$has_warmup" -eq 0 ]] && defaults+=(--warmup-batches 500)
[[ "$has_ema" -eq 0 ]] && defaults+=(--ema-decay 0.999)
[[ "$has_out" -eq 0 ]] && defaults+=(--out "runs/rl-$(date +%Y%m%d-%H%M%S)")

exec scripts/train-bc.sh "${defaults[@]}" "$@"
