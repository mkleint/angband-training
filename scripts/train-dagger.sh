#!/usr/bin/env bash
# Fine-tune BcPolicyV2 on On-Policy Expert-Recovery Burst DAgger traces mixed with offline Borg replay.
#
# usage: scripts/train-dagger.sh [BcTrain options] [offline trace dirs...]
#   Defaults:
#     --init-from runs/baselines/bc-v2.1-250m-20261212/bc (or newest runs/bc-*)
#     --dagger-dir data-dagger
#     --dagger-frac 0.20
#     --decisions 10000000
#     --lr 2e-5 --min-lr 2e-6 --warmup-batches 500 --ema-decay 0.999
#     --out runs/dagger-<timestamp>
#     offline replay root: data
#
# examples:
#   scripts/train-dagger.sh --dagger-dir data-dagger/iter-01-burst --decisions 10000000 --out runs/dagger-iter-01-burst
#   scripts/train-dagger.sh --dagger-dir data-dagger/iter-01-burst --dagger-dir data-dagger/iter-02-burst --decisions 12000000 --out runs/dagger-iter-02-burst
set -euo pipefail
cd "$(dirname "$0")/.."

has_init=0 has_resume=0 has_dagger=0 has_out=0 has_decisions=0 has_lr=0 has_min_lr=0 has_warmup=0 has_ema=0 has_frac=0
for a in "$@"; do
    case "$a" in
        --init-from) has_init=1 ;;
        --resume) has_resume=1 ;;
        --dagger-dir) has_dagger=1 ;;
        --out) has_out=1 ;;
        --decisions) has_decisions=1 ;;
        --lr) has_lr=1 ;;
        --min-lr) has_min_lr=1 ;;
        --warmup-batches) has_warmup=1 ;;
        --ema-decay) has_ema=1 ;;
        --dagger-frac) has_frac=1 ;;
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
[[ "$has_dagger" -eq 0 ]] && defaults+=(--dagger-dir data-dagger)
[[ "$has_frac" -eq 0 ]] && defaults+=(--dagger-frac 0.20)
[[ "$has_decisions" -eq 0 ]] && defaults+=(--decisions 10000000)
[[ "$has_lr" -eq 0 ]] && defaults+=(--lr 2e-5)
[[ "$has_min_lr" -eq 0 ]] && defaults+=(--min-lr 2e-6)
[[ "$has_warmup" -eq 0 ]] && defaults+=(--warmup-batches 500)
[[ "$has_ema" -eq 0 ]] && defaults+=(--ema-decay 0.999)
[[ "$has_out" -eq 0 ]] && defaults+=(--out "runs/dagger-$(date +%Y%m%d-%H%M%S)")

exec scripts/train-bc.sh "${defaults[@]}" "$@"
