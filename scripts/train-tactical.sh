#!/usr/bin/env bash
# Fine-tune BcPolicyV2 into a Tactical Specialist on pre-filtered encounter clips
# (extracted by scripts/extract-tactical.sh into runs/tactical-data-v1/{train,val}).
#
# usage: scripts/train-tactical.sh [BcTrain options] [tactical train dir...]
#   Defaults (override any flag on the command line):
#     --init-from runs/champions/bc-random
#     --val-dir runs/tactical-data-v1/val
#     --extra-val-dir data/20261119-213357   (held-out 5% val_offline; pass --no-extra-val to disable)
#     --death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0
#     --decisions 12000000 --lr 2e-5 --min-lr 2e-6 --warmup-batches 500 --ema-decay 0.9995
#     --out runs/tactical-<timestamp>
#     train root: runs/tactical-data-v1/train
#
# examples:
#   # Anchor A/B recommended in docs/tactical-specialist-plan.md (Phase 4.2):
#   scripts/train-tactical.sh --init-from runs/champions/bc-random --out runs/tactical-v1-from-r1a
#   scripts/train-tactical.sh --init-from runs/champions/anchor-bc-v2.1 --out runs/tactical-v1-from-anchor
set -euo pipefail
cd "$(dirname "$0")/.."

value_opts=" --out --device --decisions --total-decisions --lanes --steps --lr --min-lr --warmup-batches --death-tail --early-frac --early-max-lev --early-min-depth --ema-decay --ema-every --non-move-weight --danger-mult --log-every --val-every --val-batches --val-percent --val-dir --extra-val-dir --extra-val-percent --save-every --resume --init-from --dagger-dir --dagger-frac --dagger-val-percent --seed "

has_init=0 has_resume=0 has_out=0 has_decisions=0 has_lr=0 has_min_lr=0
has_warmup=0 has_ema=0 has_death_tail=0 has_no_loop=0 has_early=0 has_non_move=0
has_val_dir=0 has_extra_val=0 no_extra_val=0 paths=0 prev=""
pass_args=()

for a in "$@"; do
    case "$a" in
        -h|--help)
            awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
            exit 0
            ;;
        --no-extra-val) no_extra_val=1; prev=""; continue ;;
        --init-from) has_init=1 ;;
        --resume) has_resume=1 ;;
        --out) has_out=1 ;;
        --decisions) has_decisions=1 ;;
        --lr) has_lr=1 ;;
        --min-lr) has_min_lr=1 ;;
        --warmup-batches) has_warmup=1 ;;
        --ema-decay) has_ema=1 ;;
        --death-tail) has_death_tail=1 ;;
        --no-loop-filter) has_no_loop=1 ;;
        --early-frac) has_early=1 ;;
        --non-move-weight) has_non_move=1 ;;
        --val-dir) has_val_dir=1 ;;
        --extra-val-dir) has_extra_val=1 ;;
    esac
    pass_args+=("$a")
    if [[ "$a" != --* && ( -z "$prev" || "$value_opts" != *" $prev "* ) ]]; then
        paths=$((paths + 1))
    fi
    if [[ "$a" == --* ]]; then prev=$a; else prev=""; fi
done

defaults=()
if [[ "$has_init" -eq 0 && "$has_resume" -eq 0 ]]; then
    if [[ -d runs/champions/bc-random ]]; then
        defaults+=(--init-from runs/champions/bc-random)
    else
        echo "no --init-from specified and runs/champions/bc-random not found" >&2
        exit 2
    fi
fi
[[ "$has_val_dir" -eq 0 ]] && defaults+=(--val-dir runs/tactical-data-v1/val)
if [[ "$has_extra_val" -eq 0 && "$no_extra_val" -eq 0 && -d data/20261119-213357 ]]; then
    defaults+=(--extra-val-dir data/20261119-213357)
fi
[[ "$has_death_tail" -eq 0 ]] && defaults+=(--death-tail 0)
[[ "$has_no_loop" -eq 0 ]] && defaults+=(--no-loop-filter)
[[ "$has_early" -eq 0 ]] && defaults+=(--early-frac 0.0)
[[ "$has_non_move" -eq 0 ]] && defaults+=(--non-move-weight 1.0)
[[ "$has_decisions" -eq 0 ]] && defaults+=(--decisions 12000000)
[[ "$has_lr" -eq 0 ]] && defaults+=(--lr 2e-5)
[[ "$has_min_lr" -eq 0 ]] && defaults+=(--min-lr 2e-6)
[[ "$has_warmup" -eq 0 ]] && defaults+=(--warmup-batches 500)
[[ "$has_ema" -eq 0 ]] && defaults+=(--ema-decay 0.9995)
[[ "$has_out" -eq 0 ]] && defaults+=(--out "runs/tactical-$(date +%Y%m%d-%H%M%S)")

trailing=()
if [[ "$paths" -eq 0 ]]; then
    trailing+=(runs/tactical-data-v1/train)
fi

exec scripts/train-bc.sh ${defaults[@]+"${defaults[@]}"} ${pass_args[@]+"${pass_args[@]}"} ${trailing[@]+"${trailing[@]}"}
