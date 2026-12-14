#!/usr/bin/env bash
# End-to-end dependency-ordered rebuild (and optional multi-iteration) pipeline:
#   [build-angband] -> [collect] -> train-bc -> train-gear -> train-store (using gear) -> eval-sweep
#
# usage: scripts/pipeline.sh [options] [trace dirs...]
#   With no trace dirs, uses data/. Writes artifacts to runs/{bc,gear,store,sweep}-<ts> so
#   standalone scripts auto-discover them, and links everything under runs/pipeline-<ts>/.
#
# Pipeline control:
#   --out DIR               pipeline summary directory (default runs/pipeline-<timestamp>)
#   --iterations K          number of pipeline cycles to run (default 1)
#   --build-angband         rebuild ../angband first via scripts/build-angband.sh
#   --dry-run               print resolved stages and commands without executing
#
# Stage 1 - Borg trace collection (off by default):
#   --collect-hours H       collect Borg traces for H hours (e.g. 0.5, 2) into data/collect-<ts>
#   --collect-instances N   parallel Borg instances for collect.sh (default: CPU core count)
#
# Stage 2 - Behavior Cloning (BcPolicy):
#   --skip-bc               skip BC training; use --bc-model or newest runs/bc-*
#   --bc-decisions N        training decisions per iteration (default 250000000)
#   --bc-total-decisions N  cosine LR horizon for BcTrain (default: resumed + bc-decisions)
#   --bc-resume MODE        'none' (from scratch, default), 'latest' (newest runs/bc-*), or DIR
#                           (on iteration 2+, automatically resumes from previous iteration's BC)
#   --bc-lr X               Adam learning rate for BcTrain (default 3e-4)
#   --bc-steps T            BPTT sequence length for BcTrain (default 64)
#   --bc-lanes B            parallel batch lanes for BcTrain (default 32)
#   --bc-model PATH         existing BC model when --skip-bc is set
#
# Stage 3 - GearScorer (Module A):
#   --skip-gear             skip Gear training; use --gear-model or newest runs/gear-*
#   --gear-epochs N         GearTrain epochs (default 25)
#   --gear-data DIR         extracted .gpair.gz cache dir (default runs/gear-data)
#   --gear-model PATH       existing Gear model when --skip-gear is set (or 'none')
#
# Stage 4 - StorePolicy (Module B; uses Stage 3 GearScorer):
#   --skip-store            skip Store training; use --store-model or newest runs/store-*
#   --store-epochs N        StoreTrain epochs (default 20)
#   --store-data DIR        extracted .sdec.gz cache dir (default runs/store-data)
#   --store-model PATH      existing Store model when --skip-store is set (or 'none')
#
# Extraction & hardware:
#   --no-reextract          reuse existing --gear-data / --store-data caches if present
#   --threads T             extraction worker threads (default 8)
#   --device mps|cpu        device for training and evaluation (default mps)
#
# Stage 5 - Evaluation sweep (eval-sweep.sh):
#   --skip-eval             skip evaluation sweep
#   --eval-preset NAME      eval-sweep preset: default | quick | temps | switches (default: quick)
#   --eval-games N          games per config in eval-sweep (default 50)
#   --eval-parallel P       parallel games in eval-sweep (default 12)
#   --eval-seed S           shared RNG seed in eval-sweep (default 1)
#   --eval-fixed            evaluate with Human Warriors only (--fixed)
#
# examples:
#   # Preview exact commands and resolved model paths without running anything:
#   scripts/pipeline.sh --dry-run --bc-decisions 50000000 --eval-preset default
#
#   # Full clean rebuild from existing data/ (train BC 50M + Gear + Store + quick eval sweep):
#   scripts/pipeline.sh --bc-decisions 50000000
#
#   # Fine-tune existing BC at lower LR + retrain Gear & Store + full 9-config ablation sweep:
#   scripts/pipeline.sh --bc-resume latest --bc-lr 1e-4 --bc-decisions 20000000 --eval-preset default
#
#   # Rebuild only Gear + Store after feature tweaks (reusing existing BC) and sweep switches:
#   scripts/pipeline.sh --skip-bc --eval-preset switches
#
#   # Rebuild C binary, collect 2h of fresh Borg traces, then rebuild all models:
#   scripts/pipeline.sh --build-angband --collect-hours 2 --bc-decisions 50000000
#
#   # Multi-cycle run (2 iterations: 30m Borg collection + BC resume + Gear/Store + quick sweep):
#   scripts/pipeline.sh --iterations 2 --collect-hours 0.5 --bc-resume latest --bc-lr 1e-4 --bc-decisions 10000000
set -euo pipefail
cd "$(dirname "$0")/.."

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

fmt_duration() {
    local s=$1
    printf "%dh%02dm%02ds" $((s / 3600)) $(((s % 3600) / 60)) $((s % 60))
}

out=""
iterations=1
build_angband=0
dry_run=0

collect_hours=""
collect_instances=$(sysctl -n hw.ncpu 2>/dev/null || nproc)

skip_bc=0
bc_decisions=250000000
bc_total_decisions=""
bc_resume="none"
bc_lr="3e-4"
bc_steps=64
bc_lanes=32
bc_model=""

skip_gear=0
gear_epochs=25
gear_data="runs/gear-data"
gear_model=""

skip_store=0
store_epochs=20
store_data="runs/store-data"
store_model=""

reextract=1
threads=8
device="mps"

skip_eval=0
eval_preset="quick"
eval_games=50
eval_parallel=12
eval_seed=1
eval_fixed=0

trace_roots=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) out=$2; shift 2 ;;
        --iterations) iterations=$2; shift 2 ;;
        --build-angband) build_angband=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --collect-hours) collect_hours=$2; shift 2 ;;
        --collect-instances) collect_instances=$2; shift 2 ;;
        --skip-bc) skip_bc=1; shift ;;
        --bc-decisions) bc_decisions=${2//_/}; shift 2 ;;
        --bc-total-decisions) bc_total_decisions=${2//_/}; shift 2 ;;
        --bc-resume) bc_resume=$2; shift 2 ;;
        --bc-lr) bc_lr=$2; shift 2 ;;
        --bc-steps) bc_steps=$2; shift 2 ;;
        --bc-lanes) bc_lanes=$2; shift 2 ;;
        --bc-model) bc_model=$2; shift 2 ;;
        --skip-gear) skip_gear=1; shift ;;
        --gear-epochs) gear_epochs=$2; shift 2 ;;
        --gear-data) gear_data=$2; shift 2 ;;
        --gear-model) gear_model=$2; shift 2 ;;
        --skip-store) skip_store=1; shift ;;
        --store-epochs) store_epochs=$2; shift 2 ;;
        --store-data) store_data=$2; shift 2 ;;
        --store-model) store_model=$2; shift 2 ;;
        --no-reextract) reextract=0; shift ;;
        --threads) threads=$2; shift 2 ;;
        --device) device=$2; shift 2 ;;
        --skip-eval) skip_eval=1; shift ;;
        --eval-preset) eval_preset=$2; shift 2 ;;
        --eval-games) eval_games=$2; shift 2 ;;
        --eval-parallel) eval_parallel=$2; shift 2 ;;
        --eval-seed) eval_seed=$2; shift 2 ;;
        --eval-fixed) eval_fixed=1; shift ;;
        -h|--help) usage 0 ;;
        --*) echo "unknown option: $1" >&2; usage 2 ;;
        *) trace_roots+=("$1"); shift ;;
    esac
done

explicit_roots=1
if [[ ${#trace_roots[@]} -eq 0 ]]; then
    explicit_roots=0
    trace_roots=(data)
fi

pipe_ts=$(date +%Y%m%d-%H%M%S)
if [[ -z "$out" ]]; then
    out="runs/pipeline-$pipe_ts"
fi

# Resolve initial models when stages are skipped or --bc-resume latest is used
if [[ "$bc_resume" == "latest" ]]; then
    bc_resume=$(latest_model_dir bc)
    if [[ -z "$bc_resume" ]]; then
        echo "--bc-resume latest requested, but no runs/bc-*/bc-*.params found" >&2
        exit 2
    fi
fi

if [[ "$skip_bc" -eq 1 && -z "$bc_model" ]]; then
    bc_model=$(latest_model_dir bc)
    if [[ -z "$bc_model" && "$skip_eval" -eq 0 ]]; then
        echo "--skip-bc set, no --bc-model given, and no runs/bc-* checkpoint found" >&2
        exit 2
    fi
fi
if [[ "$skip_gear" -eq 1 && -z "$gear_model" ]]; then
    gear_model=$(latest_model_dir gear)
    [[ -z "$gear_model" ]] && gear_model="none"
fi
if [[ "$skip_store" -eq 1 && -z "$store_model" ]]; then
    store_model=$(latest_model_dir store)
    [[ -z "$store_model" ]] && store_model="none"
fi

run_or_echo() {
    if [[ "$dry_run" -eq 1 ]]; then
        echo "  + $*"
    else
        echo "  + $*"
        "$@"
    fi
}

echo "pipeline dir : $out"
echo "iterations   : $iterations"
echo "trace roots  : ${trace_roots[*]}"
echo "device       : $device"

if [[ "$dry_run" -eq 0 ]]; then
    mkdir -p "$out"
    log_pipe=$(mktemp -u "$out/pipeline.log.pipe.XXXXXX")
    mkfifo "$log_pipe"
    tee -a "$out/pipeline.log" < "$log_pipe" &
    log_pid=$!
    exec > "$log_pipe" 2>&1
    rm -f "$log_pipe"
    trap 'exec >&- 2>&-; wait "$log_pid" 2>/dev/null || true' EXIT
    {
        echo "pipeline started: $(date)"
        echo "trace_roots=${trace_roots[*]}"
        echo "iterations=$iterations device=$device reextract=$reextract"
    } > "$out/manifest.txt"
fi

keepawake=()
if [[ "$dry_run" -eq 0 ]] && command -v caffeinate >/dev/null; then
    keepawake=(caffeinate -i)
fi

pipeline_t0=$SECONDS

if [[ "$build_angband" -eq 1 ]]; then
    echo ""
    echo "=== [Stage 0] Building Angband ==="
    t0=$SECONDS
    run_or_echo ${keepawake[@]+"${keepawake[@]}"} scripts/build-angband.sh
    [[ "$dry_run" -eq 0 ]] && echo "build_angband_duration=$(fmt_duration $((SECONDS - t0)))" >> "$out/manifest.txt"
fi

prev_bc_dir=""
all_sweep_dirs=()

for (( iter = 1; iter <= iterations; iter++ )); do
    if [[ "$iterations" -gt 1 ]]; then
        iter_tag=$(printf "iter-%02d" "$iter")
        iter_ts="${pipe_ts}-i$(printf "%02d" "$iter")"
        stage_home="$out/$iter_tag"
        echo ""
        echo "============================================================"
        echo "=== Iteration $iter / $iterations ($stage_home) ==="
        echo "============================================================"
    else
        iter_tag="single"
        iter_ts="$pipe_ts"
        stage_home="$out"
    fi
    [[ "$dry_run" -eq 0 ]] && mkdir -p "$stage_home"

    # --- Stage 1: Optional Borg collection ---
    if [[ -n "$collect_hours" && "$collect_hours" != "0" ]]; then
        collect_dir="data/collect-$iter_ts"
        echo ""
        echo "=== [$iter_tag / Stage 1] Collecting Borg traces (${collect_hours}h, $collect_instances instances) -> $collect_dir ==="
        t0=$SECONDS
        run_or_echo ${keepawake[@]+"${keepawake[@]}"} scripts/collect.sh -n "$collect_instances" -t "$collect_hours" -o "$collect_dir"
        if [[ "$explicit_roots" -eq 1 ]]; then
            trace_roots+=("$collect_dir")
        fi
        if [[ "$dry_run" -eq 0 ]]; then
            ln -sfn "$(cd "$collect_dir" && pwd)" "$stage_home/traces"
            echo "${iter_tag}.collect=$collect_dir ($(fmt_duration $((SECONDS - t0))))" >> "$out/manifest.txt"
        fi
    fi

    # --- Stage 2: Behavior Cloning (BcPolicy) ---
    if [[ "$skip_bc" -eq 1 ]]; then
        cur_bc="$bc_model"
        echo ""
        echo "=== [$iter_tag / Stage 2] Skipping BC training (using $cur_bc) ==="
    else
        cur_bc="runs/bc-$iter_ts"
        cur_resume="$bc_resume"
        if [[ "$iter" -gt 1 && -n "$prev_bc_dir" ]]; then
            cur_resume="$prev_bc_dir"
        fi
        bc_cmd=(
            scripts/train-bc.sh
            --out "$cur_bc"
            --decisions "$bc_decisions"
            --lr "$bc_lr"
            --steps "$bc_steps"
            --lanes "$bc_lanes"
            --device "$device"
        )
        if [[ -n "$bc_total_decisions" ]]; then
            bc_cmd+=(--total-decisions "$bc_total_decisions")
        fi
        if [[ -n "$cur_resume" && "$cur_resume" != "none" ]]; then
            bc_cmd+=(--resume "$cur_resume")
        fi
        bc_cmd+=("${trace_roots[@]}")

        echo ""
        echo "=== [$iter_tag / Stage 2] Training BcPolicy ($bc_decisions decisions, resume=${cur_resume:-none}) -> $cur_bc ==="
        t0=$SECONDS
        run_or_echo ${keepawake[@]+"${keepawake[@]}"} "${bc_cmd[@]}"
        prev_bc_dir="$cur_bc"
        if [[ "$dry_run" -eq 0 ]]; then
            ln -sfn "$(cd "$cur_bc" && pwd)" "$stage_home/bc"
            echo "${iter_tag}.bc=$cur_bc ($(fmt_duration $((SECONDS - t0))))" >> "$out/manifest.txt"
        fi
    fi

    # --- Stage 3: GearScorer (Module A) ---
    if [[ "$skip_gear" -eq 1 ]]; then
        cur_gear="$gear_model"
        echo ""
        echo "=== [$iter_tag / Stage 3] Skipping GearScorer training (using $cur_gear) ==="
    else
        cur_gear="runs/gear-$iter_ts"
        gear_cmd=(
            scripts/train-gear.sh
            --data "$gear_data"
            --out "$cur_gear"
            --epochs "$gear_epochs"
            --threads "$threads"
            --device "$device"
        )
        if [[ "$reextract" -eq 1 ]]; then
            gear_cmd+=(--reextract)
        fi
        gear_cmd+=("${trace_roots[@]}")

        echo ""
        echo "=== [$iter_tag / Stage 3] Training GearScorer ($gear_epochs epochs, reextract=$reextract) -> $cur_gear ==="
        t0=$SECONDS
        run_or_echo ${keepawake[@]+"${keepawake[@]}"} "${gear_cmd[@]}"
        if [[ "$dry_run" -eq 0 ]]; then
            ln -sfn "$(cd "$cur_gear" && pwd)" "$stage_home/gear"
            echo "${iter_tag}.gear=$cur_gear ($(fmt_duration $((SECONDS - t0))))" >> "$out/manifest.txt"
        fi
    fi

    # --- Stage 4: StorePolicy (Module B; depends on GearScorer) ---
    if [[ "$skip_store" -eq 1 ]]; then
        cur_store="$store_model"
        echo ""
        echo "=== [$iter_tag / Stage 4] Skipping StorePolicy training (using $cur_store) ==="
    else
        cur_store="runs/store-$iter_ts"
        store_cmd=(
            scripts/train-store.sh
            --data "$store_data"
            --out "$cur_store"
            --epochs "$store_epochs"
            --threads "$threads"
            --device "$device"
        )
        if [[ -n "$cur_gear" && "$cur_gear" != "none" ]]; then
            store_cmd+=(--gear-model "$cur_gear")
        fi
        if [[ "$reextract" -eq 1 ]]; then
            store_cmd+=(--reextract)
        elif [[ "$skip_gear" -eq 0 ]]; then
            echo "note: --no-reextract set; reusing $store_data without recomputing gear upgrade scores"
        fi
        store_cmd+=("${trace_roots[@]}")

        echo ""
        echo "=== [$iter_tag / Stage 4] Training StorePolicy ($store_epochs epochs, gear=$cur_gear, reextract=$reextract) -> $cur_store ==="
        t0=$SECONDS
        run_or_echo ${keepawake[@]+"${keepawake[@]}"} "${store_cmd[@]}"
        if [[ "$dry_run" -eq 0 ]]; then
            ln -sfn "$(cd "$cur_store" && pwd)" "$stage_home/store"
            echo "${iter_tag}.store=$cur_store ($(fmt_duration $((SECONDS - t0))))" >> "$out/manifest.txt"
        fi
    fi

    # --- Stage 5: Evaluation sweep ---
    if [[ "$skip_eval" -eq 1 ]]; then
        echo ""
        echo "=== [$iter_tag / Stage 5] Skipping evaluation sweep ==="
    else
        cur_sweep="runs/sweep-$iter_ts"
        eval_cmd=(
            scripts/eval-sweep.sh
            --out "$cur_sweep"
            --model "$cur_bc"
            --gear-model "${cur_gear:-none}"
            --store-model "${cur_store:-none}"
            --preset "$eval_preset"
            --games "$eval_games"
            --parallel "$eval_parallel"
            --seed "$eval_seed"
            --device "$device"
        )
        if [[ "$eval_fixed" -eq 1 ]]; then
            eval_cmd+=(--fixed)
        fi

        echo ""
        echo "=== [$iter_tag / Stage 5] Running evaluation sweep ($eval_preset, $eval_games games/config) -> $cur_sweep ==="
        t0=$SECONDS
        run_or_echo ${keepawake[@]+"${keepawake[@]}"} "${eval_cmd[@]}"
        all_sweep_dirs+=("$cur_sweep")
        if [[ "$dry_run" -eq 0 ]]; then
            ln -sfn "$(cd "$cur_sweep" && pwd)" "$stage_home/sweep"
            cp -f "$cur_sweep/comparison.txt" "$stage_home/comparison.txt" 2>/dev/null || true
            cp -f "$cur_sweep/comparison.csv" "$stage_home/comparison.csv" 2>/dev/null || true
            echo "${iter_tag}.sweep=$cur_sweep ($(fmt_duration $((SECONDS - t0))))" >> "$out/manifest.txt"
        fi
    fi
done

if [[ "$iterations" -gt 1 && ${#all_sweep_dirs[@]} -gt 1 ]]; then
    echo ""
    echo "=== Cross-iteration comparison ($out/comparison.txt) ==="
    run_or_echo scripts/eval-sweep.sh --summarize-only "${all_sweep_dirs[@]}" --out "$out"
fi

total_dur=$(fmt_duration $((SECONDS - pipeline_t0)))
echo ""
echo "=== Pipeline complete in $total_dur ($out) ==="
if [[ "$dry_run" -eq 0 ]]; then
    echo "total_duration=$total_dur" >> "$out/manifest.txt"
fi
