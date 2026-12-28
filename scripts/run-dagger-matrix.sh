#!/usr/bin/env bash
# Orchestrate the 2-Round Orthogonal DAgger Training Matrix + 3-Gate Paired Screening Funnel.
#
# Rounds:
#   --round r1           Train 4 hyperparameter candidates (r1a..r1d) on raw --dagger-dir,
#                        check Gate 1 (metrics.csv val drift), run Gate 2 paired screen (t=1.0 & t=0.8),
#                        and print ranked leaderboard vs base BC.
#   --round r2           Generate 4 filtered datasets (survived, ctx0, denoised, caster2x) via
#                        scripts/filter-dagger.sh, train r2a..r2d using the winning Round-1 recipe
#                        (--winner auto|r1a|r1b|r1c|r1d), run Gate 1 + Gate 2, and update leaderboard.
#   --round m04          DAgger Iteration-2 4-candidate matrix (m04a..m04d) combining --prev-dagger-dir
#                        (iter-03-100p) + --dagger-dir (iter-04-100p), testing fresh base-BC init vs
#                        chained --r1-parent (r1a) init and danger-mult 1.0 vs 1.4 / 1.25.
#   --round confirm      Gate 3 full confirmation sweep (random-class multi-temp + --fixed Warrior)
#                        for --only ID1[,ID2] against base-bc.
#   --round leaderboard  Print / refresh runs/matrix-<tag>/leaderboard.{txt,csv} from existing runs.
#
# Options:
#   --dagger-dir DIR     Raw collected DAgger directory (default: iter-03-100p, or iter-04-100p for m04)
#   --prev-dagger-dir D  Prior DAgger directory aggregated in --round m04 (default: data-dagger/iter-03-100p)
#   --r1-parent DIR      Iteration-1 parent checkpoint for chained m04c/m04d (default: runs/dagger-m03-r1a)
#   --tag TAG            Experiment tag prefix (default: m03, or m04 when --round m04)
#   --init-from DIR      Base BC checkpoint to fine-tune & benchmark against
#                        (default: runs/bc-20261212-111551 or runs/baselines/bc-v2.1-250m-20261212/bc)
#   --gear-model DIR     GearScorer checkpoint for all paired evals (default: newest runs/gear-*)
#   --store-model DIR    StorePolicy checkpoint for all paired evals (default: newest runs/store-*)
#   --offline-data DIR   Offline Borg trace root for replay anchor lanes (default: data)
#   --winner ID          Round-1 winner for --round r2: auto | r1a | r1b | r1c | r1d (default: auto)
#   --only ID1,ID2       Run only a comma-separated subset of candidates (e.g. --only r1a,r1b)
#   --screen-games N     Paired games per temperature in Gate-2 screen (default: 100)
#   --screen-parallel P  Parallel Angband workers in Gate-2 screen (default: 24)
#   --confirm-games N    Paired games per spec in Gate-3 confirm sweep (default: 100)
#   --seed S             Shared paired evaluation seed across all candidates (default: 1)
#   --max-val-drift X    Gate-1 max allowed offline val loss increase (default: 0.012)
#   --no-gate1           Run Gate-2 eval even if Gate-1 val drift exceeds --max-val-drift
#   --skip-eval          Train candidates and check Gate 1 only (skip Gate-2 gameplay screen)
#   --eval-only          Skip training; run Gate-1 + Gate-2 screen on already-trained checkpoints
#   --force              Re-train / re-evaluate even if outputs already exist
#   --dry-run            Print resolved configuration and commands without executing
#
# Examples:
#   scripts/run-dagger-matrix.sh --round r1 --dry-run
#   scripts/run-dagger-matrix.sh --round r1 --dagger-dir data-dagger/iter-03-100p
#   scripts/run-dagger-matrix.sh --round r2 --dagger-dir data-dagger/iter-03-100p --winner auto
#   scripts/run-dagger-matrix.sh --round confirm --only r2c-denoised
#   scripts/run-dagger-matrix.sh --round leaderboard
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

round="r1"
dagger_dir="data-dagger/iter-03-100p"
prev_dagger_dir="data-dagger/iter-03-100p"
r1_parent="runs/dagger-m03-r1a"
tag="m03"
dagger_dir_explicit=0
tag_explicit=0
init_from=""
gear_model=""
store_model=""
offline_data="data"
winner="auto"
only_csv=""
screen_games=100
screen_parallel=24
confirm_games=100
seed=1
max_val_drift="0.012"
enforce_gate1=1
skip_eval=0
eval_only=0
force=0
dry_run=0

# Optional manual overrides for Round 2 recipe
r2_frac_override=""
r2_lr_override=""
r2_min_lr_override=""
r2_decisions_override=""
r2_danger_override=""
r2_early_override=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --round) round=$2; shift 2 ;;
        --dagger-dir) dagger_dir=${2%/}; dagger_dir_explicit=1; shift 2 ;;
        --prev-dagger-dir) prev_dagger_dir=${2%/}; shift 2 ;;
        --r1-parent) r1_parent=${2%/}; shift 2 ;;
        --tag) tag=$2; tag_explicit=1; shift 2 ;;
        --init-from) init_from=$2; shift 2 ;;
        --gear-model) gear_model=$2; shift 2 ;;
        --store-model) store_model=$2; shift 2 ;;
        --offline-data) offline_data=$2; shift 2 ;;
        --winner) winner=$2; shift 2 ;;
        --only) only_csv=$2; shift 2 ;;
        --screen-games) screen_games=$2; shift 2 ;;
        --screen-parallel) screen_parallel=$2; shift 2 ;;
        --confirm-games) confirm_games=$2; shift 2 ;;
        --seed) seed=$2; shift 2 ;;
        --max-val-drift) max_val_drift=$2; shift 2 ;;
        --no-gate1) enforce_gate1=0; shift ;;
        --skip-eval) skip_eval=1; shift ;;
        --eval-only) eval_only=1; shift ;;
        --force) force=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --r2-frac) r2_frac_override=$2; shift 2 ;;
        --r2-lr) r2_lr_override=$2; shift 2 ;;
        --r2-min-lr) r2_min_lr_override=$2; shift 2 ;;
        --r2-decisions) r2_decisions_override=$2; shift 2 ;;
        --r2-danger-mult) r2_danger_override=$2; shift 2 ;;
        --r2-early-frac) r2_early_override=$2; shift 2 ;;
        -h|--help) usage 0 ;;
        *) echo "error: unknown option $1" >&2; usage 2 ;;
    esac
done

if [[ "$round" == "m04" ]]; then
    [[ "$tag_explicit" -eq 0 ]] && tag="m04"
    [[ "$dagger_dir_explicit" -eq 0 ]] && dagger_dir="data-dagger/iter-04-100p"
fi

# Resolve base BC, GearScorer, and StorePolicy checkpoints consistently across training & eval
if [[ -z "$init_from" ]]; then
    if [[ -d runs/bc-20261212-111551 ]]; then
        init_from="runs/bc-20261212-111551"
    elif [[ -d runs/baselines/bc-v2.1-250m-20261212/bc ]]; then
        init_from="runs/baselines/bc-v2.1-250m-20261212/bc"
    else
        init_from=$(latest_model_dir bc)
    fi
fi
if [[ -z "$gear_model" ]]; then
    gear_model=$(latest_model_dir gear)
    [[ -z "$gear_model" && -d runs/baselines/bc-v2.1-250m-20261212/gear ]] && gear_model="runs/baselines/bc-v2.1-250m-20261212/gear"
fi
if [[ -z "$store_model" ]]; then
    store_model=$(latest_model_dir store)
    [[ -z "$store_model" && -d runs/baselines/bc-v2.1-250m-20261212/store ]] && store_model="runs/baselines/bc-v2.1-250m-20261212/store"
fi

if [[ -z "$init_from" || ! -e "$init_from" ]]; then
    echo "error: could not resolve --init-from checkpoint ($init_from)" >&2
    exit 2
fi
if [[ -z "$gear_model" || ! -e "$gear_model" ]]; then
    echo "error: could not resolve --gear-model checkpoint ($gear_model)" >&2
    exit 2
fi
if [[ -z "$store_model" || ! -e "$store_model" ]]; then
    echo "error: could not resolve --store-model checkpoint ($store_model)" >&2
    exit 2
fi

matrix_dir="runs/matrix-${tag}"
[[ "$dry_run" -eq 0 ]] && mkdir -p "$matrix_dir"

echo "======================================================================"
echo "DAgger Experiment Matrix (tag=$tag, round=$round)"
echo "  init-from / base : $init_from"
echo "  gear-model       : $gear_model"
echo "  store-model      : $store_model"
echo "  dagger-dir       : $dagger_dir"
echo "  offline-data     : $offline_data"
echo "  matrix-dir       : $matrix_dir"
echo "  gate-1 drift cap : +$max_val_drift"
echo "  gate-2 screen    : $screen_games paired games @ t=1.0 & t=0.8 (seed=$seed, parallel=$screen_parallel)"
echo "======================================================================"

matches_only() {
    local cid=$1
    if [[ -z "$only_csv" ]]; then return 0; fi
    local item
    IFS=',' read -ra items <<< "$only_csv"
    for item in "${items[@]}"; do
        if [[ "$item" == "$cid" ]]; then return 0; fi
    done
    return 1
}

model_dir_for() {
    echo "runs/dagger-${tag}-$1"
}

is_training_done() {
    local mdir=$1
    [[ -f "$mdir/train.log" ]] && grep -q "^done in " "$mdir/train.log" && ls "$mdir"/bc-ema-*.params >/dev/null 2>&1
}

# Gate 1: returns "PASS|<summary>" or "FAIL|<summary>" based on metrics.csv offline val drift.
check_gate1() {
    local mdir=$1
    python3 - "$mdir" "$max_val_drift" <<'PY'
import csv, os, sys

mdir = sys.argv[1]
max_drift = float(sys.argv[2])
mpath = os.path.join(mdir, "metrics.csv")
if not os.path.isfile(mpath):
    print("MISSING|no metrics.csv")
    sys.exit(0)

vals, dvals = [], []
with open(mpath, newline="", encoding="utf-8", errors="replace") as f:
    for row in csv.DictReader(f):
        sp = row.get("split", "")
        if sp == "val":
            vals.append((int(row["batch"]), float(row["loss"]), float(row["action_acc"])))
        elif sp == "val_dagger":
            dvals.append((int(row["batch"]), float(row["loss"]), float(row["action_acc"])))

if not vals:
    print("MISSING|no val rows in metrics.csv")
    sys.exit(0)

v0 = vals[0][1]
vf, vacc = vals[-1][1], vals[-1][2]
# Anchor against min(initial_val, 0.1812) so early drift at batch 1000 is also caught
anchor = min(v0, 0.1812)
drift = vf - anchor
dv_str = f"val_dag={dvals[-1][1]:.4f} (acc {100*dvals[-1][2]:.1f}%)" if dvals else "val_dag=n/a"
status = "PASS" if drift <= max_drift else "FAIL"
print(f"{status}|val={vf:.4f} (drift {drift:+.4f} vs {anchor:.4f}, acc {100*vacc:.1f}%), {dv_str}")
PY
}

baseline_checked=0
ensure_baseline_screen() {
    if [[ "$baseline_checked" -eq 1 ]]; then return 0; fi
    baseline_checked=1
    local base_eval="$matrix_dir/eval-base-bc"
    local cmd=(
        scripts/eval-sweep.sh
        --model "$init_from"
        --gear-model "$gear_model"
        --store-model "$store_model"
        --games "$screen_games"
        --parallel "$screen_parallel"
        --seed "$seed"
        --out "$base_eval"
        --spec "full-t1.0:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 1.0"
        --spec "full-t0.8:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.8"
    )
    # Only force-rerun base-bc when no --only filter is restricting to specific candidates (or base-bc is in --only).
    if [[ "$force" -eq 1 ]] && { [[ -z "$only_csv" ]] || matches_only "base-bc"; }; then
        cmd+=(--force)
    fi
    if [[ "$dry_run" -eq 1 ]]; then
        echo "[dry-run baseline screen] ${cmd[*]}"
        return 0
    fi
    echo "--- Gate 2 baseline anchor -> $base_eval ---"
    "${cmd[@]}"
}

seed_m03_references() {
    # When running Iteration 2 (tag!=m03) at matching seed=1 & games=100, reuse existing clean
    # matrix-m03 evaluations for base-bc, r1a, and r1c so zero hours are wasted re-running baselines
    # and the leaderboard compares Iteration-2 models directly against base-bc, r1a, and r1c.
    if [[ "$tag" == "m03" || "$seed" -ne 1 || "$screen_games" -ne 100 ]]; then return 0; fi
    local src_matrix="runs/matrix-m03"
    [[ -d "$src_matrix" ]] || return 0
    for ref in eval-base-bc eval-r1a eval-r1c confirm-base-bc confirm-fixed-base-bc; do
        local src="$src_matrix/$ref"
        local dst="$matrix_dir/$ref"
        if [[ -d "$src" && ! -e "$dst" ]]; then
            if [[ "$dry_run" -eq 1 ]]; then
                echo "[dry-run] ln -s ../matrix-m03/$ref $dst"
            else
                ln -s "../matrix-m03/$ref" "$dst"
            fi
        fi
    done
}

run_candidate() {
    local cid=$1 ddir_spec=$2 frac=$3 lr=$4 min_lr=$5 decisions=$6 danger_mult=$7 early_frac=$8 seed_off=$9 cand_init=${10:-$init_from}
    if ! matches_only "$cid"; then
        return 0
    fi
    local mdir
    mdir=$(model_dir_for "$cid")
    local eval_dir="$matrix_dir/eval-$cid"

    local ddirs=()
    local dagger_dir_args=()
    IFS=',' read -ra ddirs <<< "$ddir_spec"
    for d in "${ddirs[@]}"; do
        dagger_dir_args+=(--dagger-dir "$d")
    done

    echo ""
    echo ">>> Candidate [$cid]: init=$cand_init dirs=$ddir_spec frac=$frac lr=${lr}->${min_lr} decisions=$decisions danger=$danger_mult early=$early_frac"

    if [[ "$eval_only" -eq 0 ]]; then
        if [[ "$force" -eq 0 ]] && is_training_done "$mdir"; then
            echo "  [train] skipping $mdir (already completed; pass --force to retrain)"
        else
            if [[ "$dry_run" -eq 0 ]]; then
                for d in "${ddirs[@]}"; do
                    if [[ ! -e "$d" ]]; then
                        echo "error: DAgger trace dir missing: $d" >&2
                        exit 2
                    fi
                done
                if [[ ! -e "$cand_init" ]]; then
                    echo "error: --init-from checkpoint missing: $cand_init" >&2
                    exit 2
                fi
            fi
            if [[ "$force" -eq 1 && "$dry_run" -eq 0 && -d "$mdir" ]]; then
                rm -rf "$mdir"
            fi
            local train_cmd=(
                scripts/train-dagger.sh
                --init-from "$cand_init"
                "${dagger_dir_args[@]}"
                --dagger-frac "$frac"
                --lr "$lr"
                --min-lr "$min_lr"
                --warmup-batches 500
                --ema-decay 0.999
                --decisions "$decisions"
                --total-decisions "$decisions"
                --danger-mult "$danger_mult"
                --non-move-weight 1.0
                --early-frac "$early_frac"
                --early-min-depth 5
                --seed "$seed_off"
                --out "$mdir"
                "$offline_data"
            )
            if [[ "$dry_run" -eq 1 ]]; then
                echo "  [dry-run train] ${train_cmd[*]}"
            else
                "${train_cmd[@]}"
            fi
        fi
    fi

    if [[ "$dry_run" -eq 1 ]]; then
        if [[ "$skip_eval" -eq 0 ]]; then
            echo "  [dry-run gate2] scripts/eval-sweep.sh --model $mdir --gear-model $gear_model --store-model $store_model --games $screen_games --parallel $screen_parallel --seed $seed --out $eval_dir --spec full-t1.0:... --spec full-t0.8:..."
        fi
        return 0
    fi

    local g1
    g1=$(check_gate1 "$mdir")
    local g1_status=${g1%%|*}
    local g1_msg=${g1#*|}
    echo "  [Gate 1] $g1_status — $g1_msg"

    if [[ "$skip_eval" -eq 1 ]]; then
        return 0
    fi
    if [[ "$g1_status" == "FAIL" && "$enforce_gate1" -eq 1 && "$force" -eq 0 ]]; then
        echo "  [Gate 2] SKIPPED (Gate-1 val drift exceeded +$max_val_drift; pass --no-gate1 to override)"
        return 0
    fi
    if [[ "$g1_status" == "MISSING" ]]; then
        echo "  [Gate 2] SKIPPED (checkpoint not trained yet: $mdir)"
        return 0
    fi

    ensure_baseline_screen
    local eval_cmd=(
        scripts/eval-sweep.sh
        --model "$mdir"
        --gear-model "$gear_model"
        --store-model "$store_model"
        --games "$screen_games"
        --parallel "$screen_parallel"
        --seed "$seed"
        --out "$eval_dir"
        --spec "full-t1.0:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 1.0"
        --spec "full-t0.8:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.8"
    )
    [[ "$force" -eq 1 ]] && eval_cmd+=(--force)
    echo "  [Gate 2] running paired screen -> $eval_dir"
    "${eval_cmd[@]}"
}

# Look up Round-1 recipe tuple: "frac lr min_lr decisions danger_mult early_frac"
r1_recipe() {
    case "$1" in
        r1a) echo "0.20 1e-5 1e-6 12000000 1.0 0.20" ;;
        r1b) echo "0.28 2e-5 2e-6 15000000 1.0 0.20" ;;
        r1c) echo "0.24 1.5e-5 1.5e-6 12000000 1.4 0.20" ;;
        r1d) echo "0.24 1.5e-5 1.5e-6 12000000 1.0 0.35" ;;
        *) echo "error: unknown Round-1 candidate ID '$1' (expected r1a|r1b|r1c|r1d)" >&2; exit 2 ;;
    esac
}

pick_r1_winner_auto() {
    python3 - "$tag" "$matrix_dir" "$max_val_drift" <<'PY'
import csv, os, sys

tag, matrix_dir, max_drift = sys.argv[1], sys.argv[2], float(sys.argv[3])
cands = ["r1a", "r1b", "r1c", "r1d"]

def mean_depth(csv_path):
    if not os.path.isfile(csv_path):
        return None
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return sum(int(r.get("max_depth", 0) or 0) for r in rows) / len(rows)

def gate1_ok(mdir):
    mpath = os.path.join(mdir, "metrics.csv")
    if not os.path.isfile(mpath):
        return False
    vals = []
    with open(mpath, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("split") == "val":
                vals.append(float(row["loss"]))
    if not vals:
        return False
    return (vals[-1] - min(vals[0], 0.1812)) <= max_drift

best_id, best_score = None, -1.0
for cid in cands:
    mdir = f"runs/dagger-{tag}-{cid}"
    if not gate1_ok(mdir):
        continue
    d10 = mean_depth(os.path.join(matrix_dir, f"eval-{cid}", "full-t1.0", "games.csv"))
    d08 = mean_depth(os.path.join(matrix_dir, f"eval-{cid}", "full-t0.8", "games.csv"))
    if d10 is None and d08 is None:
        continue
    vals = [x for x in (d10, d08) if x is not None]
    score = sum(vals) / len(vals)
    if score > best_score:
        best_score = score
        best_id = cid

print(best_id or "r1b")
PY
}

scale_ctx0_frac() {
    local base_frac=$1 stats_file=$2
    python3 - "$base_frac" "$stats_file" <<'PY'
import os, re, sys

base = float(sys.argv[1])
sfile = sys.argv[2]
scale = 0.56
if os.path.isfile(sfile):
    txt = open(sfile, encoding="utf-8", errors="replace").read()
    m = re.search(r"multiply raw --dagger-frac by ([0-9.]+)", txt)
    if m:
        scale = float(m.group(1))
scaled = max(0.05, min(0.50, round(base * scale, 3)))
print(f"{scaled:.3f}".rstrip("0").rstrip("."))
PY
}

generate_leaderboard() {
    if [[ "$dry_run" -eq 1 ]]; then
        echo "[dry-run] leaderboard -> $matrix_dir/leaderboard.{txt,csv}"
        return 0
    fi
    python3 - "$tag" "$matrix_dir" "$max_val_drift" <<'PY'
import csv, glob, math, os, sys

tag, matrix_dir, max_drift = sys.argv[1], sys.argv[2], float(sys.argv[3])
CASTER = {"Mage", "Priest", "Druid", "Necromancer"}
MELEE = {"Warrior"}

def load_games(eval_dir, spec):
    p = os.path.join(eval_dir, spec, "games.csv")
    if not os.path.isfile(p):
        return None
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows if rows else None

def wilcoxon_p(diffs):
    nz = [d for d in diffs if d != 0]
    n = len(nz)
    if n < 5:
        return None
    ranked = sorted((abs(d), i, d) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j < n and ranked[j][0] == ranked[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        t = j - i
        tie_term += t * t * t - t
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    w_pos = sum(ranks[k] for k in range(n) if ranked[k][2] > 0)
    w_neg = sum(ranks[k] for k in range(n) if ranked[k][2] < 0)
    w = min(w_pos, w_neg)
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_term) / 24.0
    if var <= 0:
        return 1.0
    z = (abs(w - mu) - 0.5) / math.sqrt(var)
    return math.erfc(max(0.0, z) / math.sqrt(2.0))

def summarize_spec(rows, base_rows):
    if not rows:
        return None
    n = len(rows)
    depths = [int(r.get("max_depth", 0) or 0) for r in rows]
    d_mean = sum(depths) / n
    d5 = 100.0 * sum(1 for d in depths if d >= 5) / n
    stuck = 100.0 * sum(1 for r in rows if r.get("outcome") == "stuck") / n
    starv = 100.0 * sum(1 for r in rows if (r.get("cause") or "").strip() == "starvation") / n
    casters = [int(r["max_depth"]) for r in rows if r.get("class") in CASTER]
    warriors = [int(r["max_depth"]) for r in rows if r.get("class") in MELEE]
    c_mean = sum(casters) / len(casters) if casters else None
    w_mean = sum(warriors) / len(warriors) if warriors else None

    delta, wlt, pval = None, "", None
    if base_rows:
        by_game_b = {int(r["game"]): int(r["max_depth"]) for r in base_rows if "game" in r}
        diffs = []
        wins = losses = ties = 0
        for r in rows:
            gid = int(r.get("game", -1))
            if gid in by_game_b:
                d = int(r["max_depth"]) - by_game_b[gid]
                diffs.append(d)
                if d > 0: wins += 1
                elif d < 0: losses += 1
                else: ties += 1
        if diffs:
            delta = sum(diffs) / len(diffs)
            wlt = f"{wins}/{losses}/{ties}"
            pval = wilcoxon_p(diffs)
    return {
        "n": n, "d_mean": d_mean, "delta": delta, "wlt": wlt, "pval": pval,
        "d5": d5, "caster": c_mean, "warrior": w_mean, "stuck": stuck, "starv": starv
    }

def load_metrics(mdir):
    p = os.path.join(mdir, "metrics.csv")
    if not os.path.isfile(p):
        return None, None, None, None, "N/A"
    vals, dvals = [], []
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("split") == "val":
                vals.append((float(row["loss"]), float(row["action_acc"])))
            elif row.get("split") == "val_dagger":
                dvals.append((float(row["loss"]), float(row["action_acc"])))
    if not vals:
        return None, None, None, None, "N/A"
    vf = vals[-1][0]
    drift = vf - min(vals[0][0], 0.1812)
    dv = dvals[-1][0] if dvals else None
    dacc = 100.0 * dvals[-1][1] if dvals else None
    gate = "PASS" if drift <= max_drift else "FAIL"
    return vf, drift, dv, dacc, gate

base_eval = os.path.join(matrix_dir, "eval-base-bc")
base_t10 = load_games(base_eval, "full-t1.0")
base_t08 = load_games(base_eval, "full-t0.8")

cand_ids = []
seen = set()
for mdir in sorted(glob.glob(f"runs/dagger-{tag}-*")):
    if os.path.isdir(mdir):
        cid = os.path.basename(mdir)[len(f"dagger-{tag}-"):]
        if cid not in seen:
            seen.add(cid)
            cand_ids.append(cid)
for edir in sorted(glob.glob(os.path.join(matrix_dir, "eval-*"))):
    cid = os.path.basename(edir)[len("eval-"):]
    if cid != "base-bc" and cid not in seen:
        seen.add(cid)
        cand_ids.append(cid)

entries = []
if base_t10 or base_t08:
    s10 = summarize_spec(base_t10, None)
    s08 = summarize_spec(base_t08, None)
    scores = [s["d_mean"] for s in (s10, s08) if s]
    entries.append({
        "id": "base-bc", "is_base": True,
        "val_loss": 0.1780, "val_drift": 0.0, "val_dag": None, "dag_acc": None, "gate1": "BASE",
        "t10": s10, "t08": s08,
        "score": sum(scores) / len(scores) if scores else -1.0
    })

for cid in cand_ids:
    mdir = f"runs/dagger-{tag}-{cid}"
    if not os.path.isdir(mdir) and os.path.isdir(f"runs/dagger-m03-{cid}"):
        mdir = f"runs/dagger-m03-{cid}"
    edir = os.path.join(matrix_dir, f"eval-{cid}")
    vf, drift, dv, dacc, gate = load_metrics(mdir)
    s10 = summarize_spec(load_games(edir, "full-t1.0"), base_t10)
    s08 = summarize_spec(load_games(edir, "full-t0.8"), base_t08)
    scores = [s["d_mean"] for s in (s10, s08) if s]
    score = (sum(scores) / len(scores)) if (scores and gate != "FAIL") else (-0.5 if scores else -1.0)
    entries.append({
        "id": cid, "is_base": False,
        "val_loss": vf, "val_drift": drift, "val_dag": dv, "dag_acc": dacc, "gate1": gate,
        "t10": s10, "t08": s08, "score": score
    })

if not entries:
    print("No trained checkpoints or evaluations found yet under", matrix_dir)
    sys.exit(0)

entries.sort(key=lambda e: (0 if e["is_base"] else 1, -e["score"], e["id"]))
# Keep base-bc at top as reference row, then rank candidates descending by composite depth score
base_rows_out = [e for e in entries if e["is_base"]]
cand_rows_out = sorted([e for e in entries if not e["is_base"]], key=lambda e: (-e["score"], e["id"]))
ordered = base_rows_out + cand_rows_out

def fmt_f(v, pat):
    return pat.format(v) if v is not None else "   -  "

lines = []
hdr = (
    f"{'candidate':<14} {'gate1':<5} {'val_loss(drift)':>16} {'dag_acc':>7} | "
    f"{'t1.0_d':>6} {'Δbase':>6} {'W/L/T':>9} {'p_wilc':>6} {'cstr_d':>6} {'d>=5%':>6} | "
    f"{'t0.8_d':>6} {'Δbase':>6} {'cstr_d':>6} {'stk%':>5} {'strv%':>5} | {'avg_d':>5}"
)
lines.append(hdr)
lines.append("-" * len(hdr))

csv_rows = []
for e in ordered:
    s10, s08 = e["t10"], e["t08"]
    v_str = f"{e['val_loss']:.4f}({e['val_drift']:+.4f})" if e["val_loss"] is not None else "       -        "
    da_str = f"{e['dag_acc']:5.1f}%" if e["dag_acc"] is not None else "   -  "
    t10_d = f"{s10['d_mean']:6.2f}" if s10 else "   -  "
    t10_dl = f"{s10['delta']:+6.2f}" if (s10 and s10["delta"] is not None) else "   -  "
    t10_wlt = f"{s10['wlt']:>9}" if (s10 and s10["wlt"]) else "    -    "
    t10_p = f"{s10['pval']:6.3f}" if (s10 and s10["pval"] is not None) else "   -  "
    t10_c = f"{s10['caster']:6.2f}" if (s10 and s10["caster"] is not None) else "   -  "
    t10_5 = f"{s10['d5']:5.1f}%" if s10 else "   -  "

    t08_d = f"{s08['d_mean']:6.2f}" if s08 else "   -  "
    t08_dl = f"{s08['delta']:+6.2f}" if (s08 and s08["delta"] is not None) else "   -  "
    t08_c = f"{s08['caster']:6.2f}" if (s08 and s08["caster"] is not None) else "   -  "
    t08_st = f"{s08['stuck']:4.1f}%" if s08 else "  -  "
    t08_sv = f"{s08['starv']:4.1f}%" if s08 else "  -  "

    avg_s = [s["d_mean"] for s in (s10, s08) if s]
    avg_str = f"{sum(avg_s)/len(avg_s):5.2f}" if avg_s else "  -  "

    lines.append(
        f"{e['id']:<14} {e['gate1']:<5} {v_str:>16} {da_str:>7} | "
        f"{t10_d} {t10_dl} {t10_wlt} {t10_p} {t10_c} {t10_5} | "
        f"{t08_d} {t08_dl} {t08_c} {t08_st} {t08_sv} | {avg_str}"
    )
    csv_rows.append({
        "candidate": e["id"],
        "gate1": e["gate1"],
        "val_loss": round(e["val_loss"], 5) if e["val_loss"] is not None else "",
        "val_drift": round(e["val_drift"], 5) if e["val_drift"] is not None else "",
        "val_dagger_loss": round(e["val_dag"], 5) if e["val_dag"] is not None else "",
        "val_dagger_acc_pct": round(e["dag_acc"], 2) if e["dag_acc"] is not None else "",
        "t10_d_mean": round(s10["d_mean"], 3) if s10 else "",
        "t10_delta_base": round(s10["delta"], 3) if (s10 and s10["delta"] is not None) else "",
        "t10_wlt": s10["wlt"] if s10 else "",
        "t10_wilcoxon_p": round(s10["pval"], 4) if (s10 and s10["pval"] is not None) else "",
        "t10_caster_d": round(s10["caster"], 3) if (s10 and s10["caster"] is not None) else "",
        "t10_warrior_d": round(s10["warrior"], 3) if (s10 and s10["warrior"] is not None) else "",
        "t10_d_ge5_pct": round(s10["d5"], 1) if s10 else "",
        "t08_d_mean": round(s08["d_mean"], 3) if s08 else "",
        "t08_delta_base": round(s08["delta"], 3) if (s08 and s08["delta"] is not None) else "",
        "t08_wilcoxon_p": round(s08["pval"], 4) if (s08 and s08["pval"] is not None) else "",
        "t08_caster_d": round(s08["caster"], 3) if (s08 and s08["caster"] is not None) else "",
        "t08_stuck_pct": round(s08["stuck"], 1) if s08 else "",
        "t08_starv_pct": round(s08["starv"], 1) if s08 else "",
        "avg_d_mean": round(sum(avg_s) / len(avg_s), 3) if avg_s else "",
    })

report = "\n=== Matrix Leaderboard (" + matrix_dir + ") ===\n" + "\n".join(lines) + "\n"
print(report)
os.makedirs(matrix_dir, exist_ok=True)
with open(os.path.join(matrix_dir, "leaderboard.txt"), "w", encoding="utf-8") as f:
    f.write(report)
if csv_rows:
    with open(os.path.join(matrix_dir, "leaderboard.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
PY
}

run_confirm() {
    if [[ -z "$only_csv" ]]; then
        echo "error: --round confirm requires --only ID1[,ID2] (e.g. --only r2c-denoised)" >&2
        exit 2
    fi
    local targets=("base-bc")
    IFS=',' read -ra user_ids <<< "$only_csv"
    for uid in "${user_ids[@]}"; do
        targets+=("$uid")
    done

    for cid in "${targets[@]}"; do
        local mpath="$init_from"
        if [[ "$cid" != "base-bc" ]]; then
            mpath=$(model_dir_for "$cid")
        fi
        local cdir="$matrix_dir/confirm-$cid"
        local fdir="$matrix_dir/confirm-fixed-$cid"

        local cmd_rand=(
            scripts/eval-sweep.sh
            --model "$mpath"
            --gear-model "$gear_model"
            --store-model "$store_model"
            --games "$confirm_games"
            --parallel "$screen_parallel"
            --seed "$seed"
            --out "$cdir"
            --spec "bc-only:--temperature 1.0"
            --spec "full-t1.0:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 1.0"
            --spec "full-t0.8:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.8"
            --spec "full-t0.6:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.6"
        )
        local cmd_fixed=(
            scripts/eval-sweep.sh
            --model "$mpath"
            --gear-model "$gear_model"
            --store-model "$store_model"
            --fixed
            --games "$confirm_games"
            --parallel "$screen_parallel"
            --seed "$seed"
            --out "$fdir"
            --spec "warrior-t1.0:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 1.0"
            --spec "warrior-t0.8:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --temperature 0.8"
        )
        if [[ "$force" -eq 1 ]] && { [[ "$cid" != "base-bc" ]] || matches_only "base-bc"; }; then
            cmd_rand+=(--force)
            cmd_fixed+=(--force)
        fi
        if [[ "$dry_run" -eq 1 ]]; then
            echo "[dry-run confirm random ($cid)] ${cmd_rand[*]}"
            echo "[dry-run confirm fixed  ($cid)] ${cmd_fixed[*]}"
        else
            echo "=== Gate 3 Confirmation Sweep [$cid] (random classes) -> $cdir ==="
            "${cmd_rand[@]}"
            echo "=== Gate 3 Confirmation Sweep [$cid] (fixed Human Warrior) -> $fdir ==="
            "${cmd_fixed[@]}"
        fi
    done

    if [[ "$dry_run" -eq 0 ]]; then
        scripts/eval-sweep.sh --summarize-only "$matrix_dir"/confirm-* --out "$matrix_dir/confirm-summary"
    fi
}

case "$round" in
    r1)
        # candidate_id  dagger_dir   frac  lr      min_lr  decisions  danger_mult  early_frac  seed
        run_candidate "r1a" "$dagger_dir" "0.20" "1e-5"   "1e-6"   "12000000" "1.0" "0.20" 11
        run_candidate "r1b" "$dagger_dir" "0.28" "2e-5"   "2e-6"   "15000000" "1.0" "0.20" 12
        run_candidate "r1c" "$dagger_dir" "0.24" "1.5e-5" "1.5e-6" "12000000" "1.4" "0.20" 13
        run_candidate "r1d" "$dagger_dir" "0.24" "1.5e-5" "1.5e-6" "12000000" "1.0" "0.35" 14
        generate_leaderboard
        ;;
    r2)
        win_id="$winner"
        if [[ "$win_id" == "auto" ]]; then
            win_id=$(pick_r1_winner_auto)
            echo "Auto-selected Round-1 base recipe: $win_id"
        fi
        read -r w_frac w_lr w_min_lr w_decisions w_danger w_early <<< "$(r1_recipe "$win_id")"
        [[ -n "$r2_frac_override" ]] && w_frac=$r2_frac_override
        [[ -n "$r2_lr_override" ]] && w_lr=$r2_lr_override
        [[ -n "$r2_min_lr_override" ]] && w_min_lr=$r2_min_lr_override
        [[ -n "$r2_decisions_override" ]] && w_decisions=$r2_decisions_override
        [[ -n "$r2_danger_override" ]] && w_danger=$r2_danger_override
        [[ -n "$r2_early_override" ]] && w_early=$r2_early_override

        echo "Round-2 base training recipe (from $win_id): frac=$w_frac lr=${w_lr}->${w_min_lr} decisions=$w_decisions danger=$w_danger early=$w_early"

        filter_args=(--in "$dagger_dir" --all)
        [[ "$force" -eq 1 ]] && filter_args+=(--force)
        [[ "$dry_run" -eq 1 ]] && filter_args+=(--dry-run)
        if [[ "$eval_only" -eq 0 ]]; then
            scripts/filter-dagger.sh "${filter_args[@]}"
        fi

        ctx0_frac=$(scale_ctx0_frac "$w_frac" "${dagger_dir}-ctx0/filter-stats.txt")

        run_candidate "r2a-survived" "${dagger_dir}-survived" "$w_frac"    "$w_lr" "$w_min_lr" "$w_decisions" "$w_danger" "$w_early" 21
        run_candidate "r2b-ctx0"     "${dagger_dir}-ctx0"     "$ctx0_frac" "$w_lr" "$w_min_lr" "$w_decisions" "$w_danger" "$w_early" 22
        run_candidate "r2c-denoised" "${dagger_dir}-denoised" "$w_frac"    "$w_lr" "$w_min_lr" "$w_decisions" "$w_danger" "$w_early" 23
        run_candidate "r2d-caster2x" "${dagger_dir}-caster2x" "$w_frac"    "$w_lr" "$w_min_lr" "$w_decisions" "$w_danger" "$w_early" 24
        generate_leaderboard
        ;;
    m04)
        seed_m03_references
        agg_dirs="${prev_dagger_dir},${dagger_dir}"
        # candidate_id  dagger_dirs    frac   lr       min_lr   decisions  danger  early  seed  init_from
        run_candidate "m04a" "$agg_dirs"   "0.24" "1e-5"   "1e-6"   "16000000" "1.0"  "0.20" 41 "$init_from"
        run_candidate "m04b" "$agg_dirs"   "0.25" "1.5e-5" "1.5e-6" "16000000" "1.4"  "0.20" 42 "$init_from"
        run_candidate "m04c" "$agg_dirs"   "0.22" "7e-6"   "1e-6"   "12000000" "1.0"  "0.20" 43 "$r1_parent"
        run_candidate "m04d" "$dagger_dir" "0.20" "7e-6"   "1e-6"   "10000000" "1.25" "0.20" 44 "$r1_parent"
        generate_leaderboard
        ;;
    confirm)
        seed_m03_references
        run_confirm
        ;;
    leaderboard)
        seed_m03_references
        generate_leaderboard
        ;;
    *)
        echo "error: unknown --round '$round' (expected r1 | r2 | m04 | confirm | leaderboard)" >&2
        usage 2
        ;;
esac
