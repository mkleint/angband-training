#!/usr/bin/env bash
# Run a grid of BcPlay configurations against the same model checkpoint(s) and aggregate
# results into comparison.txt and comparison.csv.
#
# usage: scripts/eval-sweep.sh [options]
#
# Model selection (auto-discovers newest runs/{bc,gear,inven,store,skill}-* checkpoint by default):
#   --model PATH          BC run dir or bc-NNNN.params
#   --gear-model PATH     GearScorer run dir, gear-NNNN.params, or 'none'
#   --inven-model PATH    InvenScorer run dir, inven-NNNN.params, or 'none'
#   --store-model PATH    StorePolicy run dir, store-NNNN.params, or 'none'
#   --skill-model PATH    SkillPolicy run dir, skill-NNNN.params, 'auto', or 'none' (default: auto)
#
# Sweep definition:
#   --preset NAME         built-in grid: default | quick | temps | switches (default: default)
#   --spec "LABEL:ARGS"   custom config (repeatable; overrides --preset when given).
#                         In ARGS, @GEAR@, @INVEN@, @STORE@, and @SKILL@ expand to model paths.
#
# Shared BcPlay options (applied before each spec's extra args; spec args override):
#   --games N             games per config (default 50)
#   --parallel P          parallel games (default 12)
#   --max-actions N       max actions per game (default 50000)
#   --stuck N             stuck threshold without game turns (default 300)
#   --escape-after N      Esc after N unchanged/turnless steps (default 20)
#   --record N            recorded games per config (default 2)
#   --record-screens N    screens kept per recorded game (default 300)
#   --seed S              RNG seed shared across all configs (default 1)
#   --fixed               play Human Warriors only (removes race/class variance)
#   --device mps|cpu      inference device (default mps)
#   --angband DIR         Angband binary checkout (default ../angband)
#   --out DIR             sweep output directory (default runs/sweep-<timestamp>)
#   --force               re-run configs even if <out>/<label>/games.csv already exists
#
# Other modes:
#   --summarize-only DIR [DIR...]
#                         skip playing; compare existing play-* or sweep-* directories
#   --dry-run             print resolved models and commands without running games
#
# examples:
#   # Full 8-config navigation mode & readiness/dive grid (60 games each, shared seed):
#   scripts/eval-sweep.sh --preset default --games 60
#
#   # Fast 4-config navigation mode check (off, unstick, rule-hybrid, learned):
#   scripts/eval-sweep.sh --preset quick --games 30
#
#   # Low-variance temperature curve using Human Warriors only (--fixed):
#   scripts/eval-sweep.sh --preset temps --fixed --games 50
#
#   # Sweep learned navigation readiness scale, stair biases, and skill temperature:
#   scripts/eval-sweep.sh --preset switches --games 50
#
#   # Custom comparison specs (@GEAR@, @INVEN@, @STORE@, @SKILL@ expand to model paths):
#   scripts/eval-sweep.sh --games 40 \
#     --spec "nav-off:--gear-model @GEAR@ --auto-wield --inven-model @INVEN@ --auto-inven --store-model @STORE@ --nav-mode off --temperature 0.8" \
#     --spec "nav-learned:--gear-model @GEAR@ --auto-wield --inven-model @INVEN@ --auto-inven --store-model @STORE@ --nav-mode learned --skill-model @SKILL@ --temperature 0.8"
#
#   # Resume an interrupted sweep (completed <out>/<label> dirs are skipped unless --force):
#   scripts/eval-sweep.sh --out runs/sweep-20261203-220000 --preset default --games 60
#
#   # Instant comparison table from existing play-* or sweep-* directories (no games run):
#   scripts/eval-sweep.sh --summarize-only runs/play-2026*
#   scripts/eval-sweep.sh --summarize-only runs/sweep-20261203-* --out runs/compare-latest
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx4g}

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit "${1:-0}"
}

latest_model_dir() {
    local prefix=$1 newest=""
    # Prefer non-smoke runs/<prefix>-* checkpoints by mtime; fall back to any runs/<prefix>-*.
    newest=$(ls -t runs/"${prefix}"-*/"${prefix}"-*.params 2>/dev/null | grep -vE "/${prefix}-[^/]*smoke" | head -1 || true)
    if [[ -z "$newest" ]]; then
        newest=$(ls -t runs/"${prefix}"-*/"${prefix}"-*.params 2>/dev/null | head -1 || true)
    fi
    if [[ -n "$newest" ]]; then
        dirname "$newest"
    fi
}

model=""
gear_model="auto"
inven_model="auto"
store_model="auto"
skill_model="auto"
preset="default"
custom_specs=()
games=50
parallel=12
max_actions=50000
stuck=300
escape_after=20
record=2
record_screens=300
seed=1
fixed=0
device="mps"
angband="../angband"
out=""
force=0
dry_run=0
summarize_only=0
summarize_dirs=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) model=$2; shift 2 ;;
        --gear-model) gear_model=$2; shift 2 ;;
        --inven-model) inven_model=$2; shift 2 ;;
        --store-model) store_model=$2; shift 2 ;;
        --skill-model) skill_model=$2; shift 2 ;;
        --preset) preset=$2; shift 2 ;;
        --spec) custom_specs+=("$2"); shift 2 ;;
        --games) games=$2; shift 2 ;;
        --parallel) parallel=$2; shift 2 ;;
        --max-actions) max_actions=$2; shift 2 ;;
        --stuck) stuck=$2; shift 2 ;;
        --escape-after) escape_after=$2; shift 2 ;;
        --record) record=$2; shift 2 ;;
        --record-screens) record_screens=$2; shift 2 ;;
        --seed) seed=$2; shift 2 ;;
        --fixed) fixed=1; shift ;;
        --device) device=$2; shift 2 ;;
        --angband) angband=$2; shift 2 ;;
        --out) out=$2; shift 2 ;;
        --force) force=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --summarize-only)
            summarize_only=1
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                summarize_dirs+=("$1")
                shift
            done
            ;;
        -h|--help) usage 0 ;;
        *) echo "unknown option: $1" >&2; usage 2 ;;
    esac
done

summarize_runs() {
    local dest_dir=$1
    shift
    python3 - "$dest_dir" "$@" <<'PY'
import csv
import math
import os
import re
import sys

dest_dir = sys.argv[1]
raw_inputs = sys.argv[2:]

MELEE = {"Warrior"}
HYBRID = {"Paladin", "Ranger", "Rogue", "Blackguard"}
CASTER = {"Mage", "Priest", "Druid", "Necromancer"}

def discover(paths):
    found = []
    seen = set()
    for p in paths:
        if not os.path.exists(p):
            continue
        csv_direct = os.path.join(p, "games.csv")
        if os.path.isfile(csv_direct):
            rp = os.path.realpath(p)
            if rp not in seen:
                seen.add(rp)
                found.append((os.path.basename(os.path.normpath(p)), p))
        elif os.path.isdir(p):
            # Could be a sweep-* directory containing subdirectories with games.csv
            entries = sorted(os.listdir(p))
            sweep_meta = os.path.join(p, "sweep.txt")
            if os.path.isfile(sweep_meta):
                with open(sweep_meta, encoding="utf-8", errors="replace") as mf:
                    for line in mf:
                        if line.startswith("configs="):
                            ordered = line.strip().split("=", 1)[1].split()
                            rest = [e for e in entries if e not in ordered]
                            entries = [e for e in ordered if e in entries] + rest
                            break
            for entry in entries:
                sub = os.path.join(p, entry)
                if os.path.isfile(os.path.join(sub, "games.csv")):
                    rp = os.path.realpath(sub)
                    if rp not in seen:
                        seen.add(rp)
                        label = f"{os.path.basename(os.path.normpath(p))}/{entry}" if len(paths) > 1 else entry
                        found.append((label, sub))
    return found

def pct(vals, q):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return s[lo] * (hi - idx) + s[hi] * (idx - lo)

def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0

def wall_time(run_dir, rows):
    summary_path = os.path.join(run_dir, "summary.txt")
    if os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8", errors="replace") as f:
            txt = f.read(300)
        m = re.search(r"games in ([0-9:]+)", txt)
        if m:
            return m.group(1)
    secs = sum(int(r.get("seconds", 0) or 0) for r in rows)
    return f"~{secs}s"

runs = discover(raw_inputs)
if not runs:
    print("no completed runs with games.csv found yet.", file=sys.stderr)
    sys.exit(0)

records = []
for label, rdir in runs:
    csv_path = os.path.join(rdir, "games.csv")
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        continue
    n = len(rows)
    depths = [int(r.get("max_depth", 0) or 0) for r in rows]
    clvls = [int(r.get("max_clvl", 0) or 0) for r in rows]
    actions = sum(int(r.get("actions", 0) or 0) for r in rows)
    frozen = sum(int(r.get("frozen_actions", 0) or 0) for r in rows)
    stuck_n = sum(1 for r in rows if r.get("outcome") == "stuck")
    limit_n = sum(1 for r in rows if r.get("outcome") == "limit")
    town_n = sum(1 for r in rows if int(r.get("max_depth", 0) or 0) == 0)
    d5_n = sum(1 for d in depths if d >= 5)
    d10_n = sum(1 for d in depths if d >= 10)
    starv_n = sum(1 for r in rows if (r.get("cause") or "").strip() == "starvation")
    awld = mean([int(r.get("auto_wielded", 0) or 0) for r in rows])
    gblk = mean([int(r.get("gear_blocked", 0) or 0) for r in rows])
    svis = mean([int(r.get("store_visits", 0) or 0) for r in rows])
    sbuy = mean([int(r.get("store_buys", 0) or 0) for r in rows])
    ssel = mean([int(r.get("store_sells", 0) or 0) for r in rows])
    studied = mean([int(r.get("spells_studied", 0) or 0) for r in rows])

    melee_d = [int(r["max_depth"]) for r in rows if r.get("class") in MELEE]
    hybrid_d = [int(r["max_depth"]) for r in rows if r.get("class") in HYBRID]
    caster_d = [int(r["max_depth"]) for r in rows if r.get("class") in CASTER]

    run_args = ""
    run_txt = os.path.join(rdir, "run.txt")
    if os.path.isfile(run_txt):
        with open(run_txt, encoding="utf-8", errors="replace") as f:
            first_line = f.readline().strip()
            run_args = re.sub(r"^args:\s*", "", first_line)

    records.append({
        "config": label,
        "dir": rdir,
        "games": n,
        "depth_mean": round(mean(depths), 3),
        "depth_med": round(pct(depths, 0.5), 1),
        "depth_p90": round(pct(depths, 0.9), 1),
        "depth_max": max(depths),
        "depth_ge5_pct": round(100.0 * d5_n / n, 1),
        "depth_ge10_pct": round(100.0 * d10_n / n, 1),
        "clvl_mean": round(mean(clvls), 2),
        "clvl_max": max(clvls),
        "stuck_pct": round(100.0 * stuck_n / n, 1),
        "limit_pct": round(100.0 * limit_n / n, 1),
        "frozen_pct": round(100.0 * frozen / max(1, actions), 1),
        "town_death_pct": round(100.0 * town_n / n, 1),
        "starve_pct": round(100.0 * starv_n / n, 1),
        "auto_wield_per_game": round(awld, 2),
        "gear_blocked_per_game": round(gblk, 2),
        "store_visits_per_game": round(svis, 2),
        "store_buys_per_game": round(sbuy, 2),
        "store_sells_per_game": round(ssel, 2),
        "studied_per_game": round(studied, 2),
        "melee_depth": round(mean(melee_d), 2) if melee_d else None,
        "melee_n": len(melee_d),
        "hybrid_depth": round(mean(hybrid_d), 2) if hybrid_d else None,
        "hybrid_n": len(hybrid_d),
        "caster_depth": round(mean(caster_d), 2) if caster_d else None,
        "caster_n": len(caster_d),
        "wall_time": wall_time(rdir, rows),
        "args": run_args,
    })

if not records:
    print("no non-empty games.csv files found.", file=sys.stderr)
    sys.exit(0)

# Write machine-readable comparison.csv
if dest_dir:
    os.makedirs(dest_dir, exist_ok=True)
    csv_out = os.path.join(dest_dir, "comparison.csv")
    fieldnames = list(records[0].keys())
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)

# Build aligned human-readable report
w_cfg = max(12, max(len(r["config"]) for r in records))
hdr = (
    f"{'config':<{w_cfg}}  {'n':>4}  {'d_mean':>6} {'d_med':>5} {'d_p90':>5} {'d_max':>5} "
    f"{'d>=5%':>6}  {'clvl':>5}  {'stuck%':>6} {'froz%':>5} {'town%':>5} {'starv%':>6}  "
    f"{'awld/g':>6} {'buys/g':>6}  {'time':>8}"
)
sep = "-" * len(hdr)
lines = [hdr, sep]
for r in records:
    lines.append(
        f"{r['config']:<{w_cfg}}  {r['games']:>4d}  "
        f"{r['depth_mean']:>6.2f} {r['depth_med']:>5.1f} {r['depth_p90']:>5.1f} {r['depth_max']:>5d} "
        f"{r['depth_ge5_pct']:>5.1f}%  {r['clvl_mean']:>5.2f}  "
        f"{r['stuck_pct']:>5.1f}% {r['frozen_pct']:>4.1f}% {r['town_death_pct']:>4.1f}% {r['starve_pct']:>5.1f}%  "
        f"{r['auto_wield_per_game']:>6.2f} {r['store_buys_per_game']:>6.2f}  {r['wall_time']:>8}"
    )

lines.append("")
hdr2 = f"{'config':<{w_cfg}}  {'warrior_depth (n)':>18}  {'hybrid_depth (n)':>18}  {'caster_depth (n)':>18}"
lines.append(hdr2)
lines.append("-" * len(hdr2))
def fmt_grp(d, cnt):
    return f"{d:5.2f} ({cnt:>3d})" if d is not None else f"{'-':>5} (  0)"
for r in records:
    lines.append(
        f"{r['config']:<{w_cfg}}  "
        f"{fmt_grp(r['melee_depth'], r['melee_n']):>18}  "
        f"{fmt_grp(r['hybrid_depth'], r['hybrid_n']):>18}  "
        f"{fmt_grp(r['caster_depth'], r['caster_n']):>18}"
    )

lines.append("")
lines.append("commands / args:")
for r in records:
    lines.append(f"  {r['config']:<{w_cfg}}  {r['args']}")

report = "\n".join(lines) + "\n"
print(report, end="")
if dest_dir:
    with open(os.path.join(dest_dir, "comparison.txt"), "w", encoding="utf-8") as f:
        f.write(report)
PY
}

if [[ "$summarize_only" -eq 1 ]]; then
    if [[ ${#summarize_dirs[@]} -eq 0 ]]; then
        echo "--summarize-only requires at least one directory" >&2
        exit 2
    fi
    summarize_runs "$out" "${summarize_dirs[@]}"
    if [[ -n "$out" ]]; then
        echo "wrote $out/comparison.txt and $out/comparison.csv"
    fi
    exit 0
fi

# Resolve models
if [[ -z "$model" ]]; then
    model=$(latest_model_dir bc)
    if [[ -z "$model" ]]; then
        echo "no --model given and no runs/bc-*/bc-*.params checkpoint found" >&2
        exit 2
    fi
fi
if [[ "$gear_model" == "auto" ]]; then
    gear_model=$(latest_model_dir gear)
    [[ -z "$gear_model" ]] && gear_model="none"
fi
if [[ "$inven_model" == "auto" ]]; then
    inven_model=$(latest_model_dir inven)
    [[ -z "$inven_model" ]] && inven_model="none"
fi
if [[ "$store_model" == "auto" ]]; then
    store_model=$(latest_model_dir store)
    [[ -z "$store_model" ]] && store_model="none"
fi
if [[ "$skill_model" == "auto" ]]; then
    skill_model=$(latest_model_dir skill)
    [[ -z "$skill_model" ]] && skill_model="none"
fi

helper_stack=""
[[ "$gear_model" != "none" ]] && helper_stack+=" --gear-model @GEAR@ --auto-wield"
[[ "$inven_model" != "none" ]] && helper_stack+=" --inven-model @INVEN@ --auto-inven"
[[ "$store_model" != "none" ]] && helper_stack+=" --store-model @STORE@"
helper_stack="${helper_stack# }"
helper_prefix="${helper_stack:+${helper_stack} }"

skill_full_flags="--nav-mode off"
if [[ "$skill_model" != "none" ]]; then
    skill_full_flags="--nav-mode learned --skill-model @SKILL@"
fi

# Build spec list: each entry is "label:extra args"
specs=()
if [[ ${#custom_specs[@]} -gt 0 ]]; then
    specs=("${custom_specs[@]}")
else
    case "$preset" in
        quick)
            specs=(
                "nav-off:${helper_prefix}--nav-mode off --temperature 0.8"
                "nav-unstick:${helper_prefix}--nav-mode unstick --temperature 0.8"
                "nav-rule:${helper_prefix}--nav-mode rule-hybrid --temperature 0.8"
                "nav-learned:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --temperature 0.8"
            )
            ;;
        default)
            specs=(
                "nav-off-t0.8:${helper_prefix}--nav-mode off --temperature 0.8"
                "nav-unstick-t0.8:${helper_prefix}--nav-mode unstick --temperature 0.8"
                "nav-rule-t0.8:${helper_prefix}--nav-mode rule-hybrid --temperature 0.8"
                "learned-pure-t0.8:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 0.0 --temperature 0.8"
                "learned-ready-t0.8:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --temperature 0.8"
                "learned-dive-t0.8:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --skill-down-bias 0.5 --skill-up-bias -0.25 --temperature 0.8"
                "learned-t1.0:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --temperature 1.0"
                "learned-dive-t1.0:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --skill-down-bias 0.5 --skill-up-bias -0.25 --temperature 1.0"
            )
            ;;
        temps)
            for t in 0.0 0.3 0.6 0.8 1.0 1.2; do
                specs+=("t${t}:${helper_prefix}${skill_full_flags} --temperature ${t}")
            done
            ;;
        switches)
            specs=(
                "nav-off:${helper_prefix}--nav-mode off --temperature 0.8"
                "nav-rule:${helper_prefix}--nav-mode rule-hybrid --temperature 0.8"
                "learned-r0.0:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 0.0 --temperature 0.8"
                "learned-r0.5:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 0.5 --temperature 0.8"
                "learned-r1.0:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --temperature 0.8"
                "learned-r1.5:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.5 --temperature 0.8"
                "learned-dive-mild:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --skill-down-bias 0.5 --skill-up-bias -0.25 --temperature 0.8"
                "learned-dive-strong:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --skill-down-bias 1.0 --skill-up-bias -0.5 --temperature 0.8"
                "learned-stemp0.5:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --skill-temp 0.5 --temperature 0.8"
                "learned-stemp1.0:${helper_prefix}--nav-mode learned --skill-model @SKILL@ --skill-readiness-scale 1.0 --skill-temp 1.0 --temperature 0.8"
            )
            ;;
        *)
            echo "unknown --preset '$preset' (expected: default | quick | temps | switches)" >&2
            exit 2
            ;;
    esac
fi

if [[ -z "$out" ]]; then
    out="runs/sweep-$(date +%Y%m%d-%H%M%S)"
fi

shared_args=(
    --model "$model"
    --games "$games"
    --parallel "$parallel"
    --max-actions "$max_actions"
    --stuck "$stuck"
    --escape-after "$escape_after"
    --record "$record"
    --record-screens "$record_screens"
    --seed "$seed"
    --device "$device"
    --angband "$angband"
)
if [[ "$fixed" -eq 1 ]]; then
    shared_args+=(--fixed)
fi

# Filter & expand specs
active_labels=()
active_cmds=()
for entry in "${specs[@]}"; do
    if [[ "$entry" != *:* ]]; then
        echo "invalid --spec '$entry' (expected 'LABEL:ARGS')" >&2
        exit 2
    fi
    label=${entry%%:*}
    raw_extra=${entry#*:}
    if [[ "$raw_extra" == *"@GEAR@"* && "$gear_model" == "none" ]]; then
        echo "skipping $label (requires --gear-model, none available)"
        continue
    fi
    if [[ "$raw_extra" == *"@INVEN@"* && "$inven_model" == "none" ]]; then
        echo "skipping $label (requires --inven-model, none available)"
        continue
    fi
    if [[ "$raw_extra" == *"@STORE@"* && "$store_model" == "none" ]]; then
        echo "skipping $label (requires --store-model, none available)"
        continue
    fi
    if [[ "$raw_extra" == *"@SKILL@"* && "$skill_model" == "none" ]]; then
        echo "skipping $label (requires --skill-model, none available)"
        continue
    fi
    expanded=${raw_extra//@GEAR@/$gear_model}
    expanded=${expanded//@INVEN@/$inven_model}
    expanded=${expanded//@STORE@/$store_model}
    expanded=${expanded//@SKILL@/$skill_model}
    active_labels+=("$label")
    active_cmds+=("$expanded")
done

if [[ ${#active_labels[@]} -eq 0 ]]; then
    echo "no runnable configs in sweep" >&2
    exit 2
fi

echo "sweep output : $out"
echo "bc model     : $model"
echo "gear model   : $gear_model"
echo "inven model  : $inven_model"
echo "store model  : $store_model"
if [[ "$skill_model" != "none" ]]; then
    echo "skill model  : $skill_model"
fi
echo "configs (${#active_labels[@]}) : ${active_labels[*]}"

if [[ "$dry_run" -eq 1 ]]; then
    for idx in "${!active_labels[@]}"; do
        label=${active_labels[$idx]}
        # shellcheck disable=SC2206
        extra_arr=(${active_cmds[$idx]})
        echo "  [$((idx + 1))/${#active_labels[@]}] $label -> BcPlay --out $out/$label ${shared_args[*]} ${extra_arr[*]}"
    done
    exit 0
fi

mkdir -p "$out"
{
    echo "sweep started: $(date)"
    echo "bc_model=$model"
    echo "gear_model=$gear_model"
    echo "inven_model=$inven_model"
    echo "store_model=$store_model"
    echo "skill_model=$skill_model"
    echo "preset=$preset"
    echo "configs=${active_labels[*]}"
    echo "games=$games parallel=$parallel seed=$seed fixed=$fixed device=$device"
} > "$out/sweep.txt"

echo "building Java project..."
"$MVN" -q package dependency:build-classpath -Dmdep.outputFile=target/cp.txt
cp="target/classes:$(cat target/cp.txt)"

keepawake=()
if command -v caffeinate >/dev/null; then keepawake=(caffeinate -i); fi

run_dirs=()
total=${#active_labels[@]}
for idx in "${!active_labels[@]}"; do
    label=${active_labels[$idx]}
    run_dir="$out/$label"
    run_dirs+=("$run_dir")

    if [[ "$force" -eq 0 && -s "$run_dir/games.csv" && -s "$run_dir/summary.txt" ]]; then
        echo "=== [$((idx + 1))/$total] $label: already complete in $run_dir (skipping; use --force to rerun) ==="
        continue
    fi

    mkdir -p "$run_dir"
    # shellcheck disable=SC2206
    extra_arr=(${active_cmds[$idx]})
    echo ""
    echo "=== [$((idx + 1))/$total] $label ($games games, seed $seed) -> $run_dir ==="
    "${keepawake[@]}" java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
        -cp "$cp" angband.training.bc.BcPlay \
        --out "$run_dir" "${shared_args[@]}" "${extra_arr[@]}" 2>&1 \
        | grep --line-buffered -v "LegacyTypeDispatch" | tee "$run_dir/play.log"

    echo ""
    echo "--- comparison after [$((idx + 1))/$total] ($label) ---"
    summarize_runs "$out" "${run_dirs[@]}"
done

echo ""
echo "=== Final sweep comparison ($out/comparison.txt) ==="
summarize_runs "$out" "${run_dirs[@]}"
echo "saved $out/comparison.txt and $out/comparison.csv"
