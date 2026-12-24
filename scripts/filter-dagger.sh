#!/usr/bin/env bash
# Offline burst-level filtering, context trimming, and class rebalancing for collected DAgger traces.
#
# usage:
#   scripts/filter-dagger.sh --in data-dagger/iter-03-100p --preset inspect
#   scripts/filter-dagger.sh --in data-dagger/iter-03-100p --all
#   scripts/filter-dagger.sh --in data-dagger/iter-03-100p --preset denoised [--out DIR] [extra DaggerFilter flags...]
#
# options:
#   --in DIR         REQUIRED: source DAgger directory (e.g. data-dagger/iter-03-100p)
#   --all            build all 4 Round-2 datasets:
#                      <in>-survived, <in>-ctx0, <in>-denoised, <in>-caster2x
#   --preset NAME    inspect | survived | ctx0 | denoised | caster2x
#   --out DIR        destination directory (defaults to <in>-<preset> when --preset != inspect)
#   --force          regenerate output directory even if filter-stats.txt already exists
#   --dry-run        print commands without running
#
# Any additional flags (--max-context, --caster-mult, --min-burst-len, --max-rest-frac, --threads, ...)
# are forwarded to angband.training.bc.DaggerFilter.
set -euo pipefail
cd "$(dirname "$0")/.."

MVN=${MVN:-$(command -v mvn || echo "/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn")}
JAVA_OPTS=${JAVA_OPTS:--Xmx4g}

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit "${1:-0}"
}

in_dir=""
out_dir=""
preset=""
run_all=0
force=0
dry_run=0
extra_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --in) in_dir=${2%/}; shift 2 ;;
        --out) out_dir=${2%/}; shift 2 ;;
        --preset) preset=$2; shift 2 ;;
        --all) run_all=1; shift ;;
        --force) force=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage 0 ;;
        *) extra_args+=("$1"); shift ;;
    esac
done

if [[ -z "$in_dir" ]]; then
    echo "error: --in DIR is required" >&2
    usage 2
fi
if [[ ! -e "$in_dir" ]]; then
    echo "error: input path does not exist: $in_dir" >&2
    exit 2
fi

build_java() {
    if [[ "$dry_run" -eq 1 ]]; then return 0; fi
    if [[ ! -f target/cp.txt ]]; then
        echo "building classpath..."
        "$MVN" -q compile dependency:build-classpath -Dmdep.outputFile=target/cp.txt
    else
        "$MVN" -q compile
    fi
}

run_one() {
    local p=$1 dest=$2
    local cmd_args=(--in "$in_dir")
    if [[ -n "$p" ]]; then
        cmd_args+=(--preset "$p")
    fi
    if [[ -n "$dest" ]]; then
        if [[ "$force" -eq 0 && -f "$dest/filter-stats.txt" ]]; then
            echo "=== skipping $dest (already exists; pass --force to regenerate) ==="
            cat "$dest/filter-stats.txt"
            echo ""
            return 0
        fi
        if [[ "$force" -eq 1 && -d "$dest" ]]; then
            rm -rf "$dest"
        fi
        cmd_args+=(--out "$dest")
    fi
    if [[ ${#extra_args[@]} -gt 0 ]]; then
        cmd_args+=("${extra_args[@]}")
    fi

    if [[ "$dry_run" -eq 1 ]]; then
        echo "[dry-run] java $JAVA_OPTS -cp target/classes:... angband.training.bc.DaggerFilter ${cmd_args[*]}"
        return 0
    fi

    echo "=== running DaggerFilter (${p:-custom}) -> ${dest:-inspect} ==="
    java $JAVA_OPTS -Dorg.slf4j.simpleLogger.defaultLogLevel=warn \
        -cp "target/classes:$(cat target/cp.txt)" \
        angband.training.bc.DaggerFilter "${cmd_args[@]}"
    echo ""
}

build_java

if [[ "$run_all" -eq 1 ]]; then
    for p in survived ctx0 denoised caster2x; do
        run_one "$p" "${in_dir}-${p}"
    done
    exit 0
fi

if [[ -z "$out_dir" && -n "$preset" && "$preset" != "inspect" ]]; then
    out_dir="${in_dir}-${preset}"
fi

run_one "$preset" "$out_dir"
