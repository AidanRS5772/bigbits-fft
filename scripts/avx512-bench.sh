#!/usr/bin/env bash
# AVX-512 correctness suite & benchmark collector for `bigbits-fft`.
#
#   ./scripts/avx512-bench.sh [options]
#
# Options:
#   --quick                  fast smoke check + compact benchmark subset
#   --only-correctness       run only correctness, precision, nm inlining audit, and clippy
#   --only-bench             run only benchmark collection (skip correctness tests)
#   --builds LIST            comma-separated builds to benchmark (default: avx2,avx512f,native;
#                            valid: generic, avx2, avx512f, native)
#   --filter REGEX           Criterion benchmark filter regex (default: all benchmarks, or a
#                            compact core subset under --quick)
#   --full-criterion         use Criterion's default warm-up/measurement times (3s/5s) instead of 1s/3s
#   --out DIR                output directory (default: target/avx512-run-<YYYYMMDD-HHMMSS>)
#   --allow-no-avx512        continue even if avx512f is absent from /proc/cpuinfo
#   -h, --help               show this help
#
# Environment:
#   PIN="taskset -c 2"       optional prefix for benchmark binaries (avoid pinning to 1 core if
#                            running `*_par` parallel benchmarks)
#
# Outputs under <out>/:
#   summary.md               human-readable scorecard + AVX2 vs AVX-512F vs native speedup table
#   benchmarks.csv           flat CSV of every collected benchmark median/mean/stddev/CI
#   criterion/               saved Criterion baselines (`--save-baseline <build>`) for later diffs
#   env.txt                  CPU topology, flags, compiler version, git SHA
#   logs/                    raw logs of every test, precision report, and benchmark run
#
# Exit status: 0 if all enabled steps pass, 1 if any correctness check or build/bench fails.
# Bash 3.2 compatible.
set -euo pipefail

# shellcheck source=scripts/lib.sh
. "$(dirname "$0")/lib.sh"

usage() { sed -n '2,29p' "$0" >&2; exit 0; }

QUICK=0
RUN_CORRECTNESS=1
RUN_BENCH=1
BUILDS_CSV="avx2,avx512f,native"
FILTER=""
FULL_CRITERION=0
OUT=""
ALLOW_NO_AVX512=0

while [ $# -gt 0 ]; do
    case "$1" in
        --quick) QUICK=1 ;;
        --only-correctness) RUN_CORRECTNESS=1; RUN_BENCH=0 ;;
        --only-bench) RUN_CORRECTNESS=0; RUN_BENCH=1 ;;
        --builds) BUILDS_CSV=$2; shift ;;
        --builds=*) BUILDS_CSV=${1#--builds=} ;;
        --filter) FILTER=$2; shift ;;
        --filter=*) FILTER=${1#--filter=} ;;
        --full-criterion) FULL_CRITERION=1 ;;
        --out) OUT=$2; shift ;;
        --out=*) OUT=${1#--out=} ;;
        --allow-no-avx512) ALLOW_NO_AVX512=1 ;;
        -h | --help) usage ;;
        *) echo "avx512-bench.sh: unknown option '$1'" >&2; usage ;;
    esac
    shift
done

if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
fi

STAMP=$(date '+%Y%m%d-%H%M%S')
if [ -z "$OUT" ]; then
    OUT="$ROOT/target/avx512-run-$STAMP"
else
    case "$OUT" in
        /*) ;;
        *) OUT="$ROOT/$OUT" ;;
    esac
fi

PIN=${PIN:-}
LOGS="$OUT/logs"
TARGETS="$ROOT/target/avx512-builds"
CRIT_HOME="$OUT/criterion"
SUMMARY="$OUT/summary.md"
ENV_FILE="$OUT/env.txt"
CSV_FILE="$OUT/benchmarks.csv"

mkdir -p "$LOGS" "$TARGETS"

# Acquire the shared bench lock when benchmarking so concurrent gates/benches don't interfere.
trap 'exit 130' INT TERM HUP
trap 'release_bench_lock' EXIT
if [ "$RUN_BENCH" = 1 ]; then
    acquire_bench_lock
    wait_for_gates
else
    wait_for_bench_lock
fi

cpu_model() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'
    else
        sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
    fi
}

cpu_flags() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' \
            | grep -E '^(avx|avx2|fma|f16c|bmi2|avx512f|avx512dq|avx512vl|avx512bw)$' \
            | sort -u | tr '\n' ' '
    fi
}

read_sys() { cat "$1" 2>/dev/null || echo n/a; }

FLAGS=$(cpu_flags)
if [ "$(uname -m)" != "x86_64" ] || ! printf '%s\n' "$FLAGS" | grep -qw avx512f; then
    if [ "$ALLOW_NO_AVX512" = 0 ]; then
        log "error: AVX-512F not detected (arch=$(uname -m), flags='${FLAGS}'). Pass --allow-no-avx512 to override."
        exit 1
    fi
    log "warning: AVX-512F not detected; continuing due to --allow-no-avx512"
fi

SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
BRANCH=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
DIRTY=$([ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null || true)" ] && echo "-dirty" || true)
NO_TURBO=$(read_sys /sys/devices/system/cpu/intel_pstate/no_turbo)
BOOST=$(read_sys /sys/devices/system/cpu/cpufreq/boost)
GOVERNOR=$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
CPU_MODEL=$(cpu_model)
RUSTC_V=$(rustc -V)
VCPUS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo unknown)

{
    echo "date: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "repo: bigbits-fft"
    echo "git: $BRANCH @ $SHA$DIRTY"
    echo "host: $(uname -srm)"
    echo "cpu: $CPU_MODEL"
    echo "vcpus: $VCPUS"
    echo "flags: $FLAGS"
    echo "no_turbo: $NO_TURBO  boost: $BOOST  governor: $GOVERNOR  PIN: '$PIN'"
    echo "rustc: $RUSTC_V"
    echo "cargo: $(cargo -V)"
    echo "quick: $QUICK  builds: $BUILDS_CSV  filter: '$FILTER'"
    echo
    echo "=== lscpu ==="
    lscpu 2>/dev/null || true
    echo
    echo "=== free -h ==="
    free -h 2>/dev/null || true
} >"$ENV_FILE"

{
    echo "# bigbits-fft AVX-512 Run ($STAMP)"
    echo
    echo "- **Date**: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "- **Commit**: \`$SHA$DIRTY\` (\`$BRANCH\`)"
    echo "- **Host**: $(uname -srm)"
    echo "- **CPU**: $CPU_MODEL ($VCPUS vCPUs)"
    echo "- **SIMD flags**: \`$FLAGS\`"
    echo "- **Rust**: \`$RUSTC_V\`"
    echo "- **Mode**: quick=$QUICK, builds=\`$BUILDS_CSV\`, filter=\`${FILTER:-<all>}\`, PIN=\`${PIN:-<unset>}\`"
    echo
} >"$SUMMARY"

# Map build label -> RUSTFLAGS
build_flags() {
    case "$1" in
        generic) printf '%s' "" ;;
        avx2) printf '%s' "-C target-feature=+avx2,+fma" ;;
        avx512f) printf '%s' "-C target-feature=+avx512f" ;;
        native) printf '%s' "-C target-cpu=native" ;;
        *) echo "avx512-bench.sh: unknown build '$1' (expected generic, avx2, avx512f, native)" >&2; return 1 ;;
    esac
}

FAILED=0

# run_step NAME CMD...
run_step() {
    local name=$1
    shift
    local logf="$LOGS/$name.log"
    local start secs rc status
    log "step [$name]: $*"
    start=$(date +%s)
    rc=0
    (cd "$ROOT" && "$@") >"$logf" 2>&1 || rc=$?
    secs=$(($(date +%s) - start))
    status="PASS"
    if [ "$rc" -ne 0 ]; then
        status="FAIL (exit $rc)"
        grep -qE 'SIGILL|signal: 4' "$logf" && status="FAIL (SIGILL)"
        FAILED=1
    fi
    log "step [$name]: $status (${secs}s)"
    printf '| `%s` | %s | %ss | `logs/%s.log` |\n' "$name" "$status" "$secs" "$name" >>"$SUMMARY"
    if [ "$rc" -ne 0 ]; then
        {
            echo
            echo "<details><summary>Failure excerpt: $name</summary>"
            echo
            echo '```'
            grep -E '^test result|panicked|FAILED|failures:|SIGILL|^error' "$logf" | head -n 40 || tail -n 30 "$logf"
            echo '```'
            echo "</details>"
            echo
        } >>"$SUMMARY"
    fi
    return 0
}

# --- Part 1: AVX-512 Correctness ---
if [ "$RUN_CORRECTNESS" = 1 ]; then
    {
        echo "## 1. Correctness Scorecard"
        echo
        echo "| Check | Status | Time | Log |"
        echo "|---|---|---:|---|"
    } >>"$SUMMARY"

    # Generic runtime-dispatch builds (unit tests hit AVX-512F via cap_lanes & test_cpu_found_matches_std)
    run_step "generic-debug" \
        env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
        cargo test
    run_step "generic-release" \
        env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
        cargo test --release
    if [ "$QUICK" = 0 ]; then
        run_step "generic-nostd" \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
            cargo test --no-default-features --test no_std
        run_step "generic-std-norayon" \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
            cargo test --no-default-features --features std
    fi

    # Compile-time AVX-512F builds (Vector = Avx512 directly, fft_lanes() == 8 in production)
    if [ "$QUICK" = 0 ]; then
        run_step "avx512f-debug" \
            env CARGO_TARGET_DIR="$TARGETS/avx512f" RUSTFLAGS="-C target-feature=+avx512f" \
            cargo test
    fi
    run_step "avx512f-release" \
        env CARGO_TARGET_DIR="$TARGETS/avx512f" RUSTFLAGS="-C target-feature=+avx512f" \
        cargo test --release
    run_step "avx512f-nostd" \
        env CARGO_TARGET_DIR="$TARGETS/avx512f" RUSTFLAGS="-C target-feature=+avx512f" \
        cargo test --no-default-features --test no_std
    run_step "avx512f-precision" \
        env CARGO_TARGET_DIR="$TARGETS/avx512f" RUSTFLAGS="-C target-feature=+avx512f" \
        cargo test --release precision -- --nocapture

    # Native & AVX2+FMA compile-time builds
    run_step "native-release" \
        env CARGO_TARGET_DIR="$TARGETS/native" RUSTFLAGS="-C target-cpu=native" \
        cargo test --release
    if [ "$QUICK" = 0 ]; then
        run_step "avx2-release" \
            env CARGO_TARGET_DIR="$TARGETS/avx2" RUSTFLAGS="-C target-feature=+avx2,+fma" \
            cargo test --release
    fi

    # Inlining audit: zero out-of-line _mm256_ or _mm512_ calls in generic or +avx512f release rlibs
    run_step "nm-no-avx-closures-generic" \
        bash -euo pipefail -c '
            CARGO_TARGET_DIR="$1" RUSTFLAGS="" cargo build --release --lib
            ! nm "$1/release/libbigbits_fft.rlib" | grep -E "_mm(256|512)_"
        ' _ "$TARGETS/generic"
    run_step "nm-no-avx-closures-avx512f" \
        bash -euo pipefail -c '
            CARGO_TARGET_DIR="$1" RUSTFLAGS="-C target-feature=+avx512f" cargo build --release --lib
            ! nm "$1/release/libbigbits_fft.rlib" | grep -E "_mm(256|512)_"
        ' _ "$TARGETS/avx512f"

    if [ "$QUICK" = 0 ]; then
        run_step "clippy-avx512f" \
            env CARGO_TARGET_DIR="$TARGETS/avx512f" RUSTFLAGS="-C target-feature=+avx512f" \
            cargo clippy --all-targets -- -D warnings
        run_step "clippy-avx512f-nostd" \
            env CARGO_TARGET_DIR="$TARGETS/avx512f" RUSTFLAGS="-C target-feature=+avx512f" \
            cargo clippy --lib --no-default-features -- -D warnings
    fi

    echo >>"$SUMMARY"
fi

# --- Part 2: Benchmarks (Criterion baselines + CSV + Markdown comparison) ---
if [ "$RUN_BENCH" = 1 ]; then
    mkdir -p "$CRIT_HOME"
    BUILDS=()
    OLD_IFS=$IFS
    IFS=,
    for b in $BUILDS_CSV; do
        [ -n "$b" ] && BUILDS+=("$b")
    done
    IFS=$OLD_IFS

    # Validate build names up front
    if [ "${#BUILDS[@]}" -eq 0 ]; then
        log "error: --builds cannot be empty"
        exit 1
    fi
    for b in "${BUILDS[@]}"; do
        build_flags "$b" >/dev/null
    done

    EFFECTIVE_FILTER=$FILTER
    if [ "$QUICK" = 1 ] && [ -z "$EFFECTIVE_FILTER" ]; then
        EFFECTIVE_FILTER='^(complex_fwd_bwd/bigbits-fft/(1024|4096|9216|65536|262144)|complex_convolution/bigbits-fft/(4096|65536)|product_limbs/mul/(1024|4096|15809)|product_par/mul/(4096|16384|65536)|complex_fft_par/fwd_bwd/(65536|262144))'
    fi

    CRIT_ARGS=(--bench)
    [ -n "$EFFECTIVE_FILTER" ] && CRIT_ARGS+=("$EFFECTIVE_FILTER")
    CRIT_ARGS+=(--noplot)
    if [ "$QUICK" = 1 ]; then
        CRIT_ARGS+=(--warm-up-time 1 --measurement-time 1 --sample-size 15)
    elif [ "$FULL_CRITERION" = 0 ]; then
        CRIT_ARGS+=(--warm-up-time 1 --measurement-time 3)
    fi

    log "benchmarking builds: ${BUILDS[*]} (filter='${EFFECTIVE_FILTER:-<all>}')"

    for b in "${BUILDS[@]}"; do
        flags=$(build_flags "$b")
        bdir="$TARGETS/bench-$b"
        bjson="$LOGS/build-bench-$b.json"
        log "building fft bench [$b] (RUSTFLAGS='$flags')"
        if ! (cd "$ROOT" && CARGO_TARGET_DIR="$bdir" RUSTFLAGS="$flags" \
            cargo bench --bench fft --no-run --message-format=json >"$bjson" 2>"$LOGS/build-bench-$b.stderr"); then
            log "error: failed to build fft bench for $b (see $LOGS/build-bench-$b.stderr)"
            FAILED=1
            continue
        fi
        exe=$(python3 - "$bjson" <<'PY'
import json, sys
exe = ""
with open(sys.argv[1]) as f:
    for line in f:
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "fft" and msg.get("executable"):
            exe = msg["executable"]
if not exe:
    sys.exit("could not locate fft bench executable in cargo JSON output")
print(exe)
PY
        )
        log "running fft bench [$b] -> baseline '$b' (exe=$exe)"
        set +e
        # shellcheck disable=SC2086
        (cd "$ROOT" && CRITERION_HOME="$CRIT_HOME" $PIN "$exe" "${CRIT_ARGS[@]}" --save-baseline "$b") \
            2>&1 | tee "$LOGS/bench-$b.log" | grep -E 'time:|^[A-Za-z_0-9-]+/[^ ]+$' >&2
        rc=${PIPESTATUS[0]}
        set -e
        if [ "$rc" -ne 0 ]; then
            log "error: benchmark run [$b] exited $rc"
            FAILED=1
        fi
    done

    # Parse saved Criterion baselines into benchmarks.csv and summary.md
    log "aggregating Criterion baselines into $CSV_FILE and $SUMMARY"
    python3 - "$CRIT_HOME" "$CSV_FILE" "$SUMMARY" "$BUILDS_CSV" <<'PY'
import csv, json, math, os, sys

crit_home, csv_path, summary_path, builds_csv = sys.argv[1:5]
builds = [b for b in builds_csv.split(",") if b]

# Criterion stores <crit_home>/<group>/<bench>/<param>/<baseline>/estimates.json
# or <crit_home>/<group>/<bench>/<baseline>/estimates.json
data = {}  # bench_id -> {build: (median_ns, mean_ns, stddev_ns, ci_lo, ci_hi)}
for root, dirs, files in os.walk(crit_home):
    if "estimates.json" not in files:
        continue
    base = os.path.basename(root)
    if base not in builds:
        continue
    rel = os.path.relpath(os.path.dirname(root), crit_home)
    if rel.startswith("report"):
        continue
    try:
        with open(os.path.join(root, "estimates.json")) as f:
            est = json.load(f)
        med = est["median"]["point_estimate"]
        mean = est["mean"]["point_estimate"]
        sd = est["std_dev"]["point_estimate"]
        ci = est["median"]["confidence_interval"]
        data.setdefault(rel, {})[base] = (med, mean, sd, ci["lower_bound"], ci["upper_bound"])
    except Exception as e:
        print(f"warning: skipping {root}: {e}", file=sys.stderr)

def nat_key(s):
    parts = []
    cur = ""
    digit = False
    for ch in s:
        if ch.isdigit() != digit and cur:
            parts.append((0, int(cur)) if digit else (1, cur))
            cur = ch
            digit = ch.isdigit()
        else:
            cur += ch
            digit = ch.isdigit()
    if cur:
        parts.append((0, int(cur)) if digit else (1, cur))
    return parts

bench_ids = sorted(data.keys(), key=nat_key)

with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["benchmark", "build", "median_ns", "mean_ns", "std_dev_ns", "ci_low_ns", "ci_high_ns"])
    for bid in bench_ids:
        for b in builds:
            if b in data[bid]:
                med, mean, sd, lo, hi = data[bid][b]
                w.writerow([bid, b, f"{med:.3f}", f"{mean:.3f}", f"{sd:.3f}", f"{lo:.3f}", f"{hi:.3f}"])

def fmt_ns(ns):
    if ns >= 1e9:
        return f"{ns/1e9:.3f} s"
    if ns >= 1e6:
        return f"{ns/1e6:.3f} ms"
    if ns >= 1e3:
        return f"{ns/1e3:.2f} us"
    return f"{ns:.1f} ns"

ref = "avx2" if "avx2" in builds else builds[0]
others = [b for b in builds if b != ref]

with open(summary_path, "a") as out:
    out.write("## 2. Benchmarks (Criterion Medians)\n\n")
    if not bench_ids:
        out.write("_No Criterion estimates found._\n\n")
        sys.exit(0)

    # Per-group geometric mean speedup vs reference build
    if others:
        groups = {}
        for bid in bench_ids:
            g = bid.split("/", 1)[0]
            groups.setdefault(g, []).append(bid)
        out.write(f"### Per-Group Geometric Mean Speedup vs `{ref}` (>1.00x = faster)\n\n")
        hdr = "| Group | Count | " + " | ".join(f"`{b}` / `{ref}`" for b in others) + " |\n"
        sep = "|---|---:|" + "|".join("---:" for _ in others) + "|\n"
        out.write(hdr + sep)
        for g in sorted(groups.keys()):
            cols = []
            for b in others:
                ratios = [
                    data[bid][ref][0] / data[bid][b][0]
                    for bid in groups[g]
                    if ref in data[bid] and b in data[bid] and data[bid][b][0] > 0
                ]
                if ratios:
                    gmean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
                    cols.append(f"**{gmean:.3f}x**")
                else:
                    cols.append("n/a")
            out.write(f"| `{g}` | {len(groups[g])} | " + " | ".join(cols) + " |\n")
        out.write("\n")

    # Full per-benchmark table
    out.write(f"### All Benchmarks (reference: `{ref}`)\n\n")
    cols = [f"`{b}`" for b in builds] + [f"`{b}` vs `{ref}`" for b in others]
    out.write("| Benchmark | " + " | ".join(cols) + " |\n")
    out.write("|---|" + "|".join("---:" for _ in cols) + "|\n")
    for bid in bench_ids:
        row = [f"`{bid}`"]
        for b in builds:
            row.append(fmt_ns(data[bid][b][0]) if b in data[bid] else "n/a")
        for b in others:
            if ref in data[bid] and b in data[bid] and data[bid][b][0] > 0:
                sp = data[bid][ref][0] / data[bid][b][0]
                row.append(f"{sp:.3f}x")
            else:
                row.append("n/a")
        out.write("| " + " | ".join(row) + " |\n")
    out.write("\n")
PY
fi

log "done -> $SUMMARY"
if [ "$FAILED" != 0 ]; then
    log "ONE OR MORE STEPS FAILED — inspect $SUMMARY and $LOGS"
    exit 1
fi
exit 0
