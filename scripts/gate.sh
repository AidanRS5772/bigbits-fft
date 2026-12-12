#!/usr/bin/env bash
# The full correctness gate: every command in CLAUDE.md, clippy and rustdoc with -D warnings on every
# supported target, WebAssembly tests under Node's WASI and x86-64 tests under Rosetta.
#
#   scripts/gate.sh                    every step
#   scripts/gate.sh --quick            cargo test, native clippy, rustdoc (for iterative work)
#   scripts/gate.sh --allow doc        a known-failing step reports XFAIL instead of FAIL (repeatable)
#   scripts/gate.sh --only clippy-native --only doc   just these steps (repeatable)
#   scripts/gate.sh --list             print the step names
#   scripts/gate.sh -v                 stream every step's output (always saved to target/gate/<step>.log)
#
# Every step runs even after a failure; a PASS/FAIL table closes the run. Exit status is 1 if any step
# that is not --allow'ed failed. The precision suite's observed/bound ratios are kept in
# target/gate/precision.log and target/gate/precision-<sha>.log for diffing between commits.
# Waits while a benchmark holds /tmp/bigbits-fft-bench.lock. Bash 3.2 compatible.
set -euo pipefail

# shellcheck source=scripts/lib.sh
. "$(dirname "$0")/lib.sh"
cd "$ROOT"

QUICK=0
VERBOSE=0
LIST=0
ALLOW=" "
ONLY=" "
while [ $# -gt 0 ]; do
    case $1 in
        --quick) QUICK=1 ;;
        --allow) shift; ALLOW="$ALLOW$1 " ;;
        --allow=*) ALLOW="$ALLOW${1#--allow=} " ;;
        --only) shift; ONLY="$ONLY$1 " ;;
        --only=*) ONLY="$ONLY${1#--only=} " ;;
        --list) LIST=1 ;;
        -v | --verbose) VERBOSE=1 ;;
        -h | --help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "gate.sh: unknown argument '$1' (see --help)" >&2; exit 64 ;;
    esac
    shift
done

QUICK_STEPS=" test clippy-native clippy-native-nostd clippy-native-std-norayon doc doc-nostd doc-std-norayon "
GATE_DIR="$ROOT/target/gate"
T="$ROOT/target"
WASM_RUNNER="node --no-warnings scripts/wasi-run.mjs"

# Results, as parallel indexed arrays (bash 3.2 has no associative arrays).
NAMES=()
STATUSES=()
SECS=()
NOTES=()
record() { NAMES+=("$1"); STATUSES+=("$2"); SECS+=("$3"); NOTES+=("$4"); }

selected() {
    case $ONLY in *" $1 "*) return 0 ;; esac
    [ "$ONLY" != " " ] && return 1
    [ "$QUICK" = 1 ] && case $QUICK_STEPS in *" $1 "*) ;; *) return 1 ;; esac
    return 0
}

have_target() { rustup target list --installed 2>/dev/null | grep -qx "$1"; }

# step NAME [--needs-target T] [--needs-cmd C] [--sigill-skip] -- COMMAND...
# Runs COMMAND with its output in target/gate/NAME.log and records PASS/FAIL/XFAIL/XPASS/SKIP.
step() {
    local name=$1 need_target="" need_cmd="" sigill_skip=0
    shift
    while [ "$1" != "--" ]; do
        case $1 in
            --needs-target) need_target=$2; shift ;;
            --needs-cmd) need_cmd=$2; shift ;;
            --sigill-skip) sigill_skip=1 ;;
        esac
        shift
    done
    shift
    if [ "$LIST" = 1 ]; then printf '%s\n' "$name"; return 0; fi
    selected "$name" || return 0
    local logf="$GATE_DIR/$name.log"
    if [ -n "$need_target" ] && ! have_target "$need_target"; then
        record "$name" SKIP 0 "rust target $need_target not installed"; log "SKIP $name"; return 0
    fi
    if [ -n "$need_cmd" ] && ! eval "$need_cmd" >/dev/null 2>&1; then
        record "$name" SKIP 0 "prerequisite failed: $need_cmd"; log "SKIP $name"; return 0
    fi
    log "RUN  $name: $*"
    local start rc=0
    start=$(date +%s)
    {
        printf '$ %s\n' "$*"
        if [ "$VERBOSE" = 1 ]; then
            "$@" 2>&1 | tee /dev/stderr || rc=$?
        else
            "$@" 2>&1 || rc=$?
        fi
        echo "[exit $rc]"
    } >"$logf"
    local secs=$(($(date +%s) - start)) status note=""
    if [ "$rc" = 0 ]; then
        status=PASS
        case $ALLOW in *" $name "*) status=XPASS; note="passed though --allow'ed" ;; esac
    elif [ "$sigill_skip" = 1 ] && grep -q 'SIGILL' "$logf"; then
        status=SKIP; note="SIGILL: this CPU (or Rosetta) lacks the requested target features"
    else
        note="exit $rc, see ${logf#"$ROOT"/}"
        case $ALLOW in *" $name "*) status=XFAIL ;; *) status=FAIL ;; esac
    fi
    record "$name" "$status" "$secs" "$note"
    log "$status $name (${secs}s)"
    if [ "$status" = FAIL ] || [ "$status" = XFAIL ]; then
        grep -E '^(error|warning)(\[|:)|panicked|FAILED|failures:|SIGILL|^test result' "$logf" | head -n 15 | sed 's/^/      /' >&2 || true
    fi
}

if [ "$LIST" = 0 ]; then
    mkdir -p "$GATE_DIR"
    # Drop the marker before looking at the lock, so a bench that takes the lock in between still
    # sees this gate and waits for it; if a bench already holds the lock, step aside until it is done.
    GATE_MARK="$GATE_MARK_PREFIX$$"
    trap 'rm -f "$GATE_MARK"' EXIT
    : >"$GATE_MARK"
    while [ -d "$BENCH_LOCK" ]; do
        rm -f "$GATE_MARK"
        wait_for_bench_lock
        : >"$GATE_MARK"
    done
    trap 'exit 130' INT TERM HUP
fi

# --- tests (the commands of CLAUDE.md) ---
step test -- cargo test
step test-release -- cargo test --release
step test-threads -- cargo test --release --test threads
step test-std-norayon -- cargo test --no-default-features --features std
step precision -- cargo test --release precision -- --nocapture
step no_std -- cargo test --no-default-features --test no_std
step no_heap -- cargo test --test no_heap
step limb_no_heap -- cargo test --test limb_no_heap
step doctest -- cargo test --doc
step api_tour -- cargo run --example api_tour

# --- clippy -D warnings ---
step clippy-native -- cargo clippy --all-targets -- -D warnings
step clippy-native-nostd -- cargo clippy --lib --no-default-features -- -D warnings
step clippy-native-std-norayon -- cargo clippy --all-targets --no-default-features --features std -- -D warnings
step clippy-x86-darwin --needs-target x86_64-apple-darwin -- \
    cargo clippy --target x86_64-apple-darwin --all-targets -- -D warnings
step clippy-x86-darwin-nostd --needs-target x86_64-apple-darwin -- \
    cargo clippy --target x86_64-apple-darwin --lib --no-default-features -- -D warnings
step clippy-aarch64-linux --needs-target aarch64-unknown-linux-gnu -- \
    cargo clippy --target aarch64-unknown-linux-gnu --tests -- -D warnings
step clippy-aarch64-linux-nostd --needs-target aarch64-unknown-linux-gnu -- \
    cargo clippy --target aarch64-unknown-linux-gnu --lib --no-default-features -- -D warnings
step clippy-avx512 --needs-target x86_64-unknown-linux-gnu -- \
    env CARGO_TARGET_DIR="$T/avx512" RUSTFLAGS="-C target-feature=+avx512f" \
    cargo clippy --target x86_64-unknown-linux-gnu --tests -- -D warnings
step clippy-wasm --needs-target wasm32-wasip1 -- \
    cargo clippy --target wasm32-wasip1 --lib -- -D warnings
step clippy-wasm-nostd --needs-target wasm32-wasip1 -- \
    cargo clippy --target wasm32-wasip1 --lib --no-default-features -- -D warnings
step clippy-wasm-simd --needs-target wasm32-wasip1 -- \
    env CARGO_TARGET_DIR="$T/wasm-simd" RUSTFLAGS="-C target-feature=+simd128" \
    cargo clippy --target wasm32-wasip1 --lib --tests -- -D warnings
step clippy-wasm-simd-nostd --needs-target wasm32-wasip1 -- \
    env CARGO_TARGET_DIR="$T/wasm-simd" RUSTFLAGS="-C target-feature=+simd128" \
    cargo clippy --target wasm32-wasip1 --lib --no-default-features -- -D warnings

# --- rustdoc -D warnings ---
step doc -- env RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
step doc-nostd -- env RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features
step doc-std-norayon -- env RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features --features std

# --- x86-64 inlining audit (by_arch! closure rule: zero out-of-line _mm256_ calls) ---
step nm-no-avx-closures --needs-cmd "[ \"\$(uname -m)\" = x86_64 ] && command -v nm" -- \
    bash -euo pipefail -c 'cargo build --release --lib && ! nm "$1/release/libbigbits_fft.rlib" | grep -E "_mm256_"' _ "$T"

# --- WebAssembly under Node's WASI ---
step test-wasm-simd --needs-target wasm32-wasip1 --needs-cmd "command -v node" -- \
    env CARGO_TARGET_DIR="$T/wasm-simd" CARGO_TARGET_WASM32_WASIP1_RUNNER="$WASM_RUNNER" \
    RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib

# --- x86-64 under Rosetta (macOS on Apple silicon) ---
ROSETTA="[ \"\$(uname -s)\" = Darwin ] && arch -x86_64 /usr/bin/true"
step test-x86-rosetta --needs-target x86_64-apple-darwin --needs-cmd "$ROSETTA" -- \
    env CARGO_TARGET_DIR="$T/x86-rosetta" cargo test --release --target x86_64-apple-darwin
# Rosetta 2 mistranslates `vcmpunordsd X; vmovapd X, [mem]; v<op>sd Y, Z, X` (the scalar op reads
# the stale compare mask, not the load), so LLVM's correct AVX2 code for `SpectrumError::product`
# computes a wrong bound under Rosetta only. Repro: scripts/rosetta-avx-repro.c. That one test is
# verified on real x86 by scripts/x86-gate.sh instead.
step test-x86-rosetta-avx2 --needs-target x86_64-apple-darwin --needs-cmd "$ROSETTA" --sigill-skip -- \
    env CARGO_TARGET_DIR="$T/x86-rosetta-avx2" RUSTFLAGS="-C target-feature=+avx2,+fma" \
    cargo test --release --target x86_64-apple-darwin -- --skip test_spectrum_error_bounds_hold_against_dd_reference

[ "$LIST" = 1 ] && exit 0

# Keep a per-commit copy of the precision suite's observed/bound ratios.
if [ -f "$GATE_DIR/precision.log" ]; then
    sha=$(git rev-parse --short=12 HEAD)
    [ -n "$(git status --porcelain --untracked-files=no)" ] && sha="$sha-dirty"
    cp "$GATE_DIR/precision.log" "$GATE_DIR/precision-$sha.log"
fi

# --- summary ---
fails=0
echo
printf '| %-26s | %-6s | %6s | %s\n' step status time note
printf '|%s|%s|%s|%s\n' "----------------------------" "--------" "--------" "------"
i=0
while [ $i -lt ${#NAMES[@]} ]; do
    printf '| %-26s | %-6s | %5ss | %s\n' "${NAMES[$i]}" "${STATUSES[$i]}" "${SECS[$i]}" "${NOTES[$i]}"
    [ "${STATUSES[$i]}" = FAIL ] && fails=$((fails + 1))
    i=$((i + 1))
done
echo
if [ ${#NAMES[@]} -eq 0 ]; then echo "gate: no step selected"; exit 64; fi
if [ $fails -gt 0 ]; then
    echo "gate: $fails step(s) FAILED (logs in ${GATE_DIR#"$ROOT"/}/)"
    exit 1
fi
echo "gate: OK (logs in ${GATE_DIR#"$ROOT"/}/)"
