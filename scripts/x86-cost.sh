#!/usr/bin/env bash
# Measures Product's plan cost table for x86-64 AVX2+FMA (bound.rs, "Product plan cost",
# AVX2_FMA_COST) on this machine, written for the i7-8750H Linux box:
#
#   scripts/x86-cost.sh [--quick] [--generic] [cost_sweep options...]
#
# 1. builds examples/cost_sweep.rs in release (thin LTO, one codegen unit, as the benches build)
#    with RUSTFLAGS="-C target-cpu=native" in target/x86-cost, or with --generic as a shipped
#    generic x86-64 build (empty RUSTFLAGS: the AVX2+FMA kernels by run-time dispatch) in
#    target/x86-cost-generic;
# 2. checks that the build plans on the AVX2+FMA table (cost_sweep reports AVX2_FMA_COST; a native
#    build on an AVX-512F CPU runs the AVX-512 kernels and has no table: use --generic there);
# 3. runs `cost_sweep table`: two interleaved sweeps over every product size from 8 to 2^20 limbs,
#    then re-times every move the measured table makes (all of them: every limb sum, cut into the
#    runs of len_a that plan alike), base vs candidate, dropping (zeroing one entry of) any move not
#    faster by 2% at both `mul` and `sqr`;
# 4. runs `cost_sweep chunks` on that table: the chunk model's predicted whole / chunked time
#    against the measured one at lopsided shapes (the model stays off for AVX2_FMA_COST unless
#    this says it holds);
# 5. writes target/x86-cost-table.rs: machine details and build, the sweeps' agreement, one line
#    per move, the chunk check, and `pub(crate) const AVX2_FMA_COST: CostTable = [...]`, ready to
#    replace the zeros in src/bound.rs (then run scripts/x86-gate.sh and the tests:
#    test_cost_table_follows_the_production_backend asserts the table is still empty, so drop that
#    one assertion with it).
#
# --quick: sizes to 2^14 limbs, one round per sweep, short batches (a smoke test, not a table).
# Extra options go to cost_sweep (e.g. --rounds 7, --batch-ms 12, --hi 262144).
# Takes about 15-30 minutes. For stable numbers fix the CPU frequency first, e.g.
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   sudo cpupower frequency-set -g performance      (if available)
# and pin it to one core with PIN="taskset -c 2" scripts/x86-cost.sh
# Running it once native and once --generic and comparing the two tables
# (cost_sweep compare A B) shows whether the shipped build needs its own table.
# Exit status: 0 ok (the chunk model may still fail its check: see the output), 1 on a build or
# run failure or a backend without the AVX2+FMA table.
# Bash 3.2 compatible.
set -euo pipefail

# shellcheck source=scripts/lib.sh
. "$(dirname "$0")/lib.sh"

ARGS=()
QUICK=0
GENERIC=0
for arg in "$@"; do
    case "$arg" in
        --quick) QUICK=1 ;;
        --generic) GENERIC=1 ;;
        -h | --help) sed -n '2,39p' "$0" >&2; exit 0 ;;
        *) ARGS+=("$arg") ;;
    esac
done
if [ "$QUICK" = 1 ]; then
    ARGS=(--hi 16384 --rounds 1 --batch-ms 2 --verify-rounds 2 ${ARGS[@]+"${ARGS[@]}"})
fi
PIN=${PIN:-}
OUT="$ROOT/target/x86-cost-table.rs"
if [ "$GENERIC" = 1 ]; then
    DIR="$ROOT/target/x86-cost-generic"
    FLAGS=""
    BUILD="generic (RUSTFLAGS='', run-time dispatch)"
else
    DIR="$ROOT/target/x86-cost"
    FLAGS="-C target-cpu=native"
    BUILD="native (RUSTFLAGS='$FLAGS')"
fi
mkdir -p "$DIR"
trap 'exit 130' INT TERM HUP
trap 'release_bench_lock' EXIT

[ "$(uname -m)" = x86_64 ] || log "warning: not an x86-64 machine ($(uname -m)); the table is for x86-64 AVX2+FMA"

cpu_model() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'
    else
        sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
    fi
}
cpu_flags() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx|avx2|fma|avx512f)$' | tr '\n' ' '
    fi
}
read_sys() { cat "$1" 2>/dev/null || echo n/a; }
NO_TURBO=$(read_sys /sys/devices/system/cpu/intel_pstate/no_turbo)
BOOST=$(read_sys /sys/devices/system/cpu/cpufreq/boost)
GOVERNOR=$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
log "no_turbo=$NO_TURBO boost=$BOOST governor=$GOVERNOR PIN='$PIN'"
if [ "$NO_TURBO" = 0 ] || [ "$BOOST" = 1 ]; then log "warning: turbo is ON; the table will be noisier"; fi
if [ -z "$PIN" ] && command -v taskset >/dev/null 2>&1; then log "warning: taskset is available but PIN is unset"; fi

log "building examples/cost_sweep.rs (release, $BUILD) in ${DIR#"$ROOT"/}"
if ! (cd "$ROOT" && CARGO_TARGET_DIR="$DIR" RUSTFLAGS="$FLAGS" CARGO_PROFILE_RELEASE_LTO=thin \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 cargo build --release --example cost_sweep); then
    log "error: build failed"
    exit 1
fi
BIN="$DIR/release/examples/cost_sweep"

# The table this build plans on must be the AVX2+FMA one (an AVX-512F native build or a CPU
# without FMA has none).
BACKEND=$("$BIN" backend) || { log "error: cost_sweep backend failed"; exit 1; }
case "$BACKEND" in
    AVX2_FMA_COST*) log "backend: $BACKEND" ;;
    *)
        log "error: this build does not plan on AVX2_FMA_COST: $BACKEND"
        if [ "$GENERIC" = 0 ] && cpu_flags | grep -q avx512f; then log "(an AVX-512F CPU: run with --generic)"; fi
        exit 1
        ;;
esac

acquire_bench_lock
wait_for_gates
log "measuring (cost_sweep table ${ARGS[*]-}); progress below"
SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
DIRTY=$([ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null)" ] && echo "-dirty" || true)
{
    echo "// x86-64 Product plan cost table (bound.rs AVX2_FMA_COST), by scripts/x86-cost.sh"
    echo "// date: $(date '+%Y-%m-%d %H:%M:%S %z'); commit: $SHA$DIRTY; $(rustc -V)"
    echo "// host: $(uname -srm); cpu: $(cpu_model); flags: $(cpu_flags)"
    echo "// no_turbo: $NO_TURBO, boost: $BOOST, governor: $GOVERNOR, PIN: '$PIN'; build: $BUILD, thin LTO, 1 CGU"
} >"$DIR/head.rs"
# shellcheck disable=SC2086
if ! $PIN "$BIN" table --out "$DIR/table.rs" ${ARGS[@]+"${ARGS[@]}"}; then
    log "error: cost_sweep table failed"
    exit 1
fi
log "checking the chunk model on the measured table (cost_sweep chunks)"
# Exit 2 only says the model does not hold, which the output reports; anything else is a failure.
# shellcheck disable=SC2086
CHUNKS=0
$PIN "$BIN" chunks --table "$DIR/table.rs" --out "$DIR/chunks.rs" ${ARGS[@]+"${ARGS[@]}"} || CHUNKS=$?
if [ "$CHUNKS" != 0 ] && [ "$CHUNKS" != 2 ]; then
    log "error: cost_sweep chunks failed ($CHUNKS)"
    exit 1
fi
grep -v '^// Measured by' "$DIR/chunks.rs" >"$DIR/chunks-body.rs" || true
cat "$DIR/head.rs" "$DIR/chunks-body.rs" "$DIR/table.rs" >"$OUT"
release_bench_lock
log "wrote ${OUT#"$ROOT"/} (paste it back)"
