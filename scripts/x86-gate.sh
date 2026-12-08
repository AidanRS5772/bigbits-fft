#!/usr/bin/env bash
# x86-64 gate for an AVX2+FMA Linux box (written for an i7-8750H, no AVX-512):
#
#   scripts/x86-gate.sh <base-ref> <cand-ref> [criterion filter] [ab-bench options...]
#
# 1. correctness on <cand-ref>: `cargo test --release` generic, with RUSTFLAGS="-C target-cpu=native"
#    and with RUSTFLAGS="-C target-feature=+avx2" (each in its own target/x86/<name> dir);
# 2. scripts/ab-bench.sh <base-ref> <cand-ref> [filter] [options], e.g. --rounds 5 or --quick.
# Everything is collected into target/x86-gate-report.md to paste back.
#
# For stable numbers fix the CPU frequency first, e.g.
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   sudo cpupower frequency-set -g performance      (if available)
# and pin the benchmark to one core with PIN="taskset -c 2" scripts/x86-gate.sh ...
# Exit status: 0 ok, 1 if a correctness run failed (or ab-bench errored), 2 if ab-bench found a
# REGRESSION. Bash 3.2 compatible.
set -euo pipefail

# shellcheck source=scripts/lib.sh
. "$(dirname "$0")/lib.sh"

[ $# -ge 2 ] || { sed -n '2,17p' "$0" >&2; exit 64; }
BASE_REF=$1
CAND_REF=$2
shift 2
AB_ARGS=("$BASE_REF" "$CAND_REF" "$@")
PIN=${PIN:-}
export PIN

CAND_SHA=$(resolve_ref "$CAND_REF")
BASE_SHA=$(resolve_ref "$BASE_REF")
REPORT="$ROOT/target/x86-gate-report.md"
LOGS="$ROOT/target/x86"
mkdir -p "$LOGS"
trap 'exit 130' INT TERM HUP

cpu_model() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'
    else
        sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
    fi
}
cpu_flags() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx|avx2|fma|avx512f|bmi2)$' | tr '\n' ' '
    fi
}
read_sys() { cat "$1" 2>/dev/null || echo n/a; }

NO_TURBO=$(read_sys /sys/devices/system/cpu/intel_pstate/no_turbo)
BOOST=$(read_sys /sys/devices/system/cpu/cpufreq/boost)
GOVERNOR=$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)

cat >&2 <<EOF

NOTE: for stable benchmark numbers, disable turbo / fix the frequency before running, e.g.
    echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
and pin the benchmark to one core:  PIN="taskset -c 2" scripts/x86-gate.sh $*
Current: intel_pstate/no_turbo=$NO_TURBO  cpufreq/boost=$BOOST  governor=$GOVERNOR  PIN='${PIN}'

EOF
if [ "$NO_TURBO" = 0 ] || [ "$BOOST" = 1 ]; then log "warning: turbo is ON; A/B results will be noisier"; fi
if [ -z "$PIN" ] && command -v taskset >/dev/null 2>&1; then log "warning: taskset is available but PIN is unset"; fi

{
    echo "# x86 gate: base $BASE_REF (${BASE_SHA:0:12}) vs cand $CAND_REF (${CAND_SHA:0:12})"
    echo
    echo "- date: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "- host: $(uname -srm)"
    echo "- cpu: $(cpu_model)"
    echo "- flags: $(cpu_flags)"
    echo "- no_turbo: $NO_TURBO, boost: $BOOST, governor: $GOVERNOR, PIN: '${PIN}'"
    echo "- rustc: $(rustc -V)"
    echo "- ab-bench args: ${AB_ARGS[*]}"
    echo
    echo "## Correctness on cand (${CAND_SHA:0:12})"
    echo
} >"$REPORT"

wait_for_bench_lock
WT=$(ensure_worktree "$CAND_SHA")

FAILED=0
# correctness NAME RUSTFLAGS
correctness() {
    local name=$1 flags=$2 logf="$LOGS/test-$1.log" rc=0 start secs
    log "cargo test --release ($name, RUSTFLAGS='$flags')"
    start=$(date +%s)
    (cd "$WT" && CARGO_TARGET_DIR="$LOGS/$name" RUSTFLAGS="$flags" cargo test --release) >"$logf" 2>&1 || rc=$?
    secs=$(($(date +%s) - start))
    local status=PASS
    if [ $rc -ne 0 ]; then
        status=FAIL
        FAILED=1
        grep -q SIGILL "$logf" && status="FAIL (SIGILL)"
    fi
    log "$status $name (${secs}s)"
    {
        echo "### $name: $status (${secs}s), RUSTFLAGS='$flags'"
        echo
        echo '```'
        grep -E '^test result|Running|Doc-tests|panicked|FAILED|failures:|SIGILL|^error' "$logf" | head -n 60 || true
        echo '```'
        echo
    } >>"$REPORT"
}

correctness generic ""
correctness native "-C target-cpu=native"
correctness avx2 "-C target-feature=+avx2"

echo "## A/B benchmark" >>"$REPORT"
echo >>"$REPORT"
AB_RC=0
"$ROOT/scripts/ab-bench.sh" "${AB_ARGS[@]}" 2> >(tee "$LOGS/ab-bench.stderr" >&2) | tee "$LOGS/ab-bench.stdout" || AB_RC=$?
if [ -s "$LOGS/ab-bench.stdout" ]; then
    # The table ab_report.py printed; its markdown heading is demoted one level.
    sed 's/^## /### /' "$LOGS/ab-bench.stdout" >>"$REPORT"
else
    { echo "ab-bench.sh exited $AB_RC without a report:"; echo '```'; tail -n 40 "$LOGS/ab-bench.stderr"; echo '```'; } >>"$REPORT"
fi
echo >>"$REPORT"
echo "ab-bench exit: $AB_RC (raw output under target/ab/)" >>"$REPORT"

log "report: ${REPORT#"$ROOT"/}  (paste it back)"
if [ "$FAILED" = 1 ]; then exit 1; fi
exit $AB_RC
