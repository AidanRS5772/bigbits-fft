#!/usr/bin/env bash
# A/B benchmark of two commits with an A/A calibration and ABAB interleaving.
#
#   scripts/ab-bench.sh <base-ref> <cand-ref> [criterion filter] [--rounds N] [--quick] [--cooldown S]
#
# Each ref is checked out as a detached worktree under target/ab/<sha> (reused when present) and its
# `fft` bench is built with CARGO_TARGET_DIR=target/ab/build-<sha>. Committed state only: uncommitted
# edits are not measured. The binaries then run base (A0, warm-up and calibration), then
# base/cand alternately for N rounds (A1 B1 A2 B2 ...), each run as
#   $PIN <exe> --bench <filter> --save-baseline <tag> --noplot
# with CRITERION_HOME=target/ab/criterion-<base>-<cand> and a cooldown between runs.
# scripts/ab_report.py then compares min-over-A with min-over-B per benchmark against
# max(2%, 3 x the A/A spread) and writes target/ab/report-<base>-<cand>.md.
#
#   --rounds N     ABAB rounds after A0 (default 3)
#   --quick        criterion --warm-up-time 1 --measurement-time 2
#   --cooldown S   seconds of sleep between runs (default 20, or $COOLDOWN)
#   PIN="taskset -c 2"   prefix for every bench executable run (CPU pinning)
#
# Holds /tmp/bigbits-fft-bench.lock (gate.sh waits for it) and waits for running gates before
# measuring. Exit status: 0 ok, 2 if any REGRESSION, 1 on errors. Bash 3.2 compatible.
set -euo pipefail

# shellcheck source=scripts/lib.sh
. "$(dirname "$0")/lib.sh"

usage() { sed -n '2,21p' "$0" >&2; exit 64; }

ROUNDS=3
QUICK=0
COOLDOWN=${COOLDOWN:-20}
POS=()
while [ $# -gt 0 ]; do
    case $1 in
        --rounds) ROUNDS=$2; shift ;;
        --rounds=*) ROUNDS=${1#--rounds=} ;;
        --quick) QUICK=1 ;;
        --cooldown) COOLDOWN=$2; shift ;;
        --cooldown=*) COOLDOWN=${1#--cooldown=} ;;
        -h | --help) usage ;;
        -*) echo "ab-bench.sh: unknown option '$1'" >&2; usage ;;
        *) POS+=("$1") ;;
    esac
    shift
done
[ ${#POS[@]} -ge 2 ] && [ ${#POS[@]} -le 3 ] || usage
case $ROUNDS in '' | *[!0-9]*) echo "ab-bench.sh: --rounds needs a number" >&2; exit 64 ;; esac
[ "$ROUNDS" -ge 1 ] || { echo "ab-bench.sh: --rounds must be >= 1" >&2; exit 64; }
BASE_REF=${POS[0]}
CAND_REF=${POS[1]}
FILTER=""
[ ${#POS[@]} -eq 3 ] && FILTER=${POS[2]}
PIN=${PIN:-}

BASE_SHA=$(resolve_ref "$BASE_REF")
CAND_SHA=$(resolve_ref "$CAND_REF")
B12=${BASE_SHA:0:12}
C12=${CAND_SHA:0:12}
AB="$ROOT/target/ab"
HOME_DIR="$AB/criterion-$B12-$C12"
REPORT="$AB/report-$B12-$C12.md"
mkdir -p "$AB"

acquire_bench_lock
trap 'release_bench_lock' EXIT
trap 'exit 130' INT TERM HUP

# Builds the bench at commit $1 and prints the executable's path.
build_ref() {
    local sha=$1 short=${1:0:12} wt json
    wt=$(ensure_worktree "$sha")
    json="$AB/build-$short.json"
    log "building bench for $short in $wt"
    (cd "$wt" && CARGO_TARGET_DIR="$AB/build-$short" cargo bench --bench fft --no-run --message-format=json >"$json")
    python3 -I "$ROOT/scripts/ab_report.py" exe "$json"
}

BASE_EXE=$(build_ref "$BASE_SHA")
BASE_WT="$AB/$B12"
if [ "$CAND_SHA" = "$BASE_SHA" ]; then
    CAND_EXE=$BASE_EXE
else
    CAND_EXE=$(build_ref "$CAND_SHA")
fi
CAND_WT="$AB/$C12"

wait_for_gates

CRIT_ARGS=(--bench)
[ -n "$FILTER" ] && CRIT_ARGS+=("$FILTER")
CRIT_ARGS+=(--noplot)
[ "$QUICK" = 1 ] && CRIT_ARGS+=(--warm-up-time 1 --measurement-time 2)

rm -rf "$HOME_DIR"
mkdir -p "$HOME_DIR"
RUN_LOG="$AB/run-$B12-$C12.log"
: >"$RUN_LOG"

{
    echo "# ab-bench $BASE_REF ($B12) vs $CAND_REF ($C12)"
    echo "date: $(date '+%Y-%m-%d %H:%M:%S')  host: $(uname -sm)  filter: '${FILTER}'  rounds: $ROUNDS  quick: $QUICK  cooldown: ${COOLDOWN}s  pin: '${PIN}'"
} | tee -a "$RUN_LOG" >&2

# run TAG EXE WORKTREE
# Every run, the first included, follows a cooldown: the first one would otherwise start hot from the build.
first=0
run() {
    local tag=$1 exe=$2 wt=$3
    if [ "$first" = 0 ] && [ "$COOLDOWN" != 0 ]; then
        log "cooldown ${COOLDOWN}s"
        sleep "$COOLDOWN"
    fi
    first=0
    log "run $tag: ${PIN:+$PIN }$(basename "$exe") ${CRIT_ARGS[*]} --save-baseline $tag"
    echo "=== $tag ===" >>"$RUN_LOG"
    local st
    set +e
    # shellcheck disable=SC2086 # PIN is a command prefix and must split
    (cd "$wt" && CRITERION_HOME="$HOME_DIR" $PIN "$exe" "${CRIT_ARGS[@]}" --save-baseline "$tag") 2>&1 \
        | tee -a "$RUN_LOG" | grep -E 'time:|^[A-Za-z_0-9-]+/[^ ]+$' >&2
    st=${PIPESTATUS[0]}
    set -e
    if [ "$st" != 0 ]; then
        log "error: run $tag exited with status $st (see ${RUN_LOG#"$ROOT"/})"
        exit 1
    fi
}

# A0 is a warm-up only: it is not counted, so base and cand each take their minimum over ROUNDS runs
# and the A/A spread is measured over the same A1..AN runs that set the base.
A_TAGS=""
B_TAGS=""
run A0 "$BASE_EXE" "$BASE_WT"
r=1
while [ $r -le "$ROUNDS" ]; do
    run "A$r" "$BASE_EXE" "$BASE_WT"
    run "B$r" "$CAND_EXE" "$CAND_WT"
    A_TAGS="${A_TAGS:+$A_TAGS,}A$r"
    B_TAGS="${B_TAGS:+$B_TAGS,}B$r"
    r=$((r + 1))
done

rc=0
python3 -I "$ROOT/scripts/ab_report.py" report --home "$HOME_DIR" --a "$A_TAGS" --b "$B_TAGS" --out "$REPORT" \
    --title "A/B: base $BASE_REF ($B12) vs cand $CAND_REF ($C12), filter '${FILTER}', $ROUNDS round(s)$([ "$QUICK" = 1 ] && echo ', quick')" \
    || rc=$?
echo
log "report: ${REPORT#"$ROOT"/}  raw output: ${RUN_LOG#"$ROOT"/}"
exit $rc
