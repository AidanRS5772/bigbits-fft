#!/usr/bin/env bash
# Every pending x86-64 candidate in one unattended run, for the AVX2+FMA i7-8750H Linux box:
#
#   scripts/x86-candidates.sh [--quick] [--only NAME]... [--rounds N] [--list] [--dry-run]
#
# In order, each step's output kept under target/x86-candidates/<job>/:
# 1. every candidate branch through scripts/x86-gate.sh <base> <cand> '<filter>' --rounds 3: release
#    tests generic, native and +avx2 on the candidate, then the A/B bench on the filter its branch
#    report proposed. Bases are analysis-fixes (18b572f) except x86/p4 (against x86/p4-base),
#    x86/aos-recombine (against x86/aos) and x86/sweep16-skew (against x86/sweep16 and 18b572f).
#    A REGRESSION (exit 2) is recorded and the run goes on; a correctness failure (exit 1; x86-gate.sh
#    still finishes its A/B) skips the candidate's remaining comparisons;
# 2. the debb278 recheck: scripts/ab-bench.sh 34de8c6 debb278 'product_limbs|product_tables' (its
#    parent, so PERF-M3's 34de8c6 is not counted with it);
# 3. scripts/x86-cost.sh, native and then --generic, at analysis-fixes (18b572f): the
#    AVX2_FMA_COST table lands in target/x86-cost-table.rs (native) and
#    target/x86-cost-table-generic.rs, with `cost_sweep compare` of the two.
# target/x86-candidates-report.md starts with a summary table (correctness, A/B verdict counts, top
# three movers per comparison) followed by every report in full; it is rewritten after each job, so
# an interrupted run still leaves one. target/x86-candidates.tar.gz packs the report and the
# per-job directory (console logs included): send either back.
#
#   --quick      passes --quick to ab-bench.sh (short criterion runs) and x86-cost.sh (smoke tests)
#   --only NAME  run only this job or candidate (repeatable; see --list). Results of jobs run
#                earlier stay in the report, marked with their date
#   --rounds N   ABAB rounds per A/B (default 3)
#   --list       print the jobs with their refs and estimates, then exit
#   --dry-run    print what would run, then exit
#   PIN="taskset -c 2" and COOLDOWN are passed through to x86-gate.sh, ab-bench.sh and x86-cost.sh;
#   X86_TOOLS=DIR runs the helper scripts of the checkout DIR instead (see below).
#
# Candidates are pinned by commit hash (the branch names label them), so the run works from any
# checkout holding those commits, e.g. a clone of target/bigbits-fft-x86.bundle, and the script
# can be copied into any checkout: it runs the helper scripts (lib.sh, x86-gate.sh, ab-bench.sh,
# ab_report.py) of this checkout when they match analysis-fixes (18b572f) and otherwise from a
# detached worktree of 18b572f at target/x86-candidates-tools. With no Cargo.lock it generates one
# first, so every ref builds against the same dependencies.
# Fix the CPU frequency first, as x86-gate.sh says:
#   echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
#   sudo cpupower frequency-set -g performance      (if available)
# Takes about 11 hours in full (about 6 with --quick); the estimate is printed up front.
# Needs about 10 GB free under target/ (one bench build per ref, three test builds).
# Exit status: 0 all ok, 2 if any comparison found a REGRESSION, 1 on a correctness failure or any
# error. Bash 3.2 compatible.
set -euo pipefail

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)

# The commit whose helper scripts run everything (and whose x86-cost.sh measures the table).
TOOLS_SHA=18b572f0510bdb853a61268c56cbd456c591ca88
BASE_SHA=18b572f0510bdb853a61268c56cbd456c591ca88
HELPERS="scripts/lib.sh scripts/ab-bench.sh scripts/ab_report.py scripts/x86-gate.sh"

ALL_JOBS="u9b r1b p4 sweep16 sweep16-skew sweep16-skew-total pass9 aos aos-recombine debb278 cost"

# job_def JOB: sets J_KIND (gate, ab, cost), J_CAND (the candidate name --only also matches),
# J_BASE/J_BASE_SHA, J_REF/J_SHA, J_IDS (benchmark IDs the filter selects), J_FILTER and J_EXPECT.
job_def() {
    J_KIND=gate
    J_BASE=analysis-fixes
    J_BASE_SHA=$BASE_SHA
    J_CAND=$1
    J_FILTER=""
    J_IDS=0
    case $1 in
        u9b)
            J_REF=x86/u9b J_SHA=63efa4d6af9f69d6d01bff017e7f3c955c8e1244 J_IDS=41
            J_FILTER='complex_fwd_bwd/bigbits-fft/(1024|4096|4608|9216|12288|20480|25600|27648|28672|36864|65536|262144)$|complex_convolution/bigbits-fft(-linear)?/(4096|12288|65536)$|product_limbs/(mul|sqr)/(128|500|1024|1025|1500|2049|4096|4097|6000|6401|8192|10753)$'
            J_EXPECT='AVX2 odd passes with a const INV (pass_odd_fast) and single_layer_fast on avx2_cmul_aos. Should move: complex_fwd_bwd 4608-36864, convolution linear 12288, product 1025/2049/4097/6401/10753 (odd parts) and 128/500/1500/6000 (odd-log2 cores). Controls: complex 1024/4096/65536/262144, convolution 4096/65536, product 1024/4096/8192 (sizes inferred, not planned).'
            ;;
        r1b)
            J_REF=x86/r1b J_SHA=8c1eb056f73cb0b07db905ea58dddf7e6f8162e8 J_IDS=45
            J_FILTER='product_limbs/(mul|sqr)/(128|256|500|1024|1025|1500|2048|2049|4096|4097|6000|8192)$|product_lopsided/mul/(64x512|100x800|256x2048|1000x8000|1000x2000|22x139|3000x5000)$|complex_fwd_bwd/bigbits-fft/(1024|4096|4608|65536)$|limb/(product_mul|product_middle|middle|mul_add_4)/(1024|4096)$|mt_cached_product_6t/mul/(128|256)$'
            J_EXPECT='AVX2+FMA TOP_RADIX8 on (top_pass_8_fast on 128/512/2048/8192-point cores). Should move: product 128/500/1025/1500/2048/4097/6000, lopsided 64x512/100x800/256x2048/1000x8000/1000x2000, limb product_middle/middle/mul_add_4 at 1024 (and 4096 where listed), complex 4608, mt 128. Controls: product 256/1024/2049/4096/8192, lopsided 22x139/3000x5000, limb product_mul, complex 1024/4096/65536, mt 256.'
            ;;
        p4)
            J_BASE=x86/p4-base J_BASE_SHA=13f9184147d8c7944b859c3bb5d80fa58564ff34
            J_REF=x86/p4 J_SHA=7732a591ddcf4de50b29ae3686d4d6d97de0eb1f J_IDS=48
            J_FILTER='^(product_lent|spectrum_lent)/|^product_limbs/(mul|sqr)/(128|1024|4096|15809)$|^complex_fwd_bwd/bigbits-fft/(1024|65536)$|^limb/mul/1024$|^product_lopsided/'
            J_EXPECT='Lent data buffers skewed half a page from their tables (Product::SCRATCH_EXTRA 7 -> 511, approved only on an x86 win). Should move: product_lent/*, spectrum_lent/* (conv_cyclic only partly). Controls: product_limbs 128/1024/4096/15809, complex 1024/65536, limb/mul/1024, product_lopsided/*.'
            ;;
        sweep16)
            J_REF=x86/sweep16 J_SHA=b355af5d0677a04c60acc535f61a93adae5b6d95 J_IDS=38
            J_FILTER='product_limbs/(mul|sqr)/(1024|2048|4096|4097|6000|6401|8192|10753|15809)$|product_lopsided/mul/(3000x5000|1000x15000|1000x8000|2048x16384)$|complex_fwd_bwd/bigbits-fft/(4096|12288|36864|65536|262144)$|complex_convolution/bigbits-fft(-linear)?/(16384|65536)$|spectrum/.*/16384$|limb/(mul|product_middle)/4096$'
            J_EXPECT='AVX2 SWEEP_16 on (radix-16 sweeps on power-of-two cores from 2^14 points). Should move: product 4096/8192/15809, lopsided 3000x5000/1000x15000, complex 65536/262144, convolution 16384/65536 (linear 65536), spectrum/*/16384, limb/mul/4096. Controls: product 1024/2048/4097/6000/6401/10753, complex 4096/12288/36864, limb/product_middle/4096, lopsided 1000x8000/2048x16384.'
            ;;
        sweep16-skew | sweep16-skew-total)
            J_CAND=sweep16-skew
            J_REF=x86/sweep16-skew J_SHA=c7ec9be1c6dd546ae3eea3af259216775912f100 J_IDS=38
            J_FILTER='product_limbs/(mul|sqr)/(1024|2048|4096|4097|6000|6401|8192|10753|15809)$|product_lopsided/mul/(3000x5000|1000x15000|1000x8000|2048x16384)$|complex_fwd_bwd/bigbits-fft/(4096|12288|36864|65536|262144)$|complex_convolution/bigbits-fft(-linear)?/(16384|65536)$|spectrum/.*/16384$|limb/(mul|product_middle)/4096$'
            if [ "$1" = sweep16-skew ]; then
                J_BASE=x86/sweep16 J_BASE_SHA=b355af5d0677a04c60acc535f61a93adae5b6d95
                J_EXPECT='SweepBuf rows padded one line (17 KiB buffer), against x86/sweep16: isolates the padding. Same movers and controls as sweep16.'
            else
                J_EXPECT='SWEEP_16 with the padded SweepBuf, against analysis-fixes: the two commits together. Same movers and controls as sweep16.'
            fi
            ;;
        pass9)
            J_REF=x86/pass9 J_SHA=d6d4bd38fe3e45cb00ed5517cb7506044392b1fe J_IDS=25
            J_FILTER='complex_fwd_bwd/bigbits-fft/(4608|9216|27648|36864|12288|4096|65536)$|product_limbs/(mul|sqr)/(1025|2049|4097|6401|10753|1024|2048|4096|8192)$'
            J_EXPECT='AVX2 fused radix-9 pass_9_fast on (AVX2_PASS9). Should move: complex 4608/9216/27648/36864, product 1025/2049/4097/6401/10753. Controls: complex 12288/4096/65536, product 1024/2048/4096/8192.'
            ;;
        aos)
            J_REF=x86/aos J_SHA=087da45a84e1d0334f1a7e29df96b53a4fe577fb J_IDS=27
            J_FILTER='complex_convolution|product_limbs/sqr'
            J_EXPECT='AVX2+FMA cmul_scale_fast Convolution pointwise kernel. Should move: complex_convolution/bigbits-fft{,-linear}/*. Controls: complex_convolution/rustfft/*, product_limbs/sqr/*.'
            ;;
        aos-recombine)
            J_BASE=x86/aos J_BASE_SHA=087da45a84e1d0334f1a7e29df96b53a4fe577fb
            J_REF=x86/aos-recombine J_SHA=c7b05643d02951a3e85747605df73a25e8b92671 J_IDS=58
            J_FILTER='product_limbs|product_lopsided|limb/product_mul|complex_convolution'
            J_EXPECT='AVX2+FMA recombine_fast for plain products, against x86/aos. Should move (expected slower): product_limbs/mul/*, product_lopsided/mul/*, limb/product_mul/*. Controls: product_limbs/sqr/*, complex_convolution/*.'
            ;;
        debb278)
            J_KIND=ab
            J_BASE=x86/debb-base J_BASE_SHA=34de8c64d78741494d17a35623a9eebc030e3326
            J_REF=x86/debb J_SHA=debb278c9be90eb9cd0eb298f47a5c1425cb684c J_IDS=15
            J_FILTER='product_limbs|product_tables'
            J_EXPECT='Recheck of debb278 (AVX2 product carry chain fed from stores, not lane extracts) against its parent 34de8c6 (PERF-M3, not included): A/B only. Keep debb278 if neutral or better; if it regresses, revert its AVX2 scale_and_accumulate_4 hunk.'
            ;;
        cost)
            J_KIND=cost
            J_BASE=analysis-fixes J_BASE_SHA=$BASE_SHA
            J_REF=analysis-fixes J_SHA=$TOOLS_SHA
            J_EXPECT='scripts/x86-cost.sh native, then --generic, at analysis-fixes: the measured AVX2_FMA_COST table for bound.rs, the chunk-model check, and the two builds compared.'
            ;;
        *) return 1 ;;
    esac
}

usage() { sed -n '2,44p' "$0" >&2; exit "${1:-64}"; }

QUICK=0
DRY=0
LIST=0
ROUNDS=3
ONLY=""
while [ $# -gt 0 ]; do
    case $1 in
        --quick) QUICK=1 ;;
        --dry-run) DRY=1 ;;
        --list) LIST=1 ;;
        --only) [ $# -ge 2 ] || usage; ONLY="$ONLY $2"; shift ;;
        --only=*) ONLY="$ONLY ${1#--only=}" ;;
        --rounds) [ $# -ge 2 ] || usage; ROUNDS=$2; shift ;;
        --rounds=*) ROUNDS=${1#--rounds=} ;;
        -h | --help) usage 0 ;;
        *) echo "x86-candidates.sh: unknown argument '$1'" >&2; usage ;;
    esac
    shift
done
case $ROUNDS in '' | *[!0-9]*) echo "x86-candidates.sh: --rounds needs a number" >&2; exit 64 ;; esac
[ "$ROUNDS" -ge 1 ] || { echo "x86-candidates.sh: --rounds must be >= 1" >&2; exit 64; }

# Selected jobs, in run order.
for name in $ONLY; do
    found=0
    for job in $ALL_JOBS; do
        job_def "$job"
        if [ "$job" = "$name" ] || [ "$J_CAND" = "$name" ]; then found=1; fi
    done
    [ "$found" = 1 ] || { echo "x86-candidates.sh: no job or candidate '$name' (jobs: $ALL_JOBS)" >&2; exit 64; }
done
JOBS=""
for job in $ALL_JOBS; do
    job_def "$job"
    if [ -z "$ONLY" ]; then
        JOBS="$JOBS $job"
    else
        for name in $ONLY; do
            if [ "$job" = "$name" ] || [ "$J_CAND" = "$name" ]; then JOBS="$JOBS $job"; break; fi
        done
    fi
done

# ---- Time estimate ------------------------------------------------------------------------------
COOLDOWN=${COOLDOWN:-20}
export COOLDOWN
if [ "$QUICK" = 1 ]; then SEC_PER_ID=5 COST_SECS=240; else SEC_PER_ID=11 COST_SECS=1500; fi
TEST_SECS=480   # x86-gate.sh's three `cargo test --release` builds and runs
BUILD_SECS=180  # one bench build (thin LTO, one codegen unit) per new ref
RUNS=$((1 + 2 * ROUNDS))
BUILT=" "
# est_job JOB: prints the job's estimated seconds (counting a bench build only for a ref not yet
# built by an earlier selected job; call in run order).
est_job() {
    local secs=0 sha
    job_def "$1"
    case $J_KIND in
        cost) secs=$((2 * COST_SECS)) ;;
        *)
            [ "$J_KIND" = gate ] && secs=$TEST_SECS
            secs=$((secs + RUNS * (J_IDS * SEC_PER_ID + COOLDOWN)))
            for sha in "$J_BASE_SHA" "$J_SHA"; do
                case $BUILT in *" $sha "*) ;; *) secs=$((secs + BUILD_SECS)); BUILT="$BUILT$sha " ;; esac
            done
            ;;
    esac
    echo "$secs"
}
hm() { local m=$(((${1:-0} + 59) / 60)); printf '%dh%02dm' $((m / 60)) $((m % 60)); }
at_time() { date -d "@$1" '+%a %H:%M' 2>/dev/null || date -r "$1" '+%a %H:%M'; }

TOTAL=0
EST_LINES=""
for job in $JOBS; do
    s=$(est_job "$job")
    job_def "$job"   # est_job ran in a subshell: record its builds here too
    for sha in "$J_BASE_SHA" "$J_SHA"; do
        case $BUILT in *" $sha "*) ;; *) BUILT="$BUILT$sha " ;; esac
    done
    TOTAL=$((TOTAL + s))
    if [ "$J_KIND" = cost ]; then
        EST_LINES="$EST_LINES$(printf '  %-19s ~%-7s x86-cost.sh native + --generic at %s' "$job" "$(hm "$s")" "${J_SHA:0:7}")
"
    else
        EST_LINES="$EST_LINES$(printf '  %-19s ~%-7s %s (%s) -> %s (%s), %d IDs' "$job" "$(hm "$s")" "$J_BASE" "${J_BASE_SHA:0:7}" "$J_REF" "${J_SHA:0:7}" "$J_IDS")
"
    fi
done

{
    echo "x86-candidates: jobs:$JOBS"
    printf '%s' "$EST_LINES"
    echo "estimated total: ~$(hm "$TOTAL") (rounds $ROUNDS, quick $QUICK, cooldown ${COOLDOWN}s; ~${SEC_PER_ID}s per benchmark ID per run)"
    [ "$LIST" = 1 ] || echo "expected to finish around $(at_time $(($(date +%s) + TOTAL)))"
} >&2
[ "$LIST" = 1 ] && exit 0

# ---- Helpers and refs ---------------------------------------------------------------------------
say() { printf '%s\n' "[$(date '+%H:%M:%S')] x86-candidates: $*" >&2; }

MISSING=""
for job in $JOBS; do
    job_def "$job"
    for sha in "$J_BASE_SHA" "$J_SHA"; do
        git -C "$REPO" cat-file -e "$sha^{commit}" 2>/dev/null || MISSING="$MISSING ${sha:0:12}($job)"
    done
done
git -C "$REPO" cat-file -e "$TOOLS_SHA^{commit}" 2>/dev/null || MISSING="$MISSING ${TOOLS_SHA:0:12}(tools)"
if [ -n "$MISSING" ]; then
    say "error: commits missing from this repository:$MISSING"
    say "fetch them first, e.g. git fetch <path>/bigbits-fft-x86.bundle '+refs/heads/*:refs/remotes/bundle/*' 'refs/tags/*:refs/tags/*'"
    exit 1
fi

# The helper scripts this checkout has, if they are analysis-fixes' own; otherwise a detached
# worktree of it (a copy of this script in an older checkout, or one with edited helpers).
TOOLS=${X86_TOOLS:-$REPO}
[ -n "${X86_TOOLS:-}" ] || for f in $HELPERS; do
    if [ ! -f "$REPO/$f" ] || ! git -C "$REPO" diff --quiet "$TOOLS_SHA" -- "$f" 2>/dev/null; then
        TOOLS="$REPO/target/x86-candidates-tools"
        break
    fi
done
if [ -z "${X86_TOOLS:-}" ] && [ "$TOOLS" != "$REPO" ]; then
    if [ ! -f "$TOOLS/.git" ] || [ "$(git -C "$TOOLS" rev-parse HEAD 2>/dev/null || true)" != "$TOOLS_SHA" ]; then
        say "this checkout's helper scripts differ from ${TOOLS_SHA:0:12}: running them from a worktree of it"
        if [ "$DRY" = 0 ]; then
            git -C "$REPO" worktree remove --force "$TOOLS" >/dev/null 2>&1 || rm -rf "$TOOLS"
            git -C "$REPO" worktree prune
            mkdir -p "$REPO/target"
            git -C "$REPO" worktree add --detach "$TOOLS" "$TOOLS_SHA" >&2
        fi
    fi
    if [ "$DRY" = 0 ] && [ ! -f "$TOOLS/Cargo.lock" ] && [ -f "$REPO/Cargo.lock" ]; then
        cp "$REPO/Cargo.lock" "$TOOLS/Cargo.lock"
    fi
fi
say "helper scripts: ${TOOLS#"$REPO"/}"
if [ "$DRY" = 0 ] || [ -f "$TOOLS/scripts/lib.sh" ]; then
    # shellcheck source=scripts/lib.sh
    . "$TOOLS/scripts/lib.sh"
fi

OUTDIR="$REPO/target/x86-candidates"
REPORT="$REPO/target/x86-candidates-report.md"
TARBALL="$REPO/target/x86-candidates.tar.gz"
PIN=${PIN:-}
export PIN
QUICK_ARGS=()
[ "$QUICK" = 1 ] && QUICK_ARGS=(--quick)

if [ "$DRY" = 1 ]; then
    for job in $JOBS; do
        job_def "$job"
        case $J_KIND in
            gate) echo "$TOOLS/scripts/x86-gate.sh $J_BASE_SHA $J_SHA '$J_FILTER' --rounds $ROUNDS ${QUICK_ARGS[*]-}" ;;
            ab) echo "$TOOLS/scripts/ab-bench.sh $J_BASE_SHA $J_SHA '$J_FILTER' --rounds $ROUNDS ${QUICK_ARGS[*]-}" ;;
            cost)
                echo "<worktree of ${J_SHA:0:12}>/scripts/x86-cost.sh ${QUICK_ARGS[*]-}"
                echo "<worktree of ${J_SHA:0:12}>/scripts/x86-cost.sh --generic ${QUICK_ARGS[*]-}"
                ;;
        esac
    done
    exit 0
fi

trap 'exit 130' INT TERM HUP
mkdir -p "$OUTDIR"
if [ -z "$ONLY" ]; then rm -rf "${OUTDIR:?}"/*; fi
if [ ! -f "$TOOLS/Cargo.lock" ] && ! git -C "$TOOLS" ls-files --error-unmatch Cargo.lock >/dev/null 2>&1; then
    say "no Cargo.lock: generating one so every ref builds against the same dependencies"
    (cd "$TOOLS" && cargo generate-lockfile)
fi
[ "$(uname -m)" = x86_64 ] || say "warning: not an x86-64 machine ($(uname -m)); these candidates are for x86-64 AVX2+FMA"

read_sys() { cat "$1" 2>/dev/null || echo n/a; }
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
NO_TURBO=$(read_sys /sys/devices/system/cpu/intel_pstate/no_turbo)
BOOST=$(read_sys /sys/devices/system/cpu/cpufreq/boost)
GOVERNOR=$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
if [ "$NO_TURBO" = 0 ] || [ "$BOOST" = 1 ]; then say "warning: turbo is ON; A/B results will be noisier"; fi
if [ -z "$PIN" ] && command -v taskset >/dev/null 2>&1; then say "warning: taskset is available but PIN is unset"; fi
START=$(date +%s)
RUN_HEAD="- date: $(date '+%Y-%m-%d %H:%M:%S %z'); host: $(uname -srm); cpu: $(cpu_model); flags: $(cpu_flags)
- no_turbo: $NO_TURBO, boost: $BOOST, governor: $GOVERNOR, PIN: '$PIN', cooldown: ${COOLDOWN}s
- $(rustc -V 2>/dev/null || echo 'rustc ?'); script at $(git -C "$REPO" rev-parse --short=12 HEAD); helpers from ${TOOLS_SHA:0:12} ($([ "$TOOLS" = "$REPO" ] && echo 'this checkout' || echo "${TOOLS#"$REPO"/}"))
- options: rounds $ROUNDS, quick $QUICK, only '${ONLY# }'; estimate ~$(hm "$TOTAL")"

# ---- Results ------------------------------------------------------------------------------------
# Each job's directory holds `result` (key=value lines), its reports and console logs.
put() { printf '%s=%s\n' "$2" "$3" >>"$1/result"; }
get() { sed -n "s/^$2=//p" "$1/result" 2>/dev/null | tail -n 1; }

# correctness_of REPORT: "PASS (generic, native, avx2)", "FAIL: native (SIGILL)" or "-".
correctness_of() {
    local lines
    lines=$(grep -E '^### (generic|native|avx2): ' "$1" 2>/dev/null || true)
    [ -n "$lines" ] || { echo "-"; return; }
    if printf '%s\n' "$lines" | grep -q ': FAIL'; then
        echo "FAIL: $(printf '%s\n' "$lines" | grep ': FAIL' | sed -E 's/^### ([a-z0-9]+): FAIL( \(SIGILL\))?.*/\1\2/' | tr '\n' ',' | sed 's/,$//;s/,/, /g')"
    else
        echo "PASS ($(printf '%s\n' "$lines" | sed -E 's/^### ([a-z0-9]+): .*/\1/' | tr '\n' ',' | sed 's/,$//;s/,/, /g'))"
    fi
}

# counts_of AB_REPORT: "I 3 / N 20 / R 1" (plus missing) from ab_report.py's Summary line.
counts_of() {
    local s i n r m
    s=$(grep '^Summary: ' "$1" 2>/dev/null | tail -n 1 || true)
    [ -n "$s" ] || { echo "-"; return; }
    i=$(printf '%s' "$s" | sed -n 's/.*IMPROVEMENT \([0-9]*\).*/\1/p')
    n=$(printf '%s' "$s" | sed -n 's/.*NEUTRAL \([0-9]*\).*/\1/p')
    r=$(printf '%s' "$s" | sed -n 's/.*REGRESSION \([0-9]*\).*/\1/p')
    m=$(printf '%s' "$s" | grep -o 'MISSING-[A-Z]* [0-9]*' | tr '\n' ' ' | sed 's/ $//' || true)
    printf 'I %s / N %s / R %s%s\n' "${i:-0}" "${n:-0}" "${r:-0}" "${m:+ / $m}"
}

# verdict_of COUNTS
verdict_of() {
    case $1 in
        - | "") echo "-" ;;
        *"R 0"*) case $1 in "I 0 "*) echo NEUTRAL ;; *) echo IMPROVEMENT ;; esac ;;
        *) echo REGRESSION ;;
    esac
}

# movers_of AB_REPORT: the three largest |change|, significant verdicts first.
movers_of() {
    local tab
    tab=$(printf '\t')
    awk -F'|' '/^\|/ && $5 ~ /%\)/ {
            id = $2; gsub(/^ +| +$/, "", id)
            p = $5; sub(/.*\(/, "", p); sub(/%\).*/, "", p)
            v = $8; gsub(/[ *]/, "", v)
            a = p; sub(/^[-+]/, "", a)
            printf "%d\t%s\t%s\t%s\t%s\n", (v == "NEUTRAL"), a, id, p, v
        }' "$1" 2>/dev/null |
        sort -t "$tab" -k1,1n -k2,2gr | head -n 3 |
        awk -F'\t' '{ printf "%s`%s` %s%% %s", (NR > 1 ? "; " : ""), $3, $4, ($5 == "NEUTRAL" ? "(n)" : $5) } END { if (NR == 0) printf "-" }'
}

# ---- Jobs ---------------------------------------------------------------------------------------
FAILED_CANDS=" "
ANY_REG=0
ANY_FAIL=0

new_job_dir() {
    local dir="$OUTDIR/$1"
    rm -rf "$dir"
    mkdir -p "$dir"
    : >"$dir/result"
    put "$dir" date "$(date '+%Y-%m-%d %H:%M')"
    put "$dir" status running
    echo "$dir"
}

run_gate() {
    local job=$1 dir rc=0 start corr counts
    dir=$(new_job_dir "$job")
    start=$(date +%s)
    rm -f "$ROOT/target/x86-gate-report.md"
    say "$job: x86-gate.sh $J_BASE (${J_BASE_SHA:0:7}) -> $J_REF (${J_SHA:0:7})"
    set +e
    "$TOOLS/scripts/x86-gate.sh" "$J_BASE_SHA" "$J_SHA" "$J_FILTER" --rounds "$ROUNDS" ${QUICK_ARGS[@]+"${QUICK_ARGS[@]}"} 2>&1 |
        tee "$dir/console.log"
    rc=${PIPESTATUS[0]}
    set -e
    [ "$rc" = 130 ] && exit 130
    if [ -f "$ROOT/target/x86-gate-report.md" ]; then cp "$ROOT/target/x86-gate-report.md" "$dir/x86-gate-report.md"; fi
    corr=$(correctness_of "$dir/x86-gate-report.md")
    counts=$(counts_of "$dir/x86-gate-report.md")
    put "$dir" exit "$rc"
    put "$dir" secs $(($(date +%s) - start))
    put "$dir" correctness "$corr"
    put "$dir" counts "$counts"
    put "$dir" movers "$(movers_of "$dir/x86-gate-report.md")"
    case $corr in
        FAIL*)
            FAILED_CANDS="$FAILED_CANDS$J_CAND "
            ANY_FAIL=1
            put "$dir" status "correctness FAILED"
            ;;
        *)
            case $rc in
                0) put "$dir" status ok ;;
                2) put "$dir" status ok; ANY_REG=1 ;;
                *) put "$dir" status "error (exit $rc)"; ANY_FAIL=1 ;;
            esac
            ;;
    esac
    say "$job: exit $rc, correctness $corr, A/B $counts"
}

run_ab() {
    local job=$1 dir rc=0 start counts
    dir=$(new_job_dir "$job")
    start=$(date +%s)
    say "$job: ab-bench.sh $J_BASE (${J_BASE_SHA:0:7}) -> $J_REF (${J_SHA:0:7})"
    set +e
    "$TOOLS/scripts/ab-bench.sh" "$J_BASE_SHA" "$J_SHA" "$J_FILTER" --rounds "$ROUNDS" ${QUICK_ARGS[@]+"${QUICK_ARGS[@]}"} \
        2> >(tee "$dir/console.log" >&2) | tee "$dir/ab-report.md"
    rc=${PIPESTATUS[0]}
    set -e
    [ "$rc" = 130 ] && exit 130
    counts=$(counts_of "$dir/ab-report.md")
    put "$dir" exit "$rc"
    put "$dir" secs $(($(date +%s) - start))
    put "$dir" correctness "n/a (A/B only)"
    put "$dir" counts "$counts"
    put "$dir" movers "$(movers_of "$dir/ab-report.md")"
    case $rc in
        0) put "$dir" status ok ;;
        2) put "$dir" status ok; ANY_REG=1 ;;
        *) put "$dir" status "error (exit $rc)"; ANY_FAIL=1 ;;
    esac
    say "$job: exit $rc, A/B $counts"
}

# cost_line FILE: "N moves kept; sweeps agree ..." for the summary.
cost_line() {
    local moves agree warn
    [ -s "$1" ] || { echo "no table"; return; }
    moves=$(awk '/^\/\/ Moves/ { on = 1; next } on && /^\/\/   / { n++; next } { on = 0 } END { print n + 0 }' "$1")
    agree=$(grep -o 'sweeps agree within [^.]*\.[0-9]*% (median) and [0-9.]*% (worst)' "$1" | head -n 1 || true)
    warn=$(grep -c 'WARNING' "$1" || true)
    printf '%s move line(s)%s%s' "$moves" "${agree:+; $agree}" "$([ "${warn:-0}" -gt 0 ] && echo "; $warn WARNING line(s)")"
}

run_cost() {
    local job=$1 dir wt rc mode start args st=ok summary=""
    dir=$(new_job_dir "$job")
    start=$(date +%s)
    wt=$(ensure_worktree "$J_SHA") || wt=""
    if [ -z "$wt" ] || [ ! -x "$wt/scripts/x86-cost.sh" ]; then
        put "$dir" status "error (no worktree with scripts/x86-cost.sh at ${J_SHA:0:12})"
        ANY_FAIL=1
        return 0
    fi
    for mode in native generic; do
        args=()
        [ "$mode" = generic ] && args+=(--generic)
        [ "$QUICK" = 1 ] && args+=(--quick)
        rm -f "$wt/target/x86-cost-table.rs"
        say "$job: x86-cost.sh${args[*]+ ${args[*]}} at ${J_SHA:0:12}"
        set +e
        "$wt/scripts/x86-cost.sh" ${args[@]+"${args[@]}"} 2>&1 | tee "$dir/console-$mode.log"
        rc=${PIPESTATUS[0]}
        set -e
        [ "$rc" = 130 ] && exit 130
        put "$dir" "exit_$mode" "$rc"
        if [ "$rc" = 0 ] && [ -f "$wt/target/x86-cost-table.rs" ]; then
            cp "$wt/target/x86-cost-table.rs" "$dir/x86-cost-table-$mode.rs"
            summary="$summary${summary:+; }$mode: $(cost_line "$dir/x86-cost-table-$mode.rs")"
        else
            summary="$summary${summary:+; }$mode: FAILED (exit $rc)"
            st="error"
            ANY_FAIL=1
        fi
    done
    if [ -f "$dir/x86-cost-table-native.rs" ]; then cp "$dir/x86-cost-table-native.rs" "$REPO/target/x86-cost-table.rs"; fi
    if [ -f "$dir/x86-cost-table-generic.rs" ]; then cp "$dir/x86-cost-table-generic.rs" "$REPO/target/x86-cost-table-generic.rs"; fi
    if [ -f "$wt/target/x86-cost/table.rs" ] && [ -f "$wt/target/x86-cost-generic/table.rs" ] && [ "$st" = ok ]; then
        "$wt/target/x86-cost/release/examples/cost_sweep" compare "$wt/target/x86-cost/table.rs" \
            "$wt/target/x86-cost-generic/table.rs" >"$dir/compare.txt" 2>&1 || echo "(compare failed)" >>"$dir/compare.txt"
    fi
    put "$dir" secs $(($(date +%s) - start))
    put "$dir" summary "$summary"
    put "$dir" status "$st"
    say "$job: $summary"
}

# ---- Report -------------------------------------------------------------------------------------
# selected JOB: whether this run runs it.
selected() { case " $JOBS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
# console_tail FILE: the end of a log, for a job that left no report.
console_tail() {
    [ -s "$1" ] || return 0
    echo '```'
    tail -n 40 "$1" || true
    echo '```'
}
# demote FILE: prints it with every markdown heading two levels lower.
demote() { sed 's/^#/###/' "$1"; }

write_report() {
    local job dir st elapsed
    elapsed=$(($(date +%s) - START))
    {
        echo "# x86-64 candidates"
        echo
        printf '%s\n' "$RUN_HEAD"
        echo "- elapsed: $(hm "$elapsed")"
        echo
        echo "## Summary"
        echo
        echo "| job | base -> candidate | correctness | A/B verdict | I / N / R | top 3 movers | status |"
        echo "|---|---|---|---|---|---|---|"
        for job in $ALL_JOBS; do
            dir="$OUTDIR/$job"
            job_def "$job"
            [ "$J_KIND" = cost ] && continue
            if [ ! -f "$dir/result" ]; then
                selected "$job" || continue
                st=pending
                printf '| %s | %s -> %s (%s) | | | | | %s |\n' "$job" "$J_BASE" "$J_REF" "${J_SHA:0:7}" "$st"
                continue
            fi
            printf '| %s | %s -> %s (%s) | %s | %s | %s | %s | %s%s |\n' "$job" "$J_BASE" "$J_REF" "${J_SHA:0:7}" \
                "$(get "$dir" correctness)" "$(verdict_of "$(get "$dir" counts)")" "$(get "$dir" counts)" \
                "$(get "$dir" movers)" "$(get "$dir" status)" \
                "$(selected "$job" || echo ", from $(get "$dir" date)")"
        done
        echo
        echo "I / N / R: IMPROVEMENT / NEUTRAL / REGRESSION counts (ab_report.py: threshold max(2%, 3 x the A/A spread)). Movers: the largest |change|, significant ones first; (n) = within the threshold."
        echo
        if [ -f "$OUTDIR/cost/result" ]; then
            echo "Cost table (x86-cost.sh at ${TOOLS_SHA:0:7}): $(get "$OUTDIR/cost" status); $(get "$OUTDIR/cost" summary)"
        else
            if selected cost; then echo "Cost table: pending"; else echo "Cost table: not run"; fi
        fi
        echo
        for job in $ALL_JOBS; do
            dir="$OUTDIR/$job"
            [ -f "$dir/result" ] || continue
            job_def "$job"
            if [ "$J_KIND" = cost ]; then
                echo "## $job: x86-cost.sh at $J_REF (${J_SHA:0:12})"
            else
                echo "## $job: $J_BASE (${J_BASE_SHA:0:12}) -> $J_REF (${J_SHA:0:12})"
            fi
            echo
            echo "$J_EXPECT"
            echo
            [ -n "$J_FILTER" ] && { echo "Filter: \`$J_FILTER\`"; echo; }
            if [ -z "$(get "$dir" secs)" ]; then
                echo "Status: $(get "$dir" status); run $(get "$dir" date)"
            elif [ "$J_KIND" = cost ]; then
                echo "Status: $(get "$dir" status); exit native $(get "$dir" exit_native), generic $(get "$dir" exit_generic); $(hm "$(get "$dir" secs)"); run $(get "$dir" date)"
            else
                echo "Status: $(get "$dir" status); exit $(get "$dir" exit); $(hm "$(get "$dir" secs)"); run $(get "$dir" date)"
            fi
            echo
            case $J_KIND in
                gate)
                    if [ -f "$dir/x86-gate-report.md" ]; then demote "$dir/x86-gate-report.md"; else
                        console_tail "$dir/console.log"
                    fi
                    ;;
                ab)
                    if [ -s "$dir/ab-report.md" ]; then demote "$dir/ab-report.md"; else
                        console_tail "$dir/console.log"
                    fi
                    ;;
                cost)
                    local mode
                    for mode in native generic; do
                        echo "### $mode build"
                        echo
                        if [ -f "$dir/x86-cost-table-$mode.rs" ]; then
                            echo '```rust'; cat "$dir/x86-cost-table-$mode.rs"; echo '```'
                        else
                            console_tail "$dir/console-$mode.log"
                        fi
                        echo
                    done
                    if [ -f "$dir/compare.txt" ]; then
                        echo "### cost_sweep compare native generic"
                        echo
                        echo '```'; cat "$dir/compare.txt"; echo '```'
                    fi
                    ;;
            esac
            echo
        done
    } >"$REPORT.tmp"
    mv "$REPORT.tmp" "$REPORT"
    (cd "$REPO/target" && tar -czf "$TARBALL.tmp" "$(basename "$REPORT")" x86-candidates) && mv "$TARBALL.tmp" "$TARBALL" || true
}

for job in $JOBS; do
    job_def "$job"
    case $FAILED_CANDS in
        *" $J_CAND "*)
            dir=$(new_job_dir "$job")
            put "$dir" status "skipped: $J_CAND failed correctness"
            say "$job: skipped ($J_CAND failed correctness)"
            write_report
            continue
            ;;
    esac
    case $J_KIND in
        gate) run_gate "$job" ;;
        ab) run_ab "$job" ;;
        cost) run_cost "$job" ;;
    esac
    write_report
done

write_report
say "report: ${REPORT#"$REPO"/} (and ${TARBALL#"$REPO"/}); total $(hm $(($(date +%s) - START))) against ~$(hm "$TOTAL") estimated"
if [ "$ANY_FAIL" = 1 ]; then exit 1; fi
if [ "$ANY_REG" = 1 ]; then exit 2; fi
exit 0
