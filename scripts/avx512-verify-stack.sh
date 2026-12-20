#!/usr/bin/env bash
# Independent verification harness for the AVX-512 optimization stack (`avx512-base` .. `avx512-O11b`).
#
#   ./scripts/avx512-verify-stack.sh [options]
#
# Modes:
#   --mode=incremental       (default) Walk `avx512-base -> avx512-O1 -> ... -> avx512-O11b` in a
#                            temporary git worktree, running targeted tests + interleaved Criterion
#                            A/B (`avx512-O{k}` vs `avx512-O{k-1}`) for each optimization, plus a
#                            final cumulative summary vs `avx512-base` and AVX2+FMA.
#   --mode=ablation          Start from `--tip` (default: `avx512-O11a`) in a temporary worktree and
#                            disable ONE optimization at a time (`without-O{k}` vs `--tip`) to measure
#                            each optimization's post-Amdahl marginal effect with all others active.
#   --tests-only             Run `cargo test --release` across every selected tag (no benchmarks).
#   --check-only             Verify compilation (`cargo check`) of every selected tag or ablation
#                            without executing AVX-512 binaries (works offline on non-AVX-512 hosts).
#   --resweep-o6             Run `examples/cost_sweep -- table` and `chunks` at `--tip` to refresh
#                            the post-O1..O10 `AVX512_COST` table on AVX-512 hardware.
#
# Options:
#   --only LIST              Comma-separated optimization IDs (subset of:
#                            O1,O2,O3,O4,O5,O6,O7,O8,O9,O10,O11a,O11b).
#   --tip REF                Tip ref for `--mode=ablation` or `--resweep-o6` (default: avx512-O11a).
#   --build MODE             Build profile for O1..O10 & O11b: native | avx512f | generic
#                            (default: native; O11a always benchmarks generic + native-vs-avx512f).
#   --rounds N               Interleaved A/B rounds after A0 warm-up (default: 2 => A0,A1,B1,A2,B2).
#   --full-tests             Run full `cargo test --release` per step instead of targeted tests.
#   --skip-tests             Skip unit tests during benchmark runs (benchmarks only).
#   --full-criterion         Use Criterion 3s warm-up / 5s measurement instead of 1s / 3s.
#   --out DIR                Output directory (default: target/avx512-verify-<YYYYMMDD-HHMMSS>).
#   --dry-run                Print the verification plan without building or running anything.
#   --allow-no-avx512        Allow running on hosts without avx512f (intended for --check-only / --dry-run).
#   -h, --help               Show this help.
#
# Environment:
#   PIN="taskset -c 2"       Optional CPU pinning prefix for single-threaded benchmark runs.
#
# Safety:
#   All checkouts and ablations run in a disposable `git worktree` (or local `git clone` fallback
#   when `.git` is read-only) that is removed automatically on exit. Your working tree is never touched.
set -euo pipefail

# shellcheck source=scripts/lib.sh
. "$(dirname "$0")/lib.sh"

usage() { sed -n '2,40p' "$0" >&2; exit 0; }

MODE="incremental"
ONLY_CSV=""
TIP="avx512-O11a"
BUILD_MODE="native"
ROUNDS=2
FULL_TESTS=0
SKIP_TESTS=0
TESTS_ONLY=0
CHECK_ONLY=0
RESWEEP_O6=0
FULL_CRITERION=0
DRY_RUN=0
ALLOW_NO_AVX512=0
OUT=""

while [ $# -gt 0 ]; do
    case "$1" in
        --mode=*) MODE=${1#--mode=} ;;
        --mode) MODE=$2; shift ;;
        --only=*) ONLY_CSV=${1#--only=} ;;
        --only) ONLY_CSV=$2; shift ;;
        --tip=*) TIP=${1#--tip=} ;;
        --tip) TIP=$2; shift ;;
        --build=*) BUILD_MODE=${1#--build=} ;;
        --build) BUILD_MODE=$2; shift ;;
        --rounds=*) ROUNDS=${1#--rounds=} ;;
        --rounds) ROUNDS=$2; shift ;;
        --tests-only) TESTS_ONLY=1 ;;
        --check-only) CHECK_ONLY=1 ;;
        --resweep-o6) RESWEEP_O6=1 ;;
        --full-tests) FULL_TESTS=1 ;;
        --skip-tests) SKIP_TESTS=1 ;;
        --full-criterion) FULL_CRITERION=1 ;;
        --dry-run) DRY_RUN=1 ;;
        --allow-no-avx512) ALLOW_NO_AVX512=1 ;;
        --out=*) OUT=${1#--out=} ;;
        --out) OUT=$2; shift ;;
        -h | --help) usage ;;
        *) echo "avx512-verify-stack.sh: unknown option '$1'" >&2; usage ;;
    esac
    shift
done

case "$MODE" in
    incremental | ablation) ;;
    *) echo "avx512-verify-stack.sh: invalid --mode '$MODE' (expected incremental or ablation)" >&2; exit 1 ;;
esac
case "$BUILD_MODE" in
    native | avx512f | generic) ;;
    *) echo "avx512-verify-stack.sh: invalid --build '$BUILD_MODE' (expected native, avx512f, or generic)" >&2; exit 1 ;;
esac

if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
fi

ALL_OPTS="O1 O2 O3 O4 O5 O6 O7 O8 O9 O10 O11a O11b"
SELECTED_OPTS=""
if [ -z "$ONLY_CSV" ]; then
    SELECTED_OPTS="$ALL_OPTS"
else
    for tok in $(printf '%s' "$ONLY_CSV" | tr ',' ' '); do
        case " $ALL_OPTS " in
            *" $tok "*) SELECTED_OPTS="$SELECTED_OPTS $tok" ;;
            *) echo "avx512-verify-stack.sh: unknown optimization '$tok' (valid: $ALL_OPTS)" >&2; exit 1 ;;
        esac
    done
    SELECTED_OPTS=${SELECTED_OPTS# }
fi

# Verify AVX-512 availability unless dry-run / check-only / explicitly allowed.
if [ "$DRY_RUN" = 0 ] && [ "$CHECK_ONLY" = 0 ] && [ "$ALLOW_NO_AVX512" = 0 ]; then
    if [ -r /proc/cpuinfo ] && ! grep -qm1 -E '\bavx512f\b' /proc/cpuinfo; then
        echo "avx512-verify-stack.sh: this CPU lacks avx512f. Run on an AVX-512 machine, or pass --check-only / --dry-run / --allow-no-avx512." >&2
        exit 1
    fi
fi

# Map each optimization to its predecessor tag, targeted tests, and targeted Criterion regex.
prev_tag_of() {
    case "$1" in
        O1) echo "avx512-base" ;;
        O2) echo "avx512-O1" ;;
        O3) echo "avx512-O2" ;;
        O4) echo "avx512-O3" ;;
        O5) echo "avx512-O4" ;;
        O6) echo "avx512-O5" ;;
        O7) echo "avx512-O6" ;;
        O8) echo "avx512-O7" ;;
        O9) echo "avx512-O8" ;;
        O10) echo "avx512-O9" ;;
        O11a) echo "avx512-O10" ;;
        O11b) echo "avx512-O11a" ;;
    esac
}

tests_of() {
    case "$1" in
        O1) echo "test_simd_scale_and_accumulate_matches_i128 test_products_match_schoolbook" ;;
        O2) echo "test_quad_fast_kernels_match_generic_bit_for_bit test_forward_and_inverse_recover_input" ;;
        O3) echo "test_quad_fast_kernels_match_generic_bit_for_bit test_forward_and_inverse_recover_input" ;;
        O4) echo "test_top_pass_8_matches_unfused_passes test_quad_fast_kernels_match_generic_bit_for_bit" ;;
        O5) echo "test_fused_outer_pairs_are_bit_identical test_forward_and_inverse_recover_input" ;;
        O6) echo "test_cost_table_follows_the_production_backend test_chunk_model_choices test_chunked_products" ;;
        O7) echo "test_loaders_match_scalar_bit_for_bit test_spectrum_i64" ;;
        O8) echo "test_recombination_stays_within_mu test_products_match_schoolbook" ;;
        O9) echo "test_simd_store_quads_match_scalar test_generators_at_eight_lanes_match_scalar test_tables_are_bit_identical_across_backends" ;;
        O10) echo "test_products_match_schoolbook" ;;
        O11a) echo "test_the_cpu_is_asked_as_std_asks test_cpu_decode_requires_avx_before_avx2_and_avx2_before_avx512 test_lane_caps_select_every_backend test_fixed_cap_lists_keep_their_backends test_cost_table_follows_the_production_backend test_simd_scale_and_accumulate_matches_i128 test_simd_store_quads_match_scalar" ;;
        O11b) echo "test_fused_pairs_keep_tables_apart test_fused_outer_pairs_are_bit_identical" ;;
    esac
}

bench_regex_of() {
    case "$1" in
        O1) echo '^(product_limbs/(mul|sqr)/(128|1024|4096|8192)$|limb/mul/(1024|4096)$)' ;;
        O2) echo '^(complex_fwd_bwd/bigbits-fft/(256|1024|4096|65536)$|product_limbs/mul/(128|1024|4096)$)' ;;
        O3) echo '^(complex_fwd_bwd/bigbits-fft/(256|1024|4096|65536)$|product_limbs/mul/(1024|4096)$|complex_convolution/bigbits-fft/(1024|4096)$)' ;;
        O4) echo '^(complex_fwd_bwd/bigbits-fft/(1024|4096|65536)$|product_limbs/(mul|sqr)/(128|500|1500|6000)$)' ;;
        O5) echo '^(complex_fwd_bwd/bigbits-fft/(4608|9216|12288|20480|25600|27648|28672|36864)$|product_limbs/mul/(1025|2049|4097|6401)$)' ;;
        O6) echo '^product_lopsided/mul/(22x139|40x300|100x10000|256x16384|1000x15000)$' ;;
        O7) echo '^spectrum/(fwd_i64|fwd_real|mul_add_shifted|e2e_i64)/(1024|4096)$' ;;
        O8) echo '^(product_limbs/(mul|sqr)/(1024|4096)$|complex_convolution/bigbits-fft/(1024|4096)$)' ;;
        O9) echo '^product_tables/new_in/(256|1024|4096)$' ;;
        O10) echo '^(product_limbs/mul/(128|1024|4096)$|product_lent/mul/(1024|4096)$)' ;;
        O11a) echo '^(complex_fwd_bwd/bigbits-fft/(256|1024|4096|12288|65536)$|product_limbs/mul/(1024|4096)$|product_lopsided/mul/256x16384$|spectrum/fwd_i64/4096$)' ;;
        O11b) echo '^(complex_fwd_bwd/bigbits-fft/(4608|9216|27648|36864)$|product_limbs/(mul|sqr)/(1025|2049|4097|6401|10753)$)' ;;
    esac
}

rustflags_of() {
    case "$1" in
        native)
            if [ "$CHECK_ONLY" = 1 ]; then
                echo "-C target-cpu=x86-64-v4"
            else
                echo "-C target-cpu=native"
            fi
            ;;
        avx512f) echo "-C target-feature=+avx512f" ;;
        avx2) echo "-C target-feature=+avx2,+fma" ;;
        generic) echo "" ;;
    esac
}

build_for_opt() {
    if [ "$1" = "O11a" ]; then
        echo "generic"
    else
        echo "$BUILD_MODE"
    fi
}

if [ "$DRY_RUN" = 1 ]; then
    echo "=== avx512-verify-stack.sh dry-run ==="
    echo "Mode:       $MODE (tests_only=$TESTS_ONLY check_only=$CHECK_ONLY resweep_o6=$RESWEEP_O6)"
    echo "Tip:        $TIP"
    echo "Build:      $BUILD_MODE (O11a uses generic; cumulative also runs avx2)"
    echo "Rounds:     $ROUNDS"
    echo "Selected:   $SELECTED_OPTS"
    echo ""
    for opt in $SELECTED_OPTS; do
        bmode=$(build_for_opt "$opt")
        if [ "$MODE" = "incremental" ]; then
            echo "[$opt] incremental: $(prev_tag_of "$opt") -> avx512-$opt (build=$bmode)"
        else
            echo "[$opt] ablation:    $TIP minus $opt vs $TIP (build=$bmode)"
        fi
        echo "  tests: $(tests_of "$opt")"
        echo "  bench: $(bench_regex_of "$opt")"
    done
    exit 0
fi

STAMP=$(date '+%Y%m%d-%H%M%S')
if [ -z "$OUT" ]; then
    OUT="$ROOT/target/avx512-verify-$STAMP"
else
    case "$OUT" in
        /*) ;;
        *) OUT="$ROOT/$OUT" ;;
    esac
fi

PIN=${PIN:-}
LOGS="$OUT/logs"
BIN_DIR="$OUT/bins"
CRIT_HOME="$OUT/criterion"
SUMMARY="$OUT/summary.md"
TARGET_BASE="$ROOT/target/avx512-verify-cache"

mkdir -p "$LOGS" "$BIN_DIR" "$CRIT_HOME" "$TARGET_BASE"

# Create disposable workspace (prefer `git worktree`, fall back to local `git clone` if `.git` is read-only).
WORK_TMP=$(mktemp -d "${TMPDIR:-/tmp}/bigbits-avx512-verify.XXXXXX")
USE_WORKTREE=0
cleanup() {
    if [ "$USE_WORKTREE" = 1 ]; then
        git -C "$ROOT" worktree remove --force "$WORK_TMP" >/dev/null 2>&1 || rm -rf "$WORK_TMP"
    else
        rm -rf "$WORK_TMP"
    fi
    if [ "$TESTS_ONLY" = 0 ] && [ "$CHECK_ONLY" = 0 ]; then
        release_bench_lock
    fi
}
trap 'exit 130' INT TERM HUP
trap cleanup EXIT

if [ "$TESTS_ONLY" = 0 ] && [ "$CHECK_ONLY" = 0 ]; then
    acquire_bench_lock
    wait_for_gates
fi

if git -C "$ROOT" worktree add --detach --quiet "$WORK_TMP" "$TIP" 2>/dev/null; then
    USE_WORKTREE=1
else
    rm -rf "$WORK_TMP"
    git clone --quiet "$ROOT" "$WORK_TMP"
    git -C "$WORK_TMP" checkout --quiet --force "$TIP"
fi

# Checkout ref cleanly in WORK_TMP (preserve pinned Cargo.lock from ROOT so builds are reproducible & offline-safe).
checkout_ref() {
    git -C "$WORK_TMP" reset --hard --quiet
    git -C "$WORK_TMP" clean -fdq
    git -C "$WORK_TMP" checkout --quiet --force "$1"
    if [ -f "$ROOT/Cargo.lock" ] && [ ! -f "$WORK_TMP/Cargo.lock" ]; then
        cp "$ROOT/Cargo.lock" "$WORK_TMP/Cargo.lock"
    fi
}

# Build bench executable for the current WORK_TMP state and copy it to BIN_DIR/<key>.
# Returns the copied executable path on stdout.
build_bench_bin() {
    local key=$1 bmode=$2
    local dst="$BIN_DIR/${key}__${bmode}"
    if [ -x "$dst" ]; then
        printf '%s\n' "$dst"
        return 0
    fi
    local rf tdir json_log
    rf=$(rustflags_of "$bmode")
    tdir="$TARGET_BASE/$bmode"
    json_log="$LOGS/build_${key}_${bmode}.json"
    (
        cd "$WORK_TMP"
        if [ -n "$rf" ]; then
            CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$rf" \
                cargo bench --bench fft --no-run --message-format=json >"$json_log" 2>"$LOGS/build_${key}_${bmode}.err"
        else
            CARGO_TARGET_DIR="$tdir" \
                cargo bench --bench fft --no-run --message-format=json >"$json_log" 2>"$LOGS/build_${key}_${bmode}.err"
        fi
    )
    local exe
    exe=$(python3 -I "$ROOT/scripts/ab_report.py" exe "$json_log")
    cp "$exe" "$dst"
    chmod +x "$dst"
    printf '%s\n' "$dst"
}

# Run cargo check (with --target x86_64-unknown-linux-gnu so host build.rs never sees AVX-512 flags).
run_check_only() {
    local label=$1 bmode=$2
    local rf tdir
    rf=$(rustflags_of "$bmode")
    tdir="$TARGET_BASE/check_${bmode}"
    echo "  [check] $label (build=$bmode)"
    (
        cd "$WORK_TMP"
        if [ -n "$rf" ]; then
            CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$rf" \
                cargo check --offline --target x86_64-unknown-linux-gnu --lib --tests --benches --quiet \
                >"$LOGS/check_${label}_${bmode}.log" 2>&1
        else
            CARGO_TARGET_DIR="$tdir" \
                cargo check --offline --lib --tests --benches --quiet \
                >"$LOGS/check_${label}_${bmode}.log" 2>&1
        fi
    )
}

run_tests_for() {
    local label=$1 bmode=$2 filter_list=$3
    local rf tdir log
    rf=$(rustflags_of "$bmode")
    tdir="$TARGET_BASE/test_${bmode}"
    log="$LOGS/test_${label}_${bmode}.log"
    echo "  [test]  $label (build=$bmode)"
    (
        cd "$WORK_TMP"
        if [ "$FULL_TESTS" = 1 ] || [ "$TESTS_ONLY" = 1 ]; then
            if [ -n "$rf" ]; then
                CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$rf" cargo test --release >"$log" 2>&1
            else
                CARGO_TARGET_DIR="$tdir" cargo test --release >"$log" 2>&1
            fi
        else
            # shellcheck disable=SC2086
            if [ -n "$rf" ]; then
                CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$rf" cargo test --release --lib -- $filter_list >"$log" 2>&1
            else
                CARGO_TARGET_DIR="$tdir" cargo test --release --lib -- $filter_list >"$log" 2>&1
            fi
        fi
    )
}

run_interleaved_ab() {
    local title=$1 exe_a=$2 exe_b=$3 regex=$4 tag_prefix=$5 report_out=$6
    local crit_args="--bench --noplot"
    if [ "$FULL_CRITERION" = 0 ]; then
        crit_args="--bench --noplot --warm-up-time 1 --measurement-time 3"
    fi
    local home="$CRIT_HOME/$tag_prefix"
    mkdir -p "$home"

    # A0 warm-up (discarded from min-of-A in ab_report.py)
    # shellcheck disable=SC2086
    CRITERION_HOME="$home" $PIN "$exe_a" "$regex" $crit_args --save-baseline "${tag_prefix}_A0" \
        >"$LOGS/bench_${tag_prefix}_A0.log" 2>&1

    local a_tags="" b_tags="" r=1
    while [ "$r" -le "$ROUNDS" ]; do
        # shellcheck disable=SC2086
        CRITERION_HOME="$home" $PIN "$exe_a" "$regex" $crit_args --save-baseline "${tag_prefix}_A${r}" \
            >"$LOGS/bench_${tag_prefix}_A${r}.log" 2>&1
        # shellcheck disable=SC2086
        CRITERION_HOME="$home" $PIN "$exe_b" "$regex" $crit_args --save-baseline "${tag_prefix}_B${r}" \
            >"$LOGS/bench_${tag_prefix}_B${r}.log" 2>&1
        a_tags="${a_tags:+${a_tags},}${tag_prefix}_A${r}"
        b_tags="${b_tags:+${b_tags},}${tag_prefix}_B${r}"
        r=$((r + 1))
    done

    local rc=0
    python3 -I "$ROOT/scripts/ab_report.py" report \
        --home "$home" --a "$a_tags" --b "$b_tags" --out "$report_out" --title "$title" || rc=$?
    if [ "$rc" -eq 1 ]; then
        echo "  [WARN] no benchmarks matched regex '$regex' for $title" >&2
        return 1
    fi
    return 0
}

# Disable ONE optimization cleanly in WORK_TMP (for --mode=ablation) without altering any other.
apply_ablation() {
    local opt=$1
    case "$opt" in
        O6)
            git -C "$WORK_TMP" revert --no-commit avx512-O6 >/dev/null
            ;;
        O10)
            git -C "$WORK_TMP" revert --no-commit avx512-O10 >/dev/null
            ;;
        O11b)
            git -C "$WORK_TMP" revert --no-commit avx512-O11b >/dev/null
            ;;
        O11a)
            # Ablating O11a against avx512-O11a is literally avx512-O10; against avx512-O11b,
            # restore routed(8)->4 and Avx512FOnly dispatch while keeping O11b intact.
            if [ "$(git -C "$WORK_TMP" rev-parse HEAD)" = "$(git -C "$WORK_TMP" rev-parse "avx512-O11a^{commit}")" ]; then
                checkout_ref avx512-O10
                return 0
            fi
            python3 - "$WORK_TMP/src/simd.rs" <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
# 1. Re-enable routed(8) -> 4 in generic builds
old_r = """pub(crate) const fn routed(widest: usize) -> usize {
    widest
}"""
new_r = """pub(crate) const fn routed(widest: usize) -> usize {
    if widest == 8 && !cfg!(target_feature = "avx512f") { 4 } else { widest }
}"""
assert old_r in s, "routed pattern not found"
s = s.replace(old_r, new_r, 1)
# 2. Switch Avx512WithDq back to Avx512FOnly ops for pure-AVX512F ablation
old_dq = """pub(crate) type Avx512Dq = Avx512<Avx512WithDq>;"""
new_dq = """pub(crate) type Avx512Dq = Avx512<Avx512FOnly>;"""
assert old_dq in s, "Avx512Dq alias not found"
s = s.replace(old_dq, new_dq, 1)
open(p, "w").write(s)
PY
            ;;
        O1 | O2 | O3 | O4 | O5 | O7 | O8 | O9)
            if [ "$opt" = "O7" ]; then
                git -C "$WORK_TMP" checkout avx512-O6 -- src/spectrum.rs
            fi
            python3 - "$WORK_TMP" "$opt" <<'PY'
import re, sys

root, opt = sys.argv[1], sys.argv[2]
simd_path = f"{root}/src/simd.rs"
s = open(simd_path).read()

# Locate the `impl<O: Avx512Ops> Lanes for Avx512<O>` block so edits never touch Avx2/Neon.
marker = "impl<O: Avx512Ops> Lanes for Avx512<O> {"
pos = s.find(marker)
assert pos != -1, "Avx512 Lanes impl not found"
head, tail = s[:pos], s[pos:]

def disable_hook(src, sig_prefix):
    idx = src.find(sig_prefix)
    assert idx != -1, f"hook {sig_prefix!r} not found in Avx512 impl"
    brace = src.find(") -> bool {", idx)
    assert brace != -1, f"return bool brace for {sig_prefix!r} not found"
    ins = brace + len(") -> bool {")
    return src[:ins] + "\n        if true { return false; }" + src[ins:]

if opt == "O1":
    tail = disable_hook(tail, "unsafe fn scale_and_accumulate_4<const MODE: u8>(")
elif opt == "O2":
    tail = disable_hook(tail, "unsafe fn leaf_16_fast(")
elif opt == "O3":
    tail = disable_hook(tail, "unsafe fn quad_fast<const ZP: bool>(")
elif opt == "O4":
    tail = tail.replace("const TOP_RADIX8: bool = true;", "const TOP_RADIX8: bool = false;", 1)
    tail = disable_hook(tail, "unsafe fn single_layer_fast<const ZP: bool>(")
    tail = disable_hook(tail, "unsafe fn pair_fast<const ZP: bool>(")
    tail = disable_hook(tail, "unsafe fn top_pass_8_fast<const ZP: bool>(")
elif opt == "O5":
    tail = disable_hook(tail, "unsafe fn pass_odd_fast<const R: usize, const ZP: bool>(")
    # If O11b is present on tip, disable AVX512_PASS9 too because pass_9_fast relies on O5's bfly3_aos.
    head = head.replace("pub(crate) const AVX512_PASS9: bool = true;", "pub(crate) const AVX512_PASS9: bool = false;")
elif opt == "O7":
    # Revert load_i64_vec to scalar fallback and store_real_as_complex to 256b split
    old_i64 = """    unsafe fn load_i64_vec(src: *const i64) -> (Self, u64) {
        let (f, hint) = O::load_i64_vec(src);
        (Self::new(f), hint)
    }"""
    new_i64 = """    unsafe fn load_i64_vec(src: *const i64) -> (Self, u64) {
        let mut tmp = [0.0f64; 8];
        let mut or_abs = 0u64;
        let mut j = 0;
        while j < 8 {
            let x = *src.add(j);
            or_abs |= x.unsigned_abs();
            tmp[j] = x as f64;
            j += 1;
        }
        (Self::load(tmp.as_ptr()), or_abs)
    }"""
    assert old_i64 in tail, "O7 load_i64_vec pattern not found"
    tail = tail.replace(old_i64, new_i64, 1)
    m = re.search(r"    unsafe fn store_real_as_complex\(dst: \*mut Complex, re: Self\) \{.*?\n    \}\n", tail, re.S)
    assert m, "O7 store_real_as_complex pattern not found"
    new_real = """    unsafe fn store_real_as_complex(dst: *mut Complex, re: Self) {
        use core::arch::x86_64::*;
        let lo = _mm512_castpd512_pd256(re.0);
        let hi = _mm512_extractf64x4_pd::<1>(re.0);
        Avx2::store_real_as_complex(dst, Avx2(lo));
        Avx2::store_real_as_complex(dst.add(4), Avx2(hi));
    }
"""
    tail = tail[:m.start()] + new_real + tail[m.end():]
elif opt == "O8":
    tail = disable_hook(tail, "unsafe fn recombine_fast<const SQR: bool, const TW: bool>(")
    tail = disable_hook(tail, "unsafe fn cmul_scale_fast(")
elif opt == "O9":
    tail = disable_hook(tail, "unsafe fn dd_products_half(")
    tail = disable_hook(tail, "unsafe fn round_products_half<const QUAD: bool>(")
    tail = disable_hook(tail, "unsafe fn reflect_octant_half(")
    tail = disable_hook(tail, "unsafe fn rotate_half(")
    # Revert store_quads to 256-bit Avx2 half stores
    m = re.search(r"    unsafe fn store_quads\(dst: \*mut Complex, re: Self, im: Self\) \{.*?\n    \}\n", tail, re.S)
    assert m, "O9 store_quads pattern not found"
    repl = """    unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::x86_64::*;
        let p = dst as *mut f64;
        let (a, b) = (_mm512_unpacklo_pd(re.0, im.0), _mm512_unpackhi_pd(re.0, im.0));
        avx2_store_quad_pair(p, _mm512_castpd512_pd256(a), _mm512_castpd512_pd256(b));
        avx2_store_quad_pair(p.add(16), _mm512_extractf64x4_pd::<1>(a), _mm512_extractf64x4_pd::<1>(b));
    }
"""
    tail = tail[:m.start()] + repl + tail[m.end():]

open(simd_path, "w").write(head + tail)
PY
            ;;
    esac
}

# --- Mode: --resweep-o6 ---
if [ "$RESWEEP_O6" = 1 ]; then
    echo "=== Resweeping AVX512_COST table at $TIP (build=$BUILD_MODE) ==="
    checkout_ref "$TIP"
    rf=$(rustflags_of "$BUILD_MODE")
    tdir="$TARGET_BASE/resweep_${BUILD_MODE}"
    (
        cd "$WORK_TMP"
        if [ -n "$rf" ]; then
            CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$rf" cargo run --release --example cost_sweep -- table | tee "$OUT/cost_sweep_table.txt"
            CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$rf" cargo run --release --example cost_sweep -- chunks | tee "$OUT/cost_sweep_chunks.txt"
        else
            CARGO_TARGET_DIR="$tdir" cargo run --release --example cost_sweep -- table | tee "$OUT/cost_sweep_table.txt"
            CARGO_TARGET_DIR="$tdir" cargo run --release --example cost_sweep -- chunks | tee "$OUT/cost_sweep_chunks.txt"
        fi
    )
    echo "Saved resweep outputs to $OUT/cost_sweep_{table,chunks}.txt"
    exit 0
fi

# --- Mode: --tests-only ---
if [ "$TESTS_ONLY" = 1 ]; then
    echo "=== Full release test sweep across selected tags (build=$BUILD_MODE) ==="
    tags="avx512-base"
    for opt in $SELECTED_OPTS; do
        tags="$tags avx512-$opt"
    done
    for tag in $tags; do
        checkout_ref "$tag"
        bmode="$BUILD_MODE"
        if [ "$tag" = "avx512-O11a" ]; then bmode="generic"; fi
        run_tests_for "$tag" "$bmode" ""
        echo "  [PASS] $tag ($bmode)"
    done
    echo "All selected tags passed full release test suite!"
    exit 0
fi

# --- Initialize summary report ---
{
    echo "# AVX-512 Optimization Stack Verification Report"
    echo ""
    echo "- **Date:** $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "- **Mode:** \`$MODE\` (check_only=$CHECK_ONLY, build=\`$BUILD_MODE\`, rounds=$ROUNDS)"
    echo "- **Tip:** \`$TIP\` (\`$(git -C "$ROOT" rev-parse --short "${TIP}^{commit}")\`)"
    echo "- **Selected:** $SELECTED_OPTS"
    echo ""
} >"$SUMMARY"

# --- Mode: incremental ---
if [ "$MODE" = "incremental" ]; then
    echo "=== Incremental stack verification ($SELECTED_OPTS) ==="
    for opt in $SELECTED_OPTS; do
        prev=$(prev_tag_of "$opt")
        curr="avx512-$opt"
        bmode=$(build_for_opt "$opt")
        echo ""
        echo ">>> [$opt] $prev -> $curr (build=$bmode)"
        if [ "$CHECK_ONLY" = 1 ]; then
            checkout_ref "$curr"
            run_check_only "$curr" "$bmode"
            echo "- **$opt** (\`$curr\`, \`$bmode\`): cargo check OK" >>"$SUMMARY"
            continue
        fi
        checkout_ref "$prev"
        exe_a=$(build_bench_bin "$prev" "$bmode")
        checkout_ref "$curr"
        if [ "$SKIP_TESTS" = 0 ]; then
            run_tests_for "$curr" "$bmode" "$(tests_of "$opt")"
        fi
        exe_b=$(build_bench_bin "$curr" "$bmode")
        rep="$OUT/report_${opt}_incremental.md"
        run_interleaved_ab "$opt: $prev -> $curr ($bmode)" "$exe_a" "$exe_b" "$(bench_regex_of "$opt")" "inc_${opt}" "$rep"
        cat "$rep" >>"$SUMMARY"
        echo "" >>"$SUMMARY"
    done

    # Cumulative comparison (base -> tip, plus avx2 -> tip) when running full incremental benchmarks.
    if [ "$CHECK_ONLY" = 0 ] && [ -z "$ONLY_CSV" ]; then
        echo ""
        echo ">>> [CUMULATIVE] avx512-base -> $TIP ($BUILD_MODE) and avx2 -> $TIP"
        cum_regex='^(complex_fwd_bwd/bigbits-fft/(256|1024|4096|9216|12288|65536)$|product_limbs/(mul|sqr)/(128|1024|4096)$|product_lopsided/mul/(100x10000|256x16384)$|product_tables/new_in/(256|1024)$|spectrum/(fwd_i64|mul_add_shifted)/4096$)'
        checkout_ref "avx512-base"
        exe_base=$(build_bench_bin "avx512-base" "$BUILD_MODE")
        checkout_ref "$TIP"
        exe_tip=$(build_bench_bin "$TIP" "$BUILD_MODE")
        exe_avx2=$(build_bench_bin "$TIP" "avx2")
        rep_base="$OUT/report_cumulative_vs_base.md"
        rep_avx2="$OUT/report_cumulative_vs_avx2.md"
        run_interleaved_ab "Cumulative: avx512-base -> $TIP ($BUILD_MODE)" "$exe_base" "$exe_tip" "$cum_regex" "cum_base" "$rep_base"
        run_interleaved_ab "Cumulative: AVX2+FMA -> $TIP ($BUILD_MODE)" "$exe_avx2" "$exe_tip" "$cum_regex" "cum_avx2" "$rep_avx2"
        cat "$rep_base" >>"$SUMMARY"
        echo "" >>"$SUMMARY"
        cat "$rep_avx2" >>"$SUMMARY"
    fi
fi

# --- Mode: ablation (leave-one-out at TIP) ---
if [ "$MODE" = "ablation" ]; then
    echo "=== Leave-one-out ablation at $TIP ($SELECTED_OPTS) ==="
    tip_sha=$(git -C "$ROOT" rev-parse --short "${TIP}^{commit}")
    for opt in $SELECTED_OPTS; do
        if [ "$opt" = "O11b" ] && [ "$TIP" = "avx512-O11a" ]; then
            echo ">>> [O11b] skipped (not present on --tip avx512-O11a; pass --tip avx512-O11b to ablate O11b)"
            continue
        fi
        bmode=$(build_for_opt "$opt")
        echo ""
        echo ">>> [$opt] ablation on $TIP ($tip_sha): without-$opt vs $TIP (build=$bmode)"
        checkout_ref "$TIP"
        if [ "$CHECK_ONLY" = 1 ]; then
            apply_ablation "$opt"
            run_check_only "without_${opt}" "$bmode"
            echo "- **without-$opt** on \`$TIP\` (\`$bmode\`): ablation applied & cargo check OK" >>"$SUMMARY"
            continue
        fi
        exe_tip=$(build_bench_bin "tip_${tip_sha}" "$bmode")
        apply_ablation "$opt"
        exe_without=$(build_bench_bin "without_${opt}_${tip_sha}" "$bmode")
        rep="$OUT/report_${opt}_ablation.md"
        run_interleaved_ab "Ablation ($opt): ($TIP minus $opt) -> $TIP ($bmode)" "$exe_without" "$exe_tip" "$(bench_regex_of "$opt")" "abl_${opt}" "$rep"
        cat "$rep" >>"$SUMMARY"
        echo "" >>"$SUMMARY"
    done
fi

echo ""
echo "Verification complete! Full report: $SUMMARY"
