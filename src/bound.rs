//! A-priori error bound on `Product`, plan-time exactness test, and dynamic `SpectrumError` bounds.
//!
//! A product is exact when every digit-convolution coefficient `c = a * b` lands within `1/2` of its
//! integer before rounding. On `m` packed complex points, for any operands, backend, and `Tuning`,
//! the distance is at most `K(m) u ||a||_2 ||b||_2` (`u = 2^-53`, balanced digits `a`, `b`):
//! worst case `< 1/2` is guaranteed exact; `< 2` is checked per call.
//!
//! # Model & inputs
//!
//! IEEE-754 binary64, round to nearest: `fl(x op y) = (x op y)(1 + d)`, `|d| <= u`. FMA is modelled
//! as a rounded product then rounded sum (bounds both fused and unfused backends). Values stay `< 2^60`
//! and underflow (`<= 2^-1074`/step) is absorbed by the `2^-78` acceptance margin. Balanced digits
//! satisfy `|d| <= 2^15` (top digit lifted into `[2^15, 2^16)`), so `||a||_2^2 <= 2^30 (4 len_a + 3)`
//! and `P = (4 len_a + 3)(4 len_b + 3)` bounds `||a||_2^2 ||b||_2^2 / 2^60`.
//!
//! # Pipeline (`N_a = ||a||_2`, `N_b = ||b||_2`)
//!
//! 1. **Forward (2-norm):** Each stage `s` has `||fl(B_s v) - B_s v||_2 <= eta_s ||B_s v||_2`, giving
//!    `||Z~ - Z||_2 <= rho_f sqrt(m) N_a` with `1 + rho_f = prod (1 + eta_s)`.
//! 2. **Recombination (`W = Phi(Z_a, Z_b) = 4 Zc`):** `||Phi(P, Q)||_1 <= 8 ||P||_2 ||Q||_2` by
//!    Cauchy-Schwarz over mirror pairs and endpoints. Rounding adds `<= 8 mu ||Z~_a|| ||Z~_b||` (`MU`),
//!    so `||W~ - W||_1 <= 8 m N_a N_b ((1 + rho_f)^2 (1 + mu) - 1)`.
//! 3. **Backward (componentwise path argument):** Each node reaches each output by one unit-modulus
//!    path, so `|fl(B_s v)_j - (B_s v)_j| <= kappa_s sum_(i in group(j)) |v_i|` yields
//!    `|out~_o - (F^H W~)_o| <= (prod (1 + kappa_s) - 1) ||W~||_1` (no `sqrt(m)`), and
//!    `|F^H (W~ - W)|_o <= ||W~ - W||_1`.
//! 4. **Scale (`1 / 4m`):** `|out~ / (4m) - c| <= 2 N_a N_b Psi` with
//!    `Psi = (1 + rho_f)^2 (1 + mu)(1 + rho_b) - 1 <= e^L - 1`, `L = 2 sum eta + mu + sum kappa`.
//!    Non-pow2 scaling adds `sigma = 2u + u^2`. With `L <= 2^-21` (proved at compile time), total
//!    error is `<= (2L + sigma)(1 + 2^-19) N_a N_b =: K u N_a N_b`.
//!
//! # Stage constants & kernel audit
//!
//! A stage (core `c`, twiddle error `beta = (sqrt(2)/2) u + 2^-83`, complex multiply
//! `gamma = (1 + sqrt(2)(1 + u)) u`) is bounded by `(1 + c)(1 + beta)(1 + gamma) - 1`. Core `(eta, kappa)`
//! constants are symbolically derived on the real `bfly*_core` code in `precision_tests.rs`.
//!
//! Audited kernels (same op graph up to product fusion; ZP variants are bit-identical on zero inputs).
//! NEON's one-complex-per-register (`fcma`) kernels run the generic op graphs bit for bit: `cmul` /
//! `cmul_conj` as `FMUL` by element then `FCMLA` (`neon_cmul`, the same two roundings), `cmadd` as
//! `FCMLA` #90 then #0, `x ± i y` as a lane-wise FMA by `(∓1, ±1)` (exact product, one rounding
//! like the add it replaces), and `±(s y)` as `swap(y) * (∓s, ±s)` (one rounding, equal to
//! `-fl(s y)` in round-to-nearest) (`test_quad_fast_kernels_match_generic_bit_for_bit`,
//! `test_neon_aos_kernels_match_generic_bit_for_bit`, `test_neon_recombine_matches_generic_bit_for_bit`).
//! simd128's `leaf_16_fast` (no FMA) runs the unfused generic graph bit for bit the same way, `cmul` /
//! `cmul_conj` as `fl(z (wr, wr)) + fl(swap(z) (∓wi, ±wi))` and `x ∓ i d` as `x + (swap(d) ^ sign)`
//! (`test_neon_aos_kernels_match_generic_bit_for_bit` under WASI; `test_wasm_leaf_16_keeps_signed_zeros`
//! for the exactly-1 twiddles it applies where NEON skips them). So the constants below cover them
//! unchanged:
//! - `pass_3/5/7` & `pass_odd_fast`: `bfly3/5/7_core` + twiddles (AVX2/AVX-512: fused `cmul`;
//!   NEON: the generic graph);
//! - `pass_9` (odd parts 9, 27, 45; generic, or NEON `pass_9_fast`, on backends whose `pass_3` runs
//!   the generic graph; AVX2+FMA and AVX-512 `pass_9_fast`, whose butterflies are their
//!   `pass_odd_fast::<3>`'s `avx2_bfly3_aos`/`avx512_bfly3_aos`): two radix-3 stages in one sweep,
//!   each value through the ops of that backend's `pass_3` (bit-identical on finite values, so
//!   `OUTER_SUMS` charges two `R3` stages; `test_fused_outer_pairs_are_bit_identical`; x86 NaN
//!   payloads may differ, as LLVM may commute an add's operands, and a NaN never reaches an `Ok`);
//! - `pass_4`/`double_layer`/`quad_run`/`quad_fast`/`top_pass_8[_fast]`: `bfly4_core` + twiddles (NEON
//!   `quad_fast` and `top_pass_8_fast`, and AVX-512's 32-ZMM SoA `quad_run`/`top_pass_8`: the generic
//!   graph; AVX2 `quad_fast`: fused `cmul`);
//! - `pass_16`: two radix-4 levels as the same `quad_run` butterflies on the same values, only
//!   independent butterflies reordered: bit-identical to the unfused `pass_4` sequence on every
//!   backend, by test;
//! - `single_layer[_fast]`, `top_pass_8[_fast]` radix-2 half, `narrow_run`: radix-2 + twiddle (AVX2
//!   `top_pass_8_fast` is `single_layer_fast` + `quad_fast` op for op, bit-identical to them; NEON's
//!   and AVX-512's run the generic graph);
//! - `narrow_radix4`, `unit_pass_4_scalar`, bottom two narrow layers: untwiddled `bfly4_core`;
//! - `leaf_16_fast`: one twiddled radix-4 pass + untwiddled `bfly4_core` (AVX-512 runs this op
//!   graph too, bounded conservatively by `core_sum`).
//!
//! Recombination (`recombine_halves` then `mirror_pair`, every `recombine_range`; NEON's
//! `recombine_fast` for products runs that graph):
//! `MU`. Its out-of-place `ACC` variant
//! (`recombine_acc`, limb spectra's `mul_add`) adds the same values to an accumulator, one rounding
//! a component (`LIMB_K_ACC`, "Limb spectra" below). Its shifted variant
//! (`recombine_shift`: `shift_halves` between the two, `shift_endpoints` at slots 0 and 1, twists
//! from `spectrum::RunTwists`):
//! `LIMB_MU_EVEN` (a twist) and `LIMB_MU_ODD` (an odd digit, twisted or not) in place of `MU`.
//!
//! A `2^t` core runs: untwiddled radix-2 (`t = 1`); top twiddled radix-2 (`t >= 3` odd);
//! `floor(t/2) - 1` twiddled radix-4 + untwiddled radix-4 (`t >= 2`). AVX-512 (`t >= 4`) replaces
//! the last twiddled radix-4 with two literal radix-2 layers; `K` takes the max of both sums.
//!
//! # Per-call check (`2^76 <= P K^2 < 2^80`)
//!
//! 1. Sum exact `||a||_2^2`, `||b||_2^2` (exact `f64` over `2^20`-digit blocks -> `u128`), bound `B = K u ||a|| ||b||`.
//! 2. `B >= 1` -> early `Unproven`; `B < 1/2` -> exact.
//! 3. Otherwise compute separately-rounded `s = fl(x fl(1/(4m)))` and `d = max |s - n|` (exact by
//!    Sterbenz); `fl(B + d) < 1` proves `n = c` for every read coefficient. `K > 16u` and `P K^2 < 2^80`
//!    keep `|c| < 2^50` (inside magic round and `limb_value`).
//!
//! Change any kernel's arithmetic, and its constant here and this audit must change with it.

use super::simd::{abs_f64, is_exact_int, is_exact_pow2, up_add_nonneg, up_mul_nonneg, up_sqrt};
use super::size::{
    next_part_size, product_digit_words, product_table_words, size_parts, FFT_ODD_PARTS, PRODUCT_DIGIT_LINE,
    PRODUCT_TABLE_LINE,
};

// Fixed-point unit `u / 2^16 = 2^-69`, with `u = 2^-53`.
const UNIT_BITS: u32 = 16;
const ONE_U: u64 = 1 << UNIT_BITS;
pub(crate) const U_F64: f64 = f64::from_bits((1023 - 53) << 52);
const UNIT_SCALE: f64 = f64::from_bits((1023 - 53 - UNIT_BITS as u64) << 52);

#[inline(always)]
const fn units_f64(units: u64) -> f64 {
    (units as f64) * UNIT_SCALE
}

// Core `(eta, kappa)` in units, rounded up from `precision_tests::derived_core_constants`
// (`test_core_constants_cover_derivation` checks them): r2=1/1, r3=3.7536/4.1840, r4=2/2, r5=6.2944/6.5318, r7=7.9990/7.6721 u.
const R2: (u64, u64) = (65_538, 65_538);
const R3: (u64, u64) = (245_996, 274_204);
const R4: (u64, u64) = (131_074, 131_074);
const R5: (u64, u64) = (412_510, 428_064);
const R7: (u64, u64) = (524_221, 502_795);

// Twiddle `beta = (sqrt(2)/2)u + 2^-83`, `cmul` `gamma = (1 + sqrt(2)(1+u))u`, on-the-fly `fl(t_run * base)` `beta_w`.
pub(crate) const BETA: u64 = 46_342;
pub(crate) const GAMMA: u64 = 158_219;
pub(crate) const BETA_W: u64 = 2 * BETA + GAMMA + 1;

// `csqr` (`sqrt(5)u`), `cmadd` accumulator (`2u + u^2`), and product term (`(2 + sqrt(2)(1+u))u`).
pub(crate) const CSQR_GAMMA: u64 = 146_544;
pub(crate) const CMADD_ACC: u64 = 2 * ONE_U + 1;
pub(crate) const CMADD_TERM: u64 = GAMMA + ONE_U + 1;

// Plain (`d == 0`) `mul_add` / `sqr_add` rounding constants (in units of `u / 2^16`).
pub(crate) const PLAIN_MUL_GEN_FRESH: u64 = GAMMA + ONE_U + 1;
pub(crate) const PLAIN_MUL_GEN_ACC: u64 = GAMMA + 2 * ONE_U + 1;
pub(crate) const PLAIN_SQR_GEN_FRESH: u64 = CSQR_GAMMA + ONE_U + 1;
pub(crate) const PLAIN_SQR_GEN_ACC: u64 = CSQR_GAMMA + 2 * ONE_U + 1;

// Prescaled shifted (`d != 0`, `is_prescaled(|s|)`) rounding constants with twist root error `BETA_W`
// (`|s|` folded into the twist, fused `cmadd` accumulate).
pub(crate) const SHIFT_FRESH: u64 = BETA_W + GAMMA + 1;
pub(crate) const SHIFT_ACC_TERM: u64 = BETA_W + CMADD_TERM + 1;
pub(crate) const MUL_SHIFT_FRESH: u64 = GAMMA + BETA_W + GAMMA + 1;
pub(crate) const MUL_SHIFT_ACC_TERM: u64 = GAMMA + BETA_W + CMADD_TERM + 1;
pub(crate) const SQR_SHIFT_FRESH: u64 = CSQR_GAMMA + BETA_W + GAMMA + 1;
pub(crate) const SQR_SHIFT_ACC_TERM: u64 = CSQR_GAMMA + BETA_W + CMADD_TERM + 1;

// Post-scaled shifted (`d != 0`, `!is_prescaled(|s|)`) rounding constants: the twist stays at unit
// modulus and `s` multiplies after `cmul(p, w)`, adding one rounding `u` (fresh `fl(pw * s)`) or two
// (`fma(pw, s, a)` modelled as `fl(fl(pw * s) + a)`, so the accumulator itself takes only `u`).
pub(crate) const SHIFT_POST_FRESH: u64 = BETA_W + GAMMA + ONE_U + 1;
pub(crate) const SHIFT_POST_ACC_TERM: u64 = BETA_W + GAMMA + 2 * ONE_U + 1;
pub(crate) const MUL_SHIFT_POST_FRESH: u64 = GAMMA + BETA_W + GAMMA + ONE_U + 1;
pub(crate) const MUL_SHIFT_POST_ACC_TERM: u64 = GAMMA + BETA_W + GAMMA + 2 * ONE_U + 1;
pub(crate) const SQR_SHIFT_POST_FRESH: u64 = CSQR_GAMMA + BETA_W + GAMMA + ONE_U + 1;
pub(crate) const SQR_SHIFT_POST_ACC_TERM: u64 = CSQR_GAMMA + BETA_W + GAMMA + 2 * ONE_U + 1;

const SUBNORMAL_FLOOR: f64 = f64::from_bits((1023 - 1000) << 52); // 2^-1000
// Floors `k` charged (`|s| * k * F + F`, `SpectrumError::scaled_floor`) for underflow in the ops a term
// runs before its scale `s` multiplies it, each `<= 2 sqrt(2) 2^-1075 << F` (so `k` = op count is ample):
// plain or prescaled bilinear `cmul(x, y)` / `csqr(x)`: 1; post-scaled linear `cmul(x, w)`: 2 (one spare);
// post-scaled bilinear `cmul(x, y)` / `csqr(x)` then `cmul(p, w)`: 3 (one spare).
const PRE_SCALE_FLOORS_BILINEAR: f64 = 1.0;
const PRE_SCALE_FLOORS_POST_LINEAR: f64 = 2.0;
const PRE_SCALE_FLOORS_POST_BILINEAR: f64 = 3.0;
const SUBNORMAL_SQ_FLOOR: f64 = f64::from_bits(1u64 << 4); // 2^-1070
const OVERFLOW_CEIL: f64 = f64::from_bits((1023 + 500) << 52); // 2^500

// Shift scales `|s|` in `[2^-500, 2^500]` (or exactly 1) are folded into the double-double twist
// seed (`ShiftBases` "prescaled"); any other scale is applied after the twist.
pub(crate) const DD_SCALE_LO: f64 = f64::from_bits((1023 - 500) << 52);
pub(crate) const DD_SCALE_HI: f64 = f64::from_bits((1023 + 500) << 52);

// Whether a shifted operation with scale magnitude `abs_s` folds the scale into its twist seed.
#[inline(always)]
pub(crate) fn is_prescaled(abs_s: f64) -> bool {
    abs_s == 1.0 || (DD_SCALE_LO..=DD_SCALE_HI).contains(&abs_s)
}

// Recombination `mu = ||M||_2 / 2` (larger of mul 9.7328u, sqr 8.7567u; `recombine_range` unfused).
// `M` bounds each single output `4 Zc = ec + i oc` of a mirror pair (at `k` and at `m - k` alike) by
// `x^T M y`, `x = (|ea|, |oa|)` and `y = (|eb|, |ob|)` the operands' halves at `k`, with the
// triangle inequality: `|d ec| + |d oc|`, the errors of the computed halves (`recombine_halves`), plus
// the mirror's rounding `u |4 Zc| <= u (|ec| + |oc|)` (`mirror_pair`, one add a component). Both
// parts are symmetric in the two halves (a sum of their errors, and of their magnitudes), so `M`
// still bounds an output whose halves are swapped or rotated by unit roots (the limb spectra's
// shifts, "Limb spectra" below). Over all `m` outputs, `sum_k |x_k|^2 = 4 ||Za||^2` makes the
// 1-norm of the error at most `4 ||M||_2 ||Za|| ||Zb|| = 8 mu ||Za|| ||Zb||`
// (`test_shifted_recombination_stays_within_limb_mu` holds every output to its `x^T M y`):
// mul `M = [[2 sqrt2 + 5, 2 sqrt2 + 5], [4 sqrt2 + 2, 6 sqrt2 + 2 + BETA_W]] u`,
// sqr `M = [[sqrt5 + 5, 3 sqrt2 + 2], [3 sqrt2 + 2, sqrt5 + 4 sqrt2 + 2 + BETA_W]] u`.
// `BETA_W` charges the twiddle `fl(rec_tw * w_m^r)` of two table roots each within `beta`: `rec_tw`
// and the block root `w_m^r`, an outer stage entry up to an exact sign or conjugation (`exact_roots`).
pub(crate) const MU: u64 = 637_853;

// Non-pow2 `1 / (4m)` scaling: `2u + u^2`, rounded up.
const SIGMA: u64 = 131_074;

#[cfg(test)]
pub(crate) fn core_constant(r: usize) -> (f64, f64) {
    let (e, k) = match r {
        2 => R2,
        3 => R3,
        4 => R4,
        5 => R5,
        7 => R7,
        _ => unreachable!(),
    };
    (e as f64 / ONE_U as f64, k as f64 / ONE_U as f64)
}

// Precomputed outer odd-stage `(forward, backward)` unit sums for each entry in `FFT_ODD_PARTS`.
const OUTER_SUMS: [(u64, u64); FFT_ODD_PARTS.len()] = {
    let mut out = [(0u64, 0u64); FFT_ODD_PARTS.len()];
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let (mut odd, mut sf, mut sb) = (FFT_ODD_PARTS[part], 0, 0);
        while odd > 1 {
            let r = super::transform::fft_radix(odd);
            let c = match r {
                3 => R3,
                5 => R5,
                7 => R7,
                _ => panic!("no such odd radix"),
            };
            sf += c.0 + BETA + GAMMA;
            sb += c.1 + BETA + GAMMA;
            odd /= r;
        }
        out[part] = (sf, sb);
        part += 1;
    }
    out
};

// First-order sum of a `2^t` power-of-two core's stage constants.
const fn core_sum(t: usize, backward: bool) -> u64 {
    let (c2, c4) = if backward { (R2.1, R4.1) } else { (R2.0, R4.0) };
    let (s2, s4) = (c2 + BETA + GAMMA, c4 + BETA + GAMMA);
    match t {
        0 => 0,
        1 => c2,
        2 => c4,
        3 => s2 + c4,
        _ => {
            let top = if t % 2 == 1 { s2 } else { 0 };
            let common = top + (t as u64 / 2 - 1) * s4 + c4;
            let avx512 = 2 * s2;
            if avx512 > s4 { common + (avx512 - s4) } else { common }
        }
    }
}

#[inline(always)]
const fn stage_sums_parts(part: usize, twos: usize) -> (u64, u64) {
    let (of, ob) = OUTER_SUMS[part];
    (core_sum(twos, false) + of, core_sum(twos, true) + ob)
}

const fn stage_sums(m: usize) -> (u64, u64) {
    let Some((part, twos)) = size_parts(m) else {
        panic!("not a transform size");
    };
    stage_sums_parts(part, twos)
}

// Forward/backward relative error factors `(rho_f, rho_b)` for an `n`-point complex transform.
pub(crate) fn transform_rhos(n: usize) -> (f64, f64) {
    if n <= 1 {
        return (0.0, 0.0);
    }
    let (sf, sb) = stage_sums(n);
    // `prod (1 + stage_s) - 1 <= exp(sum) - 1 <= sum * (1 + 2^-20)` since `sum <= 2^-22`.
    let scale = 1.0 + f64::from_bits((1023 - 20) << 52);
    (up_mul_nonneg(units_f64(sf), scale), up_mul_nonneg(units_f64(sb), scale))
}

// --- Dynamic rigorous error tracking for `Spectrum` ---
//
// Kernel audit (`spectrum.rs`): every term is charged a relative constant on `|s| * raw` plus a floor
// for underflow.
// - Plain (`d == 0`): `cmul`/`csqr` (bilinear), then `p * s` or `fma(p, s, a)` (`PLAIN_*`, `CMADD_ACC`).
//   Floor `|s| F + F` bilinear; linear `F`, or none for a power of two `|s| >= 1` (exact, and a sum
//   landing on the subnormal grid is exact).
// - Shifted (`d != 0`, `add_shifted_on`), `is_prescaled(|s|)`: `s` is folded into the twist (`SHIFT_*`;
//   floor `|s| F + F` bilinear, `F` linear). Otherwise the twist keeps unit modulus and `s` multiplies
//   `cmul(p, w)` (`SHIFT_POST_*`; floor `|s| k F + F`, `k` from `PRE_SCALE_FLOORS_*`).
// - A spectrum's measured `max_k fl(|Z~_k|^2)` may come from the operation that wrote its points
//   (`Spectrum`'s cache) instead of a re-measure: both evaluate `re^2 + im^2` either fused (two
//   roundings) or not (three: `fl(fl(re^2) + fl(im^2))`), so the exact value is at most
//   `m / (1 - u)^2 <= m (1 + 4u)`, which `meas_inf`'s `4u` covers (underflow: `SUBNORMAL_SQ_FLOOR`).

pub(crate) const NORM_BLOCK: usize = 1024;
pub(crate) const NORM_FACTOR: f64 = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;

// --- Upper-bound chains (PERF-M2) ---
//
// The bookkeeping below (`normalize`, `tighten*`, `bilinear_bounds`, `product`, `accumulate_term`)
// evaluates its formulas (sums, products, one quotient by `n` and minima of nonnegative values) in
// plain round-to-nearest `f64` and rounds each stored result up once, through `Ub::finish`.
//
// Lemma. Let `t = 2^-1075`. A chain value `c` of depth `k` with `f` underflows satisfies
// `X <= (c + f t)(1 + u)^k`, where `X` is the same formula evaluated exactly:
// - a stored bound, an exact input (`n`, `|s|`, a measured norm) or an exact constant: `k = f = 0`;
// - `a + b`: depth `max + 1`, `f_a + f_b` underflows (`a + b <= fl(a + b)(1 + u)`; sums on the
//   subnormal grid are exact);
// - `a * b`, `a / b`: depth `k_a + k_b + 1`, `f_a + f_b + 1` underflows (`p <= fl(p)(1 + u) + t`). An
//   operand with `f > 0` meets only an exact constant `<= 1` as the other factor, and a divisor is
//   always exact and `>= 1`, so no underflow is ever amplified;
// - `min(a, b)`: the larger depth and count (it returns one of them, and each bounds the same quantity).
// Then `finish(c) = fl(fl(c * CHAIN_SLACK) + CHAIN_FLOOR) >= (c + f t)(1 + u)^k >= X` whenever
// `CHAIN_SLACK >= (1 + u)^(k + 2)` and `CHAIN_FLOOR >= (f (1 + u)^(k + 1) + 1) t`, which hold for
// `k <= CHAIN_DEPTH` and `f <= CHAIN_UNDERFLOWS` (`(1 + u)^15 <= 1 + 15u + 225u^2 < 1 + 16u`).
// `precision_tests::test_spectrum_chains_within_slack` runs every chain on a tracking `Ub` that
// computes the same bits, panics on an amplified underflow, an inexact divisor or a chain past these
// limits, and checks every stored field went through `finish`;
// `test_spectrum_constants_cover_derivations` re-derives both constants.
#[cfg(test)]
pub(crate) const CHAIN_DEPTH: u32 = 13;
#[cfg(test)]
pub(crate) const CHAIN_UNDERFLOWS: u32 = 30;
pub(crate) const CHAIN_SLACK: f64 = 1.0 + 16.0 * U_F64; // 1 + 2^-49
pub(crate) const CHAIN_FLOOR: f64 = f64::from_bits(16); // 2^-1070 = 32 t

// Arithmetic on the nonnegative values of an upper-bound chain (see the lemma above). `f64` is the
// production instance; `precision_tests` instantiates the same code on a tracking type.
pub(crate) trait Ub: Copy + core::fmt::Debug {
    const ZERO: Self;
    const INF: Self;
    // An exact input value (`n`, `|s|`, a measured norm).
    fn exact(v: f64) -> Self;
    // An exact constant.
    fn konst(v: f64) -> Self;
    fn v(self) -> f64;
    fn add(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn min(self, o: Self) -> Self;
    // Round the chain up into a stored bound.
    fn finish(self) -> Self;
    // `sqrt` rounded up, of a stored bound.
    fn sqrt_up(self) -> Self;
}

impl Ub for f64 {
    const ZERO: Self = 0.0;
    const INF: Self = f64::INFINITY;
    #[inline(always)]
    fn exact(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn konst(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn v(self) -> f64 {
        self
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        self / o
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        f64::min(self, o)
    }
    #[inline(always)]
    fn finish(self) -> Self {
        // Two roundings: Rust never contracts this into an FMA (which would be as sound).
        self * CHAIN_SLACK + CHAIN_FLOOR
    }
    #[inline(always)]
    fn sqrt_up(self) -> Self {
        up_sqrt(self)
    }
}

type Triple<T> = (T, T, T);

// Upper bounds on a `Spectrum` holding `Z~ = Z + E`: `a*` bound `(||Z||_1/n, ||Z||_2/sqrt(n), ||Z||_inf)`,
// `e*` bound `E` identically, and `exact_int`/`exact_real` track whether the exact inverse lies in `Z+iZ`/`R`.
// Generic only so `precision_tests` can audit the chains; the crate uses `SpectrumError` (`f64`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpectrumErrorOf<T> {
    pub(crate) a1: T,
    pub(crate) a2: T,
    pub(crate) ainf: T,
    pub(crate) e1: T,
    pub(crate) e2: T,
    pub(crate) einf: T,
    pub(crate) exact_int: bool,
    pub(crate) exact_real: bool,
}

pub(crate) type SpectrumError = SpectrumErrorOf<f64>;

impl<T: Ub> SpectrumErrorOf<T> {
    pub(crate) const ZERO: Self = SpectrumErrorOf {
        a1: T::ZERO,
        a2: T::ZERO,
        ainf: T::ZERO,
        e1: T::ZERO,
        e2: T::ZERO,
        einf: T::ZERO,
        exact_int: true,
        exact_real: true,
    };

    pub(crate) const POISON: Self = SpectrumErrorOf {
        a1: T::INF,
        a2: T::INF,
        ainf: T::INF,
        e1: T::INF,
        e2: T::INF,
        einf: T::INF,
        exact_int: false,
        exact_real: false,
    };

    #[inline(always)]
    pub(crate) fn is_finite(&self) -> bool {
        self.a1.v().is_finite()
            && self.a2.v().is_finite()
            && self.ainf.v().is_finite()
            && self.e1.v().is_finite()
            && self.e2.v().is_finite()
            && self.einf.v().is_finite()
    }

    // Every field rounded up into a stored bound.
    #[inline(always)]
    fn finish_all(self) -> Self {
        SpectrumErrorOf {
            a1: self.a1.finish(),
            a2: self.a2.finish(),
            ainf: self.ainf.finish(),
            e1: self.e1.finish(),
            e2: self.e2.finish(),
            einf: self.einf.finish(),
            ..self
        }
    }

    // Cross-tighten stored bounds and poison anything non-finite or at risk of overflow.
    #[inline(always)]
    pub(crate) fn normalize(&mut self, n: usize) {
        if !self.is_finite() {
            *self = Self::POISON;
            return;
        }
        self.a2 = self.a2.min(self.ainf);
        self.a1 = self.a1.min(self.a2);
        self.e2 = self.e2.min(self.einf);
        self.e1 = self.e1.min(self.e2);
        let tinf = self.ainf.add(self.einf).finish();
        let nt1 = T::exact(n as f64).mul(self.a1.add(self.e1)).finish();
        if tinf.v() >= OVERFLOW_CEIL || nt1.v() >= OVERFLOW_CEIL {
            *self = Self::POISON;
        }
    }

    // Upper bound on `||v||_inf` from `max_k fl(re_k^2 + im_k^2)` (`+Inf` if non-finite).
    #[inline(always)]
    fn meas_inf(max_sq: f64) -> T {
        if !(max_sq >= 0.0 && max_sq.is_finite()) {
            return T::INF;
        }
        let sq = T::exact(max_sq + 0.0).mul(T::konst(1.0 + 4.0 * U_F64)).add(T::konst(SUBNORMAL_SQ_FLOOR));
        sq.finish().sqrt_up()
    }

    // Upper bound on `||v||_2 / sqrt(n)` from blocked `two_sum` `sum_sq` (`+Inf` if non-finite).
    #[inline(always)]
    fn meas_l2(n: usize, sum_sq: f64) -> T {
        if !(sum_sq >= 0.0 && sum_sq.is_finite()) {
            return T::INF;
        }
        if n == 0 {
            return T::ZERO;
        }
        // `(sum_sq NORM_FACTOR + n SUBNORMAL_SQ_FLOOR) / n`.
        let mean = T::exact(sum_sq + 0.0).mul(T::konst(NORM_FACTOR)).div(T::exact(n as f64));
        mean.add(T::konst(SUBNORMAL_SQ_FLOOR)).finish().sqrt_up()
    }

    // `||Z|| <= ||Z~|| + ||E||` on `ainf`, `a2` from measured `m2`, `minf`: each candidate is rounded up
    // here (`FIN`, the fields are stored bounds) or with the rest of the chain by the caller (`!FIN`).
    #[inline(always)]
    fn tighten_with_meas<const FIN: bool>(&mut self, m2: T, minf: T) {
        let (ci, c2) = (minf.add(self.einf), m2.add(self.e2));
        let (ci, c2) = if FIN { (ci.finish(), c2.finish()) } else { (ci, c2) };
        self.ainf = self.ainf.min(ci);
        self.a2 = self.a2.min(c2);
    }

    // Tighten value bounds from fused SIMD `(sum_sq, max_sq)` via triangle inequality `||Z|| <= ||Z~|| + ||E||`.
    pub(crate) fn tighten_measured(&mut self, n: usize, sum_sq: f64, max_sq: f64) {
        if !sum_sq.is_finite() || !max_sq.is_finite() || !self.is_finite() {
            *self = Self::POISON;
            return;
        }
        if n == 0 || (self.a1.v() == 0.0 && self.e1.v() == 0.0 && sum_sq == 0.0 && max_sq == 0.0) {
            return;
        }
        self.tighten_with_meas::<true>(Self::meas_l2(n, sum_sq), Self::meas_inf(max_sq));
        self.normalize(n);
    }

    // Close a chain state (every field still a chain): tighten it by the output's measured norms, round
    // every field up, then normalize.
    #[inline(always)]
    fn settle(mut self, n: usize, sum_sq: f64, max_sq: f64) -> Self {
        if !sum_sq.is_finite() || !max_sq.is_finite() || !self.is_finite() {
            return Self::POISON;
        }
        if n != 0 {
            self.tighten_with_meas::<false>(Self::meas_l2(n, sum_sq), Self::meas_inf(max_sq));
        }
        let mut out = self.finish_all();
        out.normalize(n);
        out
    }

    // Underflow floor after scaling by `scale` alone: none for a power of two `>= 1` in magnitude
    // (exact, as is any sum landing on the subnormal grid); `F` otherwise (`2^-530` can round to 0).
    #[inline(always)]
    fn scale_floor(scale: f64) -> f64 {
        if is_exact_pow2(scale) && abs_f64(scale) >= 1.0 { 0.0 } else { SUBNORMAL_FLOOR }
    }

    // `|s| * k * F + F`: `k` underflows before the scale `s` multiplies a term, then one after it.
    #[inline(always)]
    fn scaled_floor(abs_s: T, k: f64) -> T {
        abs_s.mul(T::konst(k * SUBNORMAL_FLOOR)).add(T::konst(SUBNORMAL_FLOOR))
    }

    // `acc + s * term` for stored `acc` and term bounds `(ba, bp, raw)` (`a`, propagated `e`, and
    // `a + e`), charging `acc_c` on the accumulator and `term_c` on `|s| raw`, plus `floor`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn accumulate_term(
        acc: Self,
        fresh: bool,
        n: usize,
        s: T,
        (acc_c, term_c, floor): Triple<T>,
        (ba, bp, raw): (Triple<T>, Triple<T>, Triple<T>),
        exact_int: bool,
        exact_real: bool,
        sum_sq: f64,
        max_sq: f64,
    ) -> Self {
        let comb_a = |aa: T, ba: T| if fresh { s.mul(ba) } else { aa.add(s.mul(ba)) };
        let comb_e = |aa: T, ae: T, bp: T, raw: T| {
            let eb = s.mul(bp).add(term_c.mul(s.mul(raw)).add(floor));
            if fresh { eb } else { ae.add(acc_c.mul(aa.add(ae))).add(eb) }
        };
        let out = SpectrumErrorOf {
            a1: comb_a(acc.a1, ba.0),
            a2: comb_a(acc.a2, ba.1),
            ainf: comb_a(acc.ainf, ba.2),
            e1: comb_e(acc.a1, acc.e1, bp.0, raw.0),
            e2: comb_e(acc.a2, acc.e2, bp.1, raw.1),
            einf: comb_e(acc.ainf, acc.einf, bp.2, raw.2),
            exact_int,
            exact_real,
        };
        out.settle(n, sum_sq, max_sq)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_linear(
        acc: Self,
        fresh: bool,
        x: Self,
        n: usize,
        shifted: bool,
        scale: f64,
        sum_sq: f64,
        max_sq: f64,
    ) -> Self {
        if !scale.is_finite() || !x.is_finite() || (!fresh && !acc.is_finite()) {
            return Self::POISON;
        }
        let abs_s = abs_f64(scale);
        let s = T::exact(abs_s);
        let k = T::konst;
        let c = match (shifted, fresh, is_exact_pow2(scale)) {
            (false, true, true) => (k(0.0), k(0.0), k(Self::scale_floor(scale))),
            (false, true, false) => (k(0.0), k(U_F64), k(SUBNORMAL_FLOOR)),
            (false, false, true) => (k(U_F64), k(U_F64), k(Self::scale_floor(scale))),
            (false, false, false) => (k(U_F64), k(units_f64(CMADD_ACC)), k(SUBNORMAL_FLOOR)),
            (true, true, _) if is_prescaled(abs_s) => (k(0.0), k(units_f64(SHIFT_FRESH)), k(SUBNORMAL_FLOOR)),
            (true, false, _) if is_prescaled(abs_s) => {
                (k(units_f64(CMADD_ACC)), k(units_f64(SHIFT_ACC_TERM)), k(SUBNORMAL_FLOOR))
            }
            (true, true, _) => (k(0.0), k(units_f64(SHIFT_POST_FRESH)), Self::scaled_floor(s, PRE_SCALE_FLOORS_POST_LINEAR)),
            (true, false, _) => {
                (k(U_F64), k(units_f64(SHIFT_POST_ACC_TERM)), Self::scaled_floor(s, PRE_SCALE_FLOORS_POST_LINEAR))
            }
        };
        let tx = (x.a1.add(x.e1), x.a2.add(x.e2), x.ainf.add(x.einf));
        Self::accumulate_term(
            acc,
            fresh,
            n,
            s,
            c,
            ((x.a1, x.a2, x.ainf), (x.e1, x.e2, x.einf), tx),
            x.exact_int && is_exact_int(scale) && (fresh || acc.exact_int),
            x.exact_real && (fresh || acc.exact_real),
            sum_sq,
            max_sq,
        )
    }

    // Pre-rounding `(a, prop_e, raw_t)` chains for `Z_x * Z_y` (`x`, `y` stored, normalized `< 2^500`).
    #[inline(always)]
    fn bilinear_bounds(x: Self, y: Self, max_sq_x: f64, max_sq_y: f64) -> (Triple<T>, Triple<T>, Triple<T>) {
        let (tx1, tx2) = (x.a1.add(x.e1), x.a2.add(x.e2));
        let (ty1, ty2) = (y.a1.add(y.e1), y.a2.add(y.e2));
        let txinf = x.ainf.add(x.einf).min(Self::meas_inf(max_sq_x));
        let tyinf = y.ainf.add(y.einf).min(Self::meas_inf(max_sq_y));
        let axinf = x.ainf.min(txinf.add(x.einf));
        let ayinf = y.ainf.min(tyinf.add(y.einf));
        let pair = |a: T, b: T, c: T, d: T| a.mul(b).add(c.mul(d));

        let a1 = x.a2.mul(y.a2).min(x.a1.mul(ayinf)).min(axinf.mul(y.a1));
        let a2 = x.a2.mul(ayinf).min(axinf.mul(y.a2));
        let ainf = axinf.mul(ayinf);

        let p1 = pair(x.e2, y.a2, tx2, y.e2)
            .min(pair(x.a2, y.e2, x.e2, ty2))
            .min(pair(x.e1, ayinf, txinf, y.e1))
            .min(pair(axinf, y.e1, x.e1, tyinf))
            .min(pair(x.e1, ayinf, tx1, y.einf))
            .min(pair(axinf, y.e1, x.einf, ty1));
        let p2 = pair(x.e2, ayinf, txinf, y.e2).min(pair(axinf, y.e2, x.e2, tyinf));
        let pinf = pair(x.einf, ayinf, txinf, y.einf).min(pair(axinf, y.einf, x.einf, tyinf));

        let raw1 = tx2.mul(ty2).min(tx1.mul(tyinf)).min(txinf.mul(ty1));
        let raw2 = tx2.mul(tyinf).min(txinf.mul(ty2));
        let rawinf = txinf.mul(tyinf);
        ((a1, a2, ainf), (p1, p2, pinf), (raw1, raw2, rawinf))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn product(
        x: Self,
        y: Self,
        n: usize,
        sqr: bool,
        max_sq_x: f64,
        max_sq_y: f64,
        sum_sq_out: f64,
        max_sq_out: f64,
    ) -> Self {
        if !x.is_finite()
            || !y.is_finite()
            || !max_sq_x.is_finite()
            || !max_sq_y.is_finite()
            || !sum_sq_out.is_finite()
            || !max_sq_out.is_finite()
        {
            return Self::POISON;
        }
        let ((a1, a2, ainf), (p1, p2, pinf), (raw1, raw2, rawinf)) = Self::bilinear_bounds(x, y, max_sq_x, max_sq_y);
        let g = units_f64(if sqr { CSQR_GAMMA } else { GAMMA });
        // `|Z~_x Z~_y| <= |Z~_out| / (1 - g) + 2 SUBNORMAL_FLOOR`, and `1 / (1 - g) <= 1 + 2g`.
        let (inv_1mg, floor2) = (T::konst(1.0 + 2.0 * g), T::konst(2.0 * SUBNORMAL_FLOOR));
        let (m2_out, minf_out) = (Self::meas_l2(n, sum_sq_out), Self::meas_inf(max_sq_out));
        let raw2 = raw2.min(m2_out.mul(inv_1mg).add(floor2));
        let raw1 = raw1.min(raw2);
        let rawinf = rawinf.min(minf_out.mul(inv_1mg).add(floor2));
        let (g, f) = (T::konst(g), T::konst(SUBNORMAL_FLOOR));
        let out = SpectrumErrorOf {
            a1,
            a2,
            ainf,
            e1: p1.add(g.mul(raw1).add(f)),
            e2: p2.add(g.mul(raw2).add(f)),
            einf: pinf.add(g.mul(rawinf).add(f)),
            exact_int: x.exact_int && y.exact_int,
            exact_real: x.exact_real && y.exact_real,
        };
        out.settle(n, sum_sq_out, max_sq_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mul_add_term(
        acc: Self,
        fresh: bool,
        x: Self,
        y: Self,
        n: usize,
        sqr: bool,
        shifted: bool,
        scale: f64,
        max_sq_x: f64,
        max_sq_y: f64,
        sum_sq_out: f64,
        max_sq_out: f64,
    ) -> Self {
        if !scale.is_finite()
            || !x.is_finite()
            || !y.is_finite()
            || (!fresh && !acc.is_finite())
            || !max_sq_x.is_finite()
            || !max_sq_y.is_finite()
            || !sum_sq_out.is_finite()
            || !max_sq_out.is_finite()
        {
            return Self::POISON;
        }
        let abs_s = abs_f64(scale);
        let s = T::exact(abs_s);
        let post = shifted && !is_prescaled(abs_s);
        let acc_c = if fresh { 0.0 } else if shifted && !post { units_f64(CMADD_ACC) } else { U_F64 };
        let term_u = match (shifted, fresh, sqr, is_exact_pow2(scale)) {
            (false, true, false, true) => GAMMA,
            (false, true, false, false) | (false, false, false, true) => PLAIN_MUL_GEN_FRESH,
            (false, false, false, false) => PLAIN_MUL_GEN_ACC,
            (false, true, true, true) => CSQR_GAMMA,
            (false, true, true, false) | (false, false, true, true) => PLAIN_SQR_GEN_FRESH,
            (false, false, true, false) => PLAIN_SQR_GEN_ACC,
            (true, true, false, _) if post => MUL_SHIFT_POST_FRESH,
            (true, false, false, _) if post => MUL_SHIFT_POST_ACC_TERM,
            (true, true, true, _) if post => SQR_SHIFT_POST_FRESH,
            (true, false, true, _) if post => SQR_SHIFT_POST_ACC_TERM,
            (true, true, false, _) => MUL_SHIFT_FRESH,
            (true, false, false, _) => MUL_SHIFT_ACC_TERM,
            (true, true, true, _) => SQR_SHIFT_FRESH,
            (true, false, true, _) => SQR_SHIFT_ACC_TERM,
        };
        // `cmul(x, y)` / `csqr(x)` can underflow before `s` multiplies it (plain and prescaled kernels
        // alike: a prescaled twist has `|w| ~ |s|`), and the post-scaled kernel adds `cmul(p, w)`.
        let pre = if post { PRE_SCALE_FLOORS_POST_BILINEAR } else { PRE_SCALE_FLOORS_BILINEAR };
        let floor = Self::scaled_floor(s, pre);
        // `s` multiplies the term bounds, so they are rounded up first (no underflow is amplified).
        let ((a1, a2, ainf), (p1, p2, pinf), (r1, r2, rinf)) = Self::bilinear_bounds(x, y, max_sq_x, max_sq_y);
        let term = (
            (a1.finish(), a2.finish(), ainf.finish()),
            (p1.finish(), p2.finish(), pinf.finish()),
            (r1.finish(), r2.finish(), rinf.finish()),
        );
        Self::accumulate_term(
            acc,
            fresh,
            n,
            s,
            (T::konst(acc_c), T::konst(units_f64(term_u)), floor),
            term,
            x.exact_int && y.exact_int && is_exact_int(scale) && (fresh || acc.exact_int),
            x.exact_real && y.exact_real && (fresh || acc.exact_real),
            sum_sq_out,
            max_sq_out,
        )
    }
}

impl SpectrumError {
    // Error state after a forward transform of `x` into `n` points (`quant*`: pre-load i64 quantization).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_forward(
        n: usize,
        rho_f: f64,
        rho_b: f64,
        norm2: f64,
        norm1: f64,
        quant2: f64,
        quant1: f64,
        exact_int: bool,
        exact_real: bool,
    ) -> Self {
        if ![norm2, norm1, quant2, quant1].iter().all(|&v| v >= 0.0 && v.is_finite()) {
            return Self::POISON;
        }
        let (norm2, norm1, quant2, quant1) = (norm2 + 0.0, norm1 + 0.0, quant2 + 0.0, quant1 + 0.0);
        if n == 0 || (norm2 == 0.0 && norm1 == 0.0 && quant2 == 0.0 && quant1 == 0.0) {
            return SpectrumError { exact_int, exact_real, ..Self::ZERO };
        }
        let (e2, einf) = if n == 1 {
            (quant2, quant1)
        } else {
            (
                up_add_nonneg(up_add_nonneg(up_mul_nonneg(rho_f, norm2), SUBNORMAL_FLOOR), quant2),
                up_add_nonneg(up_add_nonneg(up_mul_nonneg(rho_b, norm1), SUBNORMAL_FLOOR), quant1),
            )
        };
        let (a2, ainf) = (up_add_nonneg(norm2, quant2), up_add_nonneg(norm1, quant1));
        let mut s = SpectrumError { a1: a2, a2, ainf, e1: e2, e2, einf, exact_int, exact_real };
        s.normalize(n);
        s
    }

    #[inline(always)]
    fn apply_scale(&mut self, n: usize, s: f64, round_c: f64, floor: f64) {
        let (t1, t2, tinf) = (up_add_nonneg(self.a1, self.e1), up_add_nonneg(self.a2, self.e2), up_add_nonneg(self.ainf, self.einf));
        self.a1 = up_mul_nonneg(s, self.a1);
        self.a2 = up_mul_nonneg(s, self.a2);
        self.ainf = up_mul_nonneg(s, self.ainf);
        self.e1 = up_add_nonneg(up_mul_nonneg(s, self.e1), up_add_nonneg(up_mul_nonneg(round_c, up_mul_nonneg(s, t1)), floor));
        self.e2 = up_add_nonneg(up_mul_nonneg(s, self.e2), up_add_nonneg(up_mul_nonneg(round_c, up_mul_nonneg(s, t2)), floor));
        self.einf = up_add_nonneg(up_mul_nonneg(s, self.einf), up_add_nonneg(up_mul_nonneg(round_c, up_mul_nonneg(s, tinf)), floor));
        self.normalize(n);
    }

    pub(crate) fn scale_real(&mut self, n: usize, scale: f64) {
        if !scale.is_finite() || !self.is_finite() {
            *self = Self::POISON;
            return;
        }
        if scale == 0.0 {
            *self = Self::ZERO;
            return;
        }
        let exact_p2 = is_exact_pow2(scale);
        self.exact_int = self.exact_int && is_exact_int(scale);
        self.apply_scale(n, abs_f64(scale), if exact_p2 { 0.0 } else { U_F64 }, Self::scale_floor(scale));
    }

    pub(crate) fn scale_complex(&mut self, n: usize, scale: super::simd::Complex) {
        if !(scale.re.is_finite() && scale.im.is_finite() && self.is_finite()) {
            *self = Self::POISON;
            return;
        }
        if scale.re == 0.0 && scale.im == 0.0 {
            *self = Self::ZERO;
            return;
        }
        if scale.im == 0.0 {
            self.scale_real(n, scale.re);
            return;
        }
        let (ar, ai) = (abs_f64(scale.re), abs_f64(scale.im));
        let mag = up_sqrt(up_add_nonneg(up_mul_nonneg(ar, ar), up_mul_nonneg(ai, ai)));
        self.exact_int = self.exact_int && is_exact_int(scale.re) && is_exact_int(scale.im);
        self.exact_real = false;
        self.apply_scale(n, mag, units_f64(GAMMA), SUBNORMAL_FLOOR);
    }

    pub(crate) fn shift_in_place(&mut self, n: usize, sum_sq: f64, max_sq: f64) {
        if !self.is_finite() {
            *self = Self::POISON;
            return;
        }
        let c = units_f64(SHIFT_FRESH);
        let (t1, t2, tinf) = (up_add_nonneg(self.a1, self.e1), up_add_nonneg(self.a2, self.e2), up_add_nonneg(self.ainf, self.einf));
        self.e1 = up_add_nonneg(self.e1, up_add_nonneg(up_mul_nonneg(c, t1), SUBNORMAL_FLOOR));
        self.e2 = up_add_nonneg(self.e2, up_add_nonneg(up_mul_nonneg(c, t2), SUBNORMAL_FLOOR));
        self.einf = up_add_nonneg(self.einf, up_add_nonneg(up_mul_nonneg(c, tinf), SUBNORMAL_FLOOR));
        self.tighten_measured(n, sum_sq, max_sq);
    }

    // Uniform bound `B` on `max_k |out[k] - exact[k]|` after inversion (`+Inf` if poisoned/near overflow).
    #[inline(always)]
    pub(crate) fn invert_bound(&self, n: usize, rho_b: f64) -> f64 {
        if !self.is_finite() {
            return f64::INFINITY;
        }
        if n == 0 || (self.a1 == 0.0 && self.e1 == 0.0) {
            return 0.0;
        }
        if n == 1 {
            return self.e1;
        }
        let t1 = up_add_nonneg(self.a1, self.e1);
        if up_mul_nonneg(n as f64, t1) >= OVERFLOW_CEIL {
            return f64::INFINITY;
        }
        let bwd = up_add_nonneg(up_mul_nonneg(rho_b, t1), SUBNORMAL_FLOOR);
        let pre = up_add_nonneg(self.e1, bwd);
        if n.is_power_of_two() {
            up_add_nonneg(pre, SUBNORMAL_FLOOR)
        } else {
            let sig = units_f64(SIGMA);
            up_add_nonneg(pre, up_add_nonneg(up_mul_nonneg(sig, up_add_nonneg(self.a1, pre)), SUBNORMAL_FLOOR))
        }
    }
}


#[inline(always)]
const fn error_k_parts(part: usize, twos: usize) -> u64 {
    error_k_parts_mu(part, twos, MU)
}

// `K` with a recombination of constant `mu` in place of `MU` (limb spectra's shifted terms).
#[inline(always)]
const fn error_k_parts_mu(part: usize, twos: usize, mu: u64) -> u64 {
    let (forward, backward) = stage_sums_parts(part, twos);
    let l = 2 * forward + mu + backward;
    let sigma = if part == 0 { 0 } else { SIGMA };
    let k = 2 * l + sigma;
    k + (k >> 19) + 1
}

// `K(m)` in units of `u / 2^16`, rounded up.
pub(crate) const fn error_k(m: usize) -> u64 {
    error_k_mu(m, MU)
}

// `K(m)` with the recombination constant `mu` (`MU`, `LIMB_MU_EVEN` or `LIMB_MU_ODD`).
pub(crate) const fn error_k_mu(m: usize, mu: u64) -> u64 {
    let Some((part, twos)) = size_parts(m) else {
        panic!("not a transform size");
    };
    error_k_parts_mu(part, twos, mu)
}

// `P * K^2 < 2^76` guarantees exact; `< 2^80` enters formal checked range.
pub(crate) const EXACT_NORM_LIMIT: u128 = 1u128 << 76;
pub(crate) const CHECKED_NORM_LIMIT: u128 = 1u128 << 80;

// Maximum shorter-operand length whose worst-case balanced-digit convolution coefficient stays
// safely below `2^50`: `|c_k| <= (4 * min_len + 2) * 2^30 <= (2^20 - 2) * 2^30 = 2^50 - 2^31`,
// leaving `2^31` headroom for FFT + scaling error (proven `< 2^30` by `candidate_within` below).
pub(crate) const MAX_CANDIDATE_MIN_LIMBS: usize = (1 << 18) - 1; // 262_143

// Exact integer test for `p <= (limit - 1) / k_sq` (`k_sq >= 1`), without `u128` division.
#[inline(always)]
pub(crate) const fn norm_within(p: u128, k_sq: u128, limit: u128) -> bool {
    match p.checked_mul(k_sq) {
        Some(v) => v < limit,
        None => false,
    }
}

#[cold]
#[inline(never)]
const fn candidate_within_slow(p: u128, k_sq: u128) -> bool {
    let root = p.isqrt();
    let root = if root * root < p { root + 1 } else { root };
    let k = k_sq.isqrt();
    match k.checked_mul(root) {
        Some(v) => v < (1u128 << 69),
        None => false,
    }
}

// Whether every scaled coefficient `s_k = c_k + e_k` of `(len_a, len_b)` on a transform with
// `K^2 = k_sq` stays strictly below `2^50` (inside `ROUND_MAGIC` and `limb_value` / SIMD carry):
// - `min(len_a, len_b) <= 262_143` guarantees `|c_k| <= 2^50 - 2^31`;
// - `K * ceil(sqrt(P)) < 2^69` guarantees `|e_k| <= K * 2^-39 * sqrt(P) < 2^30`.
// Combined: `|s_k| < 2^50 - 2^30 < 2^50`.
#[inline(always)]
pub(crate) const fn candidate_within(len_a: usize, len_b: usize, k_sq: u128) -> bool {
    let min = if len_a < len_b { len_a } else { len_b };
    if min > MAX_CANDIDATE_MIN_LIMBS {
        return false;
    }
    let p = norm_product(len_a, len_b);
    // `p >= 9` and `p * k_sq < 2^128` imply `k < 2^64` and `k * ceil(sqrt(p)) < 2^65 < 2^69`.
    if (p | k_sq) <= u64::MAX as u128 || p.checked_mul(k_sq).is_some() {
        return true;
    }
    candidate_within_slow(p, k_sq)
}

// The tier a planned `Product` of `(len_a, len_b)` limbs falls in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProductTier {
    Guaranteed,
    Checked,
    Verifiable,
}

// Max `P = (4 len_a + 3)(4 len_b + 3)` for guaranteed (`EXACT`) or checked (`CHECKED`) range.
pub(crate) const fn max_norm_product(digits: usize) -> u128 {
    let k = error_k(digits / 2) as u128;
    (EXACT_NORM_LIMIT - 1) / (k * k)
}

pub(crate) const fn max_checked_norm_product(digits: usize) -> u128 {
    let k = error_k(digits / 2) as u128;
    (CHECKED_NORM_LIMIT - 1) / (k * k)
}

// `Product`'s plan for `len_a` by `len_b` limbs under `costs`: `find_product_plan_extended`'s least
// size of the pair's tier, or the size of that tier `fastest_product_plan` measured faster.
pub(crate) const fn find_product_plan_with(len_a: usize, len_b: usize, costs: &ProductCosts) -> Option<(usize, u128)> {
    let Some(limbs) = len_a.checked_add(len_b) else { return None };
    let p = norm_product(len_a, len_b);
    match find_product_plan_extended(len_a, len_b, limbs, p) {
        Some(least) => Some(fastest_product_plan(len_a, len_b, limbs, p, least, costs)),
        None => None,
    }
}

// The most table words and digit words (`product_digit_words`: its scratch less the skew's skip) a
// plan holding `limbs` limbs may take: `PRODUCT_TABLE_LINE` and `PRODUCT_DIGIT_LINE`, so that its
// scratch is within `PRODUCT_SCRATCH_LINE`.
#[inline(always)]
const fn product_caps(limbs: usize) -> (u128, u128) {
    (
        PRODUCT_TABLE_LINE.0 as u128 * limbs as u128 + PRODUCT_TABLE_LINE.1 as u128,
        PRODUCT_DIGIT_LINE.0 as u128 * limbs as u128 + PRODUCT_DIGIT_LINE.1 as u128,
    )
}

// Whether a plan on `digits` holding `limbs` limbs keeps its tables and digit words within `product_caps`.
#[inline(always)]
const fn within_lines(limbs: usize, digits: usize) -> bool {
    let (table_cap, scratch_cap) = product_caps(limbs);
    match (product_table_words(digits), product_digit_words(digits)) {
        (Some(words), Some(scratch)) => words as u128 <= table_cap && scratch as u128 <= scratch_cap,
        _ => false,
    }
}

// `K^2` of the candidate `FFT_ODD_PARTS[part] << twos` limbs (`m = 2 * size` packed points).
#[inline(always)]
const fn candidate_k_sq(part: usize, twos: u32) -> u128 {
    let k = error_k_parts(part, twos as usize + 1) as u128;
    k * k
}

// Least `(digits, k_sq)` holding `limbs` limbs with `p K^2` in the guaranteed range, else in the
// checked range, among the sizes whose tables and digit words are within `product_caps(limbs)`.
// `Product` passes its pair's `(4 len_a + 3)(4 len_b + 3)`, a limb spectrum its squared weight budget.
pub(crate) const fn find_product_plan_for(limbs: usize, p: u128) -> Option<(usize, u128)> {
    let (mut best_exact, mut best_checked) = ((usize::MAX, 0u128), (usize::MAX, 0u128));
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let Some((size, twos)) = next_part_size(limbs, FFT_ODD_PARTS[part]) else {
            part += 1;
            continue;
        };
        let Some(digits) = size.checked_mul(4) else {
            part += 1;
            continue;
        };
        if digits >= best_exact.0 {
            part += 1;
            continue;
        }
        if within_lines(limbs, digits) {
            let k_sq = candidate_k_sq(part, twos);
            if norm_within(p, k_sq, EXACT_NORM_LIMIT) {
                best_exact = (digits, k_sq);
            } else if best_exact.0 == usize::MAX && digits < best_checked.0 && norm_within(p, k_sq, CHECKED_NORM_LIMIT) {
                best_checked = (digits, k_sq);
            }
        }
        part += 1;
    }
    let best = if best_exact.0 != usize::MAX { best_exact } else { best_checked };
    if best.0 != usize::MAX { Some(best) } else { None }
}

#[inline(always)]
const fn has_product_size_part<const PART: usize>(limbs: usize) -> bool {
    if let Some((size, _)) = next_part_size(limbs, FFT_ODD_PARTS[PART]) {
        if let Some(digits) = size.checked_mul(4) {
            if within_lines(limbs, digits) {
                return true;
            }
        }
    }
    false
}

// Whether any supported product transform holds `limbs` limbs within `product_caps(limbs)`
// (distinguishes `TooLarge` from `Imprecise` in `plan_product`).
pub(crate) const fn has_product_size(limbs: usize) -> bool {
    const { assert!(FFT_ODD_PARTS.len() == 10) };
    has_product_size_part::<0>(limbs)
        || has_product_size_part::<1>(limbs)
        || has_product_size_part::<2>(limbs)
        || has_product_size_part::<3>(limbs)
        || has_product_size_part::<4>(limbs)
        || has_product_size_part::<5>(limbs)
        || has_product_size_part::<6>(limbs)
        || has_product_size_part::<7>(limbs)
        || has_product_size_part::<8>(limbs)
        || has_product_size_part::<9>(limbs)
}

#[inline(always)]
const fn step_extended_part<const PART: usize>(
    limbs: usize,
    p: u128,
    can_verify: bool,
    best_exact: &mut (usize, u128),
    best_checked: &mut (usize, u128),
    best_verifiable: &mut (usize, u128),
) {
    let Some((size, twos)) = next_part_size(limbs, FFT_ODD_PARTS[PART]) else {
        return;
    };
    let Some(digits) = size.checked_mul(4) else {
        return;
    };
    if digits >= best_exact.0 {
        return;
    }
    if within_lines(limbs, digits) {
        let k_sq = candidate_k_sq(PART, twos);
        let prod = p.checked_mul(k_sq);
        if matches!(prod, Some(v) if v < EXACT_NORM_LIMIT) {
            *best_exact = (digits, k_sq);
        } else if best_exact.0 == usize::MAX {
            if digits < best_checked.0 && matches!(prod, Some(v) if v < CHECKED_NORM_LIMIT) {
                *best_checked = (digits, k_sq);
            } else if can_verify
                && best_checked.0 == usize::MAX
                && digits < best_verifiable.0
                && (prod.is_some() || candidate_within_slow(p, k_sq))
            {
                *best_verifiable = (digits, k_sq);
            }
        }
    }
}

// Least `(digits, k_sq)` for `Product` of `(len_a, len_b)` limbs (`limbs = len_a + len_b`,
// `p = norm_product(len_a, len_b)`): prefers guaranteed, then formally checked, then verifiable
// (`candidate_within`, safe `2^50` coefficient range), all within `product_caps(limbs)`.
// Pairs in the guaranteed or checked tiers get the exact same size as `find_product_plan_for`.
const fn find_product_plan_extended(len_a: usize, len_b: usize, limbs: usize, p: u128) -> Option<(usize, u128)> {
    const { assert!(FFT_ODD_PARTS.len() == 10) };
    let can_verify = (if len_a < len_b { len_a } else { len_b }) <= MAX_CANDIDATE_MIN_LIMBS;
    let mut best_exact = (usize::MAX, 0u128);
    let mut best_checked = (usize::MAX, 0u128);
    let mut best_verifiable = (usize::MAX, 0u128);
    step_extended_part::<0>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<1>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<2>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<3>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<4>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<5>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<6>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<7>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<8>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    step_extended_part::<9>(limbs, p, can_verify, &mut best_exact, &mut best_checked, &mut best_verifiable);
    let best = if best_exact.0 != usize::MAX {
        best_exact
    } else if best_checked.0 != usize::MAX {
        best_checked
    } else {
        best_verifiable
    };
    if best.0 != usize::MAX { Some(best) } else { None }
}

// --- Product plan cost (PERF2-L2) ---
//
// The least size is not always the fastest: a transform with radix-5 or several odd outer stages
// can cost more than the next sizes up (on the M1, `60 = 15 * 2^2` limbs takes 1.6x the time of
// `64`, `180 = 45 * 2^2` 1.35x that of `192`). Where the backend `Product` runs on has measured costs
// (`product_costs`: AArch64 with `fcma` today; x86-64 AVX2+FMA has a slot, still zeros),
// `Product`'s plan takes the size `fastest_product_plan` finds instead of the least, among the same
// sizes the least was chosen from (within `product_caps` of the pair's limbs, so `table_len` and
// `scratch_len` stay within the public lines) and of the least's own tier, so every public answer
// on lengths (`is_guaranteed`, `is_checked`, `Imprecise`, `TooLarge`) is the least's:
// - a guaranteed pair takes only sizes that guarantee it;
// - a checked pair takes only sizes whose `K` is at most the least's, so its tier is unchanged (it
//   can never be guaranteed: no size within the lines is) and its a-priori bound
//   `B = K u ||a|| ||b||` does not grow: the norm check before any transform refuses only operands
//   the least size would refuse too. The final test `B + d < 1` runs on the transform taken, with
//   that transform's own measured rounding distance `d`, so a call near the limit may be proven on
//   one size and `Unproven` on the other (either way never `Ok` with a wrong product).
// A larger size is taken only when its cost is below the least's by `COST_MARGIN_PCT` percent, so
// measurement noise does not move a plan. Limb spectra (`find_product_plan_for`) keep the least.
// The costs are the kernels' as they stand: a change to a kernel, a pass's choice or the default
// `Tuning` can make entries stale (a slower move costs speed, never exactness), so re-measure the
// table after one.

// A cost table: `[part][twos]` is the measured `Product::mul` time on the size
// `FFT_ODD_PARTS[part] << twos` limbs, in hundredths of a nanosecond per limb, for a guaranteed pair
// filling it (`len_a + len_b` the size, `len_a` its half or the largest power-of-two fraction of it
// the size guarantees, so no entry pays the per-call check), the least of two interleaved sweeps'
// minima. 0 where not measured: a plan whose least size has no cost keeps it, and a size without one
// is never taken. `examples/cost_sweep.rs` measures a table on the machine it runs on and re-times
// every move it makes (`scripts/x86-cost.sh` runs it on x86-64).
pub(crate) const COST_TWOS: usize = 21;
pub(crate) type CostTable = [[u16; COST_TWOS]; FFT_ODD_PARTS.len()];

// A backend's cost table, its `may_move` mask and its chunk model ("Chunked lopsided products"),
// all built at compile time. `may_move[odd / 2]` bit `twos` says whether some larger size whose
// digit words are within `PRODUCT_DIGIT_LINE` of `odd << twos` limbs `beats` it. A plan whose least
// size that is holds at most as many limbs, so a size past those is never its candidate. Where none
// beats it (every size, on an unmeasured backend) the plan stays there after one lookup.
pub(crate) struct ProductCosts {
    cost: CostTable,
    may_move: [u32; 23],
    // Whether cached plans may chunk lopsided products on this table: `new`'s `chunked` (the chunk
    // model calibrated on this backend) and some size measured.
    #[cfg(feature = "std")]
    chunked: bool,
    // The sizes `search_chunk_plan` walks (the first `chunk_count`, ascending): the cost frontier.
    #[cfg(feature = "std")]
    chunk_sizes: [ChunkSize; COST_SIZES],
    #[cfg(feature = "std")]
    chunk_count: usize,
}
const _: () = assert!(FFT_ODD_PARTS[FFT_ODD_PARTS.len() - 1] / 2 < 23 && COST_TWOS <= 32);

// The sizes a cost table holds.
#[cfg(feature = "std")]
const COST_SIZES: usize = FFT_ODD_PARTS.len() * COST_TWOS;

impl ProductCosts {
    // `cost` with its move mask, and with the chunk model on where `chunked` (and some size is
    // measured).
    pub(crate) const fn new(cost: CostTable, chunked: bool) -> ProductCosts {
        let mut costs = ProductCosts {
            cost,
            may_move: [0; 23],
            #[cfg(feature = "std")]
            chunked: false,
            #[cfg(feature = "std")]
            chunk_sizes: [ChunkSize { k_sq: 0, size: 0, per_limb: 0, floor_per_limb: 0 }; COST_SIZES],
            #[cfg(feature = "std")]
            chunk_count: 0,
        };
        #[cfg(feature = "std")]
        costs.chunk_frontier(chunked);
        #[cfg(not(feature = "std"))]
        let _ = chunked;
        let mut part = 0;
        while part < FFT_ODD_PARTS.len() {
            let mut twos = 0;
            while twos < COST_TWOS as u32 {
                let (size, least_cost) = (FFT_ODD_PARTS[part] << twos, costs.cost(part, twos));
                let scratch_cap = product_caps(size).1;
                let mut other = 0;
                while least_cost != 0 && other < FFT_ODD_PARTS.len() {
                    let mut other_twos = 0;
                    while other_twos < COST_TWOS as u32 {
                        let larger = FFT_ODD_PARTS[other] << other_twos;
                        let held = match product_digit_words(4 * larger) {
                            Some(words) => words as u128 <= scratch_cap,
                            None => false,
                        };
                        if larger > size && held && beats(costs.cost(other, other_twos), least_cost) {
                            costs.may_move[FFT_ODD_PARTS[part] / 2] |= 1 << twos;
                        }
                        other_twos += 1;
                    }
                    other += 1;
                }
                twos += 1;
            }
            part += 1;
        }
        costs
    }

    // `chunk_sizes`: every size with a measured cost that costs less than every larger size, by
    // size, each with its `floor_per_limb` (the least entry of it and every size above it); and
    // `chunked` when `chunked` and there is one.
    #[cfg(feature = "std")]
    const fn chunk_frontier(&mut self, chunked: bool) {
        // Every size with a cost, by size: `(cost, entry)` (insertion; every size is distinct).
        let mut sizes = [(0u64, ChunkSize { k_sq: 0, size: 0, per_limb: 0, floor_per_limb: 0 }); COST_SIZES];
        let (mut count, mut part) = (0, 0);
        while part < FFT_ODD_PARTS.len() {
            let mut twos = 0;
            while twos < COST_TWOS {
                let per_limb = self.cost[part][twos];
                if per_limb != 0 {
                    let size = FFT_ODD_PARTS[part] << twos;
                    assert!(size as u64 <= u32::MAX as u64);
                    let mut at = count;
                    while at > 0 && sizes[at - 1].1.size as usize > size {
                        sizes[at] = sizes[at - 1];
                        at -= 1;
                    }
                    let k_sq = candidate_k_sq(part, twos as u32);
                    let entry = ChunkSize { k_sq, size: size as u32, per_limb, floor_per_limb: per_limb };
                    sizes[at] = (self.cost(part, twos as u32), entry);
                    count += 1;
                }
                twos += 1;
            }
            part += 1;
        }
        // The frontier: a size some larger one costs no more than is left out.
        let mut at = 0;
        while at < count {
            let mut above = at + 1;
            while above < count && sizes[above].0 > sizes[at].0 {
                above += 1;
            }
            if above == count {
                self.chunk_sizes[self.chunk_count] = sizes[at].1;
                self.chunk_count += 1;
            }
            at += 1;
        }
        let mut at = self.chunk_count;
        while at > 1 {
            at -= 1;
            if self.chunk_sizes[at].floor_per_limb < self.chunk_sizes[at - 1].floor_per_limb {
                self.chunk_sizes[at - 1].floor_per_limb = self.chunk_sizes[at].floor_per_limb;
            }
        }
        self.chunked = chunked && self.chunk_count != 0;
    }

    // The cost of a plan on `FFT_ODD_PARTS[part] << twos` limbs, in hundredths of a nanosecond (0:
    // unknown).
    #[inline(always)]
    pub(crate) const fn cost(&self, part: usize, twos: u32) -> u64 {
        if twos as usize >= COST_TWOS {
            return 0;
        }
        self.cost[part][twos as usize] as u64 * ((FFT_ODD_PARTS[part] as u64) << twos)
    }

    // Whether some plan may move: some size beats a smaller one.
    pub(crate) const fn moves(&self) -> bool {
        let mut i = 0;
        while i < self.may_move.len() {
            if self.may_move[i] != 0 {
                return true;
            }
            i += 1;
        }
        false
    }

    pub(crate) const fn table(&self) -> &CostTable {
        &self.cost
    }

    // Whether cached plans may chunk lopsided products on this table.
    #[cfg(all(test, feature = "std"))]
    pub(crate) const fn chunked(&self) -> bool {
        self.chunked
    }
}

// AArch64 with the `fcma` kernels (`aarch64-apple-darwin` by default): an Apple M1 P-core at the
// default `Tuning`, sizes from 8 to `2^20` limbs. Run to run the entries agree within 0.1% (median)
// and 2.3% (worst), well inside `COST_MARGIN_PCT`; every move they make was confirmed on the M1 at
// the moved lengths themselves (balanced `mul` and `sqr`, both faster by 4-42%).
pub(crate) const NEON_FCMA_COST: CostTable = [
    // twos: 0     1     2     3     4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20
    /*  1 */ [   0,    0,    0, 1331, 1124, 1001, 1015, 1087, 1168, 1283, 1379, 1550, 1688, 1847, 1958, 2156, 2262, 2512, 2802, 2986, 3367],
    /*  3 */ [   0,    0, 2118, 1290, 1392, 1217, 1276, 1340, 1416, 1599, 1711, 1869, 1993, 2153, 2276, 2494, 2625, 2920, 3296,    0,    0],
    /*  5 */ [   0, 1867, 1864, 1234, 1405, 1280, 1358, 1421, 1564, 1690, 1810, 1959, 2081, 2256, 2420, 2667, 2804, 3092,    0,    0,    0],
    /*  7 */ [   0, 1668, 1784, 1243, 1443, 1342, 1418, 1496, 1636, 1778, 1879, 2037, 2166, 2343, 2615, 2865, 3008, 3290,    0,    0,    0],
    /*  9 */ [2216, 1592, 1766, 1268, 1486, 1382, 1466, 1564, 1695, 1920, 2009, 2158, 2279, 2447, 2613, 2885, 3112,    0,    0,    0,    0],
    /* 15 */ [2035, 1463, 1765, 1308, 1539, 1463, 1550, 1686, 1852, 2011, 2099, 2238, 2384, 2594, 2796, 3026, 3263,    0,    0,    0,    0],
    /* 21 */ [2063, 1439, 1777, 1359, 1595, 1526, 1622, 1768, 1927, 2086, 2181, 2323, 2472, 2697, 2998, 3230,    0,    0,    0,    0,    0],
    /* 25 */ [1876, 1439, 1791, 1372, 1612, 1549, 1658, 1820, 1945, 2091, 2182, 2336, 2498, 2721, 2981, 3243,    0,    0,    0,    0,    0],
    /* 27 */ [1721, 1429, 1786, 1395, 1640, 1576, 1710, 1916, 2047, 2206, 2296, 2433, 2589, 2789, 3035, 3428,    0,    0,    0,    0,    0],
    /* 45 */ [1777, 1457, 1832, 1470, 1719, 1668, 1817, 2062, 2148, 2283, 2370, 2539, 2702, 2945, 3231,    0,    0,    0,    0,    0,    0],
];

// x86-64 on the AVX2+FMA kernels (dispatch mode 4: builds compiled with AVX2+FMA, and generic
// builds on an AVX2+FMA CPU without AVX-512F+DQ+VL): an i7-8750H at a
// fixed 2.2 GHz (turbo off), sizes from 8 to `2^20` limbs, measured by `scripts/x86-cost.sh --generic`
// (the shipped run-time-dispatch build). Run to run the entries agree within 0.2% (median) and 5.7%
// (worst); every move they make was confirmed at the moved lengths themselves (balanced `mul` and
// `sqr`, both faster by 4-63%). A `target-cpu=native` build measured the same table within 1.1%
// (median) and made the same moves but one (45 limbs moves to 50 there, to 48 or 56 here).
pub(crate) const AVX2_FMA_COST: CostTable = [
    // twos: 0     1     2     3     4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20
    /*  1 */ [   0,    0,    0, 4331, 3075, 2428, 2280, 2243, 2360, 2688, 3021, 3243, 3586, 3970, 4518, 4718, 5344, 5916, 7132, 7680, 8738],
    /*  3 */ [   0,    0, 6043, 3205, 3093, 2559, 2618, 2678, 3041, 3242, 3663, 3938, 4352, 4716, 5316, 5830, 6923, 7515, 8628,    0,    0],
    /*  5 */ [   0, 5239, 4707, 2785, 2850, 2527, 2677, 2831, 3142, 3344, 3804, 4129, 4454, 4813, 5568, 6112, 7352, 7580,    0,    0,    0],
    /*  7 */ [   0, 4373, 4136, 2603, 2749, 2528, 2719, 2980, 3263, 3542, 3916, 4255, 4538, 4964, 5864, 6415, 7397, 7846,    0,    0,    0],
    /*  9 */ [9119, 4091, 4112, 2632, 2875, 2686, 2973, 3287, 3604, 3872, 4401, 4722, 5029, 5539, 6671, 7394, 8570,    0,    0,    0,    0],
    /* 15 */ [8977, 3398, 3670, 2586, 2903, 2791, 3109, 3402, 3737, 4110, 4543, 4819, 5179, 6002, 7277, 7690, 8516,    0,    0,    0,    0],
    /* 21 */ [8805, 3061, 3503, 2553, 2912, 2876, 3184, 3521, 3913, 4260, 4639, 4937, 5481, 6508, 7288, 7768,    0,    0,    0,    0,    0],
    /* 25 */ [7770, 2975, 3484, 2601, 2983, 2952, 3277, 3637, 3982, 4306, 4669, 4903, 5662, 6372, 7497, 7747,    0,    0,    0,    0,    0],
    /* 27 */ [7030, 3056, 3554, 2687, 3068, 3174, 3598, 3910, 4344, 4769, 5159, 5434, 6162, 7143, 8257, 8844,    0,    0,    0,    0,    0],
    /* 45 */ [7252, 2878, 3526, 2762, 3236, 3310, 3681, 4063, 4609, 4883, 5225, 5754, 6574, 7617, 8574,    0,    0,    0,    0,    0,    0],
];

// x86-64 on the AVX-512 kernels (dispatch mode 8): measured on GCP c4-standard-8 (Intel Xeon
// Platinum 8581C, Emerald Rapids, 16 to 65,536 limbs) by `examples/cost_sweep`, with boundary
// columns (8..15 and >65,536 limbs) provisionally scaled from `AVX2_FMA_COST` until a full
// 8..2^20 post-O1-O5 `examples/cost_sweep -- table` refresh on AVX-512 hardware. `cost_sweep chunks`
// verified every chunked shape 1.15-1.76x faster with worst model optimism +6.6% (< CHUNK_MARGIN_PCT).
pub(crate) const AVX512_COST: CostTable = [
    // twos: 0     1     2     3     4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20
    /*  1 */ [   0,    0,    0, 2242, 1592, 1149, 1009,  985, 1005, 1074, 1133, 1268, 1404, 1443, 1676, 1974, 2649, 2933, 3535, 3807, 4331],
    /*  3 */ [   0,    0, 2576, 1366, 1260, 1094, 1121, 1129, 1210, 1285, 1395, 1488, 1669, 1856, 2397, 2629, 3122, 3389, 3890,    0,    0],
    /*  5 */ [   0, 1598, 1436, 1204, 1202, 1081, 1137, 1154, 1251, 1323, 1399, 1509, 1772, 2105, 2435, 2673, 3215, 3315,    0,    0,    0],
    /*  7 */ [   0, 1268, 1199, 1115, 1179, 1103, 1158, 1184, 1282, 1337, 1419, 1563, 1922, 2308, 2726, 2983, 3439, 3648,    0,    0,    0],
    /*  9 */ [5858, 2628, 1209, 1100, 1199, 1158, 1235, 1277, 1420, 1491, 1584, 1747, 2146, 2364, 2847, 3155, 3657,    0,    0,    0,    0],
    /* 15 */ [6533, 2473, 1091, 1080, 1236, 1182, 1268, 1328, 1431, 1508, 1623, 1933, 2533, 2936, 3559, 3761, 4165,    0,    0,    0,    0],
    /* 21 */ [3524, 2323, 1061, 1088, 1239, 1211, 1312, 1358, 1443, 1554, 1721, 2110, 2342, 2781, 3115, 3320,    0,    0,    0,    0,    0],
    /* 25 */ [3085, 2603, 1057, 1095, 1243, 1219, 1325, 1361, 1453, 1537, 1763, 2237, 2583, 2907, 3421, 3535,    0,    0,    0,    0,    0],
    /* 27 */ [2823, 2261, 1082, 1153, 1306, 1291, 1440, 1513, 1595, 1703, 1957, 2476, 2808, 3255, 3762, 4030,    0,    0,    0,    0,    0],
    /* 45 */ [2798, 2250, 1117, 1165, 1334, 1346, 1467, 1505, 1622, 1804, 2209, 2433, 2779, 3220, 3625,    0,    0,    0,    0,    0,    0],
];

// The backends' tables, each with its `may_move` mask and chunk frontier built at compile time. The
// chunk model ("Chunked lopsided products": a chunk costs three quarters of a `mul` on its size,
// `CHUNK_MARGIN_PCT`, `CHUNK_MIN_LIMBS`, `CHUNK_MIN_RATIO`) was calibrated on the M1 and holds on
// both tables: `cost_sweep chunks` (run by `scripts/x86-cost.sh`) measured its predicted whole /
// chunked ratios on the i7-8750H within +7.7% (generic build) and +5.3% (native) of the measured
// ones, inside `CHUNK_MARGIN_PCT`; every chunked shape there measured 1.19-3.2x faster than whole
// (generic build).
pub(crate) static NEON_FCMA_COSTS: ProductCosts = ProductCosts::new(NEON_FCMA_COST, true);
pub(crate) static AVX2_FMA_COSTS: ProductCosts = ProductCosts::new(AVX2_FMA_COST, true);
pub(crate) static AVX512_COSTS: ProductCosts = ProductCosts::new(AVX512_COST, true);
// Unmeasured backends: every plan is the least size, and nothing is chunked. The `const` tier
// queries plan on it.
pub(crate) static NO_COSTS: ProductCosts = ProductCosts::new([[0; COST_TWOS]; FFT_ODD_PARTS.len()], false);

// The table of the backend `Product`'s kernels run on in this process (`by_arch!`'s mode), for
// mode `dispatch`: AArch64 NEON with `fcma` (2, fixed at compile time), x86-64 AVX2+FMA (4) and
// AVX-512 (8); none elsewhere (AVX2 without FMA, NEON without `fcma`, wasm, scalar).
#[inline(always)]
pub(crate) const fn costs_for_mode(dispatch: usize) -> &'static ProductCosts {
    match dispatch {
        2 if cfg!(all(target_arch = "aarch64", target_feature = "fcma")) => &NEON_FCMA_COSTS,
        4 if cfg!(target_arch = "x86_64") => &AVX2_FMA_COSTS,
        8 if cfg!(target_arch = "x86_64") => &AVX512_COSTS,
        _ => &NO_COSTS,
    }
}

// The table of this process's production backend (`simd::production_mode`, never a test's
// `cap_lanes`): fixed for the process, so `Product::new`, `new_in` and `table_len` always plan the
// same size. Only `found` CPUID bits are read at run time (x86-64 builds not compiled with both
// AVX2 and FMA, which `widest_mode` detects); elsewhere the mode, and with it the table, is a
// compile-time constant. Tests may replace it on their own
// thread (`force_product_costs`).
#[inline(always)]
pub(crate) fn product_costs() -> &'static ProductCosts {
    #[cfg(all(test, feature = "std"))]
    if let Some(forced) = FORCED_COSTS.with(|c| c.get()) {
        return forced;
    }
    costs_for_mode(crate::simd::production_mode())
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static FORCED_COSTS: core::cell::Cell<Option<&'static ProductCosts>> = const { core::cell::Cell::new(None) };
}

// Test-only: plan this thread's products on `costs` (`None`: the backend's own table).
#[cfg(all(test, feature = "std"))]
pub(crate) fn force_product_costs(costs: Option<&'static ProductCosts>) {
    FORCED_COSTS.with(|c| c.set(costs));
    crate::product::forget_chunking();
}

// A larger size must cost this many percent less than the least one to replace it.
pub(crate) const COST_MARGIN_PCT: u64 = 4;

/// Not API (`dev`): a `Product` plan cost table, for `examples/cost_sweep.rs`, which measures one on
/// the machine it runs on and re-times the moves it makes. `[part][twos]` is the size
/// `FFT_ODD_PARTS[part] << twos` limbs, in hundredths of a nanosecond per limb, 0 where not measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProductCostTable(pub [[u16; COST_TWOS]; FFT_ODD_PARTS.len()]);

impl ProductCostTable {
    /// The number of `twos` columns (`2^0` to `2^20`).
    pub const TWOS: usize = COST_TWOS;
    /// How many percent less a larger size must cost to take a plan.
    pub const MARGIN_PCT: u64 = COST_MARGIN_PCT;
    /// How many percent less a chunked product must cost than the whole one to be chunked.
    #[cfg(feature = "std")]
    pub const CHUNK_MARGIN_PCT: u64 = CHUNK_MARGIN_PCT as u64;

    /// The table `Product` plans on in this process (its production backend's), and that table's
    /// name in `bound.rs`, or `None` when the backend has no table slot (every plan the least size).
    /// [`chunks_active`](Self::chunks_active) says whether its chunk model is on.
    pub fn active() -> (ProductCostTable, Option<&'static str>) {
        let costs = product_costs();
        let name = if core::ptr::eq(costs, &NEON_FCMA_COSTS) {
            Some("NEON_FCMA_COST")
        } else if core::ptr::eq(costs, &AVX2_FMA_COSTS) {
            Some("AVX2_FMA_COST")
        } else if core::ptr::eq(costs, &AVX512_COSTS) {
            Some("AVX512_COST")
        } else {
            None
        };
        (ProductCostTable(*costs.table()), name)
    }

    /// Whether cached plans in this process may chunk lopsided products (the active table's chunk
    /// model is on).
    #[cfg(feature = "std")]
    pub fn chunks_active() -> bool {
        product_costs().chunked
    }

    /// The plans this table makes ([`CostPlanner::digits`]), and the chunks its cost model picks
    /// with the model on ([`CostPlanner::chunks`]).
    pub fn planner(&self) -> CostPlanner {
        CostPlanner(ProductCosts::new(self.0, true))
    }

    /// The table as `bound.rs` writes it: `pub(crate) const {name}: CostTable = [`, the `twos`
    /// header, one row per odd part, `];`.
    #[cfg(feature = "std")]
    pub fn to_rust(&self, name: &str) -> std::string::String {
        use core::fmt::Write;
        let mut out = std::format!("pub(crate) const {name}: CostTable = [\n    // twos: 0");
        (1..COST_TWOS).for_each(|twos| write!(out, "{twos:>6}").unwrap());
        for (odd, row) in FFT_ODD_PARTS.iter().zip(&self.0) {
            write!(out, "\n    /* {odd:>2} */ [").unwrap();
            for (twos, cost) in row.iter().enumerate() {
                write!(out, "{}{cost:>4}", if twos == 0 { "" } else { ", " }).unwrap();
            }
            out.push_str("],");
        }
        out.push_str("\n];\n");
        out
    }

    /// Reads the rows `to_rust` writes (`/* odd */ [costs],`, in `FFT_ODD_PARTS` order) from `text`,
    /// ignoring every other line.
    #[cfg(feature = "std")]
    pub fn parse(text: &str) -> Result<ProductCostTable, std::string::String> {
        let mut table = [[0u16; COST_TWOS]; FFT_ODD_PARTS.len()];
        let mut part = 0;
        for line in text.lines() {
            let Some((head, rest)) = line.trim().strip_prefix("/*").and_then(|l| l.split_once("*/")) else { continue };
            let Some(row) = rest.trim().strip_prefix('[').and_then(|r| r.trim_end().strip_suffix("],")) else { continue };
            let odd: usize = head.trim().parse().map_err(|_| std::format!("bad row label in `{line}`"))?;
            if part >= FFT_ODD_PARTS.len() || FFT_ODD_PARTS[part] != odd {
                return Err(std::format!("row `/* {odd} */` out of `FFT_ODD_PARTS` order"));
            }
            let costs: Result<std::vec::Vec<u16>, _> = row.split(',').map(|c| c.trim().parse::<u16>()).collect();
            match costs {
                Ok(costs) if costs.len() == COST_TWOS => table[part].copy_from_slice(&costs),
                _ => return Err(std::format!("row `/* {odd} */` needs {COST_TWOS} costs under 65,536")),
            }
            part += 1;
        }
        if part != FFT_ODD_PARTS.len() {
            return Err(std::format!("found {part} of {} rows", FFT_ODD_PARTS.len()));
        }
        Ok(ProductCostTable(table))
    }
}

/// Not API (`dev`): a [`ProductCostTable`] ready to plan (its move mask and chunk frontier built).
pub struct CostPlanner(ProductCosts);

impl CostPlanner {
    /// The 16-bit digits `Product::new(len_a, len_b)` would plan on this table (0 for an empty
    /// operand), `None` where planning refuses the pair.
    pub fn digits(&self, len_a: usize, len_b: usize) -> Option<usize> {
        product_plan_with(len_a, len_b, &self.0).map(|(digits, _)| digits)
    }

    /// The least size of the pair's tier, the plan of a table without costs.
    pub fn least_digits(len_a: usize, len_b: usize) -> Option<usize> {
        product_plan_with(len_a, len_b, &NO_COSTS).map(|(digits, _)| digits)
    }

    /// Whether any plan on this table can move off its least size.
    pub fn moves(&self) -> bool {
        self.0.moves()
    }

    /// `(chunk_digits, c)`: the chunks this table's cost model (on) picks for a `mul` of `short <=
    /// long` limbs on a plan of `digits`, or `None` for the whole product.
    #[cfg(feature = "std")]
    pub fn chunks(&self, short: usize, long: usize, digits: usize) -> Option<(usize, usize)> {
        if !may_chunk(short, long, &self.0) {
            return None;
        }
        search_chunk_plan(short, long, digits, &self.0)
    }

    /// Like [`chunks`](Self::chunks), using `tuning`'s thread budget and parallel thresholds.
    #[cfg(feature = "std")]
    pub fn chunks_with(&self, short: usize, long: usize, digits: usize, tuning: &crate::Tuning) -> Option<(usize, usize)> {
        if !may_chunk(short, long, &self.0) {
            return None;
        }
        let budget = crate::par::effective_threads(tuning);
        search_chunk_plan_par(short, long, digits, &self.0, tuning, budget)
    }

    /// Where a pair's plan may change along a limb sum, on any table: for pairs of `limbs` limbs in
    /// all, `len_a` from 1 to `limbs / 2`, the ascending `len_a` at which a new run starts (1 first,
    /// empty when `limbs < 2`). Every table plans each run on one size, least or moved: a plan
    /// depends on the pair only through `limbs` and whether `(4 len_a + 3)(4 len_b + 3)` is within
    /// each candidate size's guaranteed and checked range, and that product grows with `len_a` up to
    /// `limbs / 2`. So one `len_a` per run (its last, the most balanced) finds every plan of the sum.
    #[cfg(feature = "std")]
    pub fn splits(limbs: usize) -> std::vec::Vec<usize> {
        let half = limbs / 2;
        if half == 0 {
            return std::vec::Vec::new();
        }
        let mut splits = std::vec![1];
        for (part, &odd) in FFT_ODD_PARTS.iter().enumerate() {
            let Some((_, twos)) = next_part_size(limbs, odd) else { continue };
            let k_sq = candidate_k_sq(part, twos);
            for limit in [EXACT_NORM_LIMIT, CHECKED_NORM_LIMIT] {
                let within = |len_a: usize| norm_within(norm_product(len_a, limbs - len_a), k_sq, limit);
                if !within(1) || within(half) {
                    continue;
                }
                // The first `len_a` out of the range: `within(lo)`, not `within(hi)`.
                let (mut lo, mut hi) = (1, half);
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if within(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                splits.push(hi);
            }
        }
        // Verifiable -> Imprecise transition at `min(len_a, len_b) == MAX_CANDIDATE_MIN_LIMBS + 1`.
        let cand_edge = MAX_CANDIDATE_MIN_LIMBS + 1;
        if cand_edge <= half {
            splits.push(cand_edge);
        }
        splits.sort_unstable();
        splits.dedup();
        splits
    }
}

// Whether `cost` (a larger size's) beats `least_cost` by `COST_MARGIN_PCT`, exact in integers (costs
// are under `2^42`).
#[inline(always)]
const fn beats(cost: u64, least_cost: u64) -> bool {
    cost != 0 && cost * 100 < least_cost * (100 - COST_MARGIN_PCT)
}

// Among the sizes `find_product_plan_extended` chose `least` from, those of its tier,
// the one of least cost in `costs` if it `beats` `least`'s; else `least`.
#[inline(always)]
const fn fastest_product_plan(
    len_a: usize,
    len_b: usize,
    limbs: usize,
    p: u128,
    least: (usize, u128),
    costs: &ProductCosts,
) -> (usize, u128) {
    let size = least.0 / 4;
    let twos = size.trailing_zeros();
    if twos >= COST_TWOS as u32 || costs.may_move[(size >> twos) / 2] & (1 << twos) == 0 {
        return least;
    }
    search_faster_plan(len_a, len_b, limbs, p, least, costs)
}

// `fastest_product_plan`'s search, for a `least` some size may beat.
#[inline(never)]
const fn search_faster_plan(
    len_a: usize,
    len_b: usize,
    limbs: usize,
    p: u128,
    least: (usize, u128),
    costs: &ProductCosts,
) -> (usize, u128) {
    let Some((part, twos)) = size_parts(least.0 / 4) else { return least };
    let least_cost = costs.cost(part, twos as u32);
    let guaranteed = norm_within(p, least.1, EXACT_NORM_LIMIT);
    let checked = !guaranteed && norm_within(p, least.1, CHECKED_NORM_LIMIT);
    let (mut best, mut best_cost) = (least, least_cost);
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        if let Some((size, twos)) = next_part_size(limbs, FFT_ODD_PARTS[part]) {
            let cost = costs.cost(part, twos);
            // A size with a cost is under `2^21` limbs, so `4 * size` cannot overflow.
            if beats(cost, least_cost) && (best.0 == least.0 || cost < best_cost) && within_lines(limbs, 4 * size) {
                let k_sq = candidate_k_sq(part, twos);
                let same_tier = if guaranteed {
                    norm_within(p, k_sq, EXACT_NORM_LIMIT)
                } else if checked {
                    k_sq <= least.1
                } else {
                    candidate_within(len_a, len_b, k_sq)
                };
                if same_tier {
                    (best, best_cost) = ((4 * size, k_sq), cost);
                }
            }
        }
        part += 1;
    }
    best
}

// --- Chunked lopsided products (PERF2-M2) ---
//
// A cached `Product` (`Product::new`) may multiply a lopsided pair, `short` by `long` trimmed limbs,
// in chunks of the long operand (`product.rs`, `product_chunked`): the short operand is transformed
// once on a smaller size of `chunk_digits`, and each chunk of at most `c = chunk_digits / 4 - short`
// limbs of the long one is the product `chunk x short` on that size, its forward recombined against
// the short spectrum (`Product`'s own op sequence, operands in the other order), transformed back,
// scaled and carried into `out`, and added exactly in `u64` to the chunks before it.
// - **Exact a priori.** A chunk is taken only where `K(chunk)^2 (4 c + 3)(4 short + 3) < 2^76`, the
//   guarantee above, unchanged (`norm_within(.., EXACT_NORM_LIMIT)`); a shorter last chunk, or one
//   with fewer digits after trimming, has a smaller norm product. So every chunk is exact for every
//   operand, the chunked path checks nothing and never returns `Unproven` (a pair that is only
//   checked whole may be chunked: `Ok` where `Unproven` was allowed), and no bound constant is new.
//   The chunked path runs before the whole product's early norm check (`product_core`), so a pair
//   only checked whole, with operands whose digit norms that check rejects, is `Ok` on a cached plan
//   that chunks it, and `Unproven` on a lent plan, a forced one (`dev::product_forced`) or a backend
//   without the chunk model, which run it whole (documented on `Product::mul` and `new_in`): always
//   the caller's gain, never a wrong `Ok`.
// - **Overlap.** After the chunks below limb `at`, `out` holds `short * (long mod B^at) < B^(short + at)`;
//   adding the next chunk's product (`< B^(short + len)`) at `at` leaves a sum below
//   `B^(short + at + len)`, so the `u64` carry dies within the limbs that chunk wrote (or reaches the
//   product's top limb, which a call returns).
// - **Cost.** Chosen per call, from the trimmed lengths and the plan's size (a plan takes many
//   pairs). A chunk runs one forward, the recombination, one backward and the scale: about three
//   quarters of a `Product::mul` on its size. So `n` chunks cost `cost(chunk) (4 + 3 (n - 1)) / 4`
//   against the plan's own size's `cost`, both from the backend's table (`product_costs`), and a
//   pair is chunked, on the least-cost chunk size, only where that is below the whole product's by
//   `CHUNK_MARGIN_PCT` percent. The costs, the three quarters and the margin were all measured on an
//   Apple M1 (`NEON_FCMA_COST`, any AArch64 build with `fcma`, other cores unmeasured, as for
//   "Product plan cost"), so the model is on for that table alone (`ProductCosts::new`'s `chunked`);
//   another backend's table turns it on only once `cost_sweep chunks` confirms it there. On the M1 the
//   model's `whole / chunked` came within 1-7% of the measured (interleaved runs under load, always
//   on the optimistic side by at most 7%): 1.67 predicted for 1.60 measured at 100 x 10,000 (11
//   chunks), 1.68 / 1.58 at 256 x 16,384, 1.16 / 1.12 at 1000 x 15,000, 1.14 / 1.11 at 1000 x 8000
//   and 1.23 / 1.20 at 100 x 800 (2 chunks), 3.3 / 3.0 at 1 x 100,000. Where the model is off
//   (every backend but AArch64 with `fcma`) nothing is chunked, so every call runs the whole
//   product as before.
// - **Scratch.** The short spectrum, the chunk's and a save of the `short` overlapped limbs fit the
//   whole product's `2 digits` words (`chunk_scratch_words`), so `scratch_len` is unchanged; they
//   start where the whole product's digits would (`Product::place_scratch`: a 64-byte boundary, from
//   1024 plan points `DATA_SKEW` past the cached tables, which the chunk's tables share), so the
//   skew's room is never counted against a chunk. The chunk's tables come from the process cache,
//   and lent plans (`new_in`) never chunk.
// - **Per backend.** The frontier `search_chunk_plan` walks is built with each table
//   (`ProductCosts::chunk_frontier`), so the search follows the table `Product` plans on.

// A chunked product must cost this many percent less than the whole one: past the model's 7%
// optimism, so a borderline pair keeps the whole product.
#[cfg(feature = "std")]
pub(crate) const CHUNK_MARGIN_PCT: u128 = 8;

// Pairs shorter than `CHUNK_MIN_LIMBS` limbs in all, or with `long < CHUNK_MIN_RATIO * short`, are
// never chunked: below 128 limbs the per-call overhead outweighs the model (`8 x 64`, `1 x 64` ran no
// faster chunked), and nearer balance the model wins by little if at all (its first picks are near
// `long = 4.1 short`, by just its margin), so those pairs skip the search.
#[cfg(feature = "std")]
pub(crate) const CHUNK_MIN_LIMBS: usize = 128;
#[cfg(feature = "std")]
pub(crate) const CHUNK_MIN_RATIO: usize = 5;

// The words of `product_chunked`'s scratch for chunks on `chunk_digits` and a `short`-limb operand:
// its two spectra (the second from a 64-byte boundary) and the saved overlap.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) const fn chunk_scratch_words(chunk_digits: usize, short: usize) -> usize {
    chunk_digits.next_multiple_of(8) + chunk_digits + short
}

// Maximum parallel chunk-band workers whose `(zc_i, save_i, tail_i)` slots fit alongside `zs`
// inside a plan's `2 * digits` words of scratch without heap allocation.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) const fn chunk_par_capacity(chunk_digits: usize, short: usize, digits: usize) -> usize {
    let z_stride = chunk_digits.next_multiple_of(8);
    let s_stride = short.next_multiple_of(8);
    let slot = z_stride + 2 * s_stride;
    let avail = 2 * digits;
    if avail <= z_stride || slot == 0 {
        return 0;
    }
    (avail - z_stride) / slot
}

// Whether chunks of `c` limbs on `size` limbs, of `K^2 = k_sq`, are guaranteed by a `short`-limb
// operand, and their scratch fits a plan of `digits`.
#[cfg(feature = "std")]
#[inline(always)]
const fn chunk_fits(short: usize, c: usize, size: usize, k_sq: u128, digits: usize) -> bool {
    size >= short + c
        && chunk_scratch_words(4 * size, short) <= 2 * digits
        && norm_within(norm_product(short, c), k_sq, EXACT_NORM_LIMIT)
}

// `chunk_fits` for chunks of `c >= 1` limbs on `chunk_digits`, which must be a product size
// (`dev::product_forced`'s chunks, whatever the cost model would pick).
#[cfg(feature = "std")]
pub(crate) const fn chunk_fits_size(short: usize, c: usize, chunk_digits: usize, digits: usize) -> bool {
    match (c, size_parts(chunk_digits / 4)) {
        (1.., Some((part, twos))) if chunk_digits.is_multiple_of(4) && product_table_words(chunk_digits).is_some() => {
            chunk_fits(short, c, chunk_digits / 4, candidate_k_sq(part, twos as u32), digits)
        }
        _ => false,
    }
}

// `chunk_fits` on `FFT_ODD_PARTS[part] << twos` limbs (tests).
#[cfg(all(test, feature = "std"))]
pub(crate) const fn chunk_holds(short: usize, c: usize, part: usize, twos: u32, digits: usize) -> bool {
    chunk_fits(short, c, FFT_ODD_PARTS[part] << twos, candidate_k_sq(part, twos), digits)
}

// Whether `short <= long` trimmed limbs may be chunked at all on `costs`: its chunk model on, and
// past `CHUNK_MIN_LIMBS` and `CHUNK_MIN_RATIO`.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) const fn may_chunk(short: usize, long: usize, costs: &ProductCosts) -> bool {
    costs.chunked && long / CHUNK_MIN_RATIO >= short && short.saturating_add(long) >= CHUNK_MIN_LIMBS
}

// `(chunk_digits, c)`: the chunked product of `short <= long` trimmed limbs the cost model above
// picks on a plan of `digits` on this thread's table (`product_costs`), or `None` for the whole
// product.
#[cfg(all(test, feature = "std"))]
pub(crate) fn chunk_plan(short: usize, long: usize, digits: usize) -> Option<(usize, usize)> {
    let costs = product_costs();
    if !may_chunk(short, long, costs) {
        return None;
    }
    search_chunk_plan(short, long, digits, costs)
}

// The sizes `search_chunk_plan` walks, ascending (`ProductCosts::chunk_sizes`): those with a
// measured cost below every larger size's. A size some larger one costs no more than is never the
// better chunk size where that one can be taken (more limbs a chunk, no more chunks, each no
// dearer), so leaving it out loses a pick only where the larger size fails `chunk_fits` (past the
// guarantee or the plan's scratch) or would take the long operand in one chunk; it halves the walk
// at small sizes, and over 96,800 shapes lost none (`test_chunk_search_matches_a_full_walk`). Each
// holds the size, its `K^2`, its table entry (per limb) and `floor_per_limb`, the least entry of it
// and every size above it: with costs ascending, no size from there costs less than its own
// `cost + 3 long floor_per_limb` quarters.
#[cfg(feature = "std")]
#[derive(Clone, Copy)]
pub(crate) struct ChunkSize {
    k_sq: u128,
    size: u32,
    per_limb: u16,
    floor_per_limb: u16,
}

// `chunk_plan`'s search, for a pair that `may_chunk`: among the chunk sizes with a cost that hold
// `short + 1` limbs and fewer than `short + long`, guaranteed and within the plan's scratch, the one
// whose chunks cost least, if below the whole product's by `CHUNK_MARGIN_PCT`. It walks
// `costs.chunk_sizes` up from `short + 1`, and stops once a size's floors show that no size from
// there can win: `n = ceil(long / c)` chunks of `c <= size` limbs cost `cost (1 + 3 n) >= cost +
// 3 long per_limb` quarters. A search takes 15-130 ns on the M1 (under load; `product.rs` keeps each
// thread's last answer).
#[cfg(feature = "std")]
#[inline(never)]
pub(crate) const fn search_chunk_plan(short: usize, long: usize, digits: usize, costs: &ProductCosts) -> Option<(usize, usize)> {
    let Some((part, twos)) = size_parts(digits / 4) else { return None };
    let whole = costs.cost(part, twos as u32) as u128;
    if whole == 0 {
        return None;
    }
    // Costs in quarters, so `n` chunks are `cost (4 + 3 (n - 1)) = cost (1 + 3 n)`. A cost is under
    // `2^42` and `3 long` under `2^66`, so no product below exceeds `2^109`: no overflow.
    let (mut best, mut best_cost) = ((0usize, 0usize), 4 * whole * (100 - CHUNK_MARGIN_PCT) / 100);
    let long_q = 3 * long as u128;
    // The first size above `short` (binary search; no size on an unmeasured table).
    let (sizes, count) = (&costs.chunk_sizes, costs.chunk_count);
    let (mut at, mut hi) = (0, count);
    while at < hi {
        let mid = (at + hi) / 2;
        if sizes[mid].size as usize <= short {
            at = mid + 1;
        } else {
            hi = mid;
        }
    }
    while at < count {
        let e = sizes[at];
        let size = e.size as usize;
        let cost = e.per_limb as u128 * size as u128;
        if size >= short + long || cost + long_q * e.floor_per_limb as u128 >= best_cost {
            break;
        }
        // `n >= long / c` chunks cost at least `cost (c + 3 long) / c`: no division unless that wins.
        let c = size - short;
        if cost * (c as u128 + long_q) < best_cost * c as u128 {
            let total = cost * (1 + 3 * long.div_ceil(c) as u128);
            if total < best_cost && chunk_fits(short, c, size, e.k_sq, digits) {
                (best, best_cost) = ((4 * size, c), total);
            }
        }
        at += 1;
    }
    if best.0 != 0 { Some(best) } else { None }
}

// Analytic single-FFT speedup factor in 1/256ths (`256` == 1.0x) for `search_chunk_plan_par`.
#[cfg(feature = "std")]
#[inline(always)]
fn est_fft_speedup_q8(points: usize, budget: usize, tuning: &crate::Tuning) -> u128 {
    let w = crate::par::fft_workers_for(points, budget, tuning, true);
    if w <= 1 {
        return 256;
    }
    let w = w as u128;
    // On Apple Silicon, macOS barrier overhead makes small parallel FFTs ramp smoothly from ~1x at
    // `par_fft_from` toward the 12% Amdahl curve at large transforms (`>= 262k`).
    let serial_pct = if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        let from = tuning.par_fft_from.unwrap_or(points).min(points) as u128;
        12 + (88 * from) / (points as u128).max(1)
    } else {
        12
    };
    (256 * w * 100) / (100 + serial_pct * (w - 1))
}

// Thread-aware `search_chunk_plan`: delegates identically to `search_chunk_plan` when `budget <= 1`,
// and when `budget >= 2` models band-parallel wave quantization (`ceil(K / W)`), zero-allocation
// scratch capacity (`chunk_par_capacity`), serial short-forward Amdahl cost, and whole-product
// parallel speedup. Every candidate still passes `chunk_fits` (100% guaranteed exact a priori).
#[cfg(feature = "std")]
#[inline(never)]
pub(crate) fn search_chunk_plan_par(
    short: usize,
    long: usize,
    digits: usize,
    costs: &ProductCosts,
    tuning: &crate::Tuning,
    budget: usize,
) -> Option<(usize, usize)> {
    if budget <= 1 {
        return search_chunk_plan(short, long, digits, costs);
    }
    let (part, twos) = size_parts(digits / 4)?;
    let whole = costs.cost(part, twos as u32) as u128;
    if whole == 0 {
        return None;
    }
    let m_whole = digits / 2;
    let s_full = est_fft_speedup_q8(m_whole, budget, tuning);
    let whole_wall = if crate::par::may_pair(m_whole, budget, tuning) {
        let s_half = est_fft_speedup_q8(m_whole, budget / 2, tuning);
        // Two forwards run in parallel (each at `s_half` -> 1 quarter / `s_half` wall time),
        // followed by recombine + backward + scale (~2 quarters / `s_full`).
        (whole * 256) / s_half + (2 * whole * 256) / s_full
    } else {
        (4 * whole * 256) / s_full
    };
    let (mut best, mut best_cost) = ((0usize, 0usize), whole_wall * (100 - CHUNK_MARGIN_PCT) / 100);
    let (sizes, count) = (&costs.chunk_sizes, costs.chunk_count);
    let (mut at, mut hi) = (0, count);
    while at < hi {
        let mid = (at + hi) / 2;
        if sizes[mid].size as usize <= short {
            at = mid + 1;
        } else {
            hi = mid;
        }
    }
    while at < count {
        let e = sizes[at];
        let size = e.size as usize;
        if size >= short + long {
            break;
        }
        let c = size - short;
        let chunk_digits = 4 * size;
        let mc = 2 * size;
        let k = long.div_ceil(c);
        let cost = e.per_limb as u128 * size as u128;
        let s_short = est_fft_speedup_q8(mc, budget, tuning);
        let short_wall = (cost * 256) / s_short;
        let w_fit = chunk_par_capacity(chunk_digits, short, digits);
        let can_par = crate::par::may_chunk_par(k, mc, m_whole, w_fit, budget, tuning);
        let chunks_wall = if can_par {
            let w = budget.min(k).min(w_fit);
            let inner_budget = (budget / w).max(1);
            let s_inner = est_fft_speedup_q8(mc, inner_budget, tuning);
            let waves = k.div_ceil(w) as u128;
            // +5% seam/barrier margin for band-parallel execution.
            (3 * cost * waves * 256 * 105) / (s_inner * 100)
        } else {
            (3 * cost * k as u128 * 256) / s_short
        };
        let total = short_wall + chunks_wall;
        if total < best_cost && chunk_fits(short, c, size, e.k_sq, digits) {
            (best, best_cost) = ((chunk_digits, c), total);
        }
        at += 1;
    }
    if best.0 != 0 { Some(best) } else { None }
}

// The plan `Product::new(len_a, len_b)` / `new_in` / `table_len` make under `costs`: `(digits,
// k_sq)`, `(0, 0)` for an empty operand, `None` when planning returns an error. The one predicate
// `plan_product` and the public tier queries (`product_reach`) share: a size ceiling or buffer check
// that refuses a plan `find_product_plan_with` found belongs here, so the queries can never promise
// a refused plan (`test_tier_queries_match_planning_at_the_largest_plans` holds them together on
// every target).
pub(crate) const fn product_plan_with(len_a: usize, len_b: usize, costs: &ProductCosts) -> Option<(usize, u128)> {
    if len_a == 0 || len_b == 0 {
        return Some((0, 0));
    }
    find_product_plan_with(len_a, len_b, costs)
}

// `product_plan_with` on this process's backend's costs (`product_costs`): the plan `Product` makes.
#[inline(always)]
pub(crate) fn product_plan(len_a: usize, len_b: usize) -> Option<(usize, u128)> {
    product_plan_with(len_a, len_b, product_costs())
}

// The tier of the plan `product_plan` makes: `Guaranteed` (an empty operand included), `Checked`
// per call, `Verifiable` (past formal check, within the `2^50` safe candidate range), or `None`
// refused. A cost table moves a plan only within its tier ("Product plan cost"), so every backend's
// plan has the least size's tier and these `const` queries plan on `NO_COSTS`
// (`test_cost_plans_keep_every_public_answer` holds every table to it).
pub(crate) const fn product_reach(len_a: usize, len_b: usize) -> Option<ProductTier> {
    if len_a == 0 || len_b == 0 {
        return Some(ProductTier::Guaranteed);
    }
    match product_plan_with(len_a, len_b, &NO_COSTS) {
        Some((_, k_sq)) => {
            let p = norm_product(len_a, len_b);
            if norm_within(p, k_sq, EXACT_NORM_LIMIT) {
                Some(ProductTier::Guaranteed)
            } else if norm_within(p, k_sq, CHECKED_NORM_LIMIT) {
                Some(ProductTier::Checked)
            } else {
                Some(ProductTier::Verifiable)
            }
        }
        None => None,
    }
}

// `(4 len_a + 3)(4 len_b + 3)`, saturating.
pub(crate) const fn norm_product(len_a: usize, len_b: usize) -> u128 {
    let a = (len_a as u128).saturating_mul(4).saturating_add(3);
    let b = (len_b as u128).saturating_mul(4).saturating_add(3);
    a.saturating_mul(b)
}

// Error bound `K(m) u ||a||_2 ||b||_2`, rounded up.
pub(crate) fn error_bound(m: usize, norms: f64) -> f64 {
    units_f64(error_k(m)) * norms * (1.0 + 1e-12)
}

pub(crate) fn operand_bound(m: usize, norm_a_sq: u128, norm_b_sq: u128) -> f64 {
    let p = norm_a_sq.saturating_mul(norm_b_sq);
    let root = p.isqrt();
    let root = if root * root < p { root + 1 } else { root };
    error_bound(m, root as f64 * (1.0 + 1e-15))
}

// --- Limb spectra (`limb.rs`): the exact sum `S` ---
//
// A degree-2 `limb::Spectrum` is a sum of terms `T_j = x_j y_j`, each recombined from two forward
// transforms with `Product`'s op graph (`recombine_halves`, `mirror_pair`, so `MU`) and stored into a fresh
// accumulator (`mul_assign`, `square`, a first `mul_add`) or added to it with one rounding per
// component (`recombine_acc::<_, false>`). After the backward transform and the `1 / 4m` scale its
// error is at most `B = S 2^-69`, with `S` exact in `u128` (saturating):
//
//   S = sum_j k_j w_j + LIMB_K_ACC sum_(j added) Pi_j,   Pi_j = w_1 + ... + w_j,
//
// where `k_j = K(m)` (`error_k_mu`, in `2^-69` units) with the term's recombination constant, and
// `w_j = 2^rho_j ceil(sqrt(n_x n_y)) >= 2^rho_j ||x_j|| ||y_j||` from the exact or length-bounded
// (`2^30 (4 len + 3)`) digit norms `n`.
// - **Terms.** The product argument (module docs) is linear: a term's forward and recombination
//   errors add to the 1-norm of the sum, the backward error and the scale act on the sum of the
//   terms' 1-norms, so each term's share is the product's, `K u ||x_j|| ||y_j||`.
// - **Shifted terms** (`mul_add_shifted`: `±2^rho` and `d = 2 e + odd` digits, `recombine_shift`).
//   `MU`'s `M` bounds each single output `4 Zc_k = ec + i oc` of a pair by the bilinear form
//   `x^T M y` in `x = (|ea|, |oa|)`, `y = (|eb|, |ob|)` (`mu = ||M||_2 / 2`), through the triangle
//   inequality: `|d ec| + |d oc|`, plus the mirror's rounding `u (|ec| + |oc|)`. Both are symmetric
//   in the halves, a sum of their errors and of their magnitudes, so neither the odd digit's swap nor
//   a unit rotation of either half changes them (what `M` would not survive is a bound pairing the
//   halves' components separately). The shift (`shift_halves`) turns the computed halves into
//   `(t w oc, t ec)` (odd) or `(t ec, t oc)`, `|t| = |w| = 1` up to an exact `±2^rho`: their errors
//   carry over at the same size, the mirror rounds the same magnitudes, and the shift's own
//   roundings and roots add at most `eps |oc|` and `eps |ec|` (relative to the half each output half
//   comes from). With `|ec| + |oc| <= x^T J y` (`J` all ones, `||J||_2 = 2`), `M + eps J` bounds
//   the shifted output: `mu + eps`. A twist `fl(t~ h)` is one `cmul` (`GAMMA`) by a root within
//   `BETA_W` (`spectrum::RunTwists`, `ShiftBases`' runs): `eps <= (1 + BETA_W)(1 + GAMMA) - 1`, so
//   `LIMB_MU_EVEN = MU + BETA_W + GAMMA`. An odd digit adds `fl(w~ oc)`, `w~` the pair's root
//   (`BETA` in block 0, `BETA_W` past it): `eps <= (1 + BETA_W)^2 (1 + GAMMA)^2 - 1`, so
//   `LIMB_MU_ODD = LIMB_MU_EVEN + BETA_W + GAMMA`, with or without a twist. These are the analytic
//   first-order sums of rigorous constants (`BETA_W` and `GAMMA` rounded up to units); each `+ 1`
//   unit (`1.5e-5 u`) covers the second-order terms (`~58 u^2`) and the cross terms of `eps` with the
//   halves' own errors (`eps |d h|`, `O(u^2)` too). The `±2^rho` scale is exact, in `w_j`; its
//   endpoint fix-ups (`shift_endpoints`) are exact. `test_limb_shift_constants_cover_derivation`
//   confirms `eps` on `shift_halves` itself (`Tracked`, every flag combination a kernel runs) and
//   checks the endpoints round nothing; `test_shifted_recombination_stays_within_limb_mu` holds the
//   whole kernel, every output, to `x^T (M + eps J) y |s|` (so the sum to `8 mu |s| |Za| |Zb|`)
//   against a double-double reference on every backend.
// - **Adds.** `fl(acc + t)` errs by at most `u |acc + t|` a component, so the `j`-th add by at most
//   `u ||acc_j||_1 <= u 8m Pi_j (1 + 2^-20)`: `(1 + rho_f)^2 (1 + mu) <= 1 + 2^-21` bounds a term's
//   1-norm growth, and the earlier adds' errors `2 j u < 2^-25`: fewer than `2^26` adds, as
//   `S >= LIMB_K_ACC sum_(i added) Pi_i`, `Pi_i >= i` (each `w >= 1`) and `LIMB_K_ACC > 2^18` (in
//   `2^-69` units, asserted below) make `S >= 2^17 j^2`, under `2^69` only for `j < 2^26`. The
//   backward transform and the scale (`(1 + rho_b)(1 + sigma) / 4m`) turn it into
//   `2 u Pi_j (1 + 2^-19)`, which `LIMB_K_ACC = 2 CMADD_ACC (1 + 2^-21) ~ 4u` covers twice over.
// - **Check.** `S < 2^68` (`B < 1/2`) is exact. Up to `2^69` the scale measures the window's rounding
//   distance `d` and `fl(B + d) < 1` proves it, as `Product`'s check. Past it the inversion is
//   refused before any transform. Every `k > 16 u` (proved below), so `S < 2^69` keeps `Pi < 2^49`
//   and every coefficient under `2^49` (magic rounding and `limb_value` need `2^50`), a carried
//   band's carry under `2^34`.
// - **A priori.** A single plain term whose lengths pass `Product`'s own rule
//   `K^2 (4 len_x + 3)(4 len_y + 3) < 2^76` is exact without `S` (which rounds each `w` up and so
//   can reach `2^68` at that rule's edge): what makes `limb::SpectrumPlan::guaranteed` a guarantee.
pub(crate) const LIMB_K_ACC: u64 = {
    let k = 2 * CMADD_ACC;
    k + (k >> 21) + 1
};
// The recombination constants of shifted terms (`mu + eps` above), each `+ 1` for the second-order
// and cross terms.
pub(crate) const LIMB_MU_EVEN: u64 = MU + BETA_W + GAMMA + 1;
pub(crate) const LIMB_MU_ODD: u64 = LIMB_MU_EVEN + BETA_W + GAMMA + 1;
const _: () = assert!(LIMB_K_ACC > 1 << 18, "the adds' count bound needs LIMB_K_ACC > 2^18");
pub(crate) const LIMB_EXACT_S: u128 = 1 << 68;
pub(crate) const LIMB_CHECKED_S: u128 = 1 << 69;

// `Product::MAX_SQUARE_LIMBS`, `MAX_CHECKED_SQUARE_LIMBS` and `MAX_VERIFIABLE_SQUARE_LIMBS`
// (public contracts): the longest guaranteed, formally checked, and verifiable squares, tied to
// the plan search above.
pub(crate) const MAX_SQUARE_LIMBS: usize = 4096;
pub(crate) const MAX_CHECKED_SQUARE_LIMBS: usize = 15_809;
pub(crate) const MAX_VERIFIABLE_SQUARE_LIMBS: usize = MAX_CANDIDATE_MIN_LIMBS;

const _: () = {
    let (g, c, v) = (MAX_SQUARE_LIMBS, MAX_CHECKED_SQUARE_LIMBS, MAX_VERIFIABLE_SQUARE_LIMBS);
    assert!(matches!(product_reach(g, g), Some(ProductTier::Guaranteed)));
    assert!(matches!(product_reach(g + 1, g + 1), Some(ProductTier::Checked)));
    assert!(matches!(product_reach(c, c), Some(ProductTier::Checked)));
    assert!(matches!(product_reach(c + 1, c + 1), Some(ProductTier::Verifiable)));
    assert!(matches!(product_reach(v, v), Some(ProductTier::Verifiable)));
    assert!(product_reach(v + 1, v + 1).is_none());
};

// Compile-time proofs over all sizes: `L <= 2^-21`, `K > 16u` (keeps checked `|c| < 2^50`),
// candidate headroom `< 2^30` for all plannable sizes, no overflow.
const _: () = {
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let mut twos = 0u32;
        while twos <= odd.leading_zeros() {
            let m = odd << twos;
            let (sf, sb) = stage_sums(m);
            assert!(sf <= (1u64 << (53 - 22 + UNIT_BITS)) && sb <= (1u64 << (53 - 22 + UNIT_BITS)));
            if twos >= 1 && m.checked_mul(4).is_some() {
                let k = error_k(m);
                assert!(k <= (1u64 << (53 - 21 + UNIT_BITS)) && k > 16 * ONE_U);
                // Limb spectra's shifted terms keep `L <= 2^-21` too.
                assert!(error_k_mu(m, LIMB_MU_ODD) <= (1u64 << (53 - 21 + UNIT_BITS)) && error_k_mu(m, LIMB_MU_EVEN) >= k);
                assert!(max_norm_product(2 * m) >= 1 && max_checked_norm_product(2 * m) < 1 << 40);
                assert!(max_checked_norm_product(2 * m) >= max_norm_product(2 * m));
                // Every plannable transform keeps `|e_k| < 2^30` even at the widest lopsided candidate.
                if product_table_words(2 * m).is_some() {
                    let k_sq = (k as u128) * (k as u128);
                    assert!(candidate_within(MAX_CANDIDATE_MIN_LIMBS, m / 2, k_sq));
                    assert!(!candidate_within(MAX_CANDIDATE_MIN_LIMBS + 1, MAX_CANDIDATE_MIN_LIMBS + 1, k_sq));
                }
            }
            twos += 1;
        }
        part += 1;
    }
    assert!(norm_product(1, 1) <= max_norm_product(8));
};
