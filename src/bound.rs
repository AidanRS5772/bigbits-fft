//! An a-priori bound on every `Product`'s floating-point error, and the plan-time test built on it.
//!
//! A product is exact when every coefficient of the digit convolution `c = a * b` lands within
//! `1/2` of its integer before rounding. This module bounds that distance for a transform of `m`
//! packed complex points, for *any* operands, on *every* backend and under every `Tuning`, as
//! `K(m) u ||a||_2 ||b||_2` (`u = 2^-53`, `a`, `b` the balanced digit vectors). A pair whose
//! worst case is below `1/2` is guaranteed exact. Past that, up to a worst case of 2, each call
//! checks its own product (see "Past the guarantee").
//!
//! # Model
//!
//! IEEE-754 binary64, round to nearest: `fl(x op y) = (x op y)(1 + d)`, `|d| <= u`. Fused
//! multiply-adds are modelled as a rounded product then a rounded sum. That bounds the fused
//! backends (NEON, AVX2+FMA, AVX-512) as well as the unfused ones (scalar, Wasm `simd128`, AVX2
//! without FMA): fusing only sets the product's `d` to 0. Values stay far from overflow (below
//! `2^60`), and underflow adds at most `2^-1074` a step, which is absorbed by the strict acceptance
//! margin (`2^-78`) below.
//!
//! # Inputs
//!
//! Balanced digits have `|d| <= 2^15`, except the top digit, which may be lifted into
//! `[2^15, 2^16)`. So `||a||_2^2 <= 2^30 (4 len_a + 3)`, and `P = (4 len_a + 3)(4 len_b + 3)`
//! bounds `||a||_2^2 ||b||_2^2 / 2^60`.
//!
//! # The pipeline
//!
//! `x_a` holds digit pairs as complex points (`||x_a||_2 = ||a||_2 =: N_a`). The steps are:
//! forward `Z_a = F x_a`; the recombination `W = Phi(Z_a, Z_b) = 4 Zc`; backward
//! `F^H W = 4m (c_even + i c_odd)`; then scale by `1/(4m)` and round.
//!
//! 1. **Forward, in the 2-norm.** Stage `s` maps `v` to `B_s v`: disjoint `r_s`-point DFTs
//!    `F_r` (`||F_r y||_2 = sqrt(r_s) ||y||_2`) times unit twiddles. Its computed form satisfies
//!    `||fl(B_s v) - B_s v||_2 <= eta_s ||B_s v||_2`. Since the later stages are `sqrt(n)` times
//!    unitary, `||Z~ - Z||_2 <= rho_f sqrt(m) N_a`, with `1 + rho_f = prod (1 + eta_s)`.
//! 2. **Recombination.** For any `P, Q`, `||Phi(P, Q)||_1 <= 8 ||P||_2 ||Q||_2`. Each mirror pair
//!    `k, m - k` gives at most `2 (|ea| + |oa|)(|eb| + |ob|)`, and
//!    `|ea|^2 + |oa|^2 = 2 (|P_k|^2 + |P_(m-k)|^2)`. The endpoints give `8 |P_0| |Q_0|`. Then apply
//!    Cauchy-Schwarz. Rounding adds at most `8 mu ||Z~_a|| ||Z~_b||` (`MU` below), so
//!    `||W~ - W||_1 <= 8 m N_a N_b ((1 + rho_f)^2 (1 + mu) - 1)` and
//!    `||W~||_1 <= 8 m N_a N_b (1 + rho_f)^2 (1 + mu)`.
//! 3. **Backward, componentwise (the path argument).** In a Cooley-Tukey network each node reaches
//!    each output by exactly one path, and every coefficient on it has modulus 1. So the nodes
//!    after stage `s` that reach output `o` lie in distinct butterflies, and their groups'
//!    inputs are exactly the nodes before `s` that reach `o`. With `|fl(B_s v)_j - (B_s v)_j| <=
//!    kappa_s sum_(i in group(j)) |v_i|`, induction gives
//!    `|out~_o - (F^H W~)_o| <= (prod (1 + kappa_s) - 1) ||W~||_1`, with no `sqrt(m)`. Also
//!    `|F^H (W~ - W)|_o <= ||W~ - W||_1`.
//! 4. **Scale.** Dividing by `4m`: `|out~ / (4m) - c| <= 2 N_a N_b Psi` with
//!    `Psi = (1 + rho_f)^2 (1 + mu)(1 + rho_b) - 1`. Scaling by `fl(1/(4m))` then rounding the
//!    product adds a relative `sigma = 2u + u^2`, or nothing when `4m` is a power of two. Since
//!    `|c_k| <= N_a N_b` (Cauchy-Schwarz), the total is at most
//!    `N_a N_b (2 Psi + sigma (1 + 2 Psi))`.
//!
//! Every factor `1 + x` is at most `e^x`, so `Psi <= e^L - 1` with `L = 2 sum eta + mu + sum kappa`.
//! For `L <= 2^-21` (proved below for every size), the error is at most
//! `(2L + sigma)(1 + 2^-19) N_a N_b =: K u N_a N_b`.
//!
//! # Stage constants
//!
//! A stage applies a twiddle-free core and then twiddles (forward), or twiddles and then the core
//! (backward). Let the core's constant be `c`, a table or literal twiddle be within `beta` of its
//! root, and a complex product be within `gamma |x| |w|` of exact. Then the stage's constant is at
//! most `(1 + c)(1 + beta)(1 + gamma) - 1`, because
//! `|fl(s^ w~) - s w| <= gamma |s^| |w~| + |s^ - s| |w~| + |s| |w~ - w|`.
//! - `gamma = (1 + sqrt(2)(1 + u)) u` bounds any mix of fused and unfused `cmul`: each part has a
//!   rounded sum of at most two once-rounded products.
//! - `beta = (sqrt(2)/2) u + 2^-83`: every table entry is a once-rounded compensated product of
//!   double-double roots (`twiddles.rs`), and every literal root is a correctly rounded constant.
//!
//! The core constants come from `precision_tests.rs`, which runs the real `bfly*_core` code on a
//! symbolic `Lanes`. It tracks each output's exact linear form and its coefficient on every
//! rounding, and reports:
//! - `eta`: a 2-norm bound, grouped by depth, with rigorous spectral norms;
//! - `kappa`: a componentwise bound per input, with re/im roundings paired;
//! - the literal constants' error, measured against the exact DFT.
//!
//! # Kernel audit
//!
//! Each kernel the dispatcher can run is one of these stages, with the same operation graph up to
//! which product is fused:
//! - the `pass_3/5/7` loops and their AVX2 `*_fast` twins, which apply `bfly3/5/7_core` plus
//!   twiddles, with `cmul_k`/`avx2_cmul_aos` as fused `cmul`s;
//! - `pass_4`/`double_layer`/`pass_4_fast`/`top_pass_8`, which apply `bfly4_core` plus twiddles;
//! - `single_layer[_fast]`, `top_pass_8`'s radix-2 half and the `narrow_run` layers, which are
//!   radix-2 plus a twiddle;
//! - `narrow_radix4`, `unit_pass_4_scalar` and the bottom two narrow layers (exact `1`, `-i`
//!   roots), which are an untwiddled `bfly4_core`;
//! - `leaf_16_fast`, which is one twiddled radix-4 pass and then that untwiddled one.
//!
//! The zero-padded variants are bit-identical to the full kernels on zero inputs.
//!
//! A power-of-two core of `2^t` points runs as follows:
//! - an untwiddled radix-2 layer when `t = 1`;
//! - one twiddled radix-2 layer when `t` is odd and `t >= 3`;
//! - `floor(t/2) - 1` twiddled radix-4 passes, then an untwiddled radix-4 one, when `t >= 2`.
//!
//! The one exception is AVX-512 when `t >= 4`: it replaces the last twiddled radix-4 pass with two
//! literal-root radix-2 layers. `K` takes the larger of the two sums, so the accepted set is the
//! same everywhere. `leaf_log` only reorders the traversal.
//!
//! # Past the guarantee: the per-call check
//!
//! The bound above holds for the actual digit vectors, not only the worst case. So a call whose
//! lengths are past the guarantee (`P K^2 >= 2^76`) but within the checked range (`P K^2 < 2^80`)
//! proves its own product as follows:
//! 1. **Norms.** After decomposing both operands, `||a||_2^2` and `||b||_2^2` are summed exactly
//!    (`f64` over blocks of `2^20` digits, where every partial sum is an integer below `2^53`, then
//!    `u128`). `B = K u ||a|| ||b||` is computed from them and rounded up (`operand_bound`).
//! 2. **Early exit.** If `B >= 1`, nothing can be proven: the call returns `Unproven` before any
//!    transform runs. If `B < 1/2`, the product is exact as in the guaranteed case.
//! 3. **Rounding.** Otherwise the scale step also computes `s = fl(x fl(1/(4m)))` for every
//!    coefficient it reads, with a separately rounded multiply even on fused backends. It takes
//!    `d = max |s - n|`, where `n` is the integer it rounded to (from `s`, or from the unrounded
//!    `x fl(1/(4m))` on fused backends). Each difference is exact by Sterbenz: `n = 0`, or
//!    `n/2 <= s <= 2n`. `K` bounds `|s - c|`, since it models that product rounded. So
//!    `|n - c| <= d + B`, and `fl(B + d) < 1` (rounding is monotone) proves `n = c` for every
//!    coefficient. Only coefficients that reach `out` are read, and carries run upward, so `out`
//!    is exact. Otherwise the call returns `Unproven`.
//!
//! In the checked range `K > 16u` and `P K^2 < 2^80` give `|c| <= N_a N_b < 2^50` (proved below
//! for every size), and `B < 1` keeps every scaled value below `2^50 + 1`. Both stay inside the
//! magic round and `limb_value`.
//!
//! Change a kernel's arithmetic, and its constant here and this audit must change with it.

use super::simd::{abs_f64, is_exact_int, is_exact_pow2, up_add, up_div, up_mul, up_sqrt};
use super::size::{product_scratch_words, product_table_words, size_parts, FFT_ODD_PARTS, PRODUCT_SCRATCH_LINE, PRODUCT_TABLE_LINE};

/// Fixed-point unit of every constant: `u / 2^16`, with `u = 2^-53`.
pub(crate) const UNIT_BITS: u32 = 16;
const ONE_U: u64 = 1 << UNIT_BITS;
/// `u = 2^-53`.
pub(crate) const U_F64: f64 = f64::from_bits((1023 - 53) << 52);
/// One fixed-point unit `2^-69 = u / 2^16` (exact power of two).
const UNIT_SCALE: f64 = f64::from_bits((1023 - 53 - UNIT_BITS as u64) << 52);

/// Convert a fixed-point constant (`< 2^53` units) to `f64` exactly.
#[inline(always)]
pub(crate) const fn units_f64(units: u64) -> f64 {
    (units as f64) * UNIT_SCALE
}

// Core constants `(eta, kappa)` in units, each the larger over both directions, rounded up from
// `precision_tests::derived_core_constants` (`test_core_constants_cover_derivation` checks them):
// radix-2 `1, 1`; radix-3 `3.7536, 4.1840`; radix-4 `2, 2`; radix-5 `6.2944, 6.5318`;
// radix-7 `7.9990, 7.6721` (in `u`).
const R2: (u64, u64) = (65_538, 65_538);
const R3: (u64, u64) = (245_996, 274_204);
const R4: (u64, u64) = (131_074, 131_074);
const R5: (u64, u64) = (412_510, 428_064);
const R7: (u64, u64) = (524_221, 502_795);

/// Twiddle error `beta`: `(sqrt(2)/2) u + 2^-83`, rounded up (tables and literal roots).
pub(crate) const BETA: u64 = 46_342;
/// Complex product error `gamma = (1 + sqrt(2)(1 + u)) u`, rounded up.
pub(crate) const GAMMA: u64 = 158_219;
/// An on-the-fly recombination or shift root `fl(t_run * base)`: `2 beta + beta^2 + gamma (1 + beta)^2`
/// (the `+ 1` unit covers the second-order terms, below `2^-40` units).
pub(crate) const BETA_W: u64 = 2 * BETA + GAMMA + 1;

/// Complex square `csqr` rounding error: `sqrt(5) u`, rounded up (`bound.rs` derivation).
pub(crate) const CSQR_GAMMA: u64 = 146_544;
/// Accumulator rounding error in `cmadd` (`(a_r + x_r w_r) - x_i w_i`): `2u + u^2`, rounded up
/// (covers scalar `cadd`'s `u` as well).
pub(crate) const CMADD_ACC: u64 = 2 * ONE_U + 1;
/// Product-term rounding error covering both vectorized `cmadd` (`(1 + sqrt(5)) u`) and scalar
/// `cadd(a, cmul(x, w))` (`(2 + sqrt(2)(1+u)) u`), rounded up.
pub(crate) const CMADD_TERM: u64 = GAMMA + ONE_U + 1;

/// Plain (`d == 0`) `mul_add` / `sqr_add` rounding constants (in units of `u / 2^16`):
/// - `FRESH` with non-pow2 `scale`: `gamma + u + O(u^2)`;
/// - `!FRESH` with pow2 `scale`: `gamma + u + O(u^2)` (and `u` on `acc`);
/// - `!FRESH` with non-pow2 `scale`: `gamma + 2u + O(u^2)` (and `u` on `acc`).
pub(crate) const PLAIN_MUL_GEN_FRESH: u64 = GAMMA + ONE_U + 1;
pub(crate) const PLAIN_MUL_GEN_ACC: u64 = GAMMA + 2 * ONE_U + 1;
pub(crate) const PLAIN_SQR_GEN_FRESH: u64 = CSQR_GAMMA + ONE_U + 1;
pub(crate) const PLAIN_SQR_GEN_ACC: u64 = CSQR_GAMMA + 2 * ONE_U + 1;

/// Shifted (`d != 0`) rounding constants with twist root `w` within `BETA_W`:
/// - `shift` / fresh `add_shifted`: `(1 + BETA_W)(1 + GAMMA) - 1`;
/// - `!FRESH` `add_shifted`: `(1 + BETA_W)(1 + CMADD_TERM) - 1` (and `CMADD_ACC` on `acc`);
/// - `mul_add_shifted`: `(1 + GAMMA)(1 + BETA_W)(1 + GAMMA | CMADD_TERM) - 1`;
/// - `sqr_add_shifted`: `(1 + CSQR_GAMMA)(1 + BETA_W)(1 + GAMMA | CMADD_TERM) - 1`.
pub(crate) const SHIFT_FRESH: u64 = BETA_W + GAMMA + 1;
pub(crate) const SHIFT_ACC_TERM: u64 = BETA_W + CMADD_TERM + 1;
pub(crate) const MUL_SHIFT_FRESH: u64 = GAMMA + BETA_W + GAMMA + 1;
pub(crate) const MUL_SHIFT_ACC_TERM: u64 = GAMMA + BETA_W + CMADD_TERM + 1;
pub(crate) const SQR_SHIFT_FRESH: u64 = CSQR_GAMMA + BETA_W + GAMMA + 1;
pub(crate) const SQR_SHIFT_ACC_TERM: u64 = CSQR_GAMMA + BETA_W + CMADD_TERM + 1;

/// Tiny additive underflow floor (`2^-1000`) guarding subnormal multiplications/divisions.
pub(crate) const SUBNORMAL_FLOOR: f64 = f64::from_bits((1023 - 1000) << 52);
/// Additive underflow floor on squared norms `re^2 + im^2` (`2^-1070 = 16 * 2^-1074`).
const SUBNORMAL_SQ_FLOOR: f64 = f64::from_bits(1u64 << 4);
/// Safe intermediate magnitude ceiling (`2^500`, keeping squares and transforms well clear of `f64::MAX`).
pub(crate) const OVERFLOW_CEIL: f64 = f64::from_bits((1023 + 500) << 52);

/// Recombination rounding `mu`, the larger of multiply (`9.7328 u`) and square (`8.7567 u`).
///
/// For a mirror pair with exact `ea, oa, eb, ob` (of the computed spectra), `A = |ea|`, `B = |oa|`,
/// `C = |eb|`, `D = |ob|`, count the roundings on each product term (`recombine_pair`, unfused):
/// - `cmul` is within `2 sqrt(2) u` of exact;
/// - `cmadd(c, a, b)` and the final `ec +- i oc` add `3u` on `c` and `4 sqrt(2) u` on `a b`;
/// - the input sums add `2u` per product, and the root adds `BETA_W`.
///
/// Per output, the error is at most `[A B] M [C D]^T` with
/// `M = [[2 sqrt2 + 5, 2 sqrt2 + 5], [4 sqrt2 + 2, 6 sqrt2 + 2 + BETA_W]] u`. It is at most
/// `||M||_2 sqrt(A^2 + B^2) sqrt(C^2 + D^2) = 2 ||M||_2 sqrt(|P_k|^2 + ..) sqrt(|Q_k|^2 + ..)`.
/// The pair has twice that, so summing gives `4 ||M||_2 ||P|| ||Q||`, i.e. `mu = ||M||_2 / 2`.
/// The square is the symmetric case: `csqr` is within `sqrt(5) u`, `oc = 2 cmul` within `3 sqrt(2) u`
/// with the final rounding, and `M = [[sqrt5 + 5, 3 sqrt2 + 2], [3 sqrt2 + 2, sqrt5 + 4 sqrt2 + 2 + BETA_W]]`.
/// The endpoints need only `sqrt(2) u`. Second-order terms are below `2^-40` relative.
pub(crate) const MU: u64 = 637_853;

/// Scaling by `fl(1 / 4m)` when `4m` is not a power of two: `2u + u^2`, rounded up.
pub(crate) const SIGMA: u64 = 131_074;

/// The core constant `(eta, kappa)` for radix `r` in units of `u` (for the derivation test).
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

const fn odd_core(r: usize) -> (u64, u64) {
    match r {
        3 => R3,
        5 => R5,
        7 => R7,
        _ => panic!("no such odd radix"),
    }
}

const fn pick(c: (u64, u64), backward: bool) -> u64 {
    if backward { c.1 } else { c.0 }
}

// First-order sum of a `2^t` power-of-two core's stage constants (see the module docs).
const fn core_sum(t: usize, backward: bool) -> u64 {
    let (c2, c4) = (pick(R2, backward), pick(R4, backward));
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

// First-order sum of the outer odd stages for odd part `odd` (radices 7, 5, 3 largest first).
const fn outer_sum(mut odd: usize, backward: bool) -> u64 {
    let mut sum = 0;
    while odd > 1 {
        let r = if odd.is_multiple_of(7) { 7 } else if odd.is_multiple_of(5) { 5 } else { 3 };
        sum += pick(odd_core(r), backward) + BETA + GAMMA;
        odd /= r;
    }
    sum
}

/// The forward and backward stage sums `(sum eta, sum kappa)` for `m` points, in units.
pub(crate) const fn stage_sums(m: usize) -> (u64, u64) {
    let Some((part, twos)) = size_parts(m) else {
        panic!("not a transform size");
    };
    let odd = FFT_ODD_PARTS[part];
    (core_sum(twos, false) + outer_sum(odd, false), core_sum(twos, true) + outer_sum(odd, true))
}

/// Rigorous forward and backward relative transform error factors `(rho_f, rho_b)` for an
/// `n`-point complex transform (`n` a valid transform size, or `0`):
/// - `||fl(F x) - F x||_2 <= rho_f sqrt(n) ||x||_2`
/// - `||fl(F x) - F x||_inf <= rho_b ||x||_1` (dual DIF path argument)
/// - `||fl(F^H w) - F^H w||_inf <= rho_b ||w||_1` (DIT path argument)
pub(crate) fn transform_rhos(n: usize) -> (f64, f64) {
    if n <= 1 {
        return (0.0, 0.0);
    }
    let (sf, sb) = stage_sums(n);
    // `prod (1 + stage_s) - 1 <= exp(sum stage_s) - 1 <= (sum)(1 + 2^-20)` since `sum <= 2^-22`
    // and per-stage second-order products add `< 2^-43 u`.
    let scale = 1.0 + f64::from_bits((1023 - 20) << 52);
    (up_mul(units_f64(sf), scale), up_mul(units_f64(sb), scale))
}

// -----------------------------------------------------------------------------
// Dynamic rigorous error tracking for `Spectrum` (Tier 1 + Tier 2)
// -----------------------------------------------------------------------------

/// Block size for fused `(sum_sq, max_sq)` norm reductions in `Spectrum` kernels: outer block
/// sums use `two_sum`, keeping summation depth `<= NORM_BLOCK + 16` for any `n`.
pub(crate) const NORM_BLOCK: usize = 1024;

/// Dynamic upper bounds carried on a `Spectrum` holding computed vector `Z~ = Z + E`:
/// - `a1, a2, ainf` bound `||Z||_1 / n`, `||Z||_2 / sqrt(n)`, `||Z||_inf`;
/// - `e1, e2, einf` bound `||E||_1 / n`, `||E||_2 / sqrt(n)`, `||E||_inf`;
/// - `exact_int` / `exact_real` record whether the exact inverse is guaranteed to lie in
///   `Z + i Z` / `R`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SpectrumError {
    pub(crate) a1: f64,
    pub(crate) a2: f64,
    pub(crate) ainf: f64,
    pub(crate) e1: f64,
    pub(crate) e2: f64,
    pub(crate) einf: f64,
    pub(crate) exact_int: bool,
    pub(crate) exact_real: bool,
}

impl SpectrumError {
    pub(crate) const ZERO: Self = SpectrumError {
        a1: 0.0,
        a2: 0.0,
        ainf: 0.0,
        e1: 0.0,
        e2: 0.0,
        einf: 0.0,
        exact_int: true,
        exact_real: true,
    };

    pub(crate) const POISON: Self = SpectrumError {
        a1: f64::INFINITY,
        a2: f64::INFINITY,
        ainf: f64::INFINITY,
        e1: f64::INFINITY,
        e2: f64::INFINITY,
        einf: f64::INFINITY,
        exact_int: false,
        exact_real: false,
    };

    #[inline(always)]
    pub(crate) fn is_finite(&self) -> bool {
        self.a1.is_finite()
            && self.a2.is_finite()
            && self.ainf.is_finite()
            && self.e1.is_finite()
            && self.e2.is_finite()
            && self.einf.is_finite()
    }

    #[inline(always)]
    fn normalize(&mut self, n: usize) {
        if !self.is_finite() {
            *self = Self::POISON;
            return;
        }
        self.a2 = self.a2.min(self.ainf);
        self.a1 = self.a1.min(self.a2);
        self.e2 = self.e2.min(self.einf);
        self.e1 = self.e1.min(self.e2);
        let tinf = up_add(self.ainf, self.einf);
        let t1 = up_add(self.a1, self.e1);
        if tinf >= OVERFLOW_CEIL || up_mul(n as f64, t1) >= OVERFLOW_CEIL {
            *self = Self::POISON;
        }
    }

    /// Build error state for a forward transform of `x` into `n` points.
    /// `norm2`, `norm1` bound `||x_loaded||_2` and `||x_loaded||_1`; `quant2`, `quant1` bound
    /// any pre-load input quantization error (nonzero only when `forward_i64` sees `|v| > 2^53`).
    pub(crate) fn from_forward(
        n: usize,
        norm2: f64,
        norm1: f64,
        quant2: f64,
        quant1: f64,
        exact_int: bool,
        exact_real: bool,
    ) -> Self {
        if !(norm2.is_finite() && norm1.is_finite() && quant2.is_finite() && quant1.is_finite()) {
            return Self::POISON;
        }
        if n == 0 || (norm2 == 0.0 && norm1 == 0.0 && quant2 == 0.0 && quant1 == 0.0) {
            return SpectrumError { exact_int, exact_real, ..Self::ZERO };
        }
        if n == 1 {
            let mut s = SpectrumError {
                a1: up_add(norm2, quant2),
                a2: up_add(norm2, quant2),
                ainf: up_add(norm1, quant1),
                e1: quant2,
                e2: quant2,
                einf: quant1,
                exact_int,
                exact_real,
            };
            s.normalize(n);
            return s;
        }
        let (rho_f, rho_b) = transform_rhos(n);
        let e2 = up_add(up_add(up_mul(rho_f, norm2), SUBNORMAL_FLOOR), quant2);
        let einf = up_add(up_add(up_mul(rho_b, norm1), SUBNORMAL_FLOOR), quant1);
        let a2 = up_add(norm2, quant2);
        let ainf = up_add(norm1, quant1);
        let mut s = SpectrumError { a1: a2, a2, ainf, e1: e2, e2, einf, exact_int, exact_real };
        s.normalize(n);
        s
    }

    /// Upper bound on `||v||_inf` from a computed `max_k fl(re_k^2 + im_k^2)`.
    #[inline(always)]
    pub(crate) fn meas_inf(max_sq: f64) -> f64 {
        if !max_sq.is_finite() {
            return f64::INFINITY;
        }
        if max_sq == 0.0 {
            return up_sqrt(SUBNORMAL_SQ_FLOOR);
        }
        let true_max_sq = up_add(up_mul(max_sq, 1.0 + 4.0 * U_F64), SUBNORMAL_SQ_FLOOR);
        up_sqrt(true_max_sq)
    }

    /// Upper bound on `||v||_2 / sqrt(n)` from a blocked `two_sum` reduction of `fl(re_k^2 + im_k^2)`.
    #[inline(always)]
    pub(crate) fn meas_l2(n: usize, sum_sq: f64) -> f64 {
        if n == 0 {
            return 0.0;
        }
        if !sum_sq.is_finite() {
            return f64::INFINITY;
        }
        let factor = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;
        let true_sum_sq = up_add(up_mul(sum_sq, factor), up_mul(n as f64, SUBNORMAL_SQ_FLOOR));
        up_sqrt(up_div(true_sum_sq, n as f64))
    }

    /// Tighten value bounds from fused SIMD `(sum_sq, max_sq)` measured on the stored spectrum `Z~`.
    /// Valid unconditionally by triangle inequality: `||Z||_p <= ||Z~||_p + ||E||_p`.
    pub(crate) fn tighten_measured(&mut self, n: usize, sum_sq: f64, max_sq: f64) {
        if sum_sq.is_nan() || max_sq.is_nan() {
            *self = Self::POISON;
            return;
        }
        if !self.is_finite() || n == 0 {
            return;
        }
        if self.a1 == 0.0 && self.e1 == 0.0 && sum_sq == 0.0 && max_sq == 0.0 {
            return;
        }
        if max_sq.is_finite() {
            let tinf = Self::meas_inf(max_sq);
            self.ainf = self.ainf.min(up_add(tinf, self.einf));
        }
        if sum_sq.is_finite() {
            let t2 = Self::meas_l2(n, sum_sq);
            self.a2 = self.a2.min(up_add(t2, self.e2));
        }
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
        let s = abs_f64(scale);
        let exact_p2 = is_exact_pow2(scale);
        let round_c = if exact_p2 { 0.0 } else { U_F64 };
        let floor = if exact_p2 { 0.0 } else { SUBNORMAL_FLOOR };
        let t1 = up_add(self.a1, self.e1);
        let t2 = up_add(self.a2, self.e2);
        let tinf = up_add(self.ainf, self.einf);
        self.a1 = up_mul(s, self.a1);
        self.a2 = up_mul(s, self.a2);
        self.ainf = up_mul(s, self.ainf);
        self.e1 = up_add(up_mul(s, self.e1), up_add(up_mul(round_c, up_mul(s, t1)), floor));
        self.e2 = up_add(up_mul(s, self.e2), up_add(up_mul(round_c, up_mul(s, t2)), floor));
        self.einf = up_add(up_mul(s, self.einf), up_add(up_mul(round_c, up_mul(s, tinf)), floor));
        self.exact_int = self.exact_int && is_exact_int(scale);
        self.normalize(n);
    }

    pub(crate) fn scale_complex(&mut self, n: usize, scale: super::simd::Complex) {
        if !(scale.re.is_finite() && scale.im.is_finite()) || !self.is_finite() {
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
        let mag = up_sqrt(up_add(up_mul(abs_f64(scale.re), abs_f64(scale.re)), up_mul(abs_f64(scale.im), abs_f64(scale.im))));
        let g = units_f64(GAMMA);
        let t1 = up_add(self.a1, self.e1);
        let t2 = up_add(self.a2, self.e2);
        let tinf = up_add(self.ainf, self.einf);
        self.a1 = up_mul(mag, self.a1);
        self.a2 = up_mul(mag, self.a2);
        self.ainf = up_mul(mag, self.ainf);
        self.e1 = up_add(up_mul(mag, self.e1), up_add(up_mul(g, up_mul(mag, t1)), SUBNORMAL_FLOOR));
        self.e2 = up_add(up_mul(mag, self.e2), up_add(up_mul(g, up_mul(mag, t2)), SUBNORMAL_FLOOR));
        self.einf = up_add(up_mul(mag, self.einf), up_add(up_mul(g, up_mul(mag, tinf)), SUBNORMAL_FLOOR));
        self.exact_int = self.exact_int && is_exact_int(scale.re) && is_exact_int(scale.im);
        self.exact_real = false;
        self.normalize(n);
    }

    pub(crate) fn shift_in_place(&mut self, n: usize, sum_sq: f64, max_sq: f64) {
        if !self.is_finite() {
            *self = Self::POISON;
            return;
        }
        let c = units_f64(SHIFT_FRESH);
        let t1 = up_add(self.a1, self.e1);
        let t2 = up_add(self.a2, self.e2);
        let tinf = up_add(self.ainf, self.einf);
        self.e1 = up_add(self.e1, up_add(up_mul(c, t1), SUBNORMAL_FLOOR));
        self.e2 = up_add(self.e2, up_add(up_mul(c, t2), SUBNORMAL_FLOOR));
        self.einf = up_add(self.einf, up_add(up_mul(c, tinf), SUBNORMAL_FLOOR));
        self.tighten_measured(n, sum_sq, max_sq);
    }

    /// Update `acc` for `acc ±= scale * shift(x, d)` (degree-1 linear accumulation).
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
        let s = abs_f64(scale);
        let pow2 = is_exact_pow2(scale);
        let (acc_c, term_c, floor) = match (shifted, fresh, pow2) {
            (false, true, true) => (0.0, 0.0, 0.0),
            (false, true, false) => (0.0, U_F64, SUBNORMAL_FLOOR),
            (false, false, true) => (U_F64, U_F64, 0.0),
            (false, false, false) => (U_F64, units_f64(CMADD_ACC), SUBNORMAL_FLOOR),
            (true, true, _) => (0.0, units_f64(SHIFT_FRESH), SUBNORMAL_FLOOR),
            (true, false, _) => (units_f64(CMADD_ACC), units_f64(SHIFT_ACC_TERM), SUBNORMAL_FLOOR),
        };
        let tx = (up_add(x.a1, x.e1), up_add(x.a2, x.e2), up_add(x.ainf, x.einf));
        let ta = (up_add(acc.a1, acc.e1), up_add(acc.a2, acc.e2), up_add(acc.ainf, acc.einf));
        let comb_a = |aa: f64, xa: f64| if fresh { up_mul(s, xa) } else { up_add(aa, up_mul(s, xa)) };
        let comb_e = |ae: f64, at: f64, xe: f64, xt: f64| {
            let ea = if fresh { 0.0 } else { up_add(ae, up_mul(acc_c, at)) };
            let ex = up_add(up_mul(s, xe), up_add(up_mul(term_c, up_mul(s, xt)), floor));
            up_add(ea, ex)
        };
        let int_ok = x.exact_int && is_exact_int(scale) && (fresh || acc.exact_int);
        let real_ok = x.exact_real && (fresh || acc.exact_real);
        let mut out = SpectrumError {
            a1: comb_a(acc.a1, x.a1),
            a2: comb_a(acc.a2, x.a2),
            ainf: comb_a(acc.ainf, x.ainf),
            e1: comb_e(acc.e1, ta.0, x.e1, tx.0),
            e2: comb_e(acc.e2, ta.1, x.e2, tx.1),
            einf: comb_e(acc.einf, ta.2, x.einf, tx.2),
            exact_int: int_ok,
            exact_real: real_ok,
        };
        out.tighten_measured(n, sum_sq, max_sq);
        out
    }

    // Bilinear term bounds `(a, prop_e, raw_t)` for `Z_x * Z_y` (before rounding).
    #[allow(clippy::type_complexity)]
    fn bilinear_bounds(
        x: Self,
        y: Self,
        max_sq_x: Option<f64>,
        max_sq_y: Option<f64>,
    ) -> ((f64, f64, f64), (f64, f64, f64), (f64, f64, f64)) {
        let (tx1, tx2) = (up_add(x.a1, x.e1), up_add(x.a2, x.e2));
        let (ty1, ty2) = (up_add(y.a1, y.e1), up_add(y.a2, y.e2));
        let txinf = match max_sq_x {
            Some(m) => up_add(x.ainf, x.einf).min(Self::meas_inf(m)),
            None => up_add(x.ainf, x.einf),
        };
        let tyinf = match max_sq_y {
            Some(m) => up_add(y.ainf, y.einf).min(Self::meas_inf(m)),
            None => up_add(y.ainf, y.einf),
        };
        let axinf = x.ainf.min(up_add(txinf, x.einf));
        let ayinf = y.ainf.min(up_add(tyinf, y.einf));

        let a1 = up_mul(x.a2, y.a2).min(up_mul(x.a1, ayinf)).min(up_mul(axinf, y.a1));
        let a2 = up_mul(x.a2, ayinf).min(up_mul(axinf, y.a2));
        let ainf = up_mul(axinf, ayinf);

        // `Z~_x Z~_y - Z_x Z_y = E_x Z_y + Z~_x E_y = Z_x E_y + E_x Z~_y`.
        let p1 = up_add(up_mul(x.e2, y.a2), up_mul(tx2, y.e2))
            .min(up_add(up_mul(x.a2, y.e2), up_mul(x.e2, ty2)))
            .min(up_add(up_mul(x.e1, ayinf), up_mul(txinf, y.e1)))
            .min(up_add(up_mul(axinf, y.e1), up_mul(x.e1, tyinf)))
            .min(up_add(up_mul(x.e1, ayinf), up_mul(tx1, y.einf)))
            .min(up_add(up_mul(axinf, y.e1), up_mul(x.einf, ty1)));
        let p2 = up_add(up_mul(x.e2, ayinf), up_mul(txinf, y.e2))
            .min(up_add(up_mul(axinf, y.e2), up_mul(x.e2, tyinf)));
        let pinf = up_add(up_mul(x.einf, ayinf), up_mul(txinf, y.einf))
            .min(up_add(up_mul(axinf, y.einf), up_mul(x.einf, tyinf)));

        let raw1 = up_mul(tx2, ty2).min(up_mul(tx1, tyinf)).min(up_mul(txinf, ty1));
        let raw2 = up_mul(tx2, tyinf).min(up_mul(txinf, ty2));
        let rawinf = up_mul(txinf, tyinf);
        ((a1, a2, ainf), (p1, p2, pinf), (raw1, raw2, rawinf))
    }

    /// Update for `self = x * y` (`sqr == false`) or `self = x^2` (`sqr == true`), with fused
    /// measurements on inputs and output.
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
        if !x.is_finite() || !y.is_finite() || max_sq_x.is_nan() || max_sq_y.is_nan() || sum_sq_out.is_nan() || max_sq_out.is_nan() {
            return Self::POISON;
        }
        let ((a1, a2, ainf), (p1, p2, pinf), (mut raw1, mut raw2, mut rawinf)) =
            Self::bilinear_bounds(x, y, Some(max_sq_x), Some(max_sq_y));
        let g = units_f64(if sqr { CSQR_GAMMA } else { GAMMA });
        // `|Z~_x Z~_y| <= |Z~_out| / (1 - g) + 2 SUBNORMAL_FLOOR`: tighten `raw` from measured output.
        let inv_1mg = 1.0 + 2.0 * g;
        if sum_sq_out.is_finite() {
            let t2_out = up_add(up_mul(Self::meas_l2(n, sum_sq_out), inv_1mg), up_mul(2.0, SUBNORMAL_FLOOR));
            raw2 = raw2.min(t2_out);
            raw1 = raw1.min(raw2);
        }
        if max_sq_out.is_finite() {
            let tinf_out = up_add(up_mul(Self::meas_inf(max_sq_out), inv_1mg), up_mul(2.0, SUBNORMAL_FLOOR));
            rawinf = rawinf.min(tinf_out);
        }
        let mut out = SpectrumError {
            a1,
            a2,
            ainf,
            e1: up_add(p1, up_add(up_mul(g, raw1), SUBNORMAL_FLOOR)),
            e2: up_add(p2, up_add(up_mul(g, raw2), SUBNORMAL_FLOOR)),
            einf: up_add(pinf, up_add(up_mul(g, rawinf), SUBNORMAL_FLOOR)),
            exact_int: x.exact_int && y.exact_int,
            exact_real: x.exact_real && y.exact_real,
        };
        out.tighten_measured(n, sum_sq_out, max_sq_out);
        out
    }

    /// Update `acc` for `acc ±= scale * shift(x * y, d)` (`sqr == false`) or `x^2` (`sqr == true`).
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
            || max_sq_x.is_nan()
            || max_sq_y.is_nan()
            || sum_sq_out.is_nan()
            || max_sq_out.is_nan()
        {
            return Self::POISON;
        }
        let s = abs_f64(scale);
        let pow2 = is_exact_pow2(scale);
        let (acc_c, term_c) = match (shifted, fresh, sqr, pow2) {
            (false, true, false, true) => (0.0, units_f64(GAMMA)),
            (false, true, false, false) => (0.0, units_f64(PLAIN_MUL_GEN_FRESH)),
            (false, false, false, true) => (U_F64, units_f64(PLAIN_MUL_GEN_FRESH)),
            (false, false, false, false) => (U_F64, units_f64(PLAIN_MUL_GEN_ACC)),
            (false, true, true, true) => (0.0, units_f64(CSQR_GAMMA)),
            (false, true, true, false) => (0.0, units_f64(PLAIN_SQR_GEN_FRESH)),
            (false, false, true, true) => (U_F64, units_f64(PLAIN_SQR_GEN_FRESH)),
            (false, false, true, false) => (U_F64, units_f64(PLAIN_SQR_GEN_ACC)),
            (true, true, false, _) => (0.0, units_f64(MUL_SHIFT_FRESH)),
            (true, false, false, _) => (units_f64(CMADD_ACC), units_f64(MUL_SHIFT_ACC_TERM)),
            (true, true, true, _) => (0.0, units_f64(SQR_SHIFT_FRESH)),
            (true, false, true, _) => (units_f64(CMADD_ACC), units_f64(SQR_SHIFT_ACC_TERM)),
        };
        let ((ba1, ba2, bainf), (bp1, bp2, bpinf), (raw1, raw2, rawinf)) =
            Self::bilinear_bounds(x, y, Some(max_sq_x), Some(max_sq_y));
        let ta = (up_add(acc.a1, acc.e1), up_add(acc.a2, acc.e2), up_add(acc.ainf, acc.einf));
        let comb_a = |aa: f64, ba: f64| if fresh { up_mul(s, ba) } else { up_add(aa, up_mul(s, ba)) };
        let comb_e = |ae: f64, at: f64, bp: f64, raw: f64| {
            let ea = if fresh { 0.0 } else { up_add(ae, up_mul(acc_c, at)) };
            let eb = up_add(up_mul(s, bp), up_add(up_mul(term_c, up_mul(s, raw)), SUBNORMAL_FLOOR));
            up_add(ea, eb)
        };
        let int_ok = x.exact_int && y.exact_int && is_exact_int(scale) && (fresh || acc.exact_int);
        let real_ok = x.exact_real && y.exact_real && (fresh || acc.exact_real);
        let mut out = SpectrumError {
            a1: comb_a(acc.a1, ba1),
            a2: comb_a(acc.a2, ba2),
            ainf: comb_a(acc.ainf, bainf),
            e1: comb_e(acc.e1, ta.0, bp1, raw1),
            e2: comb_e(acc.e2, ta.1, bp2, raw2),
            einf: comb_e(acc.einf, ta.2, bpinf, rawinf),
            exact_int: int_ok,
            exact_real: real_ok,
        };
        out.tighten_measured(n, sum_sq_out, max_sq_out);
        out
    }

    /// Projected uniform error bound `B` on `max_k |out[k] - exact[k]|` if inverted on an
    /// `n`-point transform now. Returns `+Inf` if poisoned or near overflow.
    pub(crate) fn invert_bound(&self, n: usize) -> f64 {
        if !self.is_finite() {
            return f64::INFINITY;
        }
        if n == 0 || (self.a1 == 0.0 && self.e1 == 0.0) {
            return 0.0;
        }
        if n == 1 {
            return self.e1;
        }
        let (_, rho_b) = transform_rhos(n);
        let t1 = up_add(self.a1, self.e1);
        if up_mul(n as f64, t1) >= OVERFLOW_CEIL {
            return f64::INFINITY;
        }
        let bwd = up_add(up_mul(rho_b, t1), SUBNORMAL_FLOOR);
        let pre = up_add(self.e1, bwd);
        if n.is_power_of_two() {
            up_add(pre, SUBNORMAL_FLOOR)
        } else {
            let sig = units_f64(SIGMA);
            up_add(pre, up_add(up_mul(sig, up_add(self.a1, pre)), SUBNORMAL_FLOOR))
        }
    }
}

/// `K(m)` in units of `u / 2^16`, rounded up: a product on `m` packed complex points
/// (`m = digits / 2`, even, a supported size) has every pre-rounding coefficient within
/// `K(m) u ||a||_2 ||b||_2` of its integer.
pub(crate) const fn error_k(m: usize) -> u64 {
    let (forward, backward) = stage_sums(m);
    let l = 2 * forward + MU + backward;
    let sigma = if (4 * m).is_power_of_two() { 0 } else { SIGMA };
    let k = 2 * l + sigma;
    k + (k >> 19) + 1
}

/// The largest `P = (4 len_a + 3)(4 len_b + 3)` a product on `digits` 16-bit digits keeps exact:
/// `P K^2 < 2^76`, i.e. `2^30 sqrt(P) K u 2^-16 < 1/2` with margin at least `2^-78`.
pub(crate) const fn max_norm_product(digits: usize) -> u128 {
    let k = error_k(digits / 2) as u128;
    ((1u128 << 76) - 1) / (k * k)
}

/// The largest `P` a product on `digits` 16-bit digits takes into its checked range:
/// `P K^2 < 2^80`, i.e. a worst-case bound `2^30 sqrt(P) K u 2^-16` below 2. Operands of such
/// lengths are proven exact per call from their actual digit norms (see the module docs).
pub(crate) const fn max_checked_norm_product(digits: usize) -> u128 {
    let k = error_k(digits / 2) as u128;
    ((1u128 << 80) - 1) / (k * k)
}

/// The least digit count `4 o 2^a >= 4 (len_a + len_b)` whose transform guarantees every product
/// of `len_a` and `len_b` limbs exact (`checked == false`), or takes the pair into its checked
/// range (`checked == true`), among those within the proved table and scratch slopes (`size.rs`);
/// `None` if there is none. The least size overall is always within them, so a pair it covers is
/// planned on it.
pub(crate) const fn find_product_digits_within(len_a: usize, len_b: usize, checked: bool) -> Option<usize> {
    let Some(limbs) = len_a.checked_add(len_b) else { return None };
    let p = norm_product(len_a, len_b);
    let (table_cap, scratch_cap) = (
        PRODUCT_TABLE_LINE.0 as u128 * limbs as u128 + PRODUCT_TABLE_LINE.1 as u128,
        PRODUCT_SCRATCH_LINE.0 as u128 * limbs as u128 + PRODUCT_SCRATCH_LINE.1 as u128,
    );
    let mut best: Option<usize> = None;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        part += 1;
        // The least `odd * 2^a >= limbs`: its digits are `4 odd 2^a >= 4 limbs`.
        let need = limbs.div_ceil(odd);
        let twos = if need <= 1 { 0 } else { usize::BITS - (need - 1).leading_zeros() };
        let Some(size) = (match 1usize.checked_shl(twos) {
            Some(two) => odd.checked_mul(two),
            None => None,
        }) else {
            continue;
        };
        let Some(digits) = size.checked_mul(4) else { continue };
        let Some(words) = product_table_words(digits) else { continue };
        let cap = if checked { max_checked_norm_product(digits) } else { max_norm_product(digits) };
        let Some(scratch) = product_scratch_words(digits) else { continue };
        if words as u128 > table_cap || scratch as u128 > scratch_cap || p > cap {
            continue;
        }
        best = match best {
            Some(held) if held <= digits => Some(held),
            _ => Some(digits),
        };
    }
    best
}

/// `(4 len_a + 3)(4 len_b + 3)`, saturating.
pub(crate) const fn norm_product(len_a: usize, len_b: usize) -> u128 {
    let a = (len_a as u128).saturating_mul(4).saturating_add(3);
    let b = (len_b as u128).saturating_mul(4).saturating_add(3);
    a.saturating_mul(b)
}

/// The error bound `K(m) u ||a||_2 ||b||_2` for the digit norms' product `norms`, rounded up.
pub(crate) fn error_bound(m: usize, norms: f64) -> f64 {
    // `K` units are `2^-16 u = 2^-69`.
    error_k(m) as f64 * (1.0 / (1u128 << (53 + UNIT_BITS)) as f64) * norms * (1.0 + 1e-12)
}

/// The bound `K(m) u ||a||_2 ||b||_2` for operands whose digit vectors have the exact squared
/// norms `norm_a_sq` and `norm_b_sq`, rounded up.
pub(crate) fn operand_bound(m: usize, norm_a_sq: u128, norm_b_sq: u128) -> f64 {
    let p = norm_a_sq.saturating_mul(norm_b_sq);
    let root = p.isqrt();
    let root = if root * root < p { root + 1 } else { root };
    error_bound(m, root as f64 * (1.0 + 1e-15))
}

/// The worst-case `||a||_2 ||b||_2` over operands of `len_a` and `len_b` limbs, `2^30 sqrt(P)`,
/// rounded up.
pub(crate) fn worst_norms(len_a: usize, len_b: usize) -> f64 {
    let p = norm_product(len_a, len_b);
    let root = p.isqrt();
    let root = if root * root < p { root + 1 } else { root };
    root as f64 * (1u64 << 30) as f64 * (1.0 + 1e-15)
}

/// The largest `l` whose square every plan guarantees exact.
#[cfg(test)]
pub(crate) const MAX_SQUARE_LIMBS: usize = 4096;

/// The largest `l` whose square a plan takes into its checked range.
#[cfg(test)]
pub(crate) const MAX_CHECKED_SQUARE_LIMBS: usize = 15_809;

// Proofs over every transform size:
// - `L <= 2^-21`, which licenses the `(1 + 2^-19)` linearization;
// - no overflow anywhere;
// - `K > 16u`, so a pair even in the checked range (`P K^2 < 2^80`) has
//   `|c| <= N_a N_b <= 2^30 sqrt(P) < 2^30 2^40 / K < 2^50`. That is inside the magic round
//   (`|x| < 2^51`) and `limb_value` (`|d| < 2^50`).
const _: () = {
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        // Odd transform sizes (`twos == 0`) used by `SpectrumPlan` / `Convolution`.
        let (sf0, sb0) = stage_sums(odd);
        assert!(sf0 <= (1u64 << (53 - 22 + UNIT_BITS)) && sb0 <= (1u64 << (53 - 22 + UNIT_BITS)));
        let mut twos = 1;
        while twos < usize::BITS as usize {
            let Some(m) = odd.checked_shl(twos as u32) else { break };
            if m >> twos != odd || m.checked_mul(4).is_none() {
                break;
            }
            let (sf, sb) = stage_sums(m);
            assert!(sf <= (1u64 << (53 - 22 + UNIT_BITS)) && sb <= (1u64 << (53 - 22 + UNIT_BITS)));
            let k = error_k(m);
            // `K / 2 = L + sigma / 2 <= 2^-21 / u` units: `L u <= 2^-21`.
            assert!(k <= (1u64 << (53 - 21 + UNIT_BITS)));
            assert!(k > 16 * ONE_U);
            assert!(max_norm_product(2 * m) >= 1);
            assert!(max_checked_norm_product(2 * m) < 1 << 40);
            assert!(max_checked_norm_product(2 * m) >= max_norm_product(2 * m));
            twos += 1;
        }
        part += 1;
    }
    // The smallest product (1 x 1 limb, `m = 4`) is accepted.
    assert!(norm_product(1, 1) <= max_norm_product(8));
};
