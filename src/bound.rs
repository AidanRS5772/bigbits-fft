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

use super::size::{product_scratch_words, product_table_words, size_parts, FFT_ODD_PARTS, PRODUCT_SCRATCH_LINE, PRODUCT_TABLE_LINE};

/// Fixed-point unit of every constant: `u / 2^16`, with `u = 2^-53`.
pub(crate) const UNIT_BITS: u32 = 16;
const ONE_U: u64 = 1 << UNIT_BITS;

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
/// An on-the-fly recombination root `fl(rec_tw * bt)`: `2 beta + beta^2 + gamma (1 + beta)^2`
/// (the `+ 1` unit covers the second-order terms, below `2^-40` units).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const BETA_W: u64 = 2 * BETA + GAMMA + 1;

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
        let mut twos = 1;
        while twos < usize::BITS as usize {
            let odd = FFT_ODD_PARTS[part];
            let Some(m) = odd.checked_shl(twos as u32) else { break };
            if m >> twos != odd || m.checked_mul(4).is_none() {
                break;
            }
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
