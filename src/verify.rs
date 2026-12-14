//! Opt-in probabilistic residue verification for [`Product`](crate::Product).
//!
//! When the floating-point rounding certificate cannot prove a product exact, a caller who opted
//! into a probabilistic [`Verification`] tier checks the complete carried candidate `C` (including
//! its separately returned top limb) against `A * B` modulo `k` independent random 63-bit primes
//! drawn uniformly with replacement from `[2^62, 2^63)`:
//!
//! ```text
//! C mod p_j == (A mod p_j) * (B mod p_j) mod p_j   for j = 1, ..., k.
//! ```
//!
//! # Probability bound
//!
//! By Rosser and Schoenfeld (1962), Corollary 1 (`pi(x) > x / ln x` for `x >= 17` and
//! `pi(x) < 1.25506 x / ln x` for `x > 1`), the pool `[2^62, 2^63)` contains
//! `S = pi(2^63 - 1) - pi(2^62 - 1) > 7.65e16 > 2^56` primes.
//!
//! For operands of `len_a` and `len_b` 64-bit limbs, both the true product `A * B` and any carried
//! candidate `C` of `len_a + len_b` limbs lie in `[0, 2^L)` where `L = 64 * (len_a + len_b)`. For
//! any fixed wrong candidate (`C != A * B`), `0 < |C - A * B| < 2^L`, so at most
//! `r_max = floor(L / 62)` distinct primes from `[2^62, 2^63)` can divide `C - A * B`. With `k`
//! uniform independent draws with replacement, the probability of accepting that wrong candidate is
//! at most `(r_max / S)^k <= (r_max / 2^56)^k`.
//!
//! # Architecture
//!
//! - **Pure-`core`, zero-heap, zero-dependency:** every prime context and working buffer lives on
//!   the stack (~3.3 KiB total), working identically in `#![no_std]` and passing `no_heap`.
//! - **L1-striped fused multi-prime Block-Horner folding:** each prime precomputes `W = 64` powers
//!   `w[j] = R^(j + 2) mod p` (`R = 2^64`) plus `w[64] = R^66 mod p`. Since `x_j < 2^64` and
//!   `w_j < p < 2^63`, every pair `x_{2t} w_{2t} + x_{2t+1} w_{2t+1} < 2^128` fits in `u128`
//!   without overflow and accumulates into a 3-word `(s0, s1, s2)` sum via `u64::carrying_add`,
//!   reduced once per 64 limbs via an exact 2-step Montgomery reduction. Blocks and 512-limb (4 KiB)
//!   L1-hot stripes stream monotonically descending via Block-Horner across up to `MAX_BATCH = 6`
//!   primes, reading large operand/output buffers from L2/L3/DRAM only once for every preset tier
//!   through 262k limbs.

use core::sync::atomic::Ordering;

use super::par;
use super::Tuning;

// Lower bound on the count of primes in `[2^62, 2^63)` from Rosser & Schoenfeld (1962), Cor. 1.
const POOL_SIZE_LOG2: u32 = 56;
// Refuse lengths with `< 1` worst-case bit of protection per prime (`r_max >= 2^55`, >279 PB of limbs).
const MAX_R_MAX: u128 = 1u128 << (POOL_SIZE_LOG2 - 1);

const POOL_BASE: u64 = 1u64 << 62;
const POOL_MASK: u64 = (1u64 << 62) - 1;

// Precomputed-power block width (520 bytes/prime) and L1-hot streaming stripe (8 KiB on AArch64,
// 4 KiB elsewhere).
const BLOCK_LIMBS: usize = 64;
const STRIPE_BLOCKS: usize = if cfg!(target_arch = "aarch64") { 16 } else { 8 };
// Maximum primes fused in one pass over memory: 6 * 560 B = 3.3 KiB (~10% of a 32 KiB L1D cache),
// covering `Bits40`..`Bits200` in a single memory pass through `MAX_VERIFIABLE_SQUARE_LIMBS`.
const MAX_BATCH: usize = 6;

// Sinclair (2011) deterministic Miller-Rabin base set for all 64-bit integers `< 2^64`.
const MR_BASES: [u64; 7] = [2, 325, 9375, 28_178, 450_775, 9_780_504, 1_795_265_022];

/// Verification policy for [`Product`](crate::Product) calls that cannot be proved exact by the
/// floating-point error bound alone.
///
/// Every `Product` call first tries the deterministic proof: guaranteed products and cached
/// chunked products take no check at all, and past the guarantee the exact digit norms and
/// measured rounding distance prove the result whenever they can. Only when that formal check
/// cannot certify the product does a probabilistic tier check the complete carried candidate with
/// fresh random 63-bit primes (`C mod p == (A mod p)(B mod p) mod p`).
///
/// Each probabilistic tier bounds the worst-case probability of accepting any fixed wrong
/// candidate (over the verifier's prime draws) by `2^-b`, using the Rosser–Schoenfeld prime count
/// lower bound `S > 2^56` on `[2^62, 2^63)`. The tiers are spaced by 40 bits so that right past
/// the formal check boundary (`15,810`–`16,384` limbs per operand, ~41 bits/prime), `Bits40`
/// through `Bits200` draw 1, 2, 3, 4, and 5 primes respectively; larger products automatically
/// draw more primes to hold the same bound.
///
/// ```
/// use bigbits_fft::Verification;
///
/// assert_eq!(Verification::default(), Verification::Exact);
/// assert_eq!(Verification::Bits40.prime_count(16_384, 16_384), Some(1));
/// assert_eq!(Verification::Bits80.prime_count(16_384, 16_384), Some(2));
/// assert_eq!(Verification::Bits120.prime_count(16_384, 16_384), Some(3));
/// assert_eq!(Verification::Bits160.prime_count(16_384, 16_384), Some(4));
/// assert_eq!(Verification::Bits200.prime_count(16_384, 16_384), Some(5));
/// // Larger products automatically add primes to preserve the same false-accept bound.
/// assert_eq!(Verification::Bits120.prime_count(65_536, 65_536), Some(4));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Verification {
    /// Formal floating-point proof only (the default). Calls past what the error bound can prove
    /// return [`FftError::Unproven`](crate::FftError::Unproven).
    #[default]
    Exact,
    /// Fall back to random prime verification with false-accept probability at most `2^-40`
    /// (1 prime at 15,810–16,384 limbs/operand; 2 primes through 262,143 limbs/operand).
    Bits40,
    /// Fall back to random prime verification with false-accept probability at most `2^-80`
    /// (2 primes at 15,810–16,384 limbs/operand; 3 primes through 262,143 limbs/operand).
    Bits80,
    /// Fall back to random prime verification with false-accept probability at most `2^-120`
    /// (3 primes at 15,810–16,384 limbs/operand; 4 primes through 262,143 limbs/operand).
    Bits120,
    /// Fall back to random prime verification with false-accept probability at most `2^-160`
    /// (4 primes at 15,810–16,384 limbs/operand; 5 primes through 262,143 limbs/operand).
    Bits160,
    /// Fall back to random prime verification with false-accept probability at most `2^-200`
    /// (5 primes at 15,810–16,384 limbs/operand; 6 primes through 262,143 limbs/operand).
    Bits200,
}

impl Verification {
    /// The target false-accept probability exponent `b` (`<= 2^-b`), or `None` for [`Exact`](Self::Exact).
    #[inline]
    pub const fn error_bits(self) -> Option<u32> {
        match self {
            Verification::Exact => None,
            Verification::Bits40 => Some(40),
            Verification::Bits80 => Some(80),
            Verification::Bits120 => Some(120),
            Verification::Bits160 => Some(160),
            Verification::Bits200 => Some(200),
        }
    }

    /// The number of independent random primes drawn from `[2^62, 2^63)` to verify a candidate of
    /// `len_a + len_b` limbs under this policy (`0` for [`Exact`](Self::Exact) or an empty
    /// operand). Returns `None` only at astronomical lengths (`floor(64 (len_a + len_b) / 62) >= 2^55`)
    /// where the conservative pool bound provides less than 1 bit per draw.
    pub const fn prime_count(self, len_a: usize, len_b: usize) -> Option<usize> {
        let Some(b) = self.error_bits() else {
            return Some(0);
        };
        if len_a == 0 || len_b == 0 {
            return Some(0);
        }
        let total_limbs = (len_a as u128) + (len_b as u128);
        let Some(bits) = total_limbs.checked_mul(64) else {
            return None;
        };
        let r_max = bits / 62;
        if r_max >= MAX_R_MAX {
            return None;
        }
        // `len_a >= 1 && len_b >= 1` implies `bits >= 128`, so `r_max >= 2`.
        // Maintain an upward-rounded fixed-point upper bound `hi * 2^(-shift) >= (r_max / 2^56)^k`
        // with `2^63 <= hi <= 2^64`. Because `r_max < 2^55`, `hi * r_max < 2^119`, so `shift`
        // strictly increases by at least 1 each step (terminating in at most `b <= 200` steps).
        let mut hi: u128 = 1u128 << 64;
        let mut shift: u32 = 64;
        let mut k: usize = 0;
        loop {
            k += 1;
            let prod = hi * r_max;
            let bits_used = 128 - prod.leading_zeros();
            if bits_used > 64 {
                let drop = bits_used - 64;
                let round_up = (1u128 << drop) - 1;
                hi = (prod + round_up) >> drop;
                shift = shift + POOL_SIZE_LOG2 - drop;
            } else {
                let lift = 64 - bits_used;
                hi = prod << lift;
                shift = shift + POOL_SIZE_LOG2 + lift;
            }
            if shift >= b + 64 || (shift == b + 63 && hi == (1u128 << 63)) {
                return Some(k);
            }
        }
    }
}

// --- Pure-`core` PRNG & lock-free per-call seeder ---

#[cfg(target_has_atomic = "64")]
static SEED_COUNTER: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

#[cfg(not(target_has_atomic = "64"))]
static SEED_COUNTER: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(1);

#[inline]
fn next_call_counter() -> u64 {
    #[cfg(target_has_atomic = "64")]
    {
        SEED_COUNTER.fetch_add(1, Ordering::Relaxed)
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        SEED_COUNTER.fetch_add(1, Ordering::Relaxed) as u64
    }
}

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(feature = "std")]
fn process_seed() -> [u64; 4] {
    use core::hash::{BuildHasher, Hasher};
    use std::collections::hash_map::RandomState;
    use std::sync::OnceLock;

    static SEED: OnceLock<[u64; 4]> = OnceLock::new();
    *SEED.get_or_init(|| {
        let mut out = [0u64; 4];
        let addr = out.as_ptr() as usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let mut h = RandomState::new().build_hasher();
            h.write_usize(i);
            h.write_usize(addr);
            *slot = h.finish();
        }
        out
    })
}

#[cfg(not(feature = "std"))]
fn process_seed() -> [u64; 4] {
    // Non-zero base constants (fractional bits of pi, e, phi, sqrt(2)), mixed per call with the
    // atomic call counter and stack address below.
    [
        0x243f_6a88_85a3_08d3,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ]
}

// Xoshiro256++ (Blackman & Vigna): 256-bit state, 4-D equidistributed, 32 bytes on stack.
struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    fn from_call_entropy() -> Self {
        let base = process_seed();
        let ctr = next_call_counter();
        let stack_mix = (&ctr as *const u64 as usize) as u64;
        let mut sm0 = base[0] ^ ctr.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sm1 = base[1] ^ stack_mix.rotate_left(17) ^ ctr.rotate_left(31);
        let s0 = splitmix64(&mut sm0) ^ base[2];
        let s1 = splitmix64(&mut sm1) ^ base[3];
        let s2 = splitmix64(&mut sm0);
        let s3 = splitmix64(&mut sm1);
        let mut s = [s0, s1, s2, s3];
        if s == [0; 4] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    fn from_seed(mut seed: u64) -> Self {
        let mut s = [
            splitmix64(&mut seed),
            splitmix64(&mut seed),
            splitmix64(&mut seed),
            splitmix64(&mut seed),
        ];
        if s == [0; 4] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self { s }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
}

// --- Montgomery arithmetic & deterministic 64-bit prime sampling ---

// `-p^-1 mod 2^64` for odd `p`, via 5 Newton steps (3 -> 6 -> 12 -> 24 -> 48 -> 64 bits).
#[inline(always)]
fn mont_inv(p: u64) -> u64 {
    debug_assert!(p & 1 == 1);
    let mut inv = p;
    inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(p.wrapping_mul(inv)));
    let p_inv = inv.wrapping_neg();
    debug_assert_eq!(p.wrapping_mul(p_inv), u64::MAX);
    p_inv
}

// `2^64 mod p` for `p` in `[2^62, 2^63)` without division (`2p < 2^64 < 4p`).
#[inline(always)]
fn r1_for_pool_prime(p: u64) -> u64 {
    debug_assert!((POOL_BASE..(1u64 << 63)).contains(&p));
    let mut r = p.wrapping_neg();
    if r >= p {
        r -= p;
    }
    if r >= p {
        r -= p;
    }
    debug_assert_eq!(r as u128, (1u128 << 64) % p as u128);
    r
}

// Montgomery reduction `t * R^-1 mod p` for `t < R * p` and `p < 2^63` (`t + m * p < 2 R p < 2^128`).
#[inline(always)]
fn mont_reduce(t: u128, p: u64, p_inv: u64) -> u64 {
    let m = (t as u64).wrapping_mul(p_inv);
    let q = ((t + (m as u128) * (p as u128)) >> 64) as u64;
    if q >= p { q - p } else { q }
}

// Montgomery multiply `a * b * R^-1 mod p` for `a < 2p`, `b < p`, `p < 2^63` (`a * b < 2 p^2 < R p`).
#[inline(always)]
fn mont_mul(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    mont_reduce((a as u128) * (b as u128), p, p_inv)
}

#[inline(always)]
fn add_mod(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

// `R^2 mod p` (`2^128 mod p`) from `r1 = R mod p` without 128-bit division:
// 4 modular doublings give `2^4 * R mod p`, then 4 Montgomery squarings reach `2^64 * R = R^2 mod p`.
#[inline(always)]
fn r2_for_pool_prime(r1: u64, p: u64, p_inv: u64) -> u64 {
    let mut t = add_mod(r1, r1, p);
    t = add_mod(t, t, p);
    t = add_mod(t, t, p);
    t = add_mod(t, t, p);
    t = mont_mul(t, t, p, p_inv);
    t = mont_mul(t, t, p, p_inv);
    t = mont_mul(t, t, p, p_inv);
    t = mont_mul(t, t, p, p_inv);
    debug_assert_eq!(t as u128, ((r1 as u128) * (r1 as u128)) % (p as u128));
    t
}

// One left-to-right base-2 Montgomery exponentiation step: `(x^2 * 2^bit) * R^-1 mod p`.
// Because `x < p < 2^63`, `2 * x^2 < 2 * p^2 < 2^64 * p = R * p`, keeping the reduction exact.
#[inline(always)]
fn mont_pow2_step(x: u64, bit: bool, p: u64, p_inv: u64) -> u64 {
    let sq = (x as u128) * (x as u128);
    let t = if bit { sq << 1 } else { sq };
    mont_reduce(t, p, p_inv)
}

// Compute `2^exp mod p` in Montgomery form (`one_m = R mod p`) via branchless left-to-right
// squaring and folded doubling (`exp >= 1`, `p` odd in `[2^62, 2^63)`), requiring no `R^2 mod p`.
#[inline(always)]
fn mont_pow2(exp: u64, one_m: u64, p: u64, p_inv: u64) -> u64 {
    debug_assert!(exp >= 1);
    let mut x = add_mod(one_m, one_m, p);
    let lz = exp.leading_zeros();
    let rem = 63 - lz;
    let mut d_sh = (exp << lz) << 1;
    for _ in 0..rem {
        x = mont_pow2_step(x, (d_sh as i64) < 0, p, p_inv);
        d_sh <<= 1;
    }
    x
}

// Three-way parallel base-2 Montgomery exponentiation across three independent candidate primes.
#[inline(never)]
fn mont_pow2_x3(
    p: [u64; 3],
    p_inv: [u64; 3],
    one_m: [u64; 3],
    d: [u64; 3],
) -> [u64; 3] {
    let mut x0 = add_mod(one_m[0], one_m[0], p[0]);
    let mut x1 = add_mod(one_m[1], one_m[1], p[1]);
    let mut x2 = add_mod(one_m[2], one_m[2], p[2]);
    let lz0 = d[0].leading_zeros();
    let lz1 = d[1].leading_zeros();
    let lz2 = d[2].leading_zeros();
    let rem0 = 63 - lz0;
    let rem1 = 63 - lz1;
    let rem2 = 63 - lz2;
    let mut sh0 = (d[0] << lz0) << 1;
    let mut sh1 = (d[1] << lz1) << 1;
    let mut sh2 = (d[2] << lz2) << 1;
    let shared = rem0.min(rem1).min(rem2);
    for _ in 0..shared {
        x0 = mont_pow2_step(x0, (sh0 as i64) < 0, p[0], p_inv[0]);
        x1 = mont_pow2_step(x1, (sh1 as i64) < 0, p[1], p_inv[1]);
        x2 = mont_pow2_step(x2, (sh2 as i64) < 0, p[2], p_inv[2]);
        sh0 <<= 1;
        sh1 <<= 1;
        sh2 <<= 1;
    }
    for _ in shared..rem0 {
        x0 = mont_pow2_step(x0, (sh0 as i64) < 0, p[0], p_inv[0]);
        sh0 <<= 1;
    }
    for _ in shared..rem1 {
        x1 = mont_pow2_step(x1, (sh1 as i64) < 0, p[1], p_inv[1]);
        sh1 <<= 1;
    }
    for _ in shared..rem2 {
        x2 = mont_pow2_step(x2, (sh2 as i64) < 0, p[2], p_inv[2]);
        sh2 <<= 1;
    }
    [x0, x1, x2]
}

// Three-way interleaved 3-bit fixed-window Montgomery exponentiation for bases sharing `(exp, p)`:
// overlaps three independent `mont_mul` chains with zero exponent-bit branches.
#[inline(always)]
fn mont_pow3(
    b0: u64,
    b1: u64,
    b2: u64,
    exp: u64,
    one_m: u64,
    p: u64,
    p_inv: u64,
) -> (u64, u64, u64) {
    debug_assert!(exp >= 1);
    let mut t0 = [one_m; 8];
    let mut t1 = [one_m; 8];
    let mut t2 = [one_m; 8];
    t0[1] = b0;
    t1[1] = b1;
    t2[1] = b2;
    t0[2] = mont_mul(b0, b0, p, p_inv);
    t1[2] = mont_mul(b1, b1, p, p_inv);
    t2[2] = mont_mul(b2, b2, p, p_inv);
    t0[3] = mont_mul(t0[2], b0, p, p_inv);
    t1[3] = mont_mul(t1[2], b1, p, p_inv);
    t2[3] = mont_mul(t2[2], b2, p, p_inv);
    t0[4] = mont_mul(t0[2], t0[2], p, p_inv);
    t1[4] = mont_mul(t1[2], t1[2], p, p_inv);
    t2[4] = mont_mul(t2[2], t2[2], p, p_inv);
    t0[5] = mont_mul(t0[4], b0, p, p_inv);
    t1[5] = mont_mul(t1[4], b1, p, p_inv);
    t2[5] = mont_mul(t2[4], b2, p, p_inv);
    t0[6] = mont_mul(t0[3], t0[3], p, p_inv);
    t1[6] = mont_mul(t1[3], t1[3], p, p_inv);
    t2[6] = mont_mul(t2[3], t2[3], p, p_inv);
    t0[7] = mont_mul(t0[6], b0, p, p_inv);
    t1[7] = mont_mul(t1[6], b1, p, p_inv);
    t2[7] = mont_mul(t2[6], b2, p, p_inv);

    let bits = 64 - exp.leading_zeros();
    let top_w = ((bits - 1) % 3) + 1;
    let mut shift = bits - top_w;
    let w0 = ((exp >> shift) & 7) as usize;
    let (mut a0, mut a1, mut a2) = (t0[w0], t1[w0], t2[w0]);
    while shift > 0 {
        shift -= 3;
        a0 = mont_mul(a0, a0, p, p_inv);
        a1 = mont_mul(a1, a1, p, p_inv);
        a2 = mont_mul(a2, a2, p, p_inv);
        a0 = mont_mul(a0, a0, p, p_inv);
        a1 = mont_mul(a1, a1, p, p_inv);
        a2 = mont_mul(a2, a2, p, p_inv);
        a0 = mont_mul(a0, a0, p, p_inv);
        a1 = mont_mul(a1, a1, p, p_inv);
        a2 = mont_mul(a2, a2, p, p_inv);
        let w = ((exp >> shift) & 7) as usize;
        a0 = mont_mul(a0, t0[w], p, p_inv);
        a1 = mont_mul(a1, t1[w], p, p_inv);
        a2 = mont_mul(a2, t2[w], p, p_inv);
    }
    (a0, a1, a2)
}

#[inline(always)]
fn witness_passes(mut x: u64, one_m: u64, neg_one_m: u64, s: u32, p: u64, p_inv: u64) -> bool {
    if x == one_m || x == neg_one_m {
        return true;
    }
    for _ in 1..s {
        x = mont_mul(x, x, p, p_inv);
        if x == neg_one_m {
            return true;
        }
    }
    false
}

#[inline(always)]
fn mont_pow(mut base: u64, mut exp: u64, one_m: u64, p: u64, p_inv: u64) -> u64 {
    let mut acc = one_m;
    while exp != 0 {
        if exp & 1 != 0 {
            acc = mont_mul(acc, base, p, p_inv);
        }
        exp >>= 1;
        if exp != 0 {
            base = mont_mul(base, base, p, p_inv);
        }
    }
    acc
}

// Exact divisibility check `Q | r` for odd `Q` via Granlund-Montgomery multiplicative inverse.
#[inline(always)]
const fn inv_mod_2_32(q: u32) -> u32 {
    let mut inv = q;
    inv = inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)));
    inv
}

#[inline(always)]
fn div_by_u32<const Q: u32>(r: u32) -> bool {
    const { assert!(Q & 1 == 1) };
    let inv = const { inv_mod_2_32(Q) };
    let lim = const { u32::MAX / Q };
    r.wrapping_mul(inv) <= lim
}

// Grouped `u32` trial filter over odd primes `3..=137` (each group product `< 2^32`, all primes
// `<< 2^62 <= p`), rejecting ~77.5% of odd pool candidates before Montgomery arithmetic.
#[inline(always)]
fn passes_trial_filter(p: u64) -> bool {
    let r0 = (p % 3_234_846_615) as u32; // 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 * 29
    if u32::from(div_by_u32::<3>(r0))
        | u32::from(div_by_u32::<5>(r0))
        | u32::from(div_by_u32::<7>(r0))
        | u32::from(div_by_u32::<11>(r0))
        | u32::from(div_by_u32::<13>(r0))
        | u32::from(div_by_u32::<17>(r0))
        | u32::from(div_by_u32::<19>(r0))
        | u32::from(div_by_u32::<23>(r0))
        | u32::from(div_by_u32::<29>(r0))
        != 0
    {
        return false;
    }
    let r1 = (p % 95_041_567) as u32; // 31 * 37 * 41 * 43 * 47
    if u32::from(div_by_u32::<31>(r1))
        | u32::from(div_by_u32::<37>(r1))
        | u32::from(div_by_u32::<41>(r1))
        | u32::from(div_by_u32::<43>(r1))
        | u32::from(div_by_u32::<47>(r1))
        != 0
    {
        return false;
    }
    let r2 = (p % 907_383_479) as u32; // 53 * 59 * 61 * 67 * 71
    if u32::from(div_by_u32::<53>(r2))
        | u32::from(div_by_u32::<59>(r2))
        | u32::from(div_by_u32::<61>(r2))
        | u32::from(div_by_u32::<67>(r2))
        | u32::from(div_by_u32::<71>(r2))
        != 0
    {
        return false;
    }
    let r3 = (p % 4_132_280_413) as u32; // 73 * 79 * 83 * 89 * 97
    if u32::from(div_by_u32::<73>(r3))
        | u32::from(div_by_u32::<79>(r3))
        | u32::from(div_by_u32::<83>(r3))
        | u32::from(div_by_u32::<89>(r3))
        | u32::from(div_by_u32::<97>(r3))
        != 0
    {
        return false;
    }
    let r4 = (p % 121_330_189) as u32; // 101 * 103 * 107 * 109
    if u32::from(div_by_u32::<101>(r4))
        | u32::from(div_by_u32::<103>(r4))
        | u32::from(div_by_u32::<107>(r4))
        | u32::from(div_by_u32::<109>(r4))
        != 0
    {
        return false;
    }
    let r5 = (p % 257_557_397) as u32; // 113 * 127 * 131 * 137
    if u32::from(div_by_u32::<113>(r5))
        | u32::from(div_by_u32::<127>(r5))
        | u32::from(div_by_u32::<131>(r5))
        | u32::from(div_by_u32::<137>(r5))
        != 0
    {
        return false;
    }
    true
}

// Finish Sinclair bases 1..=6 for a candidate that already passed trial division and base 2.
#[inline(never)]
fn finish_sinclair_bases(
    p: u64,
    p_inv: u64,
    one_m: u64,
    neg_one_m: u64,
    s: u32,
    d: u64,
) -> Option<(u64, u64, u64, u64)> {
    let r2 = r2_for_pool_prime(one_m, p, p_inv);
    let (x1, x2, x3) = mont_pow3(
        mont_mul(MR_BASES[1], r2, p, p_inv),
        mont_mul(MR_BASES[2], r2, p, p_inv),
        mont_mul(MR_BASES[3], r2, p, p_inv),
        d,
        one_m,
        p,
        p_inv,
    );
    if !witness_passes(x1, one_m, neg_one_m, s, p, p_inv)
        || !witness_passes(x2, one_m, neg_one_m, s, p, p_inv)
        || !witness_passes(x3, one_m, neg_one_m, s, p, p_inv)
    {
        return None;
    }
    let (x4, x5, x6) = mont_pow3(
        mont_mul(MR_BASES[4], r2, p, p_inv),
        mont_mul(MR_BASES[5], r2, p, p_inv),
        mont_mul(MR_BASES[6], r2, p, p_inv),
        d,
        one_m,
        p,
        p_inv,
    );
    if !witness_passes(x4, one_m, neg_one_m, s, p, p_inv)
        || !witness_passes(x5, one_m, neg_one_m, s, p, p_inv)
        || !witness_passes(x6, one_m, neg_one_m, s, p, p_inv)
    {
        return None;
    }
    Some((p, p_inv, one_m, r2))
}

// Deterministic primality test for odd `p` in `[2^62, 2^63)`; returns Montgomery parameters
// `(p, p_inv, r1, r2)` on success so `PrimeFolder::init` reuses them directly.
fn is_prime_pool_params(p: u64) -> Option<(u64, u64, u64, u64)> {
    debug_assert!((POOL_BASE..(1u64 << 63)).contains(&p) && p & 1 == 1);
    if !passes_trial_filter(p) {
        return None;
    }
    let p_inv = mont_inv(p);
    let one_m = r1_for_pool_prime(p);
    let neg_one_m = p - one_m;
    let s = (p - 1).trailing_zeros();
    let d = (p - 1) >> s;
    let x_two = mont_pow2(d, one_m, p, p_inv);
    if !witness_passes(x_two, one_m, neg_one_m, s, p, p_inv) {
        return None;
    }
    finish_sinclair_bases(p, p_inv, one_m, neg_one_m, s, d)
}

#[cfg(all(test, feature = "std"))]
fn is_prime_pool(p: u64) -> bool {
    is_prime_pool_params(p).is_some()
}

// Draw one prime uniformly from `[2^62, 2^63)` by uniform odd rejection sampling, returning
// `(p, p_inv, r1, r2)`.
#[inline(always)]
fn sample_prime_params<R: FnMut() -> u64>(next_u64: &mut R) -> (u64, u64, u64, u64) {
    loop {
        let cand = POOL_BASE | (next_u64() & POOL_MASK) | 1;
        if let Some(params) = is_prime_pool_params(cand) {
            return params;
        }
    }
}

// Shared 3-way base-2 Miller-Rabin screening loop over `Xoshiro256PlusPlus`, feeding each
// verified prime's `(p, p_inv, r1, r2)` to `on_prime` until `done()` is true or `on_prime` returns `false`.
#[inline(always)]
fn sample_primes_loop(
    rng: &mut Xoshiro256PlusPlus,
    mut done: impl FnMut() -> bool,
    mut on_prime: impl FnMut(u64, u64, u64, u64) -> bool,
) {
    let mut next_filtered = || -> u64 {
        loop {
            let cand = POOL_BASE | (rng.next_u64() & POOL_MASK) | 1;
            if passes_trial_filter(cand) {
                return cand;
            }
        }
    };
    while !done() {
        let ps = [next_filtered(), next_filtered(), next_filtered()];
        let pinvs = [mont_inv(ps[0]), mont_inv(ps[1]), mont_inv(ps[2])];
        let r1s = [r1_for_pool_prime(ps[0]), r1_for_pool_prime(ps[1]), r1_for_pool_prime(ps[2])];
        let ss = [
            (ps[0] - 1).trailing_zeros(),
            (ps[1] - 1).trailing_zeros(),
            (ps[2] - 1).trailing_zeros(),
        ];
        let ds = [(ps[0] - 1) >> ss[0], (ps[1] - 1) >> ss[1], (ps[2] - 1) >> ss[2]];
        let xs = mont_pow2_x3(ps, pinvs, r1s, ds);
        for i in 0..3 {
            if done() {
                return;
            }
            let p = ps[i];
            let one_m = r1s[i];
            let neg_one_m = p - one_m;
            if witness_passes(xs[i], one_m, neg_one_m, ss[i], p, pinvs[i]) {
                if let Some((p, p_inv, r1, r2)) =
                    finish_sinclair_bases(p, pinvs[i], one_m, neg_one_m, ss[i], ds[i])
                {
                    if !on_prime(p, p_inv, r1, r2) {
                        return;
                    }
                }
            }
        }
    }
}

// Draw `out.len()` independent uniform primes from `[2^62, 2^63)` using `Xoshiro256PlusPlus`,
// screening 3 trial-filtered candidates in parallel through base-2 Miller-Rabin.
fn sample_primes_xoshiro(rng: &mut Xoshiro256PlusPlus, out: &mut [PrimeFolder]) {
    let n_need = out.len();
    if n_need == 0 {
        return;
    }
    let mut filled = 0;
    sample_primes_loop(
        rng,
        || false,
        |p, p_inv, r1, r2| {
            out[filled].init(p, p_inv, r1, r2);
            filled += 1;
            filled < n_need
        },
    );
}

// Parallel pool prime sampling: `w` workers run independent `Xoshiro256PlusPlus` streams and
// `mont_pow2_x3` / `finish_sinclair_bases`, claiming output slots lock-free via `AtomicUsize`
// (avoiding the `H_k` static-assignment tail) and initializing each `PrimeFolder` in parallel.
fn sample_primes_xoshiro_par(rng: &mut Xoshiro256PlusPlus, out: &mut [PrimeFolder], workers: usize) {
    #[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
    {
        let n_need = out.len();
        let w = workers.min(n_need).min(4);
        if w >= 2 && n_need >= 2 {
            let mut seeds = [0u64; 4];
            for slot in &mut seeds[..w] {
                *slot = rng.next_u64();
            }
            let filled = core::sync::atomic::AtomicUsize::new(0);
            let out_p = par::SendMutPtr(out.as_mut_ptr());
            par::for_each_range(w, w, |wi, _, _| {
                let mut local_rng = Xoshiro256PlusPlus::from_seed(seeds[wi]);
                sample_primes_loop(
                    &mut local_rng,
                    || filled.load(Ordering::Relaxed) >= n_need,
                    |p, p_inv, r1, r2| {
                        let idx = filled.fetch_add(1, Ordering::Relaxed);
                        if idx < n_need {
                            // SAFETY: `fetch_add(1)` grants exclusive ownership of `out[idx]`
                            // (`idx < n_need`); `par::for_each_range` joins all workers before
                            // `out` is read by `fold_all`.
                            unsafe { (*out_p.get().add(idx)).init(p, p_inv, r1, r2) };
                            idx + 1 < n_need
                        } else {
                            false
                        }
                    },
                );
            });
            debug_assert!(filled.load(Ordering::Relaxed) >= n_need);
            return;
        }
    }
    let _ = workers;
    sample_primes_xoshiro(rng, out);
}

#[cfg(all(test, feature = "std"))]
fn sample_prime(next_u64: &mut dyn FnMut() -> u64) -> u64 {
    sample_prime_params(&mut || next_u64()).0
}

// --- L1-striped multi-prime blocked precomputed-power Montgomery folder ---

#[cfg_attr(target_arch = "aarch64", repr(align(128)))]
#[cfg_attr(not(target_arch = "aarch64"), repr(align(64)))]
struct PrimeFolder {
    p: u64,
    p_inv: u64,
    r1: u64,
    // `w[j] = R^(j + 2) mod p` for `j = 0..=BLOCK_LIMBS`; `w[BLOCK_LIMBS]` carries the Horner
    // accumulator across consecutive blocks.
    w: [u64; BLOCK_LIMBS + 1],
    // 21-bit limb splits of `w[..BLOCK_LIMBS]` grouped 4 limbs per row (`[w0[0..4], w1[0..4],
    // w2[0..4]]`, each `< 2^21`) for baseline ARMv8 NEON `vld2q_u32` + `vmlal_u32` folding.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    w_neon: [[u32; 12]; BLOCK_LIMBS / 4],
}

impl PrimeFolder {
    const EMPTY: Self = Self {
        p: 0,
        p_inv: 0,
        r1: 0,
        w: [0; BLOCK_LIMBS + 1],
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        w_neon: [[0; 12]; BLOCK_LIMBS / 4],
    };

    fn init(&mut self, p: u64, p_inv: u64, r1: u64, r2: u64) {
        const { assert!(BLOCK_LIMBS >= 4 && BLOCK_LIMBS.is_multiple_of(4)) };
        self.p = p;
        self.p_inv = p_inv;
        self.r1 = r1;
        // `w[j] = R^(j + 2) mod p`: seed `w[0..4]`, then advance 4 independent chains by
        // `step4 = R^5 mod p` (`mont_mul(w[j], R^5) = w[j + 4]`). `w[0] == r2` is also reused
        // for final residue multiplication without division.
        let mut c0 = r2;
        let mut c1 = mont_mul(c0, r2, p, p_inv);
        let mut c2 = mont_mul(c1, r2, p, p_inv);
        let mut c3 = mont_mul(c2, r2, p, p_inv);
        let step4 = c3;
        self.w[0] = c0;
        self.w[1] = c1;
        self.w[2] = c2;
        self.w[3] = c3;
        let mut i = 4;
        while i + 3 < BLOCK_LIMBS {
            c0 = mont_mul(c0, step4, p, p_inv);
            c1 = mont_mul(c1, step4, p, p_inv);
            c2 = mont_mul(c2, step4, p, p_inv);
            c3 = mont_mul(c3, step4, p, p_inv);
            self.w[i] = c0;
            self.w[i + 1] = c1;
            self.w[i + 2] = c2;
            self.w[i + 3] = c3;
            i += 4;
        }
        self.w[BLOCK_LIMBS] = mont_mul(c0, step4, p, p_inv);
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            const MASK21: u64 = (1u64 << 21) - 1;
            let mut g = 0;
            while g < BLOCK_LIMBS / 4 {
                let base = 4 * g;
                let mut k = 0;
                while k < 4 {
                    let wj = self.w[base + k];
                    self.w_neon[g][k] = (wj & MASK21) as u32;
                    self.w_neon[g][4 + k] = ((wj >> 21) & MASK21) as u32;
                    self.w_neon[g][8 + k] = (wj >> 42) as u32;
                    k += 1;
                }
                g += 1;
            }
        }
    }

    #[cfg(all(test, feature = "std"))]
    fn new(p: u64) -> Self {
        let p_inv = mont_inv(p);
        let r1 = r1_for_pool_prime(p);
        let r2 = r2_for_pool_prime(r1, p, p_inv);
        let mut folder = Self::EMPTY;
        folder.init(p, p_inv, r1, r2);
        folder
    }

    // Reduce the 192-bit sum `S = lo + mid * R + hi * R^2` (`hi <= 32`, at most 65 terms `< 2^127`,
    // `S === R^2 * V mod p`) via two Montgomery steps to `s_b === V mod p` with `s_b <= p + 18 < 2p`.
    #[inline(always)]
    fn reduce_2step(&self, lo: u64, mid: u64, hi: u64) -> u64 {
        let p = self.p;
        let p_inv = self.p_inv;
        // Step 1: eliminate `lo` (`q1 = (lo + m1 * p) / R <= p < 2^63`).
        let m1 = lo.wrapping_mul(p_inv);
        let q1 = (((lo as u128) + (m1 as u128) * (p as u128)) >> 64) as u64;
        let (lo2, c1) = mid.overflowing_add(q1);
        let hi2 = hi + u64::from(c1); // <= 33
        // Step 2: fold `hi2 * R` into `lo2` via `r1 = R mod p`, then divide by `R` again.
        // `t2 < 2^64 + 33 * p < 37 * p`, so `t2 + m2 * p < (2^64 + 36) * p < 2^128`
        // and `s_b <= p + 18 < 2 * p`.
        let t2 = (lo2 as u128) + (hi2 as u128) * (self.r1 as u128);
        let m2 = (t2 as u64).wrapping_mul(p_inv);
        ((t2 + (m2 as u128) * (p as u128)) >> 64) as u64
    }

    #[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
    #[inline(always)]
    fn fold_block(&self, block: &[u64; BLOCK_LIMBS], acc: u64) -> u64 {
        let w = &self.w;
        // Explicit 3-word `(s0, s1, s2)` accumulator via `carrying_add` fed by exact pair sums
        // (`x * w < 2^127`, so each pair sum fits in `u128` without overflow). The Horner carry
        // `acc * w[64]` joins at the end so this block's accumulation overlaps with the previous
        // block's `reduce_2step`.
        #[inline(always)]
        fn add_pair(s0: &mut u64, s1: &mut u64, s2: &mut u64, x0: u64, w0: u64, x1: u64, w1: u64) {
            let pair = (x0 as u128) * (w0 as u128) + (x1 as u128) * (w1 as u128);
            let (n0, c0) = s0.overflowing_add(pair as u64);
            let (n1, c1) = s1.carrying_add((pair >> 64) as u64, c0);
            *s0 = n0;
            *s1 = n1;
            *s2 += u64::from(c1);
        }
        let (mut s0, mut s1, mut s2) = (0u64, 0u64, 0u64);
        let (x_chunks, _) = block.as_chunks::<8>();
        let (w_chunks, _) = w[..BLOCK_LIMBS].as_chunks::<8>();
        for (xc, wc) in x_chunks.iter().zip(w_chunks.iter()) {
            add_pair(&mut s0, &mut s1, &mut s2, xc[0], wc[0], xc[1], wc[1]);
            add_pair(&mut s0, &mut s1, &mut s2, xc[2], wc[2], xc[3], wc[3]);
            add_pair(&mut s0, &mut s1, &mut s2, xc[4], wc[4], xc[5], wc[5]);
            add_pair(&mut s0, &mut s1, &mut s2, xc[6], wc[6], xc[7], wc[7]);
        }
        let carry = (acc as u128) * (w[BLOCK_LIMBS] as u128);
        let (n0, c0) = s0.overflowing_add(carry as u64);
        let (n1, c1) = s1.carrying_add((carry >> 64) as u64, c0);
        self.reduce_2step(n0, n1, s2 + u64::from(c1))
    }

    #[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
    #[inline(always)]
    fn fold_blocks_inner(&self, blocks: &[[u64; BLOCK_LIMBS]], mut acc: u64) -> u64 {
        let mut b = blocks.len();
        while b > 0 {
            b -= 1;
            acc = self.fold_block(&blocks[b], acc);
        }
        acc
    }

    // Baseline ARMv8 NEON 3x21-bit block folder: splits each 64-bit limb into `(lo32, hi32)` via
    // `vld2q_u32` and multiplies against pre-split 21-bit weights (`< 2^21`) via 12 independent
    // `umlal`/`umlal2` accumulators (`< 2^59 < 2^64` across all 64 limbs, zero inner carries).
    // Recombines exact 192-bit `(lo, mid, hi)` identically to `fold_block` before `reduce_2step`.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[inline(always)]
    unsafe fn fold_blocks_neon(&self, blocks: &[[u64; BLOCK_LIMBS]], mut acc: u64) -> u64 {
        use core::arch::aarch64::*;
        const MASK54: u64 = (1u64 << 54) - 1;
        let mut b = blocks.len();
        while b > 0 {
            b -= 1;
            let x_ptr = blocks[b].as_ptr() as *const u32;
            let w_ptr = self.w_neon.as_ptr() as *const u32;
            let z = vdupq_n_u64(0);
            let (mut lo0a, mut lo0b, mut lo1a, mut lo1b, mut lo2a, mut lo2b) = (z, z, z, z, z, z);
            let (mut hi0a, mut hi0b, mut hi1a, mut hi1b, mut hi2a, mut hi2b) = (z, z, z, z, z, z);
            let mut g = 0;
            while g < BLOCK_LIMBS / 4 {
                let x = vld2q_u32(x_ptr.add(8 * g));
                let wp = w_ptr.add(12 * g);
                let w0 = vld1q_u32(wp);
                let w1 = vld1q_u32(wp.add(4));
                let w2 = vld1q_u32(wp.add(8));
                let xlo_l = vget_low_u32(x.0);
                let xhi_l = vget_low_u32(x.1);
                lo0a = vmlal_u32(lo0a, xlo_l, vget_low_u32(w0));
                lo0b = vmlal_high_u32(lo0b, x.0, w0);
                lo1a = vmlal_u32(lo1a, xlo_l, vget_low_u32(w1));
                lo1b = vmlal_high_u32(lo1b, x.0, w1);
                lo2a = vmlal_u32(lo2a, xlo_l, vget_low_u32(w2));
                lo2b = vmlal_high_u32(lo2b, x.0, w2);
                hi0a = vmlal_u32(hi0a, xhi_l, vget_low_u32(w0));
                hi0b = vmlal_high_u32(hi0b, x.1, w0);
                hi1a = vmlal_u32(hi1a, xhi_l, vget_low_u32(w1));
                hi1b = vmlal_high_u32(hi1b, x.1, w1);
                hi2a = vmlal_u32(hi2a, xhi_l, vget_low_u32(w2));
                hi2b = vmlal_high_u32(hi2b, x.1, w2);
                g += 1;
            }
            let r01 = vpaddq_u64(vaddq_u64(lo0a, lo0b), vaddq_u64(lo1a, lo1b));
            let r23 = vpaddq_u64(vaddq_u64(lo2a, lo2b), vaddq_u64(hi0a, hi0b));
            let r45 = vpaddq_u64(vaddq_u64(hi1a, hi1b), vaddq_u64(hi2a, hi2b));
            let (s_lo0, s_lo1) = (vgetq_lane_u64::<0>(r01), vgetq_lane_u64::<1>(r01));
            let (s_lo2, s_hi0) = (vgetq_lane_u64::<0>(r23), vgetq_lane_u64::<1>(r23));
            let (s_hi1, s_hi2) = (vgetq_lane_u64::<0>(r45), vgetq_lane_u64::<1>(r45));
            let t01 = (s_lo0 as u128)
                + ((s_lo1 as u128) << 21)
                + ((s_lo2 as u128) << 42)
                + ((s_hi0 as u128) << 32)
                + ((s_hi1 as u128) << 53);
            let (sum1, c1) = t01.overflowing_add(((s_hi2 & MASK54) as u128) << 74);
            let hi1 = (s_hi2 >> 54) + u64::from(c1);
            let carry = (acc as u128) * (self.w[BLOCK_LIMBS] as u128);
            let (sum, c2) = sum1.overflowing_add(carry);
            acc = self.reduce_2step(sum as u64, (sum >> 64) as u64, hi1 + u64::from(c2));
        }
        acc
    }

    // Keep out-of-line so LLVM gives the 64-limb inner loop a dedicated spill-free register frame
    // and reads weights directly from L1. Blocks stream descending via Block-Horner, eliminating
    // all per-block and per-stripe power tracking.
    #[inline(never)]
    fn fold_blocks(&self, blocks: &[[u64; BLOCK_LIMBS]], acc: u64) -> u64 {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            // SAFETY: baseline ARMv8 NEON is mandatory on `aarch64`, and `w_neon` holds exact
            // 21-bit splits of `self.w[..BLOCK_LIMBS]` (`< 2^63`).
            unsafe { self.fold_blocks_neon(blocks, acc) }
        }
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
        {
            self.fold_blocks_inner(blocks, acc)
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        feature = "std",
        not(all(target_feature = "bmi2", target_feature = "adx")),
    ))]
    #[target_feature(enable = "bmi2,adx")]
    #[inline(never)]
    fn fold_blocks_bmi2_adx(&self, blocks: &[[u64; BLOCK_LIMBS]], acc: u64) -> u64 {
        self.fold_blocks_inner(blocks, acc)
    }

    // Fold the trailing `< 64` limbs plus optional `top` limb (at most 64 terms total) into an
    // unnormalized residue `<= p + 18 < 2p` that seeds the descending Block-Horner pass.
    fn fold_tail(&self, tail: &[u64], top: Option<u64>) -> u64 {
        debug_assert!(tail.len() < BLOCK_LIMBS);
        if tail.is_empty() && top.is_none() {
            return 0;
        }
        let mut sum_lo = 0u128;
        let mut hi = 0u64;
        for (i, &x) in tail.iter().enumerate() {
            let (s, c) = sum_lo.overflowing_add((x as u128) * (self.w[i] as u128));
            sum_lo = s;
            hi += u64::from(c);
        }
        if let Some(top) = top {
            let (s, c) = sum_lo.overflowing_add((top as u128) * (self.w[tail.len()] as u128));
            sum_lo = s;
            hi += u64::from(c);
        }
        self.reduce_2step(sum_lo as u64, (sum_lo >> 64) as u64, hi)
    }
}

// Stream `limbs` (plus optional `top` limb) once descending in 4 KiB L1-hot stripes across `folders`.
fn fold_batch(folders: &[PrimeFolder], limbs: &[u64], top: Option<u64>, out: &mut [u64]) {
    let n = folders.len();
    debug_assert!(n <= MAX_BATCH && out.len() >= n);
    let (blocks, tail) = limbs.as_chunks::<BLOCK_LIMBS>();
    let mut accs = [0u64; MAX_BATCH];
    for j in 0..n {
        accs[j] = folders[j].fold_tail(tail, top);
    }
    #[cfg(all(
        target_arch = "x86_64",
        feature = "std",
        not(all(target_feature = "bmi2", target_feature = "adx")),
    ))]
    if std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("adx") {
        for stripe in blocks.chunks(STRIPE_BLOCKS).rev() {
            for j in 0..n {
                // SAFETY: guarded by runtime `bmi2` and `adx` feature detection above.
                accs[j] = unsafe { folders[j].fold_blocks_bmi2_adx(stripe, accs[j]) };
            }
        }
        for j in 0..n {
            let p = folders[j].p;
            out[j] = if accs[j] >= p { accs[j] - p } else { accs[j] };
        }
        return;
    }
    for stripe in blocks.chunks(STRIPE_BLOCKS).rev() {
        for j in 0..n {
            accs[j] = folders[j].fold_blocks(stripe, accs[j]);
        }
    }
    for j in 0..n {
        let p = folders[j].p;
        out[j] = if accs[j] >= p { accs[j] - p } else { accs[j] };
    }
}

// Partial residue accumulator for one contiguous interval of a buffer's `BLOCK_LIMBS`-limb units.
#[derive(Clone, Copy)]
struct BufFold {
    res: [u64; MAX_BATCH],
    // Full `BLOCK_LIMBS` blocks covered (meaningful whenever another higher chunk merges above this).
    blocks: usize,
    present: bool,
}

impl BufFold {
    const EMPTY: Self = BufFold { res: [0; MAX_BATCH], blocks: 0, present: false };
}

#[derive(Clone, Copy)]
struct AllFold {
    c: BufFold,
    a: BufFold,
    b: BufFold,
}

#[inline(always)]
fn fold_unit_slice(
    folders: &[PrimeFolder],
    limbs: &[u64],
    top: Option<u64>,
    units: usize,
    lo: usize,
    hi: usize,
) -> BufFold {
    if lo >= hi {
        return BufFold::EMPTY;
    }
    let start = lo * BLOCK_LIMBS;
    let end = (hi * BLOCK_LIMBS).min(limbs.len());
    let is_top = hi == units;
    let mut res = [0u64; MAX_BATCH];
    fold_batch(folders, &limbs[start..end], if is_top { top } else { None }, &mut res);
    BufFold { res, blocks: hi - lo, present: true }
}

#[inline(always)]
fn merge_buf_fold(folders: &[PrimeFolder], left: BufFold, right: BufFold) -> BufFold {
    if !left.present {
        return right;
    }
    if !right.present {
        return left;
    }
    let mut res = [0u64; MAX_BATCH];
    for (j, f) in folders.iter().enumerate() {
        // `f.w[BLOCK_LIMBS - 1] = R^(BLOCK_LIMBS + 1) mod p` is the Montgomery form of `R^BLOCK_LIMBS`.
        // Raising it to `left.blocks` gives `R^(left.blocks * BLOCK_LIMBS + 1) mod p`, so
        // `mont_mul(right, shift_m) = right * R^(left.blocks * BLOCK_LIMBS) mod p`.
        let shift_m = mont_pow(f.w[BLOCK_LIMBS - 1], left.blocks as u64, f.r1, f.p, f.p_inv);
        res[j] = add_mod(mont_mul(right.res[j], shift_m, f.p, f.p_inv), left.res[j], f.p);
    }
    BufFold { res, blocks: left.blocks + right.blocks, present: true }
}

// Fold `(C, A, B)` across `folders` in one parallel `reduce_range` pass when worthwhile, else serially.
fn fold_all(
    folders: &[PrimeFolder],
    limbs: &[u64],
    top: u64,
    a: &[u64],
    b: Option<&[u64]>,
    tuning: &Tuning,
) -> ([u64; MAX_BATCH], [u64; MAX_BATCH], [u64; MAX_BATCH]) {
    let batch = folders.len();
    let total_limbs = limbs.len() + a.len() + b.map_or(0, <[u64]>::len);
    let budget = par::effective_threads(tuning);
    let workers = par::linear_workers(total_limbs.saturating_mul(batch), budget, tuning);
    let nc = limbs.len().div_ceil(BLOCK_LIMBS).max(1);
    let na = a.len().div_ceil(BLOCK_LIMBS);
    let nb = b.map_or(0, |b| b.len().div_ceil(BLOCK_LIMBS));
    let total_units = nc + na + nb;
    if workers <= 1 || total_units < 2 {
        let (mut res_c, mut res_a, mut res_b) = ([0u64; MAX_BATCH], [0u64; MAX_BATCH], [0u64; MAX_BATCH]);
        // Fold `C` first while `limbs` is still hot in L2/L3 right after `scale_and_accumulate`.
        fold_batch(folders, limbs, Some(top), &mut res_c);
        fold_batch(folders, a, None, &mut res_a);
        if let Some(b) = b {
            fold_batch(folders, b, None, &mut res_b);
        } else {
            res_b[..batch].copy_from_slice(&res_a[..batch]);
        }
        return (res_c, res_a, res_b);
    }
    let ab_off = nc + na;
    let combined = par::reduce_range_grain(
        total_units,
        workers,
        16,
        |lo, hi| {
            let c = fold_unit_slice(folders, limbs, Some(top), nc, lo.min(nc), hi.min(nc));
            let a_fold = fold_unit_slice(
                folders,
                a,
                None,
                na,
                lo.saturating_sub(nc).min(na),
                hi.saturating_sub(nc).min(na),
            );
            let b_fold = match b {
                Some(b) => fold_unit_slice(
                    folders,
                    b,
                    None,
                    nb,
                    lo.saturating_sub(ab_off).min(nb),
                    hi.saturating_sub(ab_off).min(nb),
                ),
                None => BufFold::EMPTY,
            };
            AllFold { c, a: a_fold, b: b_fold }
        },
        |l, r| AllFold {
            c: merge_buf_fold(folders, l.c, r.c),
            a: merge_buf_fold(folders, l.a, r.a),
            b: merge_buf_fold(folders, l.b, r.b),
        },
    );
    let res_b = if b.is_some() { combined.b.res } else { combined.a.res };
    (combined.c.res, combined.a.res, res_b)
}

// Verify `C == A * B` (with `C = limbs + top * 2^(64 * limbs.len())`, total candidate width
// `orig_la + orig_lb = limbs.len() + 1`) under `verification`.
//
// `a` and `b` (`None` for squaring) may be trimmed; `limbs` MUST be the full `orig_la + orig_lb - 1`
// output slice so the candidate bit-width `L = 64 * (limbs.len() + 1)` matches the probability bound
// and every written limb is checked.
#[allow(clippy::too_many_arguments)]
fn verify_product_with<F: FnMut(&mut [PrimeFolder])>(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &[u64],
    top: u64,
    mut remaining: usize,
    fill_batch: &mut F,
    tuning: &Tuning,
) -> bool {
    // Fixed stack storage for up to `MAX_BATCH` cache-line-aligned prime folders (zero heap).
    let mut built = [PrimeFolder::EMPTY; MAX_BATCH];
    while remaining > 0 {
        let batch = remaining.min(MAX_BATCH);
        fill_batch(&mut built[..batch]);
        let batch_folders = &built[..batch];
        let (res_c, res_a, res_b) = fold_all(batch_folders, limbs, top, a, b, tuning);
        for j in 0..batch {
            let f = &batch_folders[j];
            // `(res_a * res_b * R^-1) * R^2 * R^-1 mod p == res_a * res_b mod p`, using `w[0] == r2`.
            let prod_r_inv = mont_mul(res_a[j], res_b[j], f.p, f.p_inv);
            let expected = mont_mul(prod_r_inv, f.w[0], f.p, f.p_inv);
            if res_c[j] != expected {
                return false;
            }
        }
        remaining -= batch;
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_product(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &[u64],
    top: u64,
    orig_lens: (usize, usize),
    verification: Verification,
    custom_rng: Option<&mut dyn FnMut() -> u64>,
    tuning: &Tuning,
) -> bool {
    let (orig_la, orig_lb) = orig_lens;
    debug_assert_eq!(limbs.len() + 1, orig_la + orig_lb);
    let Some(remaining) = verification.prime_count(orig_la, orig_lb) else {
        return false;
    };
    if remaining == 0 {
        return true;
    }
    match custom_rng {
        Some(f) => verify_product_with(
            a,
            b,
            limbs,
            top,
            remaining,
            &mut |slots| {
                let mut rng = || f();
                for slot in slots {
                    let (p, p_inv, r1, r2) = sample_prime_params(&mut rng);
                    slot.init(p, p_inv, r1, r2);
                }
            },
            tuning,
        ),
        None => {
            let budget = par::effective_threads(tuning);
            let total_limbs = limbs.len() + a.len() + b.map_or(0, <[u64]>::len);
            let fold_workers = par::linear_workers(total_limbs.saturating_mul(remaining.min(MAX_BATCH)), budget, tuning);
            let sample_workers = if budget >= 2
                && remaining >= 2
                && tuning.par_linear_from.is_some()
                && (fold_workers >= 2 || remaining >= 3)
            {
                budget
            } else {
                1
            };
            let want_enter = fold_workers >= 2 || sample_workers >= 2;
            par::enter(want_enter, || {
                let mut rng = Xoshiro256PlusPlus::from_call_entropy();
                verify_product_with(
                    a,
                    b,
                    limbs,
                    top,
                    remaining,
                    &mut |slots| {
                        sample_primes_xoshiro_par(&mut rng, slots, sample_workers);
                    },
                    tuning,
                )
            })
        }
    }
}

/// Not API (`dev`): run probabilistic prime residue verification directly over `a`, `b` (`None`
/// for squaring) and carried candidate `(limbs, top)` (`limbs.len() + 1 == a.len() + b.len()`),
/// for benchmarking verifier throughput in isolation (single-threaded preset).
pub fn verify_product_raw(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &[u64],
    top: u64,
    verification: Verification,
) -> bool {
    verify_product_raw_tuned(a, b, limbs, top, verification, &Tuning::preset(1))
}

/// Not API (`dev`): [`verify_product_raw`] using `tuning` (for multithreaded verifier benchmarks).
pub fn verify_product_raw_tuned(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &[u64],
    top: u64,
    verification: Verification,
    tuning: &Tuning,
) -> bool {
    let (orig_la, orig_lb) = (a.len(), b.map_or(a.len(), <[u64]>::len));
    let (ta, tb) = (crate::product::trim(a), b.map(crate::product::trim));
    verify_product(ta, tb, limbs, top, (orig_la, orig_lb), verification, None, tuning)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    // Naive exact reference `sum x[i] * (2^64)^i mod p` (+ optional `top` at `x.len()`).
    fn fold_naive(limbs: &[u64], top: Option<u64>, p: u64) -> u64 {
        let p128 = p as u128;
        let r = (1u128 << 64) % p128;
        let mut acc = match top {
            Some(t) => (t as u128) % p128,
            None => 0u128,
        };
        for &x in limbs.iter().rev() {
            acc = (acc * r + (x as u128)) % p128;
        }
        acc as u64
    }

    // General deterministic 64-bit Miller-Rabin for testing `is_prime_pool` against any small/large value.
    fn is_prime_naive_trial(n: u64) -> bool {
        if n < 2 {
            return false;
        }
        let mut d = 2u64;
        while d * d <= n {
            if n.is_multiple_of(d) {
                return false;
            }
            d += if d == 2 { 1 } else { 2 };
        }
        true
    }

    #[test]
    fn test_prime_counts_match_rosser_schoenfeld_tiers() {
        assert_eq!(Verification::Exact.error_bits(), None);
        assert_eq!(Verification::Exact.prime_count(65_536, 65_536), Some(0));
        assert_eq!(Verification::Bits40.prime_count(0, 65_536), Some(0));
        assert_eq!(Verification::Bits40.prime_count(65_536, 0), Some(0));

        // Right past formal verification (15,810 and 16,384 limbs/operand): tiers map 1-to-1 to 1..=5 primes.
        for n in [15_810usize, 16_384] {
            assert_eq!(Verification::Bits40.prime_count(n, n), Some(1), "n={n}");
            assert_eq!(Verification::Bits80.prime_count(n, n), Some(2), "n={n}");
            assert_eq!(Verification::Bits120.prime_count(n, n), Some(3), "n={n}");
            assert_eq!(Verification::Bits160.prime_count(n, n), Some(4), "n={n}");
            assert_eq!(Verification::Bits200.prime_count(n, n), Some(5), "n={n}");
        }
        // Larger products (32k through 262k limbs/operand) automatically step up by 1 prime to keep the bound.
        for n in [32_768usize, 65_536, 131_072, 262_143] {
            assert_eq!(Verification::Bits40.prime_count(n, n), Some(2), "n={n}");
            assert_eq!(Verification::Bits80.prime_count(n, n), Some(3), "n={n}");
            assert_eq!(Verification::Bits120.prime_count(n, n), Some(4), "n={n}");
            assert_eq!(Verification::Bits160.prime_count(n, n), Some(5), "n={n}");
            assert_eq!(Verification::Bits200.prime_count(n, n), Some(6), "n={n}");
        }
        // Verify exact inequality `r_max^k <= 2^(56*k - b)` and minimality of `k` via f64 log check.
        for tier in [
            Verification::Bits40,
            Verification::Bits80,
            Verification::Bits120,
            Verification::Bits160,
            Verification::Bits200,
        ] {
            let b = tier.error_bits().unwrap() as f64;
            for (la, lb) in [(1, 1), (1000, 15_000), (15_810, 15_810), (65_536, 65_536), (1, 10_000_000)] {
                let k = tier.prime_count(la, lb).unwrap();
                let r_max = (64 * (la as u128 + lb as u128)) / 62;
                let bits_per_prime = 56.0 - (r_max as f64).log2();
                assert!((k as f64) * bits_per_prime >= b - 1e-12, "{tier:?} {la}x{lb}: k={k}");
                if k > 1 {
                    assert!(((k - 1) as f64) * bits_per_prime < b + 1e-12, "{tier:?} {la}x{lb}: k={k} not minimal");
                }
            }
        }
        // Astronomical lengths past `MAX_R_MAX` return `None` without hanging or overflowing.
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(Verification::Bits40.prime_count(usize::MAX, usize::MAX), None);
            assert_eq!(Verification::Bits40.prime_count(1usize << 55, 1), None);
        }
    }

    #[test]
    fn test_pool_primality_and_sampling() {
        // Known primes and composites at the boundaries of `[2^62, 2^63)`.
        // 2^62 + 135 is prime; 2^63 - 25 is the largest prime < 2^63.
        assert!(is_prime_pool((1u64 << 62) + 135));
        assert!(is_prime_pool((1u64 << 63) - 25));
        assert!(!is_prime_pool((1u64 << 62) + 1)); // divisible by 5
        assert!(!is_prime_pool((1u64 << 63) - 1)); // Mersenne 2^63 - 1 = 7 * 73 * 127 * ...
        // Products of two ~31-bit primes (semi-primes in `[2^62, 2^63)` that pass small-prime trial division).
        let p31_a = 2_147_483_647u64; // 2^31 - 1 (prime)
        let p31_b = 2_147_483_659u64; // prime > 2^31
        let p31_c = 3_037_000_493u64; // prime near sqrt(2^63)
        assert!(is_prime_naive_trial(p31_a) && is_prime_naive_trial(p31_b) && is_prime_naive_trial(p31_c));
        for &(x, y) in &[(p31_b, p31_b), (p31_a, p31_c), (p31_b, p31_c)] {
            let n = x * y;
            assert!((POOL_BASE..(1u64 << 63)).contains(&n));
            assert!(!is_prime_pool(n), "composite {x} * {y} = {n} passed");
        }
        // Sampled primes stay strictly inside `[2^62, 2^63)`, are odd, and pass independent Miller-Rabin
        // with 12 prime bases `{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}` (proven deterministic to > 3e24).
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rng = || splitmix64(&mut s);
        for _ in 0..64 {
            let p = sample_prime(&mut rng);
            assert!((POOL_BASE..(1u64 << 63)).contains(&p) && p & 1 == 1);
            let p_inv = mont_inv(p);
            let r1 = r1_for_pool_prime(p);
            let r2 = (((r1 as u128) * (r1 as u128)) % (p as u128)) as u64;
            let one_m = r1;
            let neg_one_m = p - r1;
            let z = (p - 1).trailing_zeros();
            let d = (p - 1) >> z;
            for a in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
                let mut x = mont_pow(mont_mul(a, r2, p, p_inv), d, one_m, p, p_inv);
                if x == one_m || x == neg_one_m {
                    continue;
                }
                let mut ok = false;
                for _ in 1..z {
                    x = mont_mul(x, x, p, p_inv);
                    if x == neg_one_m {
                        ok = true;
                        break;
                    }
                }
                assert!(ok, "sampled non-prime {p} caught by base {a}");
            }
        }
    }

    #[test]
    fn test_prime_folder_matches_naive_across_lengths_and_extremes() {
        let mut pseed = 0x5555_5555_5555_5543u64;
        let mut prng = || splitmix64(&mut pseed);
        let primes = [(1u64 << 62) + 135, (1u64 << 63) - 25, sample_prime(&mut prng), sample_prime(&mut prng)];
        assert!(primes.iter().all(|&p| is_prime_pool(p)));
        let folders: Vec<PrimeFolder> = primes.iter().map(|&p| PrimeFolder::new(p)).collect();

        let mut seed = 0xfeed_face_cafe_babeu64;
        let mut lengths: Vec<usize> = (0..=70).collect();
        lengths.extend([511, 512, 513, 543, 544, 545, 1023, 1024, 1025, 2050]);
        for len in lengths {
            let random: Vec<u64> = (0..len).map(|_| splitmix64(&mut seed)).collect();
            let all_max = vec![u64::MAX; len];
            for buf in [&random, &all_max] {
                for top in [None, Some(0), Some(1), Some(u64::MAX), Some(splitmix64(&mut seed))] {
                    let mut got = [0u64; MAX_BATCH];
                    fold_batch(&folders, buf, top, &mut got);
                    for (j, &p) in primes.iter().enumerate() {
                        let want = fold_naive(buf, top, p);
                        assert_eq!(got[j], want, "len={len} top={top:?} p={p:#x}");
                    }
                }
                let (blocks, _) = buf.as_chunks::<BLOCK_LIMBS>();
                if !blocks.is_empty() {
                    for f in &folders {
                        let acc = f.p.saturating_add(7);
                        assert_eq!(f.fold_blocks(blocks, acc), f.fold_blocks_inner(blocks, acc));
                    }
                }
            }
        }
    }

    #[test]
    fn test_verify_product_accepts_exact_and_catches_faults() {
        let mut seed = 0xdead_beef_1234_5678u64;
        let a: Vec<u64> = (0..130).map(|_| splitmix64(&mut seed)).collect();
        let b: Vec<u64> = (0..95).map(|_| splitmix64(&mut seed)).collect();
        let mut prod = vec![0u64; a.len() + b.len()];
        for (i, &x) in a.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &y) in b.iter().enumerate() {
                let t = (x as u128) * (y as u128) + (prod[i + j] as u128) + carry;
                prod[i + j] = t as u64;
                carry = t >> 64;
            }
            prod[i + b.len()] = carry as u64;
        }
        let top = prod.pop().unwrap();
        let t = Tuning::preset(1);
        for tier in [
            Verification::Bits40,
            Verification::Bits80,
            Verification::Bits120,
            Verification::Bits160,
            Verification::Bits200,
        ] {
            assert!(verify_product(&a, Some(&b), &prod, top, (a.len(), b.len()), tier, None, &t));
            // Single-bit flip in low, mid, high, and top limbs must be caught.
            for idx in [0, 31, 32, 100, prod.len() - 1] {
                let mut bad = prod.clone();
                bad[idx] ^= 1u64 << 37;
                assert!(!verify_product(&a, Some(&b), &bad, top, (a.len(), b.len()), tier, None, &t));
            }
            assert!(!verify_product(&a, Some(&b), &prod, top ^ 1, (a.len(), b.len()), tier, None, &t));
        }

        // Crafted difference divisible by one forced prime `p` passes 1 draw of `p`, fails when a
        // second distinct prime is drawn (validating the exact `(r/S)^k` model).
        let p = (1u64 << 62) + 135;
        let q = (1u64 << 63) - 25;
        let mut bad = prod.clone();
        let mut carry = p as u128;
        for w in &mut bad {
            let s = (*w as u128) + carry;
            *w = s as u64;
            carry = s >> 64;
        }
        let bad_top = top.wrapping_add(carry as u64);
        // Force RNG to draw `p` on draw 1, `q` on draw 2.
        let mut seq = [p & POOL_MASK, q & POOL_MASK].into_iter();
        let mut mock = || seq.next().unwrap();
        assert!(verify_product(&a, Some(&b), &bad, bad_top, (a.len(), b.len()), Verification::Bits40, Some(&mut mock), &t));
        let mut seq2 = [p & POOL_MASK, q & POOL_MASK].into_iter();
        let mut mock2 = || seq2.next().unwrap();
        assert!(!verify_product(&a, Some(&b), &bad, bad_top, (a.len(), b.len()), Verification::Bits80, Some(&mut mock2), &t));
    }
}
