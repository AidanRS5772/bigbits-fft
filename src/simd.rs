//! Complex `f64` type, pure-`core` trigonometry and rounding, vector SIMD backends (`Lanes`),
//! runtime x86-64 CPU detection in `core`, and compile-time/runtime dispatch macros.

use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// A complex number in double-precision floating point (`re + i * im`), laid out as two
/// consecutive `f64` values (`#[repr(C)]`, matching `[f64; 2]` and `num_complex::Complex<f64>`).
///
/// It converts from a real `f64` (imaginary part `+0.0`), from `(re, im)` and `[re, im]`, and back
/// into `[re, im]`. Besides complex `+`, `-`, `*` (and their assigning forms) and unary `-`, `c * s`
/// and `c / s` take a real `f64` scalar `s` on the right, rounding each part once: `c / s` divides
/// both parts by `s`; it does not multiply by `1 / s`. `Display` prints `re±imi`, such as `1.5-2i`.
///
/// # Layout and alignment
///
/// 16 bytes, aligned to 8 (`f64`'s alignment), with `re` first. A `&mut [u64]` arena can therefore
/// lend [`Convolution`](crate::Convolution) or [`SpectrumPlan`](crate::SpectrumPlan) buffers
/// viewed as `&mut [Complex]` (`len / 2` points, through `from_raw_parts_mut`): every bit pattern
/// is a valid `Complex`, and plans do not need the buffers zeroed. Plans start their data on a
/// 64-byte boundary (on larger transforms, one half a 4 KiB page from their tables; see
/// [`Product::scratch_len`](crate::Product::scratch_len)), but they can only skip whole 16-byte
/// points: a view that starts at an odd word (8 modulo 16 bytes) never reaches one and runs
/// unaligned, measurably slower. Start such views on an even word, or better on a 64-byte
/// boundary. ([`Product`](crate::Product) takes `u64` words itself and aligns them to the word.)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    /// `0 + 0i`.
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };
    /// `1 + 0i`.
    pub const ONE: Complex = Complex { re: 1.0, im: 0.0 };
    /// The imaginary unit `0 + 1i`.
    pub const I: Complex = Complex { re: 0.0, im: 1.0 };

    /// `re + i * im`.
    #[inline(always)]
    pub const fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }

    /// Complex conjugate `re - i * im`, as a new value; `self` is unchanged.
    #[inline(always)]
    #[must_use]
    pub const fn conj(self) -> Self {
        Complex { re: self.re, im: -self.im }
    }

    /// Real scalar multiple `(re * s) + i * (im * s)`, as a new value (the same as `self * s`);
    /// `self` is unchanged.
    #[inline(always)]
    #[must_use]
    pub const fn scale(self, s: f64) -> Self {
        Complex { re: self.re * s, im: self.im * s }
    }

    /// Squared modulus `re^2 + im^2`.
    #[inline(always)]
    pub const fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Complex { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Complex { re: self.re - rhs.re, im: self.im - rhs.im }
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Complex {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Neg for Complex {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Complex { re: -self.re, im: -self.im }
    }
}

impl AddAssign for Complex {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl SubAssign for Complex {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl MulAssign for Complex {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

/// `(re * s) + i * (im * s)`, the same as [`Complex::scale`].
impl Mul<f64> for Complex {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: f64) -> Self {
        self.scale(rhs)
    }
}

/// `(re / s) + i * (im / s)`: each part divided by `s` and rounded once.
impl Div<f64> for Complex {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: f64) -> Self {
        Complex { re: self.re / rhs, im: self.im / rhs }
    }
}

/// `re + 0i`.
impl From<f64> for Complex {
    #[inline(always)]
    fn from(re: f64) -> Self {
        Complex { re, im: 0.0 }
    }
}

/// `(re, im)`.
impl From<(f64, f64)> for Complex {
    #[inline(always)]
    fn from((re, im): (f64, f64)) -> Self {
        Complex { re, im }
    }
}

/// `[re, im]`, the same layout as `Complex`.
impl From<[f64; 2]> for Complex {
    #[inline(always)]
    fn from([re, im]: [f64; 2]) -> Self {
        Complex { re, im }
    }
}

/// `[re, im]`, the same layout as `Complex`.
impl From<Complex> for [f64; 2] {
    #[inline(always)]
    fn from(c: Complex) -> Self {
        [c.re, c.im]
    }
}

/// Prints `re`, the sign of `im`, `|im|` and `i`: `1.5+2i`, `1.5-2i`, `0-0i`, `inf-infi`,
/// `NaN+NaNi`. Each part prints as its `f64` does (shortest round-trip digits, never an exponent).
/// A precision (`{:.3}`) applies to both parts and `+` (`{:+}`) to the real part; width, fill and
/// alignment are ignored.
impl core::fmt::Display for Complex {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The sign bit picks the separator, so a `-0.0` part prints as `-0i`; NaN prints `+NaNi`.
        let (sep, im) = if self.im.is_sign_negative() && !self.im.is_nan() { ('-', -self.im) } else { ('+', self.im) };
        let re = self.re;
        match (f.precision(), f.sign_plus()) {
            (Some(p), true) => write!(f, "{re:+.p$}{sep}{im:.p$}i"),
            (Some(p), false) => write!(f, "{re:.p$}{sep}{im:.p$}i"),
            (None, true) => write!(f, "{re:+}{sep}{im}i"),
            (None, false) => write!(f, "{re}{sep}{im}i"),
        }
    }
}

#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !(1u64 << 63))
}

// The larger of `a` and `b`, NaN if either is NaN (`f64::max` drops a NaN operand, which would let a
// poisoned error bound look finite).
#[inline(always)]
pub(crate) fn max_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

// Pure-core IEEE-754 round-to-nearest-even, bit-identical to `f64::round_ties_even` (which `core`
// lacks) on every finite and infinite input, and NaN for NaN.
#[inline(always)]
pub(crate) fn round_ties_even(x: f64) -> f64 {
    // `FRINTN` is roundToIntegralTiesToEven; NEON is in the AArch64 baseline.
    #[cfg(target_arch = "aarch64")]
    // SAFETY: a register-only NEON operation.
    unsafe {
        use core::arch::aarch64::{vdup_n_f64, vget_lane_f64, vrndn_f64};
        vget_lane_f64::<0>(vrndn_f64(vdup_n_f64(x)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    round_ties_even_soft(x)
}

// `round_ties_even` from IEEE `+`/`-` alone (tested on every target).
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
pub(crate) fn round_ties_even_soft(x: f64) -> f64 {
    const TWO_52: f64 = 4_503_599_627_370_496.0;
    let a = abs_f64(x);
    // False for NaN; `|x| >= 2^52` and the infinities are already integers.
    if a < TWO_52 {
        // `a + 2^52` lies in `[2^52, 2^53)`, whose ulp is 1: the sum rounds `a` to an integer, ties
        // to even, and the subtraction is exact. The sign is `x`'s (`-0.3` -> `-0.0`).
        let r = (a + TWO_52) - TWO_52;
        f64::from_bits(r.to_bits() | (x.to_bits() & (1u64 << 63)))
    } else {
        x
    }
}

// IEEE-754 magic rounding bias `3 * 2^51`: for `|x| < 2^51`, `x + ROUND_MAGIC` rounds to even
// in the low 52 mantissa bits with signed offset `ROUND_MAGIC_BITS`.
pub(crate) const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0;
pub(crate) const ROUND_MAGIC_BITS: i64 = ROUND_MAGIC.to_bits() as i64;

// Mode selector for `scale_and_accumulate_4` / `scale_limbs`:
// - `SCALE_PLAIN`: no extra tracking (guaranteed or `bound < 0.5`).
// - `SCALE_DIST`: raises `*metric` to `max |fl(x * inv_s) - round(x * inv_s)|` (formal check).
// - `SCALE_GUARD`: raises `*metric` to `max |x|` (NaN-propagating) for the `|s| < 2^50` range guard.
pub(crate) const SCALE_PLAIN: u8 = 0;
pub(crate) const SCALE_DIST: u8 = 1;
pub(crate) const SCALE_GUARD: u8 = 2;

#[inline(always)]
pub(crate) fn magic_unbias_i64(biased: f64) -> i64 {
    (biased.to_bits() as i64).wrapping_sub(ROUND_MAGIC_BITS)
}

// Pure-core directed-upward arithmetic (`a, b >= +0.0`, no `-0.0`; `+Inf`/`NaN` preserved).

#[inline(always)]
pub(crate) fn up_add_nonneg(a: f64, b: f64) -> f64 {
    debug_assert!((a.is_nan() || (a >= 0.0 && a.to_bits() >> 63 == 0)) && (b.is_nan() || (b >= 0.0 && b.to_bits() >> 63 == 0)));
    let s = a + b;
    let bits = s.to_bits();
    f64::from_bits(bits + u64::from(bits != 0 && bits < 0x7FF0_0000_0000_0000))
}

#[inline(always)]
pub(crate) fn up_mul_nonneg(a: f64, b: f64) -> f64 {
    debug_assert!((a.is_nan() || (a >= 0.0 && a.to_bits() >> 63 == 0)) && (b.is_nan() || (b >= 0.0 && b.to_bits() >> 63 == 0)));
    let p = a * b;
    let bits = p.to_bits();
    let nz = (a.to_bits() != 0) & (b.to_bits() != 0);
    f64::from_bits(bits + u64::from(nz & (bits < 0x7FF0_0000_0000_0000)))
}

// `sqrt(x)` rounded upward: the least `f64` `r` with `r * r >= x` exactly (`+Inf` on a negative or
// non-finite `x`, `0` on `±0`). Every target and build returns the same bits: a correctly rounded
// hardware square root plus one exact check where there is one, a Newton search otherwise.
#[cfg(any(
    feature = "std",
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn up_sqrt(x: f64) -> f64 {
    up_sqrt_with(x, up_root_rounded)
}

#[cfg(not(any(
    feature = "std",
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) fn up_sqrt(x: f64) -> f64 {
    up_sqrt_with(x, up_root_newton)
}

// `up_sqrt` through `root`, which must return the least `r` with `r * r >= y` for `y` in
// `[2^-562, 2^512]`. Scaling by `4^±256` is exact both ways: `y` stays a normal `f64` (subnormal `x`
// included), and the root and its predecessor stay normal after unscaling (at least `2^-537`, at most
// `2^512`), so the least root of `x` is exactly `2^∓256` times the least root of `y`. That range keeps every `r` near `sqrt(y)` in
// `[2^-282, 2^257]`, where `square_reaches` is exact.
#[inline(always)]
pub(crate) fn up_sqrt_with(x: f64, root: impl FnOnce(f64) -> f64) -> f64 {
    if !(x >= 0.0 && x.is_finite()) {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 0.0;
    }
    const SMALL: f64 = f64::from_bits((1023 - 512) << 52);
    const LARGE: f64 = f64::from_bits((1023 + 512) << 52);
    const UP_512: f64 = LARGE;
    const DN_512: f64 = SMALL;
    const UP_256: f64 = f64::from_bits((1023 + 256) << 52);
    const DN_256: f64 = f64::from_bits((1023 - 256) << 52);
    if x < SMALL {
        root(x * UP_512) * DN_256
    } else if x > LARGE {
        root(x * DN_512) * UP_256
    } else {
        root(x)
    }
}

// Exactly whether `r * r >= y`, for positive `r` in `[2^-282, 2^257]` and normal `y`: there the
// error-free product `p + e = r * r` neither overflows nor underflows. With `p = RN(r * r)`: `p > y`
// puts `r * r` at least halfway from `prev(p) >= y` to `p`, so above `y`; `p < y` puts it below `y`
// likewise; `p == y` leaves the sign of `e`.
#[inline(always)]
fn square_reaches(r: f64, y: f64) -> bool {
    let (p, e) = Vector::two_prod_f64(r, r);
    p > y || (p == y && e >= 0.0)
}

// `sqrt(y)` correctly rounded to nearest (IEEE `squareRoot`, which every one of these is).
#[cfg(feature = "std")]
#[inline(always)]
fn sqrt_rounded(y: f64) -> f64 {
    y.sqrt()
}

#[cfg(all(
    not(feature = "std"),
    any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))
))]
#[inline(always)]
fn sqrt_rounded(y: f64) -> f64 {
    sqrt_instruction(y)
}

// The `core::arch` square root `no_std` builds use (also built in tests, to check it against `std`).
#[cfg(all(
    any(not(feature = "std"), test),
    any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))
))]
#[inline(always)]
#[allow(unused_unsafe)]
pub(crate) fn sqrt_instruction(y: f64) -> f64 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the AArch64 baseline.
    let r = unsafe {
        use core::arch::aarch64::{vdup_n_f64, vget_lane_f64, vsqrt_f64};
        vget_lane_f64::<0>(vsqrt_f64(vdup_n_f64(y)))
    };
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of the x86-64 baseline.
    let r = unsafe {
        use core::arch::x86_64::{_mm_cvtsd_f64, _mm_set_sd, _mm_sqrt_pd};
        _mm_cvtsd_f64(_mm_sqrt_pd(_mm_set_sd(y)))
    };
    #[cfg(target_arch = "wasm32")]
    // SAFETY: this build enables `simd128`.
    let r = unsafe {
        use core::arch::wasm32::{f64x2_extract_lane, f64x2_splat, f64x2_sqrt};
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(y)))
    };
    r
}

// The least root from a correctly rounded `s = RN(sqrt(y))`: `s` is `sqrt(y)` rounded down or up, so
// if `s * s >= y` then `s >= sqrt(y)` and `s` is the upward rounding; otherwise `s < sqrt(y)` is the
// downward rounding and the upward one is the next `f64`. `s` is never one too high.
#[cfg(any(
    feature = "std",
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
pub(crate) fn up_root_rounded(y: f64) -> f64 {
    let s = sqrt_rounded(y);
    if square_reaches(s, y) {
        s
    } else {
        f64::from_bits(s.to_bits() + 1)
    }
}

// The least root without a hardware square root: Newton from a halved exponent (within 6% of `sqrt`,
// so 6 steps reach an ulp or two), then a walk on `square_reaches`, which is monotone in `r`, to the
// least `r` it holds for.
#[cfg(any(
    all(test, feature = "std"),
    not(any(
        feature = "std",
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
pub(crate) fn up_root_newton(y: f64) -> f64 {
    let mut r = f64::from_bits((y.to_bits() >> 1) + (1023u64 << 51));
    for _ in 0..6 {
        r = 0.5 * (r + y / r);
    }
    while !square_reaches(r, y) {
        r = f64::from_bits(r.to_bits() + 1);
    }
    loop {
        let below = f64::from_bits(r.to_bits() - 1);
        if !square_reaches(below, y) {
            return r;
        }
        r = below;
    }
}

#[inline(always)]
pub(crate) fn is_exact_int(x: f64) -> bool {
    x.is_finite() && x == round_ties_even(x)
}

#[inline(always)]
pub(crate) fn is_exact_pow2(x: f64) -> bool {
    let abs = x.to_bits() & !(1u64 << 63);
    abs == 0 || (abs < 0x7FF0_0000_0000_0000 && if abs < (1u64 << 52) { abs.is_power_of_two() } else { abs & ((1u64 << 52) - 1) == 0 })
}

// Double-double arithmetic (pure `core`, error-free transforms -> bit-identical across backends).

// `two_sum` for `|a| >= |b|` (or `a == 0`).
#[inline(always)]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

// Veltkamp's split constant `2^27 + 1`.
const DEKKER_SPLIT: f64 = 134_217_729.0;

// A double-double `hi + lo` (`hi = fl(hi + lo)`), ~106 significant bits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dd {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

impl Dd {
    pub(crate) const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };
    pub(crate) const ONE: Dd = Dd { hi: 1.0, lo: 0.0 };

    #[inline(always)]
    fn norm(hi: f64, lo: f64) -> Dd {
        let (hi, lo) = fast_two_sum(hi, lo);
        Dd { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn neg(self) -> Dd {
        Dd { hi: -self.hi, lo: -self.lo }
    }

    #[inline(always)]
    pub(crate) fn add(self, o: Dd) -> Dd {
        let (s, e) = two_sum_v(self.hi, o.hi);
        let (t, f) = two_sum_v(self.lo, o.lo);
        let (s, e) = fast_two_sum(s, e + t);
        Dd::norm(s, e + f)
    }

    #[inline(always)]
    pub(crate) fn sub(self, o: Dd) -> Dd {
        self.add(o.neg())
    }

    #[inline(always)]
    pub(crate) fn mul_on<V: Lanes>(self, o: Dd) -> Dd {
        let (p, e) = V::two_prod_f64(self.hi, o.hi);
        Dd::norm(p, e + (self.hi * o.lo + self.lo * o.hi))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DdC {
    pub(crate) re: Dd,
    pub(crate) im: Dd,
}

impl DdC {
    pub(crate) const ONE: DdC = DdC { re: Dd::ONE, im: Dd::ZERO };

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn mul(self, o: DdC) -> DdC {
        self.mul_on::<f64>(o)
    }

    #[inline(always)]
    pub(crate) fn mul_on<V: Lanes>(self, o: DdC) -> DdC {
        DdC {
            re: self.re.mul_on::<V>(o.re).sub(self.im.mul_on::<V>(o.im)),
            im: self.re.mul_on::<V>(o.im).add(self.im.mul_on::<V>(o.re)),
        }
    }

    #[inline(always)]
    pub(crate) fn round(self) -> Complex {
        Complex { re: self.re.hi, im: self.im.hi }
    }
}

// pi/4 (~160 bits) and sqrt(2)/2 (~106 bits).
const PI4_DD: Dd = Dd { hi: core::f64::consts::FRAC_PI_4, lo: 3.061_616_997_868_383e-17 };
const PI4_LO3: f64 = -7.486_924_524_295_849e-34;
const SQRT1_2_DD: Dd = Dd { hi: f64::from_bits(0x3fe6_a09e_667f_3bcd), lo: f64::from_bits(0xbc8b_dd34_13b2_6456) };

// Precomputed Taylor coefficients for `sin(x)/x` and `cos(x)` on `[0, pi/4]` (error < 2^-110).
const SIN_DD: [Dd; 8] = [
    Dd { hi: f64::from_bits(0xbfc5_5555_5555_5555), lo: f64::from_bits(0xbc65_5555_5555_5555) },
    Dd { hi: f64::from_bits(0x3f81_1111_1111_1111), lo: f64::from_bits(0x3c01_1111_1111_1111) },
    Dd { hi: f64::from_bits(0xbf2a_01a0_1a01_a01a), lo: f64::from_bits(0xbb6a_01a0_1a01_a01a) },
    Dd { hi: f64::from_bits(0x3ec7_1de3_a556_c734), lo: f64::from_bits(0xbb6c_154f_8ddc_6c00) },
    Dd { hi: f64::from_bits(0xbe5a_e645_67f5_44e4), lo: f64::from_bits(0x3afc_062e_06d1_f209) },
    Dd { hi: f64::from_bits(0x3de6_1246_13a8_6d09), lo: f64::from_bits(0x3a8f_28e0_cc74_8ebe) },
    Dd { hi: f64::from_bits(0xbd6a_e7f3_e733_b81f), lo: f64::from_bits(0xb9e1_d865_6b0e_e8cb) },
    Dd { hi: f64::from_bits(0x3ce9_52c7_7030_ad4a), lo: f64::from_bits(0x398a_c981_465d_dc6c) },
];
const SIN_TAIL: [f64; 5] = [
    f64::from_bits(0xbc62_f49b_4681_4157),
    f64::from_bits(0x3bd7_1b8e_f6dc_f572),
    f64::from_bits(0xbb47_61b4_1316_381a),
    f64::from_bits(0x3ab3_f3cc_dd16_5fa9),
    f64::from_bits(0xba1d_1ab1_c2dc_cea3),
];
const COS_DD: [Dd; 8] = [
    Dd { hi: f64::from_bits(0xbfe0_0000_0000_0000), lo: 0.0 },
    Dd { hi: f64::from_bits(0x3fa5_5555_5555_5555), lo: f64::from_bits(0x3c45_5555_5555_5555) },
    Dd { hi: f64::from_bits(0xbf56_c16c_16c1_6c17), lo: f64::from_bits(0x3bef_49f4_9f49_f49f) },
    Dd { hi: f64::from_bits(0x3efa_01a0_1a01_a01a), lo: f64::from_bits(0x3b3a_01a0_1a01_a01a) },
    Dd { hi: f64::from_bits(0xbe92_7e4f_b778_9f5c), lo: f64::from_bits(0xbb3c_bbc0_5b4f_a99a) },
    Dd { hi: f64::from_bits(0x3e21_eed8_eff8_d898), lo: f64::from_bits(0xbac2_aec9_59e1_4c06) },
    Dd { hi: f64::from_bits(0xbda9_3974_a8c0_7c9d), lo: f64::from_bits(0xba30_5d6f_8a2e_fd1f) },
    Dd { hi: f64::from_bits(0x3d2a_e7f3_e733_b81f), lo: f64::from_bits(0x39a1_d865_6b0e_e8cb) },
];
const COS_TAIL: [f64; 6] = [
    f64::from_bits(0xbca6_8278_63b9_7d97),
    f64::from_bits(0x3c1e_542b_a402_0225),
    f64::from_bits(0xbb90_ce39_6db7_f853),
    f64::from_bits(0x3aff_2cf0_1972_f578),
    f64::from_bits(0xba68_8e85_fc6a_4e5a),
    f64::from_bits(0x39d0_a18a_2635_085d),
];

// `(sin(2 pi k / n), cos(2 pi k / n))` as double-doubles (< 2^-100 error, bit-identical across backends).
#[inline(always)]
pub(crate) fn sin_cos_dd_on<V: Lanes>(k: usize, n: usize) -> (Dd, Dd) {
    debug_assert!(n > 0 && (n as u64) < (1u64 << 53));
    let k_mod = (if k < n { k } else { k % n }) as u64;
    let n64 = n as u64;
    let t = k_mod << 3;
    let (oct, rem) = ((t / n64) as u32, t % n64);
    if rem == 0 && (oct & 1) == 0 {
        let (s, c) = match oct {
            0 => (0.0, 1.0),
            2 => (1.0, 0.0),
            4 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
        return (Dd { hi: s, lo: 0.0 }, Dd { hi: c, lo: 0.0 });
    }
    let (s, c) = if rem == 0 {
        (SQRT1_2_DD, SQRT1_2_DD)
    } else {
        let r = if (oct & 1) == 1 { n64 - rem } else { rem };
        let (rf, nf) = (r as f64, n64 as f64);
        let q_hi = rf / nf;
        let (p, e) = V::two_prod_f64(q_hi, nf);
        let q = Dd::norm(q_hi, ((rf - p) - e) / nf);
        let m = q.mul_on::<V>(PI4_DD);
        let x = Dd::norm(m.hi, m.lo + q.hi * PI4_LO3);
        let x2 = x.mul_on::<V>(x);
        macro_rules! horner {
            ($head:expr, $tail:expr) => {{
                let mut t = $tail[$tail.len() - 1];
                let mut i = $tail.len() - 1;
                while i > 0 {
                    i -= 1;
                    t = $tail[i] + x2.hi * t;
                }
                let mut acc = Dd { hi: t, lo: 0.0 };
                let mut i = $head.len();
                while i > 0 {
                    i -= 1;
                    acc = $head[i].add(x2.mul_on::<V>(acc));
                }
                Dd::ONE.add(x2.mul_on::<V>(acc))
            }};
        }
        (x.mul_on::<V>(horner!(SIN_DD, SIN_TAIL)), horner!(COS_DD, COS_TAIL))
    };
    match oct {
        0 => (s, c),
        1 => (c, s),
        2 => (c, s.neg()),
        3 => (s, c.neg()),
        4 => (s.neg(), c.neg()),
        5 => (c.neg(), s.neg()),
        6 => (c.neg(), s),
        _ => (s.neg(), c),
    }
}

#[inline(always)]
pub(crate) fn root_dd_on<V: Lanes>(k: usize, n: usize) -> DdC {
    let (s, c) = sin_cos_dd_on::<V>(k, n);
    DdC { re: c, im: s.neg() }
}

#[cfg(test)]
pub(crate) fn root_dd(k: usize, n: usize) -> DdC {
    root_dd_on::<f64>(k, n)
}

#[inline(always)]
pub(crate) fn two_sum_v<V: Lanes>(a: V, b: V) -> (V, V) {
    let s = a.vadd(b);
    let v = s.vsub(a);
    (s, a.vsub(s.vsub(v)).vadd(b.vsub(v)))
}

pub(crate) const MAX_LANES: usize = 8;

// Prefetch `ptr` into L1 (`prfm` on AArch64, `prefetcht0` on x86-64, no-op elsewhere).
#[inline(always)]
pub(crate) fn ahead<T>(ptr: *const T) {
    // SAFETY: a prefetch faults on no address and writes nothing (no register, no flag: so
    // `preserves_flags` holds, `NZCV` and `FPSR` alike). Do not copy these options to asm that
    // writes `FPSR` (any float instruction, e.g. `FCMLA`): see the note above `neon_cmul`.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{0}]", in(reg) ptr, options(nostack, preserves_flags, readonly))
    };
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        _mm_prefetch::<_MM_HINT_T0>(ptr as *const i8)
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = ptr;
}

// f64 vector lanes: scalar (1), NEON/Wasm (2), AVX2 (4), AVX-512F (8).
pub(crate) trait Lanes: Copy {
    const N: usize;
    fn splat(x: f64) -> Self;
    unsafe fn load(src: *const f64) -> Self;
    unsafe fn store(self, dst: *mut f64);
    unsafe fn load_complex(src: *const Complex) -> (Self, Self);
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self);
    // Load/store N Complex descending from `src` in `load_complex` lane order (for real-FFT mirrors).
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self);
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self);
    fn vadd(self, rhs: Self) -> Self;
    fn vsub(self, rhs: Self) -> Self;
    fn vmul(self, rhs: Self) -> Self;
    fn vneg(self) -> Self;
    fn vabs(self) -> Self;
    // Lane-wise maximum that propagates NaN from either operand (IEEE-754-2019 `maximum`, not
    // `maxNum`): a NaN lane anywhere in a `vmax` chain reaches the reduced result, so a poisoned
    // norm or rounding distance cannot look finite. Ties between `+0.0`/`-0.0` are unspecified.
    fn vmax(self, rhs: Self) -> Self;
    fn vround(self) -> Self;
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        self.vmul(b).vadd(c)
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        c.vsub(self.vmul(b))
    }
    fn split<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("no layer is narrower than one lane")
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        Self::split::<H>(x, y)
    }
    const HAS_FMA: bool = false;
    // Error-free product `(p, e)`: `a * b = p + e` exactly (hardware FMA when `HAS_FMA`, else Dekker).
    #[inline(always)]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let p = a.vmul(b);
        if Self::HAS_FMA {
            return (p, a.fmadd(b, p.vneg()));
        }
        let c = Self::splat(DEKKER_SPLIT);
        let (ta, tb) = (c.vmul(a), c.vmul(b));
        let (ah, bh) = (ta.vsub(ta.vsub(a)), tb.vsub(tb.vsub(b)));
        let (al, bl) = (a.vsub(ah), b.vsub(bh));
        (p, ah.vmul(bh).vsub(p).vadd(ah.vmul(bl)).vadd(al.vmul(bh)).vadd(al.vmul(bl)))
    }
    #[inline(always)]
    fn two_prod_f64(a: f64, b: f64) -> (f64, f64) {
        if !Self::HAS_FMA {
            return f64::two_prod(a, b);
        }
        let (p, e) = Self::two_prod(Self::splat(a), Self::splat(b));
        let (mut ps, mut es) = ([0.0f64; MAX_LANES], [0.0f64; MAX_LANES]);
        // SAFETY: `MAX_LANES >= Self::N`.
        unsafe {
            p.store(ps.as_mut_ptr());
            e.store(es.as_mut_ptr());
        }
        (ps[0], es[0])
    }
    // Fuse odd-log2 top radix-2 + radix-4 into radix-8 (`top_pass_8`; AVX2+FMA's interleaved
    // `top_pass_8_fast` keeps eight data registers live, so 16-register AVX2+FMA runs it too; the
    // generic SoA form spills there, so AVX2 without FMA does not), while the halves are at most
    // `TOP_RADIX8_REACH` log2 levels past `leaf_log` and `q = n / 8` is at least
    // `TOP_RADIX8_MIN_Q` (as well as `min_q`) (`core_block`).
    const TOP_RADIX8: bool = false;
    const TOP_RADIX8_REACH: u32 = 0;
    const TOP_RADIX8_MIN_Q: usize = 0;
    // Fused radix-9 outer pass (`transform::pass_9`, `transform::fused_pairs`): two radix-3 stages
    // run as one sweep while the inner leg `h` is from `PASS9_MIN_H` to `PASS9_MAX_H` points (0:
    // never) and, past `PASS9_FREE_H`, only when both twiddle tables start at least `PASS9_GAP`
    // bytes from the data modulo `PASS9_SET_SPAN` (`transform::pass9_apart`; the defaults are the
    // M1's, measured on NEON). Only for backends whose fused pass runs the op graph of their
    // `pass_3`, so that its results are bit-identical: the generic loop (or NEON's `pass_9_fast`)
    // where `pass_3` is generic (or NEON's `pass_odd_fast::<3>`, the same graph), and AVX2+FMA's
    // `pass_9_fast`, built on `avx2_odd_step::<3>`'s butterfly (`avx2_bfly3_aos`). AVX2+FMA's
    // limits are a candidate for x86 measurement (PERF2-M1, on `Avx2`); AVX2 without FMA,
    // AVX-512, Wasm and scalar x86 keep two passes.
    const PASS9_MIN_H: usize = 0;
    const PASS9_MAX_H: usize = 0;
    const PASS9_FREE_H: usize = 0;
    const PASS9_SET_SPAN: usize = 1 << 14;
    const PASS9_GAP: usize = 2048;
    // Store the `N` lanes of `re` (memory order, as `load` reads them) as `N` consecutive
    // `Complex { re, im: 0.0 }`. The default suits backends whose `store_complex` lane order is
    // memory order (scalar, NEON, Wasm); AVX2 and AVX-512 permute complex lanes and override it.
    #[inline(always)]
    unsafe fn store_real_as_complex(dst: *mut Complex, re: Self) {
        Self::store_complex(dst, re, Self::splat(0.0));
    }
    // Store each lane's `z = (re, im)` as the 4-point quadrant `[z, -z, -i z, +i z]` =
    // `[(re, im), (-re, -im), (im, -re), (-im, re)]` at `dst[4 j..4 j + 4]`, where `j` is the slot
    // `store_complex(dst, re, im)` would give the lane (`Product` recombination's bit-reversed
    // quadrants, `twiddles::fill_blocks_quad_on`). Copies and sign flips only, so every backend
    // writes the scalar form's bits. The default goes through `store_complex` and the scalar form.
    // Every shipping backend overrides it (scalar `f64` with direct writes, the SIMD backends with
    // shuffles); the test-only `Emu8` (`twiddles/legacy.rs`) keeps the default, so
    // `test_generators_at_eight_lanes_match_scalar` runs it.
    #[inline(always)]
    unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
        let mut tmp = [Complex::ZERO; MAX_LANES];
        Self::store_complex(tmp.as_mut_ptr(), re, im);
        let mut j = 0;
        while j < Self::N {
            f64::store_quads(dst.add(4 * j), tmp[j].re, tmp[j].im);
            j += 1;
        }
    }
    // Load `N` `i64` (memory order) converted exactly as `v as f64` (round to nearest, ties to
    // even), with a magnitude hint `h`: `h == 0` iff every lane is 0, and `h > 2^53` whenever some
    // `|v| > 2^53` (`h` may exceed `2^53` spuriously; callers then recheck lanes one by one).
    #[inline(always)]
    unsafe fn load_i64_vec(src: *const i64) -> (Self, u64) {
        let mut tmp = [0.0f64; MAX_LANES];
        let mut or_abs = 0u64;
        let mut j = 0;
        while j < Self::N {
            let v = *src.add(j);
            or_abs |= v.unsigned_abs();
            tmp[j] = v as f64;
            j += 1;
        }
        (Self::load(tmp.as_ptr()), or_abs)
    }
    // Store `magic_unbias_i64` of each lane of `a`, then of `b`, at `dst[..N]` and `dst[N..2N]` in
    // `store_complex(_, a, b)` order (`a` lane `j` of the `j`th `Complex`). `false`: no kernel, the
    // caller unbiases through `store_complex`.
    #[inline(always)]
    unsafe fn store_unbiased_i64_pair(_dst: *mut i64, _a: Self, _b: Self) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn narrow_radix4(_x: *mut Complex, _n: usize, _inv: bool) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn leaf_16_fast(_x: *mut Complex, _n: usize, _inv: bool) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn single_layer_fast<const ZP: bool>(
        _x: *mut Complex,
        _h: usize,
        _tw: *const Complex,
        _range: (usize, usize),
        _inv: bool,
    ) -> bool {
        false
    }
    // Out-of-place (or in-place) radix-2 pair pass over `len` points (`src[0..2] -> dst[0..2]`,
    // `tw`, `len` a multiple of 4). Used by tiled `pass_8_range` and out-of-place forward peels.
    #[inline(always)]
    unsafe fn pair_fast<const ZP: bool>(
        _src: [*const Complex; 2],
        _dst: [*mut Complex; 2],
        _tw: *const Complex,
        _len: usize,
        _inv: bool,
    ) -> bool {
        false
    }
    // `transform::quad_run`'s butterflies (`src`, `dst`, twiddle rows `w`, `len` a multiple of 4).
    #[inline(always)]
    unsafe fn quad_fast<const ZP: bool>(
        _src: [*const Complex; 4],
        _dst: [*mut Complex; 4],
        _w: [*const Complex; 3],
        _len: usize,
        _inv: bool,
    ) -> bool {
        false
    }
    // `top_pass_8` over `8 q` points (`q >= 4`, a multiple of 4); `false`: no kernel, the caller runs
    // the generic one.
    #[inline(always)]
    unsafe fn top_pass_8_fast<const ZP: bool>(
        _x: *mut Complex,
        _q: usize,
        _top_rad2: *const Complex,
        _core_even: *const Complex,
        _range: (usize, usize),
        _inv: bool,
    ) -> bool {
        false
    }
    // Fuse radix-4 level pairs above the leaves into radix-16 sweeps (`transform::pass_16`). The
    // butterflies are `quad_run`'s either way, so the output is the same bits; only speed differs.
    // Off on every backend: on the M1 (NEON) the sweeps measured 1-10% slower than the separate
    // passes from `2^16` to `2^20` points, as a pass above a 4,096-point leaf costs only about 1.4x
    // one in L1d there and a sweep's 16 rows, a power-of-two stride apart, share one set of the
    // 8-way L1d, so its writes miss again. On the i7-8750H (AVX2+FMA) they measured 2-15% slower
    // too (complex transforms of `2^16` and `2^18` points, products of 4096-15809 limbs), with or
    // without rows padded off one L1d set.
    const SWEEP_16: bool = false;
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_odd_fast<const R: usize, const ZP: bool>(
        _buf: *mut Complex,
        _total: usize,
        _len: usize,
        _leg: usize,
        _tw: *const Complex,
        _whole: usize,
        _inv: bool,
        _prefetch: Option<usize>,
    ) -> bool {
        false
    }
    // `product::recombine_range`'s plain (stored, unshifted) mirror pairs, `len` of them, with the op
    // graph of the generic loop (`TW`: each root times `block_tw`); `false`: no kernel, the caller
    // runs the generic one.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn recombine_fast<const SQR: bool, const TW: bool>(
        _dst: *mut Complex,
        _za: *const Complex,
        _zb: *const Complex,
        _tw: *const Complex,
        _offs: (usize, usize, usize),
        _len: usize,
        _block_tw: Complex,
    ) -> bool {
        false
    }
    // `convolution::pointwise_run`'s product loop: `a[i] = cmul(a[i], b[i]) * scale` for `i < len`
    // (a multiple of `N`); `false`: no kernel, the caller runs the generic one.
    #[inline(always)]
    unsafe fn cmul_scale_fast(_a: *mut Complex, _b: *const Complex, _len: usize, _scale: f64) -> bool {
        false
    }
    // `transform::pass_9` over `range` within its inner leg `h = leg / 3` (endpoints multiples of
    // `N`), with the op graph of the generic loop; `false`: no kernel, the caller runs the generic one.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_9_fast<const ZP: bool>(
        _buf: *mut Complex,
        _total: usize,
        _len: usize,
        _leg: usize,
        _tw: *const Complex,
        _tw_in: *const Complex,
        _range: (usize, usize),
        _inv: bool,
    ) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn scale_and_accumulate_4<const MODE: u8>(
        _coefs: *const f64,
        _out: *mut u64,
        _n_limbs: usize,
        _inv: f64,
        _carry: &mut i64,
        _metric: &mut f64,
    ) -> bool {
        false
    }
    // Optional 4-lane half-width twiddle steps for 8-lane backends (`s = 4` doubling and 4..7 tails).
    #[inline(always)]
    unsafe fn dd_products_half(
        _hi: *const Complex,
        _lo: *const Complex,
        _a: DdC,
        _dh: *mut Complex,
        _dl: *mut Complex,
    ) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn round_products_half<const QUAD: bool>(
        _hi: *const Complex,
        _lo: *const Complex,
        _a: DdC,
        _dst: *mut Complex,
    ) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn reflect_octant_half(_src_rev: *const Complex, _dst: *mut Complex) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn rotate_half(_src: *const Complex, _dst: *mut Complex) -> bool {
        false
    }
}

#[inline(always)]
pub(crate) fn cadd<V: Lanes>((ar, ai): (V, V), (br, bi): (V, V)) -> (V, V) {
    (ar.vadd(br), ai.vadd(bi))
}

#[inline(always)]
pub(crate) fn csub<V: Lanes>((ar, ai): (V, V), (br, bi): (V, V)) -> (V, V) {
    (ar.vsub(br), ai.vsub(bi))
}

#[inline(always)]
pub(crate) fn cmul<V: Lanes>((ar, ai): (V, V), (wr, wi): (V, V)) -> (V, V) {
    (ai.fnmadd(wi, ar.vmul(wr)), ai.fmadd(wr, ar.vmul(wi)))
}

#[inline(always)]
pub(crate) fn cmadd<V: Lanes>((cr, ci): (V, V), (ar, ai): (V, V), (br, bi): (V, V)) -> (V, V) {
    (ar.fmadd(br, ai.fnmadd(bi, cr)), ar.fmadd(bi, ai.fmadd(br, ci)))
}

#[inline(always)]
pub(crate) fn cmul_conj<V: Lanes>((ar, ai): (V, V), (wr, wi): (V, V)) -> (V, V) {
    (ai.fmadd(wi, ar.vmul(wr)), ar.fnmadd(wi, ai.vmul(wr)))
}

#[inline(always)]
pub(crate) fn csqr<V: Lanes>((ar, ai): (V, V)) -> (V, V) {
    let two_ar = ar.vadd(ar);
    (ai.fnmadd(ai, ar.vmul(ar)), two_ar.vmul(ai))
}

#[inline(always)]
pub(crate) fn cmul_pos_i<V: Lanes>((re, im): (V, V)) -> (V, V) {
    (im.vneg(), re)
}

// Permute tables for AVX-512 `split`/`join` on lane order `[0, 4, 1, 5, 2, 6, 3, 7]`.
#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const AVX512_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const fn lanes_512(h: usize, join: bool) -> [[u64; 8]; 2] {
    let mut out = [[0u64; 8]; 2];
    let mut lane = 0;
    while lane < 16 {
        let point = (lane & 8) + AVX512_ORDER[lane & 7];
        let idx = point / (2 * h) * h + point % h;
        let from = if point % (2 * h) < h { idx } else { 8 + idx };
        let (dst, val) = if join { (lane, from) } else { (from, lane) };
        out[dst / 8][dst % 8] = val as u64;
        lane += 1;
    }
    out
}

// Compile-time vector type selection; generic x86-64 uses runtime `simd::cpu`.
#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
pub(crate) type Vector = Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code)]
pub(crate) type Vector = Wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "avx512vl"))]
#[allow(dead_code)]
pub(crate) type Vector = Avx512Dq;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    not(all(target_feature = "avx512dq", target_feature = "avx512vl"))
))]
#[allow(dead_code)]
pub(crate) type Vector = Avx512;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f")))]
#[allow(dead_code)]
pub(crate) type Vector = Avx2;
#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", target_feature = "avx512f"),
    all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"),
)))]
#[allow(dead_code)]
pub(crate) type Vector = f64;

// Runtime x86-64 CPUID + XCR0 detection in `core`. The pure `decode` also builds in tests on every
// target, so its gating is checked natively.
#[cfg(any(all(test, feature = "std"), all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma")))))]
pub(crate) mod cpu {
    pub(crate) const AVX2: u8 = 2;
    pub(crate) const AVX2_FMA: u8 = 4;
    pub(crate) const AVX512F: u8 = 8;

    // CPUID.01H:ECX, CPUID.(07H,0):EBX and XCR0 bits.
    pub(crate) const FMA: u32 = 1 << 12;
    pub(crate) const XSAVE: u32 = 1 << 26;
    pub(crate) const OSXSAVE: u32 = 1 << 27;
    pub(crate) const AVX: u32 = 1 << 28;
    pub(crate) const F16C: u32 = 1 << 29;
    pub(crate) const AVX2_BIT: u32 = 1 << 5;
    pub(crate) const AVX512F_BIT: u32 = 1 << 16;
    pub(crate) const AVX512DQ_BIT: u32 = 1 << 17;
    pub(crate) const AVX512VL_BIT: u32 = 1 << 31;
    pub(crate) const AVX512_BITS: u32 = AVX512F_BIT | AVX512DQ_BIT | AVX512VL_BIT;
    pub(crate) const XCR0_YMM: u64 = 0x6;
    pub(crate) const XCR0_ZMM: u64 = 0xe0;

    // The backends `(most, one, seven, xcr0)` allow: `most` = CPUID.00H:EAX, `one` = CPUID.01H:ECX,
    // `seven` = CPUID.(07H,0):EBX (read only when `most >= 7`), `xcr0` = XGETBV(0) (read only with
    // OSXSAVE). YMM code needs OSXSAVE, XCR0's SSE+AVX state and the AVX bit (as std asks); runtime
    // AVX-512 dispatch needs AVX2 (its kernels run AVX2 code for half-width tails), XCR0's ZMM
    // state, FMA+F16C (rustc's avx512f implies them), and AVX-512F+DQ+VL (for FP-domain
    // `vxorpd`/`vandnotpd` and hardware `vcvtqq2pd`, present on all mainstream AVX-512 CPUs from
    // Skylake-X and Zen 4 onward; bare-AVX-512F CPUs such as Xeon Phi fall back to AVX2+FMA in
    // generic builds, while explicit `-C target-feature=+avx512f` builds still use `Avx512FOnly`).
    pub(crate) const fn decode(most: u32, one: u32, seven: u32, xcr0: u64) -> u8 {
        if most < 7 || one & XSAVE == 0 || one & OSXSAVE == 0 || xcr0 & XCR0_YMM != XCR0_YMM {
            return 0;
        }
        if one & AVX == 0 || seven & AVX2_BIT == 0 {
            return 0;
        }
        let (fma, f16c) = (one & FMA != 0, one & F16C != 0);
        if !fma {
            return AVX2;
        }
        if xcr0 & XCR0_ZMM == XCR0_ZMM && f16c && (seven & AVX512_BITS) == AVX512_BITS {
            return AVX2 | AVX2_FMA | AVX512F;
        }
        AVX2 | AVX2_FMA
    }

    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    pub(crate) use detect::found;

    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    mod detect {
        use super::{decode, OSXSAVE, XSAVE};
        use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
        use core::sync::atomic::{AtomicU8, Ordering};

        const ASKED: u8 = 1;

        static FOUND: AtomicU8 = AtomicU8::new(0);

        #[inline(always)]
        pub(crate) fn found() -> u8 {
            match FOUND.load(Ordering::Relaxed) {
                0 => ask(),
                found => found,
            }
        }

        #[cold]
        #[inline(never)]
        fn ask() -> u8 {
            let found = ASKED | features();
            FOUND.store(found, Ordering::Relaxed);
            found
        }

        // SGX faults on CPUID.
        #[allow(unused_unsafe)]
        fn features() -> u8 {
            if cfg!(target_env = "sgx") {
                return 0;
            }
            // SAFETY: every x86-64 CPU has CPUID.
            let (most, one) = unsafe { (__cpuid(0).eax, __cpuid(1).ecx) };
            if most < 7 || one & XSAVE == 0 || one & OSXSAVE == 0 {
                return 0;
            }
            // SAFETY: OSXSAVE says the OS enabled XGETBV; `most >= 7` says leaf 7 exists.
            let (xcr0, seven) = unsafe { (_xgetbv(0), __cpuid_count(7, 0).ebx) };
            decode(most, one, seven, xcr0)
        }
    }
}

// The widest backend this build runs on this CPU: 8 = AVX-512F, 4 = AVX2+FMA, 3 = AVX2 unfused,
// 2 = NEON/Wasm, 1 = scalar.
#[inline(always)]
fn widest_mode() -> usize {
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    let mode = match cpu::found() {
        found if found & cpu::AVX512F != 0 => 8,
        found if found & cpu::AVX2_FMA != 0 => 4,
        found if found & cpu::AVX2 != 0 => 3,
        _ => 1,
    };
    #[cfg(not(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma")))))]
    let mode = Vector::N;
    mode
}

// The production backend for the widest one: every supported SIMD backend has dedicated fast
// kernels, so generic x86-64 builds run AVX-512F+DQ+VL CPUs directly on the 8-lane AVX-512
// kernels (and explicit `-C target-feature=+avx512f` builds use `Avx512FOnly`).
#[inline(always)]
pub(crate) const fn routed(widest: usize) -> usize {
    widest
}

// The mode production runs on this CPU, `routed(widest)`: the backend `Product`'s plan cost table
// is chosen for (`bound::product_costs`), in tests too, whatever `cap_lanes` says.
#[inline(always)]
pub(crate) fn production_mode() -> usize {
    routed(widest_mode())
}

// Active dispatch mode, numbered as `widest_mode`: 8 only on an AVX-512F CPU, 4 only with AVX2+FMA,
// 3 only with AVX2. Production runs `production_mode()`; tests run `capped(widest)`.
#[inline(always)]
pub(crate) fn dispatch_mode() -> usize {
    #[cfg(all(test, feature = "std"))]
    return capped(widest_mode());
    #[cfg(not(all(test, feature = "std")))]
    production_mode()
}

/// The number of `f64` lanes the FFT kernels run in: 8 on AVX-512 CPUs (either compiled with
/// AVX-512F or detected at run time as AVX-512F+DQ+VL in generic x86-64 builds), 4 with AVX2,
/// 2 with NEON or WebAssembly `simd128`, 1 otherwise.
#[inline(always)]
pub fn fft_lanes() -> usize {
    match dispatch_mode() {
        3 => 4,
        other => other,
    }
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static LANES_CAP: core::cell::Cell<usize> = const { core::cell::Cell::new(usize::MAX) };
}

// Test-only backend choice for this thread: `usize::MAX` (the default) is the widest backend this build
// dispatches on this CPU, as it always was, so a fixed caps list ending in `usize::MAX` keeps reaching
// the AVX-512 kernels on AVX-512F CPUs that generic builds route to AVX2+FMA in production (cap 4 is
// that production choice there). A mode number of `widest_mode` (8, 4, 3, 2 or 1) forces that backend
// where this CPU runs it, else the widest one below it; a cap of 8 also reaches AVX-512 under builds
// fixed at AVX2+FMA.
#[cfg(all(test, feature = "std"))]
pub(crate) fn cap_lanes(cap: usize) {
    LANES_CAP.with(|c| c.set(cap));
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn capped(widest: usize) -> usize {
    let cap = LANES_CAP.with(|c| c.get());
    if cap == usize::MAX {
        return widest;
    }
    let runs = |mode: usize| match mode {
        1 => true,
        2 => widest == 2,
        3 | 4 => widest >= mode,
        8 => widest == 8 || (widest == 4 && avx512_under_fixed_avx2()),
        _ => false,
    };
    [8, 4, 3, 2, 1].into_iter().find(|&mode| mode <= cap && runs(mode)).unwrap_or(1)
}

// An AVX-512F+DQ+VL CPU running a build compiled with AVX2+FMA, which has no `cpu` detection to report it.
#[cfg(all(test, feature = "std"))]
fn avx512_under_fixed_avx2() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    return std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("f16c");
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    false
}

// Test-only: every backend this CPU runs, as `(cap, name)` for `cap_lanes`, in ascending order with
// the uncapped (widest) one last as `usize::MAX`. The production choice is always among them.
#[cfg(all(test, feature = "std"))]
pub(crate) fn backends() -> std::vec::Vec<(usize, &'static str)> {
    let name = |mode: usize| match mode {
        8 => "AVX-512F",
        4 => "AVX2+FMA",
        3 => "AVX2 unfused",
        2 if cfg!(target_arch = "aarch64") => "NEON",
        2 => "simd128",
        _ => "scalar",
    };
    let saved = LANES_CAP.with(|c| c.get());
    let mode_at = |cap: usize| {
        cap_lanes(cap);
        dispatch_mode()
    };
    let native = mode_at(usize::MAX);
    let mut out: std::vec::Vec<(usize, &'static str)> =
        [1, 2, 3, 4, 8].into_iter().filter(|&mode| mode != native && mode_at(mode) == mode).map(|mode| (mode, name(mode))).collect();
    out.push((usize::MAX, name(native)));
    cap_lanes(saved);
    out
}

// --- Scalar backend (1 f64 lane) ---

impl Lanes for f64 {
    const N: usize = 1;
    // The scalar fallback fuses as NEON does on AArch64 (32 registers), never elsewhere.
    #[cfg(target_arch = "aarch64")]
    const PASS9_MIN_H: usize = Neon::PASS9_MIN_H;
    #[cfg(target_arch = "aarch64")]
    const PASS9_MAX_H: usize = Neon::PASS9_MAX_H;
    #[cfg(target_arch = "aarch64")]
    const PASS9_FREE_H: usize = Neon::PASS9_FREE_H;
    #[inline(always)]
    fn splat(x: f64) -> Self {
        x
    }
    #[inline(always)]
    unsafe fn load(src: *const f64) -> Self {
        *src
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut f64) {
        *dst = self;
    }
    #[inline(always)]
    unsafe fn load_complex(src: *const Complex) -> (Self, Self) {
        let c = *src;
        (c.re, c.im)
    }
    #[inline(always)]
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self) {
        *dst = Complex { re, im };
    }
    #[inline(always)]
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self) {
        let c = *src;
        (c.re, c.im)
    }
    #[inline(always)]
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
        *dst = Complex { re, im };
    }
    #[inline(always)]
    unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
        *dst = Complex { re, im };
        *dst.add(1) = Complex { re: -re, im: -im };
        *dst.add(2) = Complex { re: im, im: -re };
        *dst.add(3) = Complex { re: -im, im: re };
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        self - rhs
    }
    #[inline(always)]
    fn vmul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn vneg(self) -> Self {
        -self
    }
    #[inline(always)]
    fn vabs(self) -> Self {
        abs_f64(self)
    }
    // `f64::max` drops a NaN operand; this keeps it.
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        if self > rhs || self.is_nan() { self } else { rhs }
    }
    #[inline(always)]
    fn vround(self) -> Self {
        round_ties_even(self)
    }
}

// --- AArch64 NEON backend (2 f64 lanes, hardware FMA) ---

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct Neon(core::arch::aarch64::float64x2_t);

#[cfg(target_arch = "aarch64")]
impl Lanes for Neon {
    const N: usize = 2;
    const HAS_FMA: bool = true;
    const TOP_RADIX8: bool = true;
    // Measured on the M1 with `leaf_log` 12: the fused pass saves 8-12% of a transform through
    // `2^17` points (halves of `2^16`, 1 MiB) and costs 10-15% at `2^19` and `2^21`.
    const TOP_RADIX8_REACH: u32 = 4;
    // Measured on the M1 (fused against two `pass_3` sweeps, min of 24 alternating runs), with the
    // generic SoA kernels:
    // - up to `h = 512` (9 legs of 8 KiB, all in the 128 KiB L1d) fusing saved 5-9% of a transform
    //   wherever the twiddle tables lie;
    // - from `h = 1024` it saves 4-5% when both tables start at least `PASS9_GAP` from the data
    //   modulo `PASS9_SET_SPAN`, but costs 6-8% when they share the data's sets (lent tables and
    //   data both page-aligned) and up to 58% when they trail it by 64-128 bytes;
    // - past `h = 2^14` it is even at `2^15` and 6-11% slower at `2^16`-`2^17`.
    // With the one-complex-per-register kernels (`pass_9_fast` against two `pass_odd_fast::<3>`,
    // lent tables at eight placements 2 KiB apart, medians of 15 alternating runs) the fused pass
    // costs 1-2% of a transform up to `h = 256` and up to 7% at `h = 512` (placement-dependent),
    // and saves 0.5-2% from `h = 1024` to `2^14` with the tables apart: it runs only there (`fcma`
    // builds; others keep the generic kernels and their limits).
    const PASS9_MIN_H: usize = if cfg!(target_feature = "fcma") { 1024 } else { 0 };
    const PASS9_MAX_H: usize = 1 << 14;
    const PASS9_FREE_H: usize = if cfg!(target_feature = "fcma") { 0 } else { 512 };
    #[inline(always)]
    fn splat(x: f64) -> Self {
        unsafe { Neon(core::arch::aarch64::vdupq_n_f64(x)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const f64) -> Self {
        Neon(core::arch::aarch64::vld1q_f64(src))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut f64) {
        core::arch::aarch64::vst1q_f64(dst, self.0)
    }
    #[inline(always)]
    unsafe fn load_complex(src: *const Complex) -> (Self, Self) {
        let pair = core::arch::aarch64::vld2q_f64(src as *const f64);
        (Neon(pair.0), Neon(pair.1))
    }
    #[inline(always)]
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self) {
        let pair = core::arch::aarch64::float64x2x2_t(re.0, im.0);
        core::arch::aarch64::vst2q_f64(dst as *mut f64, pair);
    }
    #[inline(always)]
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self) {
        use core::arch::aarch64::*;
        let p = src as *const f64;
        let (a, b) = (vld1q_f64(p), vld1q_f64(p.sub(2)));
        (Neon(vtrn1q_f64(a, b)), Neon(vtrn2q_f64(a, b)))
    }
    #[inline(always)]
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::aarch64::*;
        let p = dst as *mut f64;
        vst1q_f64(p, vtrn1q_f64(re.0, im.0));
        vst1q_f64(p.sub(2), vtrn2q_f64(re.0, im.0));
    }
    // Lanes are in memory order: lane `j`'s `z = (re, im)` and `-i z = (im, -re)` are `TRN`s of
    // `re`, `im` and `-re`, each quadrant four 16-byte stores of `z`, `-z`, `-i z`, `-(-i z)`.
    #[inline(always)]
    unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::aarch64::*;
        let p = dst as *mut f64;
        let nre = vnegq_f64(re.0);
        let (z0, z1) = (vtrn1q_f64(re.0, im.0), vtrn2q_f64(re.0, im.0));
        let (w0, w1) = (vtrn1q_f64(im.0, nre), vtrn2q_f64(im.0, nre));
        vst1q_f64(p, z0);
        vst1q_f64(p.add(2), vnegq_f64(z0));
        vst1q_f64(p.add(4), w0);
        vst1q_f64(p.add(6), vnegq_f64(w0));
        vst1q_f64(p.add(8), z1);
        vst1q_f64(p.add(10), vnegq_f64(z1));
        vst1q_f64(p.add(12), w1);
        vst1q_f64(p.add(14), vnegq_f64(w1));
    }
    // `SCVTF` rounds to nearest-even under the default FPCR, as `v as f64` does. `vabsq_s64`
    // wraps `i64::MIN` to itself, whose `u64` view `2^63` equals `unsigned_abs`.
    #[inline(always)]
    unsafe fn load_i64_vec(src: *const i64) -> (Self, u64) {
        use core::arch::aarch64::*;
        let v = vld1q_s64(src);
        let a = vreinterpretq_u64_s64(vabsq_s64(v));
        (Neon(vcvtq_f64_s64(v)), vgetq_lane_u64::<0>(a) | vgetq_lane_u64::<1>(a))
    }
    // `store_complex` keeps NEON lanes in memory order, so each half is one integer subtract.
    #[inline(always)]
    unsafe fn store_unbiased_i64_pair(dst: *mut i64, a: Self, b: Self) -> bool {
        use core::arch::aarch64::*;
        let bits = vdupq_n_s64(ROUND_MAGIC_BITS);
        vst1q_s64(dst, vsubq_s64(vreinterpretq_s64_f64(a.0), bits));
        vst1q_s64(dst.add(2), vsubq_s64(vreinterpretq_s64_f64(b.0), bits));
        true
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vaddq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vsubq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vmul(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vmulq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vneg(self) -> Self {
        unsafe { Neon(core::arch::aarch64::vnegq_f64(self.0)) }
    }
    #[inline(always)]
    fn vabs(self) -> Self {
        unsafe { Neon(core::arch::aarch64::vabsq_f64(self.0)) }
    }
    // `FMAX` already returns NaN when either lane is NaN.
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vmaxq_f64(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vround(self) -> Self {
        unsafe { Neon(core::arch::aarch64::vrndnq_f64(self.0)) }
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        // vfmaq_f64(acc, a, b) = acc + a * b.
        unsafe { Neon(core::arch::aarch64::vfmaq_f64(c.0, self.0, b.0)) }
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vfmsq_f64(c.0, self.0, b.0)) }
    }
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::aarch64::*;
        unsafe {
            match H {
                1 => (Neon(vtrn1q_f64(a.0, b.0)), Neon(vtrn2q_f64(a.0, b.0))),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    unsafe fn narrow_radix4(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::aarch64::*;
        const SIGN_FWD: [u64; 2] = [0, 1u64 << 63];
        const SIGN_BWD: [u64; 2] = [1u64 << 63, 0];
        debug_assert!(n.is_multiple_of(4));
        let sign = vld1q_u64(if !inv { SIGN_FWD.as_ptr() } else { SIGN_BWD.as_ptr() });
        let mut p = x as *mut f64;
        let end = p.add(2 * n);
        while p < end {
            let x0 = vld1q_f64(p);
            let x1 = vld1q_f64(p.add(2));
            let x2 = vld1q_f64(p.add(4));
            let x3 = vld1q_f64(p.add(6));
            if !inv {
                let t0 = vaddq_f64(x0, x2);
                let t2 = vsubq_f64(x0, x2);
                let t1 = vaddq_f64(x1, x3);
                let d = vsubq_f64(x1, x3);
                let swp = vextq_f64::<1>(d, d);
                let t3 = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(swp), sign));
                vst1q_f64(p, vaddq_f64(t0, t1));
                vst1q_f64(p.add(2), vsubq_f64(t0, t1));
                vst1q_f64(p.add(4), vaddq_f64(t2, t3));
                vst1q_f64(p.add(6), vsubq_f64(t2, t3));
            } else {
                let t0 = vaddq_f64(x0, x1);
                let t1 = vsubq_f64(x0, x1);
                let t2 = vaddq_f64(x2, x3);
                let d = vsubq_f64(x2, x3);
                let swp = vextq_f64::<1>(d, d);
                let t3 = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(swp), sign));
                vst1q_f64(p, vaddq_f64(t0, t2));
                vst1q_f64(p.add(2), vaddq_f64(t1, t3));
                vst1q_f64(p.add(4), vsubq_f64(t0, t2));
                vst1q_f64(p.add(6), vsubq_f64(t1, t3));
            }
            p = p.add(8);
        }
        true
    }
    // 4 limbs per step: the AVX2 kernel's scale, magic-bias round to unsigned 52-bit digits, digit
    // packing (lanes = limbs `k`, `k + 1`) and carry, with `SCALE_DIST` / `SCALE_GUARD` kept in vectors.
    #[inline(always)]
    unsafe fn scale_and_accumulate_4<const MODE: u8>(
        coefs: *const f64,
        out: *mut u64,
        n_limbs: usize,
        inv_s: f64,
        carry: &mut i64,
        metric: &mut f64,
    ) -> bool {
        use super::product::carry_limb;
        use core::arch::aarch64::*;
        debug_assert!(n_limbs.is_multiple_of(4));
        let inv = vdupq_n_f64(inv_s);
        let magic = vdupq_n_f64(ROUND_MAGIC);
        // Two limbs from 8 coefficients at `p`: `(lo, hi)` per lane, as `limb_value` of the digits.
        #[inline(always)]
        unsafe fn pair<const MODE: u8>(
            p: *const f64,
            inv: float64x2_t,
            magic: float64x2_t,
            dmax: &mut float64x2_t,
        ) -> (uint64x2_t, uint64x2_t) {
            let x = [vld1q_f64(p), vld1q_f64(p.add(2)), vld1q_f64(p.add(4)), vld1q_f64(p.add(6))];
            let v = [vfmaq_f64(magic, x[0], inv), vfmaq_f64(magic, x[1], inv), vfmaq_f64(magic, x[2], inv), vfmaq_f64(magic, x[3], inv)];
            if MODE == SCALE_DIST {
                for i in 0..4 {
                    let d = vabsq_f64(vsubq_f64(vmulq_f64(x[i], inv), vsubq_f64(v[i], magic)));
                    *dmax = vmaxq_f64(*dmax, d);
                }
            } else if MODE == SCALE_GUARD {
                for xi in x {
                    *dmax = vmaxq_f64(*dmax, vabsq_f64(xi));
                }
            }
            // `u_k = d_k + 2^51` (`d_k` the signed digit); lanes: limb `k`, limb `k + 1`.
            let mask52 = vdupq_n_u64((1u64 << 52) - 1);
            let r = [
                vandq_u64(vreinterpretq_u64_f64(v[0]), mask52),
                vandq_u64(vreinterpretq_u64_f64(v[1]), mask52),
                vandq_u64(vreinterpretq_u64_f64(v[2]), mask52),
                vandq_u64(vreinterpretq_u64_f64(v[3]), mask52),
            ];
            let (u0, u1) = (vtrn1q_u64(r[0], r[2]), vtrn2q_u64(r[0], r[2]));
            let (u2, u3) = (vtrn1q_u64(r[1], r[3]), vtrn2q_u64(r[1], r[3]));
            // The bias of the packed `u_k` is `2^51 + ((1 << 3) + (1 << 19) + (1 << 35)) 2^64`.
            #[inline(always)]
            unsafe fn low16(u: uint64x2_t) -> uint64x2_t {
                vshlq_n_u64::<16>(vandq_u64(u, vdupq_n_u64(0xFFFF)))
            }
            let a = vaddq_u64(u0, low16(u1));
            let b = vsubq_u64(vaddq_u64(vsraq_n_u64::<16>(u2, u1), low16(u3)), vdupq_n_u64(1 << 19));
            let b2 = vsraq_n_u64::<32>(b, a);
            let lo = vorrq_u64(vandq_u64(a, vdupq_n_u64(0xFFFF_FFFF)), vshlq_n_u64::<32>(b2));
            let hi = vsubq_u64(vsraq_n_u64::<32>(vshrq_n_u64::<16>(u3), b2), vdupq_n_u64((1 << 3) | (1 << 19) | (1 << 35)));
            (lo, hi)
        }
        let mut c = *carry;
        let (mut d0, mut d1) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
        let mut k = 0;
        while k < n_limbs {
            let p = coefs.add(4 * k);
            let (lo0, hi0) = pair::<MODE>(p, inv, magic, &mut d0);
            let (lo1, hi1) = pair::<MODE>(p.add(8), inv, magic, &mut d1);
            let dst = out.add(k);
            *dst = carry_limb((vgetq_lane_u64::<0>(lo0), vgetq_lane_u64::<0>(hi0) as i64), &mut c);
            *dst.add(1) = carry_limb((vgetq_lane_u64::<1>(lo0), vgetq_lane_u64::<1>(hi0) as i64), &mut c);
            *dst.add(2) = carry_limb((vgetq_lane_u64::<0>(lo1), vgetq_lane_u64::<0>(hi1) as i64), &mut c);
            *dst.add(3) = carry_limb((vgetq_lane_u64::<1>(lo1), vgetq_lane_u64::<1>(hi1) as i64), &mut c);
            k += 4;
        }
        *carry = c;
        if MODE != SCALE_PLAIN {
            // `FMAX` propagates NaN, and so does `max_nan`.
            let m = vmaxq_f64(d0, d1);
            *metric = max_nan(*metric, max_nan(vgetq_lane_f64::<0>(m), vgetq_lane_f64::<1>(m)));
        }
        true
    }
    // `quad_run`'s butterflies with one complex `(re, im)` per register (plain `LD1`/`ST1` instead of
    // de-interleaving `LD2`/`ST2`), bit-identical to the generic loop: `neon_cmul` rounds the same
    // products and fuses the same sums as `cmul`/`cmul_conj`, and `x ∓ i d` is `fma(x, swap(d), ±1)`,
    // exact like the add it replaces (`leaf_16_fast`).
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    unsafe fn quad_fast<const ZP: bool>(
        src: [*const Complex; 4],
        dst: [*mut Complex; 4],
        w: [*const Complex; 3],
        len: usize,
        inv: bool,
    ) -> bool {
        use core::arch::aarch64::*;
        debug_assert!(!ZP || !inv);
        let rot = vld1q_f64(if !inv { NEON_ROT_FWD.as_ptr() } else { NEON_ROT_INV.as_ptr() });
        let (s, d, w) = (src.map(|p| p as *const f64), dst.map(|p| p as *mut f64), w.map(|p| p as *const f64));
        // The loop body is written out, not a closure, to keep CLAUDE.md's `by_arch!` rule
        // literal on every backend. AArch64's `by_arch!` has no `#[target_feature]` wrapper, so a
        // closure here had no x86-style hazard (likewise `low16`, `leaf_16_fast`'s loads).
        let mut o = 0;
        while o < 2 * len {
            let (w1, w2, w3) = (vld1q_f64(w[0].add(o)), vld1q_f64(w[1].add(o)), vld1q_f64(w[2].add(o)));
            let (y0, y1, y2, y3) = if !inv {
                let (x0, x1) = (vld1q_f64(s[0].add(o)), vld1q_f64(s[1].add(o)));
                let ((t0, t2), (t1, e)) = if ZP {
                    ((x0, x0), (x1, x1))
                } else {
                    let (x2, x3) = (vld1q_f64(s[2].add(o)), vld1q_f64(s[3].add(o)));
                    ((vaddq_f64(x0, x2), vsubq_f64(x0, x2)), (vaddq_f64(x1, x3), vsubq_f64(x1, x3)))
                };
                let es = vextq_f64::<1>(e, e);
                (
                    vaddq_f64(t0, t1),
                    neon_cmul::<false>(vsubq_f64(t0, t1), w2),
                    neon_cmul::<false>(vfmaq_f64(t2, es, rot), w1),
                    neon_cmul::<false>(vfmsq_f64(t2, es, rot), w3),
                )
            } else {
                let x0 = vld1q_f64(s[0].add(o));
                let a1 = neon_cmul::<true>(vld1q_f64(s[1].add(o)), w2);
                let a2 = neon_cmul::<true>(vld1q_f64(s[2].add(o)), w1);
                let a3 = neon_cmul::<true>(vld1q_f64(s[3].add(o)), w3);
                let (t0, t1) = (vaddq_f64(x0, a1), vsubq_f64(x0, a1));
                let (t2, e) = (vaddq_f64(a2, a3), vsubq_f64(a2, a3));
                let es = vextq_f64::<1>(e, e);
                (vaddq_f64(t0, t2), vfmaq_f64(t1, es, rot), vsubq_f64(t0, t2), vfmsq_f64(t1, es, rot))
            };
            vst1q_f64(d[0].add(o), y0);
            vst1q_f64(d[1].add(o), y1);
            vst1q_f64(d[2].add(o), y2);
            vst1q_f64(d[3].add(o), y3);
            o += 2;
        }
        true
    }
    // The odd-log2 top radix-2 layer, one complex per register (`neon_radix2_io`):
    // bit-identical to the generic loop, as `quad_fast` is.
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    unsafe fn single_layer_fast<const ZP: bool>(
        x: *mut Complex,
        h: usize,
        tw: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        if !neon_aos_on() {
            return false;
        }
        debug_assert!(from <= to && to <= h && from.is_multiple_of(2) && to.is_multiple_of(2) && (!ZP || !inv));
        let (a, b, w) = (x as *mut f64, x.add(h) as *mut f64, tw as *const f64);
        let mut o = 2 * from;
        let end = 2 * to;
        while o < end {
            neon_radix2_io::<true, ZP>(a.add(o), b.add(o), a.add(o), b.add(o), w.add(o), inv);
            neon_radix2_io::<true, ZP>(a.add(o + 2), b.add(o + 2), a.add(o + 2), b.add(o + 2), w.add(o + 2), inv);
            o += 4;
        }
        true
    }
    // Out-of-place (or in-place) radix-2 pair pass, one complex per register (`neon_radix2_io`):
    // bit-identical to `single_layer_fast` and the generic `pair_run` loop.
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    unsafe fn pair_fast<const ZP: bool>(
        src: [*const Complex; 2],
        dst: [*mut Complex; 2],
        tw: *const Complex,
        len: usize,
        inv: bool,
    ) -> bool {
        if !neon_aos_on() {
            return false;
        }
        debug_assert!(len >= 2 && len.is_multiple_of(2) && (!ZP || !inv));
        let (sa, sb) = (src[0] as *const f64, src[1] as *const f64);
        let (da, db) = (dst[0] as *mut f64, dst[1] as *mut f64);
        let w = tw as *const f64;
        let mut o = 0;
        let end = 2 * len;
        while o < end {
            neon_radix2_io::<false, ZP>(sa.add(o), sb.add(o), da.add(o), db.add(o), w.add(o), inv);
            neon_radix2_io::<false, ZP>(sa.add(o + 2), sb.add(o + 2), da.add(o + 2), db.add(o + 2), w.add(o + 2), inv);
            o += 4;
        }
        true
    }
    // `transform::top_pass_8`, one complex per register: per column, the generic loop's radix-2
    // steps and `quad_fast`'s radix-4 steps (backward: the reverse), op for op, so bit-identical.
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    unsafe fn top_pass_8_fast<const ZP: bool>(
        x: *mut Complex,
        q: usize,
        top_rad2: *const Complex,
        core_even: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        if !neon_aos_on() {
            return false;
        }
        debug_assert!(
            q >= 4 && q.is_multiple_of(4) && from <= to && to <= q && from.is_multiple_of(2) && to.is_multiple_of(2) && (!ZP || !inv)
        );
        let (x, r, w, s) = (x as *mut f64, top_rad2 as *const f64, core_even.add(q - 4) as *const f64, 2 * q);
        let mut o = 2 * from;
        let end = 2 * to;
        while o < end {
            if !inv {
                neon_top8_fwd::<ZP>(x.add(o), r.add(o), w.add(o), s);
            } else {
                neon_top8_inv(x.add(o), r.add(o), w.add(o), s);
            }
            o += 2;
        }
        true
    }
    // `transform::pass_3/5/7`, one complex per register (`neon_bfly3/5/7`: `odd_bfly` and
    // `bfly7_core` op for op, so bit-identical), two columns per iteration as the generic loop
    // takes per vector, prefetching as it does.
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_odd_fast<const R: usize, const ZP: bool>(
        buf: *mut Complex,
        total: usize,
        len: usize,
        leg: usize,
        tw: *const Complex,
        whole: usize,
        inv: bool,
        prefetch: Option<usize>,
    ) -> bool {
        if !neon_aos_on() {
            return false;
        }
        debug_assert!(whole.is_multiple_of(2) && whole <= leg && (!ZP || (!inv && total == len)));
        let mut block = 0;
        while block < total {
            let base = buf.add(block);
            let mut j = 0;
            while j < whole {
                if let Some(pa) = prefetch {
                    neon_ask_legs::<R>(base, tw, leg, j + pa);
                }
                let (p, w) = (base.add(j) as *mut f64, tw.add(j) as *const f64);
                if !inv {
                    neon_odd_step::<R, false, ZP>(p, w, 2 * leg);
                    neon_odd_step::<R, false, ZP>(p.add(2), w.add(2), 2 * leg);
                } else {
                    neon_odd_step::<R, true, false>(p, w, 2 * leg);
                    neon_odd_step::<R, true, false>(p.add(2), w.add(2), 2 * leg);
                }
                j += 2;
            }
            if ZP {
                break;
            }
            block += len;
        }
        true
    }
    // `product::recombine_range`'s plain pairs of a product, one complex per register
    // (`neon_recombine`): the mirror slot `m - k` is one `LD1`/`ST1` instead of a reversing pair of
    // loads and transposes. Measured on the M1: products 1% faster; squares, whose `csqr` takes five
    // ops a complex this way against two in the generic loop, 1.5-2.5% slower, so they keep it.
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn recombine_fast<const SQR: bool, const TW: bool>(
        dst: *mut Complex,
        za: *const Complex,
        zb: *const Complex,
        tw: *const Complex,
        (fwd_off, rev_off, tw_off): (usize, usize, usize),
        len: usize,
        block_tw: Complex,
    ) -> bool {
        use core::arch::aarch64::*;
        if SQR || !neon_aos_on() {
            return false;
        }
        let (za_f, za_r) = (za.add(fwd_off) as *const f64, za.add(rev_off) as *const f64);
        let (zb_f, zb_r) = (zb.add(fwd_off) as *const f64, zb.add(rev_off) as *const f64);
        let (dst_f, dst_r) = (dst.add(fwd_off) as *mut f64, dst.add(rev_off) as *mut f64);
        let (tw_p, bt) = (tw.add(tw_off) as *const f64, neon_pair(block_tw.re, block_tw.im));
        let mut o = 0;
        while o < 2 * len {
            let mut w = vld1q_f64(tw_p.add(o));
            if TW {
                w = neon_cmul::<false>(w, bt);
            }
            let za_pair = (vld1q_f64(za_f.add(o)), vld1q_f64(za_r.sub(o)));
            let zb_pair = (vld1q_f64(zb_f.add(o)), vld1q_f64(zb_r.sub(o)));
            let (at_k, at_mk) = neon_recombine(za_pair, zb_pair, w);
            vst1q_f64(dst_f.add(o), at_k);
            vst1q_f64(dst_r.sub(o), at_mk);
            o += 2;
        }
        true
    }
    // `convolution::pointwise_run`'s products, one complex per register (`neon_cmul`, then the
    // scale): bit-identical to the generic loop.
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    unsafe fn cmul_scale_fast(a: *mut Complex, b: *const Complex, len: usize, scale: f64) -> bool {
        use core::arch::aarch64::*;
        if !neon_aos_on() {
            return false;
        }
        let (a, b, s) = (a as *mut f64, b as *const f64, vdupq_n_f64(scale));
        let mut o = 0;
        while o < 2 * len {
            vst1q_f64(a.add(o), vmulq_f64(neon_cmul::<false>(vld1q_f64(a.add(o)), vld1q_f64(b.add(o))), s));
            o += 2;
        }
        true
    }
    // `transform::pass_9`, one complex per register: the nine points of a column in registers, each
    // through `neon_bfly3` as the generic loop runs `odd_bfly` (bit-identical).
    #[cfg(target_feature = "fcma")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_9_fast<const ZP: bool>(
        buf: *mut Complex,
        total: usize,
        len: usize,
        leg: usize,
        tw: *const Complex,
        tw_in: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        if !neon_aos_on() {
            return false;
        }
        let h = leg / 3;
        debug_assert!(
            h * 3 == leg && h.is_multiple_of(2) && from <= to && to <= h && from.is_multiple_of(2) && to.is_multiple_of(2)
                && (!ZP || (!inv && total == len))
        );
        let mut block = 0;
        while block < total {
            let base = buf.add(block);
            let mut j = from;
            while j < to {
                let (p, w, w_in) = (base.add(j) as *mut f64, tw.add(j) as *const f64, tw_in.add(j) as *const f64);
                if !inv {
                    neon_pass9_step::<false, ZP>(p, w, w_in, 2 * h);
                } else {
                    neon_pass9_step::<true, false>(p, w, w_in, 2 * h);
                }
                j += 1;
            }
            if ZP {
                break;
            }
            block += len;
        }
        true
    }
    // Fused radix-16 leaf: `pass_4(q=4)` + 4-point butterflies over each 16-point block, one complex
    // `(re, im)` per register. Same op graph as `double_layer(q=4)` + `narrow_radix4` up to product
    // fusion (`bound.rs` models a FMA as a rounded product then a rounded sum): `bfly4_core` adds,
    // with `x ± i y` as `fma(x, swap(y), ±1)`, exact like the add it replaces; `cmul`/`cmul_conj`
    // as `fma(z, (c, c), fl(swap(z) * (∓s, ±s)))`; the compile-time `ROOT16` roots of `leaf_16_fast`
    // on AVX2. The `j = 0` twiddles are exactly `1` and skipped (`z * 1 = z`).
    #[inline(always)]
    unsafe fn leaf_16_fast(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::aarch64::*;
        debug_assert!(n.is_multiple_of(16));
        let rot = vld1q_f64(if !inv { NEON_ROT_FWD.as_ptr() } else { NEON_ROT_INV.as_ptr() });
        // `w = w16^(k j)` for `j = 1..4`, `k = 1..4`, as `(c, c)` and `(-s, s)` (forward) or `(s, -s)`.
        let mut wc = [vdupq_n_f64(0.0); 9];
        let mut ws = [vdupq_n_f64(0.0); 9];
        let mut t = 0;
        while t < 9 {
            let w = NEON_LEAF16_ROOTS[t];
            wc[t] = vdupq_n_f64(w.re);
            let s = vld1q_f64([-w.im, w.im].as_ptr());
            ws[t] = if !inv { s } else { vnegq_f64(s) };
            t += 1;
        }
        // `z * w` (forward) or `z * conj(w)` (backward).
        #[inline(always)]
        unsafe fn tw(z: float64x2_t, c: float64x2_t, s: float64x2_t) -> float64x2_t {
            vfmaq_f64(vmulq_f64(vextq_f64::<1>(z, z), s), z, c)
        }
        // Forward `bfly4_core`: `(x0 + x2) ± (x1 + x3)`, `(x0 - x2) ± (-i)(x1 - x3)`.
        #[inline(always)]
        unsafe fn fwd4(
            x0: float64x2_t,
            x1: float64x2_t,
            x2: float64x2_t,
            x3: float64x2_t,
            rot: float64x2_t,
        ) -> (float64x2_t, float64x2_t, float64x2_t, float64x2_t) {
            let (t0, t2) = (vaddq_f64(x0, x2), vsubq_f64(x0, x2));
            let (t1, d) = (vaddq_f64(x1, x3), vsubq_f64(x1, x3));
            let ds = vextq_f64::<1>(d, d);
            (vaddq_f64(t0, t1), vsubq_f64(t0, t1), vfmaq_f64(t2, ds, rot), vfmsq_f64(t2, ds, rot))
        }
        // Backward `bfly4_core`: `(x0 ± x1) ± (x2 + x3)`, `(x0 - x1) ± i (x2 - x3)`.
        #[inline(always)]
        unsafe fn inv4(
            x0: float64x2_t,
            x1: float64x2_t,
            x2: float64x2_t,
            x3: float64x2_t,
            rot: float64x2_t,
        ) -> (float64x2_t, float64x2_t, float64x2_t, float64x2_t) {
            let (t0, t1) = (vaddq_f64(x0, x1), vsubq_f64(x0, x1));
            let (t2, d) = (vaddq_f64(x2, x3), vsubq_f64(x2, x3));
            let ds = vextq_f64::<1>(d, d);
            (vaddq_f64(t0, t2), vfmaq_f64(t1, ds, rot), vsubq_f64(t0, t2), vfmsq_f64(t1, ds, rot))
        }
        let mut p = x as *mut f64;
        let end = p.add(2 * n);
        while p < end {
            let mut v = [vdupq_n_f64(0.0); 16];
            let mut k = 0;
            while k < 16 {
                v[k] = vld1q_f64(p.add(2 * k));
                k += 1;
            }
            if !inv {
                let mut j = 0;
                while j < 4 {
                    let (y0, y1, y2, y3) = fwd4(v[j], v[4 + j], v[8 + j], v[12 + j], rot);
                    v[j] = y0;
                    if j == 0 {
                        (v[4], v[8], v[12]) = (y1, y2, y3);
                    } else {
                        let b = 3 * (j - 1);
                        v[4 + j] = tw(y1, wc[b + 1], ws[b + 1]);
                        v[8 + j] = tw(y2, wc[b], ws[b]);
                        v[12 + j] = tw(y3, wc[b + 2], ws[b + 2]);
                    }
                    j += 1;
                }
                let mut a = 0;
                while a < 16 {
                    let (y0, y1, y2, y3) = fwd4(v[a], v[a + 1], v[a + 2], v[a + 3], rot);
                    vst1q_f64(p.add(2 * a), y0);
                    vst1q_f64(p.add(2 * a + 2), y1);
                    vst1q_f64(p.add(2 * a + 4), y2);
                    vst1q_f64(p.add(2 * a + 6), y3);
                    a += 4;
                }
            } else {
                let mut a = 0;
                while a < 16 {
                    (v[a], v[a + 1], v[a + 2], v[a + 3]) = inv4(v[a], v[a + 1], v[a + 2], v[a + 3], rot);
                    a += 4;
                }
                let mut j = 0;
                while j < 4 {
                    let (x1, x2, x3) = if j == 0 {
                        (v[4], v[8], v[12])
                    } else {
                        let b = 3 * (j - 1);
                        (tw(v[4 + j], wc[b + 1], ws[b + 1]), tw(v[8 + j], wc[b], ws[b]), tw(v[12 + j], wc[b + 2], ws[b + 2]))
                    };
                    let (y0, y1, y2, y3) = inv4(v[j], x1, x2, x3, rot);
                    vst1q_f64(p.add(2 * j), y0);
                    vst1q_f64(p.add(2 * j + 8), y1);
                    vst1q_f64(p.add(2 * j + 16), y2);
                    vst1q_f64(p.add(2 * j + 24), y3);
                    j += 1;
                }
            }
            p = p.add(32);
        }
        true
    }
}

// One complex `z = (zr, zi)` times a twiddle `w = (wr, wi)` per register, rounded as `cmul`
// (forward: `fl(zr wr) - zi wi`, `fl(zr wi) + zi wr`) or `cmul_conj` (`INV`: `fl(zr wr) + zi wi`,
// `fl(zi wr) - zr wi`), each `±` one fused multiply-add: `FMUL` by element rounds the two first
// products, then `FCMLA` (#90 forward, #270 backward) adds the two others, fused.
//
// The `FCMLA` blocks (here and `neon_cmadd`) declare `pure, nomem, nostack` but not
// `preserves_flags`: an `FCMLA` sets `FPSR`'s cumulative exception bits (`IXC` on nearly every
// call), and on AArch64 `preserves_flags` promises `FPSR` is restored as well as `NZCV`. Without
// it the compiler treats both as clobbered. `pure, nomem` still hold: the result depends only on
// the register inputs (default rounding mode, as every Rust float op assumes), no memory is read
// or written, and a sticky `FPSR` bit is not a side effect Rust observes (Rust assumes the default
// floating-point environment and never reads the exception flags); `nostack`: no stack use. Rule
// for every asm block in this crate: one that writes `FPSR` must not claim `preserves_flags`.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_cmul<const INV: bool>(
    z: core::arch::aarch64::float64x2_t,
    w: core::arch::aarch64::float64x2_t,
) -> core::arch::aarch64::float64x2_t {
    use core::arch::aarch64::vmulq_laneq_f64;
    use core::arch::asm;
    if !INV {
        // `p = (wr zr, wi zr)`; `#90`: `p.re += zi (-wi)`, `p.im += zi wr`.
        let mut p = vmulq_laneq_f64::<0>(w, z);
        asm!("fcmla {p:v}.2d, {z:v}.2d, {w:v}.2d, #90", p = inout(vreg) p, z = in(vreg) z, w = in(vreg) w,
             options(pure, nomem, nostack));
        p
    } else {
        // `p = (zr wr, zi wr)`; `#270`: `p.re += wi zi`, `p.im += wi (-zr)`.
        let mut p = vmulq_laneq_f64::<0>(z, w);
        asm!("fcmla {p:v}.2d, {w:v}.2d, {z:v}.2d, #270", p = inout(vreg) p, z = in(vreg) z, w = in(vreg) w,
             options(pure, nomem, nostack));
        p
    }
}

// `x + rot * swap(d)` is `x - i d` (forward) or `x + i d` (backward) for `d = (re, im)`.
#[cfg(target_arch = "aarch64")]
const NEON_ROT_FWD: [f64; 2] = [1.0, -1.0];
#[cfg(target_arch = "aarch64")]
const NEON_ROT_INV: [f64; 2] = [-1.0, 1.0];

// `w16^(k j)` at `3 (j - 1) + (k - 1)` for `j, k = 1..4` (`w16^m = -w16^(m - 8)` past `ROOT16`).
#[cfg(target_arch = "aarch64")]
const NEON_LEAF16_ROOTS: [Complex; 9] = {
    use super::transform::ROOT16;
    let mut out = [Complex::ZERO; 9];
    let mut t = 0;
    while t < 9 {
        let m = (t / 3 + 1) * (t % 3 + 1);
        out[t] = if m < 8 { ROOT16[m] } else { Complex::new(-ROOT16[m - 8].re, -ROOT16[m - 8].im) };
        t += 1;
    }
    out
};

// --- NEON kernels with one complex `(re, im)` per register (`fcma`) ---
//
// Each is the generic SoA loop's op graph moved to `LD1`/`ST1` registers holding one complex: a
// lane-wise op on the `re` and `im` vectors is the same op on both lanes of one register; `cmul` /
// `cmul_conj` are `neon_cmul` (the same two roundings); `x ± i y` is `fma(x, swap(y), (∓1, ±1))`
// (an exact product, then one rounding like the add it replaces) and `±(s y)` with the `i` swap is
// `swap(y) * (∓s, ±s)` (one rounding, the generic `fl(s y)` negated: `fl(-a) = -fl(a)` in round to
// nearest). So every output bit matches the generic loop
// (`test_neon_aos_kernels_match_generic_bit_for_bit`), and `bound.rs` charges them as it.

#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
type F64x2 = core::arch::aarch64::float64x2_t;

// Test-only: run the generic loops instead of the NEON kernels below on this thread.
#[cfg(all(test, feature = "std", target_arch = "aarch64"))]
std::thread_local! {
    static NEON_AOS_OFF: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(test, feature = "std", target_arch = "aarch64"))]
pub(crate) fn force_neon_generic(off: bool) {
    NEON_AOS_OFF.with(|c| c.set(off));
}

#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
fn neon_aos_on() -> bool {
    #[cfg(all(test, feature = "std"))]
    if NEON_AOS_OFF.with(|c| c.get()) {
        return false;
    }
    true
}

// `(z.im, z.re)`.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_swap(z: F64x2) -> F64x2 {
    core::arch::aarch64::vextq_f64::<1>(z, z)
}

// `(a, b)` as two lanes.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_pair(a: f64, b: f64) -> F64x2 {
    core::arch::aarch64::vld1q_f64([a, b].as_ptr())
}

// `transform::single_layer` / `pair_run`'s step on the points at `(sa, sb) -> (da, db)` with
// twiddle `w`: forward `dif2` (`ZP`: `db = sa * w`, `da = sa` when out-of-place), backward `dit2`.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_radix2_io<const IN_PLACE: bool, const ZP: bool>(
    sa: *const f64,
    sb: *const f64,
    da: *mut f64,
    db: *mut f64,
    w: *const f64,
    inv: bool,
) {
    use core::arch::aarch64::*;
    let (x, w) = (vld1q_f64(sa), vld1q_f64(w));
    if ZP {
        if !IN_PLACE {
            vst1q_f64(da, x);
        }
        vst1q_f64(db, neon_cmul::<false>(x, w));
        return;
    }
    let y = vld1q_f64(sb);
    if !inv {
        vst1q_f64(da, vaddq_f64(x, y));
        vst1q_f64(db, neon_cmul::<false>(vsubq_f64(x, y), w));
    } else {
        let yw = neon_cmul::<true>(y, w);
        vst1q_f64(da, vaddq_f64(x, yw));
        vst1q_f64(db, vsubq_f64(x, yw));
    }
}

// Forward `bfly4` (`bfly4_core`, then `w2`, `w1`, `w3`) of `x`, stored at `p`, `p + s`, ...
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_fwd4_store(x: [F64x2; 4], p: *mut f64, s: usize, (w1, w2, w3): (F64x2, F64x2, F64x2)) {
    use core::arch::aarch64::*;
    let rot = vld1q_f64(NEON_ROT_FWD.as_ptr());
    let (t0, t2) = (vaddq_f64(x[0], x[2]), vsubq_f64(x[0], x[2]));
    let (t1, e) = (vaddq_f64(x[1], x[3]), vsubq_f64(x[1], x[3]));
    let es = neon_swap(e);
    vst1q_f64(p, vaddq_f64(t0, t1));
    vst1q_f64(p.add(s), neon_cmul::<false>(vsubq_f64(t0, t1), w2));
    vst1q_f64(p.add(2 * s), neon_cmul::<false>(vfmaq_f64(t2, es, rot), w1));
    vst1q_f64(p.add(3 * s), neon_cmul::<false>(vfmsq_f64(t2, es, rot), w3));
}

// Backward `bfly4` (`w2`, `w1`, `w3` conjugate twiddles, then `bfly4_core`) of the points at `p`,
// `p + s`, ...
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_inv4_load(p: *const f64, s: usize, (w1, w2, w3): (F64x2, F64x2, F64x2)) -> [F64x2; 4] {
    use core::arch::aarch64::*;
    let rot = vld1q_f64(NEON_ROT_INV.as_ptr());
    let x0 = vld1q_f64(p);
    let a1 = neon_cmul::<true>(vld1q_f64(p.add(s)), w2);
    let a2 = neon_cmul::<true>(vld1q_f64(p.add(2 * s)), w1);
    let a3 = neon_cmul::<true>(vld1q_f64(p.add(3 * s)), w3);
    let (t0, t1) = (vaddq_f64(x0, a1), vsubq_f64(x0, a1));
    let (t2, e) = (vaddq_f64(a2, a3), vsubq_f64(a2, a3));
    let es = neon_swap(e);
    [vaddq_f64(t0, t2), vfmaq_f64(t1, es, rot), vsubq_f64(t0, t2), vfmsq_f64(t1, es, rot)]
}

// One column of the forward `top_pass_8` at `p` (eight points `s` apart, radix-2 twiddles at `r`,
// `s` apart, radix-4 twiddles at `w`, `s` apart): `dif2` on `(p_k, p_(k + 4))`, then `bfly4` on
// each half (`ZP`: `p_(k + 4) == 0` is unread and `(p_k, p_k r_k)` go to the `bfly4`s).
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_top8_fwd<const ZP: bool>(p: *mut f64, r: *const f64, w: *const f64, s: usize) {
    use core::arch::aarch64::*;
    let ws = (vld1q_f64(w), vld1q_f64(w.add(s)), vld1q_f64(w.add(2 * s)));
    let (mut lo, mut hi) = ([vdupq_n_f64(0.0); 4], [vdupq_n_f64(0.0); 4]);
    let mut k = 0;
    while k < 4 {
        let (a, rk) = (vld1q_f64(p.add(k * s)), vld1q_f64(r.add(k * s)));
        if ZP {
            (lo[k], hi[k]) = (a, neon_cmul::<false>(a, rk));
        } else {
            let b = vld1q_f64(p.add((k + 4) * s));
            (lo[k], hi[k]) = (vaddq_f64(a, b), neon_cmul::<false>(vsubq_f64(a, b), rk));
        }
        k += 1;
    }
    neon_fwd4_store(lo, p, s, ws);
    neon_fwd4_store(hi, p.add(4 * s), s, ws);
}

// One column of the backward `top_pass_8`: `bfly4` on each half, then `dit2` on `(p_k, p_(k + 4))`.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_top8_inv(p: *mut f64, r: *const f64, w: *const f64, s: usize) {
    use core::arch::aarch64::*;
    let ws = (vld1q_f64(w), vld1q_f64(w.add(s)), vld1q_f64(w.add(2 * s)));
    let lo = neon_inv4_load(p, s, ws);
    let hi = neon_inv4_load(p.add(4 * s), s, ws);
    let mut k = 0;
    while k < 4 {
        let b = neon_cmul::<true>(hi[k], vld1q_f64(r.add(k * s)));
        vst1q_f64(p.add(k * s), vaddq_f64(lo[k], b));
        vst1q_f64(p.add((k + 4) * s), vsubq_f64(lo[k], b));
        k += 1;
    }
}

// `cmadd(c, a, b)`: `fma(ar, br, fl(cr - ai bi))`, `fma(ar, bi, fl(ci + ai br))`, as `FCMLA` #90
// then #0. Options as `neon_cmul`'s (no `preserves_flags`: `FCMLA` writes `FPSR`).
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_cmadd(c: F64x2, a: F64x2, b: F64x2) -> F64x2 {
    let mut d = c;
    core::arch::asm!(
        "fcmla {d:v}.2d, {a:v}.2d, {b:v}.2d, #90",
        "fcmla {d:v}.2d, {a:v}.2d, {b:v}.2d, #0",
        d = inout(vreg) d, a = in(vreg) a, b = in(vreg) b,
        options(pure, nomem, nostack)
    );
    d
}

// `product::recombine_halves` (a product, not a square) then `mirror_pair` on one complex per
// register: `za[k], za[m - k]` and `zb`'s with root `w` -> `4 Zc` at `k` and at `m - k`.
// `conj(z) + y` is `fma(z, (1, -1), y)` (exact product, one rounding like the add it replaces) and
// `i z` is `swap(z) * (-1, 1)` (exact, like the negation it replaces).
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_recombine((zak, zam): (F64x2, F64x2), (zbk, zbm): (F64x2, F64x2), w: F64x2) -> (F64x2, F64x2) {
    use core::arch::aarch64::*;
    let conj = vld1q_f64(NEON_ROT_FWD.as_ptr());
    // `e = (k.re + m.re, k.im - m.im)`, `o = (k.im + m.im, m.re - k.re)`.
    let ea = vfmaq_f64(zak, zam, conj);
    let oa = vfmaq_f64(neon_swap(zam), neon_swap(zak), conj);
    let eb = vfmaq_f64(zbk, zbm, conj);
    let ob = vfmaq_f64(neon_swap(zbm), neon_swap(zbk), conj);
    let ec = neon_cmadd(neon_cmul::<false>(ea, eb), neon_cmul::<false>(oa, ob), w);
    let oc = neon_cmadd(neon_cmul::<false>(ea, ob), oa, eb);
    // `mirror_pair`: `(ec.re - oc.im, ec.im + oc.re)`, `(oc.im + ec.re, oc.re - ec.im)`.
    let os = neon_swap(oc);
    (vfmaq_f64(ec, os, vld1q_f64(NEON_ROT_INV.as_ptr())), vfmaq_f64(os, ec, conj))
}

// `transform::odd_bfly::<3>`: backward, conjugate twiddles then `bfly3_core`; forward, the core
// then twiddles. `ZP` (forward): `x[2] == 0`, unread.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_bfly3<const INV: bool, const ZP: bool>(x: [F64x2; 3], w1: F64x2, w2: F64x2) -> [F64x2; 3] {
    use super::transform::R3_S1;
    use core::arch::aarch64::*;
    let s1 = if INV { R3_S1 } else { -R3_S1 };
    let (t1, t2) = if ZP {
        (x[1], x[1])
    } else {
        let (x1, x2) = if INV { (neon_cmul::<true>(x[1], w1), neon_cmul::<true>(x[2], w2)) } else { (x[1], x[2]) };
        (vaddq_f64(x1, x2), vsubq_f64(x1, x2))
    };
    let y0 = vaddq_f64(x[0], t1);
    let m1 = vfmsq_f64(x[0], t1, vdupq_n_f64(0.5));
    // `(-(s1 t2.im), s1 t2.re)`.
    let m2 = vmulq_f64(neon_swap(t2), neon_pair(-s1, s1));
    let (y1, y2) = (vaddq_f64(m1, m2), vsubq_f64(m1, m2));
    if INV {
        [y0, y1, y2]
    } else {
        [y0, neon_cmul::<false>(y1, w1), neon_cmul::<false>(y2, w2)]
    }
}

// `transform::odd_bfly::<5>` (`bfly5_core`). `ZP` (forward): `x[3] == x[4] == 0`, unread.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_bfly5<const INV: bool, const ZP: bool>(x: [F64x2; 5], w: [F64x2; 4]) -> [F64x2; 5] {
    use super::transform::{R5_C2, R5_S1, R5_S2};
    use core::arch::aarch64::*;
    let (s1, s2) = if INV { (R5_S1, R5_S2) } else { (-R5_S1, -R5_S2) };
    let (s1, s2) = (vdupq_n_f64(s1), vdupq_n_f64(s2));
    let (t1, t2, t3, t4) = if ZP {
        (x[1], x[2], x[1], x[2])
    } else {
        let mut y = [x[1], x[2], x[3], x[4]];
        if INV {
            let mut k = 0;
            while k < 4 {
                y[k] = neon_cmul::<true>(y[k], w[k]);
                k += 1;
            }
        }
        (vaddq_f64(y[0], y[3]), vaddq_f64(y[1], y[2]), vsubq_f64(y[0], y[3]), vsubq_f64(y[1], y[2]))
    };
    let t5 = vaddq_f64(t1, t2);
    let y0 = vaddq_f64(x[0], t5);
    let m1 = vfmsq_f64(x[0], t5, vdupq_n_f64(0.25));
    let m2 = vmulq_f64(vsubq_f64(t1, t2), vdupq_n_f64(R5_C2));
    let (a1, a2) = (vaddq_f64(m1, m2), vsubq_f64(m1, m2));
    let b1 = neon_swap(vfmaq_f64(vmulq_f64(s1, t3), s2, t4));
    let b2 = neon_swap(vfmsq_f64(vmulq_f64(s2, t3), s1, t4));
    let ri = vld1q_f64(NEON_ROT_INV.as_ptr());
    let y = [y0, vfmaq_f64(a1, b1, ri), vfmaq_f64(a2, b2, ri), vfmsq_f64(a2, b2, ri), vfmsq_f64(a1, b1, ri)];
    if INV {
        return y;
    }
    [y[0], neon_cmul::<false>(y[1], w[0]), neon_cmul::<false>(y[2], w[1]), neon_cmul::<false>(y[3], w[2]), neon_cmul::<false>(y[4], w[3])]
}

// `transform::pass_7`'s butterfly (`bfly7_core`). `ZP` (forward): `x[4..7] == 0`, unread.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_bfly7<const INV: bool, const ZP: bool>(x: [F64x2; 7], w: [F64x2; 6]) -> [F64x2; 7] {
    use super::transform::{R7_C1, R7_C2, R7_C3, R7_S1, R7_S2, R7_S3};
    use core::arch::aarch64::*;
    let (c1, c2, c3) = (vdupq_n_f64(R7_C1), vdupq_n_f64(R7_C2), vdupq_n_f64(R7_C3));
    let (s1, s2, s3) = if INV { (R7_S1, R7_S2, R7_S3) } else { (-R7_S1, -R7_S2, -R7_S3) };
    let (s1, s2, s3) = (vdupq_n_f64(s1), vdupq_n_f64(s2), vdupq_n_f64(s3));
    let ((u1, u2, u3), (v1, v2, v3)) = if ZP {
        ((x[1], x[2], x[3]), (x[1], x[2], x[3]))
    } else {
        let mut y = [x[1], x[2], x[3], x[4], x[5], x[6]];
        if INV {
            let mut k = 0;
            while k < 6 {
                y[k] = neon_cmul::<true>(y[k], w[k]);
                k += 1;
            }
        }
        (
            (vaddq_f64(y[0], y[5]), vaddq_f64(y[1], y[4]), vaddq_f64(y[2], y[3])),
            (vsubq_f64(y[0], y[5]), vsubq_f64(y[1], y[4]), vsubq_f64(y[2], y[3])),
        )
    };
    let x0 = x[0];
    let y0 = vaddq_f64(vaddq_f64(x0, u1), vaddq_f64(u2, u3));
    let r1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(x0, c1, u1), c2, u2), c3, u3);
    let r2 = vfmaq_f64(vfmaq_f64(vfmaq_f64(x0, c2, u1), c3, u2), c1, u3);
    let r3 = vfmaq_f64(vfmaq_f64(vfmaq_f64(x0, c3, u1), c1, u2), c2, u3);
    let q1 = neon_swap(vfmaq_f64(vfmaq_f64(vmulq_f64(s1, v1), s2, v2), s3, v3));
    let q2 = neon_swap(vfmsq_f64(vfmsq_f64(vmulq_f64(s2, v1), s3, v2), s1, v3));
    let q3 = neon_swap(vfmaq_f64(vfmsq_f64(vmulq_f64(s3, v1), s1, v2), s2, v3));
    let ri = vld1q_f64(NEON_ROT_INV.as_ptr());
    let y = [
        y0,
        vfmaq_f64(r1, q1, ri),
        vfmaq_f64(r2, q2, ri),
        vfmaq_f64(r3, q3, ri),
        vfmsq_f64(r3, q3, ri),
        vfmsq_f64(r2, q2, ri),
        vfmsq_f64(r1, q1, ri),
    ];
    if INV {
        return y;
    }
    let mut out = y;
    let mut k = 1;
    while k < 7 {
        out[k] = neon_cmul::<false>(y[k], w[k - 1]);
        k += 1;
    }
    out
}

// One radix-`R` outer butterfly on the `R` legs (`s` f64 apart) at `p`, its twiddle `k` at
// `w + (k - 1) s`. `ZP` (forward): legs past `R / 2` are zero and unread.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_odd_step<const R: usize, const INV: bool, const ZP: bool>(p: *mut f64, w: *const f64, s: usize) {
    match R {
        3 => {
            let t = neon_twiddles::<2>(w, s);
            neon_store_legs(p, s, neon_bfly3::<INV, ZP>(neon_legs::<3, ZP>(p, s), t[0], t[1]));
        }
        5 => neon_store_legs(p, s, neon_bfly5::<INV, ZP>(neon_legs::<5, ZP>(p, s), neon_twiddles::<4>(w, s))),
        7 => neon_store_legs(p, s, neon_bfly7::<INV, ZP>(neon_legs::<7, ZP>(p, s), neon_twiddles::<6>(w, s))),
        _ => unreachable!(),
    }
}

// The `R` legs `s` f64 apart at `p` (`ZP`: legs past `R / 2` are zero, unread).
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_legs<const R: usize, const ZP: bool>(p: *const f64, s: usize) -> [F64x2; R] {
    use core::arch::aarch64::*;
    let mut x = [vdupq_n_f64(0.0); R];
    let mut k = 0;
    while k < R {
        if !ZP || k <= R / 2 {
            x[k] = vld1q_f64(p.add(k * s));
        }
        k += 1;
    }
    x
}

// The first `M` twiddles, `s` f64 apart at `w`.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_twiddles<const M: usize>(w: *const f64, s: usize) -> [F64x2; M] {
    use core::arch::aarch64::*;
    let mut t = [vdupq_n_f64(0.0); M];
    let mut k = 0;
    while k < M {
        t[k] = vld1q_f64(w.add(k * s));
        k += 1;
    }
    t
}

#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_store_legs<const R: usize>(p: *mut f64, s: usize, y: [F64x2; R]) {
    let mut k = 0;
    while k < R {
        core::arch::aarch64::vst1q_f64(p.add(k * s), y[k]);
        k += 1;
    }
}

// `transform::ask_legs` for a radix-`R` pass.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
fn neon_ask_legs<const R: usize>(buf: *mut Complex, tw: *const Complex, leg: usize, at: usize) {
    let mut i = 0;
    while i < R {
        ahead(buf.wrapping_add(i * leg + at));
        if i + 1 < R {
            ahead(tw.wrapping_add(i * leg + at));
        }
        i += 1;
    }
}

// One column of `transform::pass_9` at `p`: `x[b][a]` at `p + b * 3 s + a * s` (`s = 2 h`), the
// outer stage's twiddles for column `a` at `w + a s` (legs `3 s` apart), the inner stage's at
// `w_in` (legs `s` apart). Backward: the rows, then the columns; forward: the reverse. `ZP`
// (forward): row 2 is zero and unread.
#[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
#[inline(always)]
unsafe fn neon_pass9_step<const INV: bool, const ZP: bool>(p: *mut f64, w: *const f64, w_in: *const f64, s: usize) {
    use core::arch::aarch64::*;
    let leg = 3 * s;
    let mut x = [[vdupq_n_f64(0.0); 3]; 3];
    let mut b = 0;
    while b < 3 {
        if !ZP || b < 2 {
            let mut a = 0;
            while a < 3 {
                x[b][a] = vld1q_f64(p.add(b * leg + a * s));
                a += 1;
            }
        }
        b += 1;
    }
    let (wi1, wi2) = (vld1q_f64(w_in), vld1q_f64(w_in.add(s)));
    if INV {
        let mut b = 0;
        while b < 3 {
            x[b] = neon_bfly3::<true, false>(x[b], wi1, wi2);
            b += 1;
        }
    }
    let mut a = 0;
    while a < 3 {
        let wa = w.add(a * s);
        let y = neon_bfly3::<INV, ZP>([x[0][a], x[1][a], x[2][a]], vld1q_f64(wa), vld1q_f64(wa.add(leg)));
        (x[0][a], x[1][a], x[2][a]) = (y[0], y[1], y[2]);
        a += 1;
    }
    if !INV {
        let mut b = 0;
        while b < 3 {
            x[b] = neon_bfly3::<false, false>(x[b], wi1, wi2);
            b += 1;
        }
    }
    let mut b = 0;
    while b < 3 {
        let mut a = 0;
        while a < 3 {
            vst1q_f64(p.add(b * leg + a * s), x[b][a]);
            a += 1;
        }
        b += 1;
    }
}

// --- WebAssembly simd128 backend (2 f64 lanes) ---

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[derive(Clone, Copy)]
pub(crate) struct Wasm(core::arch::wasm32::v128);

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Lanes for Wasm {
    const N: usize = 2;
    #[inline(always)]
    fn splat(x: f64) -> Self {
        Wasm(core::arch::wasm32::f64x2_splat(x))
    }
    #[inline(always)]
    unsafe fn load(src: *const f64) -> Self {
        Wasm(core::arch::wasm32::v128_load(src as *const _))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut f64) {
        core::arch::wasm32::v128_store(dst as *mut _, self.0)
    }
    #[inline(always)]
    unsafe fn load_complex(src: *const Complex) -> (Self, Self) {
        use core::arch::wasm32::*;
        let p = src as *const v128;
        let (a, b) = (v128_load(p), v128_load(p.add(1)));
        (Wasm(i64x2_shuffle::<0, 2>(a, b)), Wasm(i64x2_shuffle::<1, 3>(a, b)))
    }
    #[inline(always)]
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::wasm32::*;
        let p = dst as *mut v128;
        v128_store(p, i64x2_shuffle::<0, 2>(re.0, im.0));
        v128_store(p.add(1), i64x2_shuffle::<1, 3>(re.0, im.0));
    }
    #[inline(always)]
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self) {
        use core::arch::wasm32::*;
        let p = src as *const v128;
        let (a, b) = (v128_load(p), v128_load(p.sub(1)));
        (Wasm(i64x2_shuffle::<0, 2>(a, b)), Wasm(i64x2_shuffle::<1, 3>(a, b)))
    }
    #[inline(always)]
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::wasm32::*;
        let p = dst as *mut v128;
        v128_store(p, i64x2_shuffle::<0, 2>(re.0, im.0));
        v128_store(p.sub(1), i64x2_shuffle::<1, 3>(re.0, im.0));
    }
    // Lanes are in memory order, as on NEON: shuffles of `re`, `im` and `-re`, four stores a lane.
    #[inline(always)]
    unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::wasm32::*;
        let p = dst as *mut v128;
        let nre = f64x2_neg(re.0);
        let (z0, z1) = (i64x2_shuffle::<0, 2>(re.0, im.0), i64x2_shuffle::<1, 3>(re.0, im.0));
        let (w0, w1) = (i64x2_shuffle::<0, 2>(im.0, nre), i64x2_shuffle::<1, 3>(im.0, nre));
        v128_store(p, z0);
        v128_store(p.add(1), f64x2_neg(z0));
        v128_store(p.add(2), w0);
        v128_store(p.add(3), f64x2_neg(w0));
        v128_store(p.add(4), z1);
        v128_store(p.add(5), f64x2_neg(z1));
        v128_store(p.add(6), w1);
        v128_store(p.add(7), f64x2_neg(w1));
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::f64x2_add(self.0, rhs.0))
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::f64x2_sub(self.0, rhs.0))
    }
    #[inline(always)]
    fn vmul(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::f64x2_mul(self.0, rhs.0))
    }
    #[inline(always)]
    fn vneg(self) -> Self {
        Wasm(core::arch::wasm32::f64x2_neg(self.0))
    }
    #[inline(always)]
    fn vabs(self) -> Self {
        Wasm(core::arch::wasm32::f64x2_abs(self.0))
    }
    // `pmax(a, b) = a < b ? b : a` keeps a NaN `self`; OR-ing the all-ones `rhs != rhs` mask (a
    // NaN pattern) carries a NaN `rhs`. `f64x2_max` propagates NaN too (by the spec), so both are
    // correct; the trade-off is the host. On x64 runtimes these three ops are three instructions while
    // `f64x2_max` lowers to a longer NaN/zero-fixing sequence; on arm64 runtimes `f64x2_max` is one
    // FMAX and this form costs a few more. The extra op is off the accumulator chain (only the OR is
    // on it), so the arm64 cost is small; x64 is the common wasm deployment host.
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        use core::arch::wasm32::*;
        Wasm(v128_or(f64x2_pmax(self.0, rhs.0), f64x2_ne(rhs.0, rhs.0)))
    }
    #[inline(always)]
    fn vround(self) -> Self {
        Wasm(core::arch::wasm32::f64x2_nearest(self.0))
    }
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::wasm32::*;
        match H {
            1 => (Wasm(i64x2_shuffle::<0, 2>(a.0, b.0)), Wasm(i64x2_shuffle::<1, 3>(a.0, b.0))),
            _ => unreachable!(),
        }
    }
    // `bfly4_core` on four contiguous points, one complex per register (`wasm_fwd4`/`wasm_inv4`).
    #[inline(always)]
    unsafe fn narrow_radix4(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::wasm32::*;
        debug_assert!(n.is_multiple_of(4));
        let sign = wasm_i_sign(inv);
        let mut p = x as *mut v128;
        let end = p.add(n);
        while p < end {
            let x = [v128_load(p), v128_load(p.add(1)), v128_load(p.add(2)), v128_load(p.add(3))];
            let y = if !inv { wasm_fwd4(x, sign) } else { wasm_inv4(x, sign) };
            wasm_store4(p, 1, y);
            p = p.add(4);
        }
        true
    }
    // Fused radix-16 leaf, one complex `(re, im)` per register: `double_layer(q = 4)` (its twiddles
    // the compile-time `WASM_LEAF16_ROOTS`, the `core_even` table's `q = 4` rows bit for bit) and
    // `narrow_radix4` over each 16-point block in one sweep, with the generic loops' op graph: simd128
    // has no FMA, so every product and sum rounds once there as here (`wasm_twiddle`), and the `j = 0`
    // twiddles (exactly 1) are applied as the generic loop applies them, so signed zeros come out the
    // same too, and NaN where it has NaN (`test_neon_aos_kernels_match_generic_bit_for_bit`,
    // `test_wasm_leaf_16_keeps_signed_zeros`).
    #[inline(always)]
    unsafe fn leaf_16_fast(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::wasm32::*;
        if !wasm_fast_on() {
            return false;
        }
        debug_assert!(n.is_multiple_of(16));
        let sign = wasm_i_sign(inv);
        // Rows `k = 1..3` (`w1`, `w2`, `w3`), column `j` at `4 (k - 1) + j`: `(wr, wr)`, and
        // `(-wi, wi)` forward or `(wi, -wi)` backward.
        let mut wc = [f64x2_splat(0.0); 12];
        let mut ws = [f64x2_splat(0.0); 12];
        let mut t = 0;
        while t < 12 {
            let w = WASM_LEAF16_ROOTS[t];
            wc[t] = f64x2_splat(w.re);
            ws[t] = if !inv { f64x2(-w.im, w.im) } else { f64x2(w.im, -w.im) };
            t += 1;
        }
        let mut p = x as *mut v128;
        let end = p.add(n);
        while p < end {
            let mut v = [f64x2_splat(0.0); 16];
            let mut k = 0;
            while k < 16 {
                v[k] = v128_load(p.add(k));
                k += 1;
            }
            if !inv {
                // `bfly4`: the core, then `y1 w2`, `y2 w1`, `y3 w3`; then `narrow_radix4`.
                let mut j = 0;
                while j < 4 {
                    let y = wasm_fwd4([v[j], v[4 + j], v[8 + j], v[12 + j]], sign);
                    v[j] = y[0];
                    v[4 + j] = wasm_twiddle(y[1], wc[4 + j], ws[4 + j]);
                    v[8 + j] = wasm_twiddle(y[2], wc[j], ws[j]);
                    v[12 + j] = wasm_twiddle(y[3], wc[8 + j], ws[8 + j]);
                    j += 1;
                }
                let mut a = 0;
                while a < 16 {
                    wasm_store4(p.add(a), 1, wasm_fwd4([v[a], v[a + 1], v[a + 2], v[a + 3]], sign));
                    a += 4;
                }
            } else {
                // `narrow_radix4`, then `bfly4`: `x1 conj(w2)`, `x2 conj(w1)`, `x3 conj(w3)`, the core.
                let mut a = 0;
                while a < 16 {
                    let y = wasm_inv4([v[a], v[a + 1], v[a + 2], v[a + 3]], sign);
                    (v[a], v[a + 1], v[a + 2], v[a + 3]) = (y[0], y[1], y[2], y[3]);
                    a += 4;
                }
                let mut j = 0;
                while j < 4 {
                    let x1 = wasm_twiddle(v[4 + j], wc[4 + j], ws[4 + j]);
                    let x2 = wasm_twiddle(v[8 + j], wc[j], ws[j]);
                    let x3 = wasm_twiddle(v[12 + j], wc[8 + j], ws[8 + j]);
                    wasm_store4(p.add(j), 4, wasm_inv4([v[j], x1, x2, x3], sign));
                    j += 1;
                }
            }
            p = p.add(16);
        }
        true
    }
    // 4 limbs per step, as NEON's: scale, magic-bias round to unsigned 52-bit digits, digit packing
    // (lanes = limbs `k`, `k + 1`) and carry, with `SCALE_DIST` / `SCALE_GUARD` kept in vectors.
    // simd128 has no FMA, so the scale and the bias round separately, as the generic loop's `fmadd` does here.
    #[inline(always)]
    unsafe fn scale_and_accumulate_4<const MODE: u8>(
        coefs: *const f64,
        out: *mut u64,
        n_limbs: usize,
        inv_s: f64,
        carry: &mut i64,
        metric: &mut f64,
    ) -> bool {
        use super::product::carry_limb;
        use core::arch::wasm32::*;
        debug_assert!(n_limbs.is_multiple_of(4));
        if !wasm_fast_on() {
            return false;
        }
        let inv = f64x2_splat(inv_s);
        let magic = f64x2_splat(ROUND_MAGIC);
        // Two limbs from 8 coefficients at `p`: `(lo, hi)` per lane, as `limb_value` of the digits.
        #[inline(always)]
        unsafe fn pair<const MODE: u8>(p: *const v128, inv: v128, magic: v128, dmax: &mut Wasm) -> (v128, v128) {
            let raw = [0, 1, 2, 3].map(|i| v128_load(p.add(i)));
            let s = raw.map(|r| f64x2_mul(r, inv));
            let v = s.map(|s| f64x2_add(s, magic));
            if MODE == SCALE_DIST {
                for i in 0..4 {
                    // `v - magic` is the rounded digit `n` exactly: `|s| < 2^51` (`ROUND_MAGIC`).
                    let d = Wasm(f64x2_abs(f64x2_sub(s[i], f64x2_sub(v[i], magic))));
                    *dmax = dmax.vmax(d);
                }
            } else if MODE == SCALE_GUARD {
                for r in raw {
                    *dmax = dmax.vmax(Wasm(f64x2_abs(r)));
                }
            }
            // `u_k = d_k + 2^51` (`d_k` the signed digit); lanes: limb `k`, limb `k + 1`.
            let mask52 = i64x2_splat((1i64 << 52) - 1);
            let r = v.map(|v| v128_and(v, mask52));
            let (u0, u1) = (i64x2_shuffle::<0, 2>(r[0], r[2]), i64x2_shuffle::<1, 3>(r[0], r[2]));
            let (u2, u3) = (i64x2_shuffle::<0, 2>(r[1], r[3]), i64x2_shuffle::<1, 3>(r[1], r[3]));
            // The bias of the packed `u_k` is `2^51 + ((1 << 3) + (1 << 19) + (1 << 35)) 2^64`.
            let low16 = |u: v128| i64x2_shl(v128_and(u, i64x2_splat(0xFFFF)), 16);
            let a = i64x2_add(u0, low16(u1));
            let b = i64x2_sub(i64x2_add(i64x2_add(u2, u64x2_shr(u1, 16)), low16(u3)), i64x2_splat(1 << 19));
            let b2 = i64x2_add(b, u64x2_shr(a, 32));
            let lo = v128_or(v128_and(a, i64x2_splat(0xFFFF_FFFF)), i64x2_shl(b2, 32));
            let hi = i64x2_sub(i64x2_add(u64x2_shr(u3, 16), u64x2_shr(b2, 32)), i64x2_splat((1 << 3) | (1 << 19) | (1 << 35)));
            (lo, hi)
        }
        let mut c = *carry;
        let (mut d0, mut d1) = (Wasm::splat(0.0), Wasm::splat(0.0));
        let mut k = 0;
        while k < n_limbs {
            let p = coefs.add(4 * k) as *const v128;
            let (lo0, hi0) = pair::<MODE>(p, inv, magic, &mut d0);
            let (lo1, hi1) = pair::<MODE>(p.add(4), inv, magic, &mut d1);
            let dst = out.add(k);
            let word = |v: v128, lane: usize| if lane == 0 { u64x2_extract_lane::<0>(v) } else { u64x2_extract_lane::<1>(v) };
            *dst = carry_limb((word(lo0, 0), word(hi0, 0) as i64), &mut c);
            *dst.add(1) = carry_limb((word(lo0, 1), word(hi0, 1) as i64), &mut c);
            *dst.add(2) = carry_limb((word(lo1, 0), word(hi1, 0) as i64), &mut c);
            *dst.add(3) = carry_limb((word(lo1, 1), word(hi1, 1) as i64), &mut c);
            k += 4;
        }
        *carry = c;
        if MODE != SCALE_PLAIN {
            // `vmax` propagates NaN, and so does `max_nan`.
            let m = d0.vmax(d1).0;
            *metric = max_nan(*metric, max_nan(f64x2_extract_lane::<0>(m), f64x2_extract_lane::<1>(m)));
        }
        true
    }
}

// `x - i d` (forward) or `x + i d` (backward) is `x + (swap(d) ^ sign)` for `d = (re, im)`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn wasm_i_sign(inv: bool) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::f64x2;
    if !inv {
        f64x2(0.0, -0.0)
    } else {
        f64x2(-0.0, 0.0)
    }
}

// Forward `bfly4_core` on one complex per register: `(x0 + x2) ± (x1 + x3)`, `(x0 - x2) ± (-i)(x1 - x3)`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn wasm_fwd4(x: [core::arch::wasm32::v128; 4], sign: core::arch::wasm32::v128) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    let (t0, t2) = (f64x2_add(x[0], x[2]), f64x2_sub(x[0], x[2]));
    let (t1, d) = (f64x2_add(x[1], x[3]), f64x2_sub(x[1], x[3]));
    let t3 = v128_xor(i64x2_shuffle::<1, 0>(d, d), sign);
    [f64x2_add(t0, t1), f64x2_sub(t0, t1), f64x2_add(t2, t3), f64x2_sub(t2, t3)]
}

// Backward `bfly4_core`: `(x0 ± x1) ± (x2 + x3)`, `(x0 - x1) ± i (x2 - x3)`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn wasm_inv4(x: [core::arch::wasm32::v128; 4], sign: core::arch::wasm32::v128) -> [core::arch::wasm32::v128; 4] {
    use core::arch::wasm32::*;
    let (t0, t1) = (f64x2_add(x[0], x[1]), f64x2_sub(x[0], x[1]));
    let (t2, d) = (f64x2_add(x[2], x[3]), f64x2_sub(x[2], x[3]));
    let t3 = v128_xor(i64x2_shuffle::<1, 0>(d, d), sign);
    [f64x2_add(t0, t2), f64x2_add(t1, t3), f64x2_sub(t0, t2), f64x2_sub(t1, t3)]
}

// `y[k]` at `p + k s`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn wasm_store4(p: *mut core::arch::wasm32::v128, s: usize, y: [core::arch::wasm32::v128; 4]) {
    use core::arch::wasm32::v128_store;
    v128_store(p, y[0]);
    v128_store(p.add(s), y[1]);
    v128_store(p.add(2 * s), y[2]);
    v128_store(p.add(3 * s), y[3]);
}

// `z w` with `c = (wr, wr)`, `s = (-wi, wi)` (`cmul`: `fl(zr wr) - fl(zi wi)`, `fl(zi wr) + fl(zr wi)`)
// or `z conj(w)` with `s = (wi, -wi)` (`cmul_conj`: `fl(zr wr) + fl(zi wi)`, `fl(zi wr) - fl(zr wi)`):
// `fl(z c) + fl(swap(z) s)`, each product and sum one rounding as in the unfused generic ops
// (`fl(-a) = -fl(a)` in round to nearest, and the sums commute).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn wasm_twiddle(z: core::arch::wasm32::v128, c: core::arch::wasm32::v128, s: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    f64x2_add(f64x2_mul(z, c), f64x2_mul(i64x2_shuffle::<1, 0>(z, z), s))
}

// `w16^(j k)` at `4 (k - 1) + j` for rows `k = 1..3` (`w1`, `w2`, `w3`) and columns `j = 0..3`:
// `double_layer(q = 4)`'s twiddles, `core_even[q - 4..]` (`test_wasm_leaf16_roots_match_table`).
// `w16^m = -w16^(m - 8)` past `ROOT16`.
#[cfg(any(all(target_arch = "wasm32", target_feature = "simd128"), all(test, feature = "std")))]
pub(crate) const WASM_LEAF16_ROOTS: [Complex; 12] = {
    use super::transform::ROOT16;
    let mut out = [Complex::ZERO; 12];
    let mut t = 0;
    while t < 12 {
        let m = (t / 4 + 1) * (t % 4);
        out[t] = if m < 8 { ROOT16[m] } else { Complex::new(-ROOT16[m - 8].re, -ROOT16[m - 8].im) };
        t += 1;
    }
    out
};

// Test-only: run the generic loops instead of the simd128 kernels above on this thread.
#[cfg(all(test, feature = "std", target_arch = "wasm32", target_feature = "simd128"))]
std::thread_local! {
    static WASM_FAST_OFF: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(test, feature = "std", target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) fn force_wasm_generic(off: bool) {
    WASM_FAST_OFF.with(|c| c.set(off));
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn wasm_fast_on() -> bool {
    #[cfg(all(test, feature = "std"))]
    if WASM_FAST_OFF.with(|c| c.get()) {
        return false;
    }
    true
}

// --- x86-64 AVX2 backends (4 f64 lanes, lane order [0, 2, 1, 3]) ---

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx512f", not(test)), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2(core::arch::x86_64::__m256d);

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2NoFma(core::arch::x86_64::__m256d);

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx512f", not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx2_i_sign(inv: bool) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::_mm256_set_pd;
    if !inv { _mm256_set_pd(-0.0, 0.0, -0.0, 0.0) } else { _mm256_set_pd(0.0, -0.0, 0.0, -0.0) }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx512f", not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx2_pair_4_fwd(
    (v0, v1, v2, v3): (core::arch::x86_64::__m256d, core::arch::x86_64::__m256d, core::arch::x86_64::__m256d, core::arch::x86_64::__m256d),
    sign: core::arch::x86_64::__m256d,
    p: *mut f64,
) {
    use core::arch::x86_64::*;
    let (s0, d0) = (_mm256_add_pd(v0, v1), _mm256_sub_pd(v0, v1));
    let (s1, d1) = (_mm256_add_pd(v2, v3), _mm256_sub_pd(v2, v3));
    let (t0, t1) = (_mm256_permute2f128_pd::<0x20>(s0, s1), _mm256_permute2f128_pd::<0x31>(s0, s1));
    let (t2, u3) = (_mm256_permute2f128_pd::<0x20>(d0, d1), _mm256_permute2f128_pd::<0x31>(d0, d1));
    let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(u3), sign);
    let (y0, y1) = (_mm256_add_pd(t0, t1), _mm256_sub_pd(t0, t1));
    let (y2, y3) = (_mm256_add_pd(t2, t3), _mm256_sub_pd(t2, t3));
    _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(y0, y1));
    _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd::<0x20>(y2, y3));
    _mm256_storeu_pd(p.add(8), _mm256_permute2f128_pd::<0x31>(y0, y1));
    _mm256_storeu_pd(p.add(12), _mm256_permute2f128_pd::<0x31>(y2, y3));
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx512f", not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx2_pair_4_inv(
    p: *const f64,
    sign: core::arch::x86_64::__m256d,
) -> (core::arch::x86_64::__m256d, core::arch::x86_64::__m256d, core::arch::x86_64::__m256d, core::arch::x86_64::__m256d) {
    use core::arch::x86_64::*;
    let (v0, v1) = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)));
    let (v2, v3) = (_mm256_loadu_pd(p.add(8)), _mm256_loadu_pd(p.add(12)));
    let (a0, a1) = (_mm256_permute2f128_pd::<0x20>(v0, v2), _mm256_permute2f128_pd::<0x31>(v0, v2));
    let (a2, a3) = (_mm256_permute2f128_pd::<0x20>(v1, v3), _mm256_permute2f128_pd::<0x31>(v1, v3));
    let (t0, t1) = (_mm256_add_pd(a0, a1), _mm256_sub_pd(a0, a1));
    let (t2, u3) = (_mm256_add_pd(a2, a3), _mm256_sub_pd(a2, a3));
    let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(u3), sign);
    let (y0, y1) = (_mm256_add_pd(t0, t2), _mm256_add_pd(t1, t3));
    let (y2, y3) = (_mm256_sub_pd(t0, t2), _mm256_sub_pd(t1, t3));
    (
        _mm256_permute2f128_pd::<0x20>(y0, y1),
        _mm256_permute2f128_pd::<0x20>(y2, y3),
        _mm256_permute2f128_pd::<0x31>(y0, y1),
        _mm256_permute2f128_pd::<0x31>(y2, y3),
    )
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
unsafe fn avx2_cmul_aos<const SAFE: bool>(
    z: core::arch::x86_64::__m256d,
    wp: *const f64,
    inv: bool,
) -> core::arch::x86_64::__m256d {
    use core::arch::x86_64::*;
    let (wr, wi) = if SAFE {
        let w = _mm256_loadu_pd(wp);
        (_mm256_movedup_pd(w), _mm256_unpackhi_pd(w, w))
    } else {
        (_mm256_movedup_pd(_mm256_loadu_pd(wp)), _mm256_movedup_pd(_mm256_loadu_pd(wp.add(1))))
    };
    let prod = _mm256_mul_pd(_mm256_permute_pd::<0x5>(z), wi);
    if !inv { _mm256_fmaddsub_pd(z, wr, prod) } else { _mm256_fmsubadd_pd(z, wr, prod) }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
unsafe fn avx2_alt_sign(v: f64, inv: bool) -> core::arch::x86_64::__m256d {
    let x = if inv { v } else { -v };
    core::arch::x86_64::_mm256_set_pd(x, -x, x, -x)
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
unsafe fn avx2_odd_pair<const SAFE: bool, const ZP: bool, const INV: bool>(
    pa: *const f64,
    pb: *const f64,
    wa: *const f64,
    wb: *const f64,
) -> (core::arch::x86_64::__m256d, core::arch::x86_64::__m256d) {
    use core::arch::x86_64::*;
    let mut xa = _mm256_loadu_pd(pa);
    if ZP {
        return (xa, xa);
    }
    let mut xb = _mm256_loadu_pd(pb);
    if INV {
        xa = avx2_cmul_aos::<SAFE>(xa, wa, true);
        xb = avx2_cmul_aos::<SAFE>(xb, wb, true);
    }
    (_mm256_add_pd(xa, xb), _mm256_sub_pd(xa, xb))
}

// The output pair `(a + b, a - b)`, twiddled by `wa`/`wb` when forward. Returned, not stored: every
// `avx2_odd_step` arm loads all of its twiddles before its first store, so no store into the
// buffer can 4K-alias a later twiddle load.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
unsafe fn avx2_odd_finish<const SAFE: bool, const INV: bool>(
    a: core::arch::x86_64::__m256d,
    b: core::arch::x86_64::__m256d,
    wa: *const f64,
    wb: *const f64,
) -> (core::arch::x86_64::__m256d, core::arch::x86_64::__m256d) {
    use core::arch::x86_64::*;
    let (mut ya, mut yb) = (_mm256_add_pd(a, b), _mm256_sub_pd(a, b));
    if !INV {
        ya = avx2_cmul_aos::<SAFE>(ya, wa, false);
        yb = avx2_cmul_aos::<SAFE>(yb, wb, false);
    }
    (ya, yb)
}

// One twiddled radix-3 butterfly on two AoS points per register, in registers: forward
// `avx2_odd_pair`'s sums, the core, then `avx2_odd_finish`'s sums and twiddles (`avx2_cmul_aos`);
// backward the twiddles first. Twiddle `k` (1 or 2) is at `w + (k - 1) * stride` `f64`s; `SAFE` as in
// `avx2_cmul_aos`. `ZP` (forward): `x[2]` is zero and unread. `avx2_odd_step::<3>` (AVX2+FMA's
// `pass_odd_fast::<3>`) and the fused `avx2_pass9_step` both run it, so a finite value takes the same
// ops in each and the fused pass is bit-identical to two radix-3 passes (a NaN's payload may differ:
// LLVM may commute an add's operands, which picks the NaN x86 propagates). It returns all three
// outputs, so `avx2_odd_step::<3>`, like its other arms, loads every twiddle before its first store.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
unsafe fn avx2_bfly3_aos<const SAFE: bool, const ZP: bool>(
    x: [core::arch::x86_64::__m256d; 3],
    w: *const f64,
    stride: usize,
    inv: bool,
) -> [core::arch::x86_64::__m256d; 3] {
    use super::transform::R3_S1;
    use core::arch::x86_64::*;
    let (w1, w2) = (w, w.add(stride));
    let (t1, t2) = if ZP {
        (x[1], x[1])
    } else {
        let (mut xa, mut xb) = (x[1], x[2]);
        if inv {
            xa = avx2_cmul_aos::<SAFE>(xa, w1, true);
            xb = avx2_cmul_aos::<SAFE>(xb, w2, true);
        }
        (_mm256_add_pd(xa, xb), _mm256_sub_pd(xa, xb))
    };
    let y0 = _mm256_add_pd(x[0], t1);
    let m1 = _mm256_fnmadd_pd(_mm256_set1_pd(0.5), t1, x[0]);
    let m2 = _mm256_mul_pd(_mm256_permute_pd::<0x5>(t2), avx2_alt_sign(R3_S1, inv));
    let (mut ya, mut yb) = (_mm256_add_pd(m1, m2), _mm256_sub_pd(m1, m2));
    if !inv {
        ya = avx2_cmul_aos::<SAFE>(ya, w1, false);
        yb = avx2_cmul_aos::<SAFE>(yb, w2, false);
    }
    [y0, ya, yb]
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
unsafe fn avx2_odd_step<const R: usize, const SAFE: bool, const ZP: bool, const INV: bool>(
    base: *mut f64,
    tw: *const f64,
    stride: usize,
    off: usize,
) {
    use core::arch::x86_64::*;
    use super::transform::{R5_C2, R5_S1, R5_S2, R7_C1, R7_C2, R7_C3, R7_S1, R7_S2, R7_S3};
    let p = |k: usize| base.add(k * stride + off);
    let w = |k: usize| tw.add((k - 1) * stride + off);
    let x0 = _mm256_loadu_pd(p(0));
    match R {
        3 => {
            let x1 = _mm256_loadu_pd(p(1));
            let x2 = if ZP { x1 } else { _mm256_loadu_pd(p(2)) };
            let [y0, y1, y2] = avx2_bfly3_aos::<SAFE, ZP>([x0, x1, x2], w(1), stride, INV);
            _mm256_storeu_pd(p(0), y0);
            _mm256_storeu_pd(p(1), y1);
            _mm256_storeu_pd(p(2), y2);
        }
        5 => {
            let (t1, t3) = avx2_odd_pair::<SAFE, ZP, INV>(p(1), p(4), w(1), w(4));
            let (t2, t4) = avx2_odd_pair::<SAFE, ZP, INV>(p(2), p(3), w(2), w(3));
            let t5 = _mm256_add_pd(t1, t2);
            let y0 = _mm256_add_pd(x0, t5);
            let m1 = _mm256_fnmadd_pd(_mm256_set1_pd(0.25), t5, x0);
            let m2 = _mm256_mul_pd(_mm256_set1_pd(R5_C2), _mm256_sub_pd(t1, t2));
            let (a1, a2) = (_mm256_add_pd(m1, m2), _mm256_sub_pd(m1, m2));
            let (t3s, t4s) = (_mm256_permute_pd::<0x5>(t3), _mm256_permute_pd::<0x5>(t4));
            let (s1, s2) = (avx2_alt_sign(R5_S1, INV), avx2_alt_sign(R5_S2, INV));
            let ib1 = _mm256_fmadd_pd(s2, t4s, _mm256_mul_pd(s1, t3s));
            let ib2 = _mm256_fnmadd_pd(s1, t4s, _mm256_mul_pd(s2, t3s));
            let (y1, y4) = avx2_odd_finish::<SAFE, INV>(a1, ib1, w(1), w(4));
            let (y2, y3) = avx2_odd_finish::<SAFE, INV>(a2, ib2, w(2), w(3));
            _mm256_storeu_pd(p(0), y0);
            _mm256_storeu_pd(p(1), y1);
            _mm256_storeu_pd(p(2), y2);
            _mm256_storeu_pd(p(3), y3);
            _mm256_storeu_pd(p(4), y4);
        }
        7 => {
            let (u1, v1) = avx2_odd_pair::<SAFE, ZP, INV>(p(1), p(6), w(1), w(6));
            let (u2, v2) = avx2_odd_pair::<SAFE, ZP, INV>(p(2), p(5), w(2), w(5));
            let (u3, v3) = avx2_odd_pair::<SAFE, ZP, INV>(p(3), p(4), w(3), w(4));
            let y0 = _mm256_add_pd(_mm256_add_pd(x0, u1), _mm256_add_pd(u2, u3));
            let (c1, c2, c3) = (_mm256_set1_pd(R7_C1), _mm256_set1_pd(R7_C2), _mm256_set1_pd(R7_C3));
            let r1 = _mm256_fmadd_pd(c3, u3, _mm256_fmadd_pd(c2, u2, _mm256_fmadd_pd(c1, u1, x0)));
            let r2 = _mm256_fmadd_pd(c1, u3, _mm256_fmadd_pd(c3, u2, _mm256_fmadd_pd(c2, u1, x0)));
            let r3 = _mm256_fmadd_pd(c2, u3, _mm256_fmadd_pd(c1, u2, _mm256_fmadd_pd(c3, u1, x0)));
            let (v1s, v2s, v3s) = (
                _mm256_permute_pd::<0x5>(v1),
                _mm256_permute_pd::<0x5>(v2),
                _mm256_permute_pd::<0x5>(v3),
            );
            let (s1, s2, s3) = (avx2_alt_sign(R7_S1, INV), avx2_alt_sign(R7_S2, INV), avx2_alt_sign(R7_S3, INV));
            let iq1 = _mm256_fmadd_pd(s3, v3s, _mm256_fmadd_pd(s2, v2s, _mm256_mul_pd(s1, v1s)));
            let iq2 = _mm256_fnmadd_pd(s1, v3s, _mm256_fnmadd_pd(s3, v2s, _mm256_mul_pd(s2, v1s)));
            let iq3 = _mm256_fmadd_pd(s2, v3s, _mm256_fnmadd_pd(s1, v2s, _mm256_mul_pd(s3, v1s)));
            let (y1, y6) = avx2_odd_finish::<SAFE, INV>(r1, iq1, w(1), w(6));
            let (y2, y5) = avx2_odd_finish::<SAFE, INV>(r2, iq2, w(2), w(5));
            let (y3, y4) = avx2_odd_finish::<SAFE, INV>(r3, iq3, w(3), w(4));
            _mm256_storeu_pd(p(0), y0);
            _mm256_storeu_pd(p(1), y1);
            _mm256_storeu_pd(p(2), y2);
            _mm256_storeu_pd(p(3), y3);
            _mm256_storeu_pd(p(4), y4);
            _mm256_storeu_pd(p(5), y5);
            _mm256_storeu_pd(p(6), y6);
        }
        _ => unreachable!(),
    }
}

// `INV` is a const so the loop has no per-step direction branch and keeps no `inv` on the stack.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_odd_loop<const R: usize, const ZP: bool, const PF: bool, const INV: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    whole: usize,
    pa: usize,
) {
    let (stride, end, pa_f, tw_f) = (2 * leg, 2 * whole, 2 * pa, tw as *const f64);
    let mut block = 0;
    while block < total {
        let base = buf.add(block) as *mut f64;
        let mut off = 0;
        while off < end {
            if PF {
                let at = off + pa_f;
                for k in 0..R {
                    ahead(base.wrapping_add(k * stride + at));
                    if k + 1 < R {
                        ahead(tw_f.wrapping_add(k * stride + at));
                    }
                }
            }
            avx2_odd_step::<R, false, ZP, INV>(base, tw_f, stride, off);
            avx2_odd_step::<R, true, ZP, INV>(base, tw_f, stride, off + 4);
            off += 8;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

// The quadrants `[z, -z, w, -w]` of two complex points `a` and `b` (`z = [z_a | z_b]` and
// `w = [w_a | w_b]` by 128-bit half) at `p[0..8]` (`a`) and `p[8..16]` (`b`): one half swap of each
// vector and sign-bit `XOR`s, then blends (no further cross-lane shuffle). `Lanes::store_quads`
// for AVX2 and, by 256-bit quarter, AVX-512.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_store_quad_pair(p: *mut f64, z: core::arch::x86_64::__m256d, w: core::arch::x86_64::__m256d) {
    use core::arch::x86_64::*;
    let sign = _mm256_set1_pd(-0.0);
    let (z_sw, w_sw) = (_mm256_permute2f128_pd::<0x01>(z, z), _mm256_permute2f128_pd::<0x01>(w, w));
    _mm256_storeu_pd(p, _mm256_blend_pd::<0b1100>(z, _mm256_xor_pd(z_sw, sign)));
    _mm256_storeu_pd(p.add(4), _mm256_blend_pd::<0b1100>(w, _mm256_xor_pd(w_sw, sign)));
    _mm256_storeu_pd(p.add(8), _mm256_blend_pd::<0b1100>(z_sw, _mm256_xor_pd(z, sign)));
    _mm256_storeu_pd(p.add(12), _mm256_blend_pd::<0b1100>(w_sw, _mm256_xor_pd(w, sign)));
}

// One 32 B column of `transform::pass_9` at `p` (two AoS points per register): `x[b][a]` at
// `p + b * 3 s + a * s` `f64`s (`s = 2 h`), the outer stage's twiddles for column `a` at `w + a s`
// (legs `3 s` apart), the inner stage's at `w_in` (legs `s` apart), each butterfly
// `avx2_bfly3_aos` as `avx2_odd_step::<3>` runs it. Backward: the rows, then the columns; forward:
// the reverse. `ZP` (forward): row 2 is zero and unread. Nine of the 16 registers hold data.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn avx2_pass9_step<const SAFE: bool, const ZP: bool>(
    p: *mut f64,
    (w, w_in): (*const f64, *const f64),
    s: usize,
    inv: bool,
) {
    use core::arch::x86_64::*;
    let leg = 3 * s;
    let mut x = [[_mm256_setzero_pd(); 3]; 3];
    for (b, row) in x.iter_mut().enumerate() {
        if !ZP || b < 2 {
            for (a, v) in row.iter_mut().enumerate() {
                *v = _mm256_loadu_pd(p.add(b * leg + a * s));
            }
        }
    }
    if inv {
        for row in &mut x {
            *row = avx2_bfly3_aos::<SAFE, false>(*row, w_in, s, true);
        }
    }
    for a in 0..3 {
        let col = avx2_bfly3_aos::<SAFE, ZP>([x[0][a], x[1][a], x[2][a]], w.add(a * s), leg, inv);
        (x[0][a], x[1][a], x[2][a]) = (col[0], col[1], col[2]);
    }
    if !inv {
        for row in &mut x {
            *row = avx2_bfly3_aos::<SAFE, false>(*row, w_in, s, false);
        }
    }
    // Stored last leg first (values do not depend on the order): from `h = 512` the 9 legs' lines
    // share one 8-way L1d set and the loads just touched legs 0-8 in order (leg 8 evicting leg 0), so
    // under LRU-like replacement storing 8-0 misses once (leg 0), and the next half-line's loads once
    // (leg 8): about 12 misses per 9 lines. Storing 0-8 would miss on every store and every load of
    // the second half-line too (about 36).
    for (b, row) in x.iter().enumerate().rev() {
        for (a, v) in row.iter().enumerate().rev() {
            _mm256_storeu_pd(p.add(b * leg + a * s), *v);
        }
    }
}

// AVX2+FMA's `pass_9_fast` over the inner leg `h` (a multiple of 4): `avx2_odd_loop`'s two steps
// per 64 bytes, the first (`SAFE = false`) reading its twiddles with `vmovddup` loads.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(target_feature = "avx512f", allow(dead_code))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_pass9_loop<const ZP: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    tw_in: *const Complex,
    (from, to): (usize, usize),
    inv: bool,
) {
    let s = 2 * (leg / 3);
    let (w, w_in) = (tw as *const f64, tw_in as *const f64);
    let (start, end) = (2 * from, 2 * to);
    let mut block = 0;
    while block < total {
        let base = buf.add(block) as *mut f64;
        let mut off = start;
        while off < end {
            avx2_pass9_step::<false, ZP>(base.add(off), (w.add(off), w_in.add(off)), s, inv);
            avx2_pass9_step::<true, ZP>(base.add(off + 4), (w.add(off + 4), w_in.add(off + 4)), s, inv);
            off += 8;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! impl_avx2_lanes {
    ($name:ident $(, { $($extra:tt)* })?) => {
        impl Lanes for $name {
            const N: usize = 4;
            #[inline(always)]
            fn splat(x: f64) -> Self {
                unsafe { $name(core::arch::x86_64::_mm256_set1_pd(x)) }
            }
            #[inline(always)]
            unsafe fn load(src: *const f64) -> Self {
                $name(core::arch::x86_64::_mm256_loadu_pd(src))
            }
            #[inline(always)]
            unsafe fn store(self, dst: *mut f64) {
                core::arch::x86_64::_mm256_storeu_pd(dst, self.0)
            }
            // In-lane unpack: order [0, 2, 1, 3], zero cross-lane permutes.
            #[inline(always)]
            unsafe fn load_complex(src: *const Complex) -> (Self, Self) {
                use core::arch::x86_64::*;
                let p = src as *const f64;
                let (a, b) = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)));
                ($name(_mm256_unpacklo_pd(a, b)), $name(_mm256_unpackhi_pd(a, b)))
            }
            #[inline(always)]
            unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self) {
                use core::arch::x86_64::*;
                let p = dst as *mut f64;
                _mm256_storeu_pd(p, _mm256_unpacklo_pd(re.0, im.0));
                _mm256_storeu_pd(p.add(4), _mm256_unpackhi_pd(re.0, im.0));
            }
            #[inline(always)]
            unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self) {
                use core::arch::x86_64::*;
                let p = src as *const f64;
                // 128-bit loads + vinsertf128 avoids LLVM emitting four 3-cycle vpermpds.
                let a = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(p)), _mm_loadu_pd(p.sub(2)));
                let b = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(p.sub(4))), _mm_loadu_pd(p.sub(6)));
                ($name(_mm256_unpacklo_pd(a, b)), $name(_mm256_unpackhi_pd(a, b)))
            }
            #[inline(always)]
            unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
                use core::arch::x86_64::*;
                let p = dst as *mut f64;
                let re_swp = _mm256_permute2f128_pd::<0x01>(re.0, re.0);
                let im_swp = _mm256_permute2f128_pd::<0x01>(im.0, im.0);
                _mm256_storeu_pd(p.sub(2), _mm256_unpacklo_pd(re_swp, im_swp));
                _mm256_storeu_pd(p.sub(6), _mm256_unpackhi_pd(re_swp, im_swp));
            }
            // `[r0 r1 r2 r3]` -> unpack with zero `[r0 0 r2 0]`, `[r1 0 r3 0]` -> 128-bit halves
            // `[r0 0 r1 0]`, `[r2 0 r3 0]`: memory order, unlike `store_complex`'s `[0, 2, 1, 3]`.
            #[inline(always)]
            unsafe fn store_real_as_complex(dst: *mut Complex, re: Self) {
                use core::arch::x86_64::*;
                let z = _mm256_setzero_pd();
                let (lo, hi) = (_mm256_unpacklo_pd(re.0, z), _mm256_unpackhi_pd(re.0, z));
                let p = dst as *mut f64;
                _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(lo, hi));
                _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd::<0x31>(lo, hi));
            }
            // `store_complex`'s unpacks give points `[0 | 1]` and `[2 | 3]` by 128-bit half; the
            // same unpacks of `im` and `-re` give their `-i z`.
            #[inline(always)]
            unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
                use core::arch::x86_64::*;
                let p = dst as *mut f64;
                let nre = re.vneg().0;
                avx2_store_quad_pair(p, _mm256_unpacklo_pd(re.0, im.0), _mm256_unpacklo_pd(im.0, nre));
                avx2_store_quad_pair(p.add(16), _mm256_unpackhi_pd(re.0, im.0), _mm256_unpackhi_pd(im.0, nre));
            }
            // AVX2 has no `i64 -> f64` convert. When every lane lies in `[-2^51, 2^51)`, `v + 2^51`
            // fits the low 52 bits, OR-ing in the exponent of `2^52` makes the double
            // `2^52 + v + 2^51` exactly, and subtracting `2^52 + 2^51` (exact: both are integers
            // in `[2^52, 2^53)`) leaves `v` exactly, `+0.0` for 0 as `0 as f64`. The hint is then
            // 0/1 (no lane is past `2^53`). Other vectors convert lane by lane with `as`.
            #[inline(always)]
            unsafe fn load_i64_vec(src: *const i64) -> (Self, u64) {
                use core::arch::x86_64::*;
                const EXP_2_52: i64 = 0x4330_0000_0000_0000;
                let v = _mm256_loadu_si256(src as *const __m256i);
                let shifted = _mm256_add_epi64(v, _mm256_set1_epi64x(1i64 << 51));
                if _mm256_testz_si256(shifted, _mm256_set1_epi64x(!((1i64 << 52) - 1))) != 0 {
                    let biased = _mm256_castsi256_pd(_mm256_or_si256(shifted, _mm256_set1_epi64x(EXP_2_52)));
                    let magic = _mm256_set1_pd(f64::from_bits(EXP_2_52 as u64) + (1u64 << 51) as f64);
                    let hint = u64::from(_mm256_testz_si256(v, v) == 0);
                    return ($name(_mm256_sub_pd(biased, magic)), hint);
                }
                let mut tmp = [0.0f64; 4];
                let mut or_abs = 0u64;
                let mut j = 0;
                while j < 4 {
                    let x = *src.add(j);
                    or_abs |= x.unsigned_abs();
                    tmp[j] = x as f64;
                    j += 1;
                }
                ($name(_mm256_loadu_pd(tmp.as_ptr())), or_abs)
            }
            #[inline(always)]
            fn vadd(self, rhs: Self) -> Self {
                unsafe { $name(core::arch::x86_64::_mm256_add_pd(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn vsub(self, rhs: Self) -> Self {
                unsafe { $name(core::arch::x86_64::_mm256_sub_pd(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn vmul(self, rhs: Self) -> Self {
                unsafe { $name(core::arch::x86_64::_mm256_mul_pd(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn vneg(self) -> Self {
                use core::arch::x86_64::*;
                unsafe { $name(_mm256_xor_pd(self.0, _mm256_set1_pd(-0.0))) }
            }
            #[inline(always)]
            fn vabs(self) -> Self {
                use core::arch::x86_64::*;
                unsafe { $name(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0)) }
            }
            // `MAXPD(rhs, self)` returns `self` on unordered lanes, keeping a NaN `self`; OR-ing
            // the all-ones unordered mask of `rhs` (a NaN pattern) carries a NaN `rhs`. The mask
            // does not depend on `self`, so an accumulator chain gains one OR of latency.
            #[inline(always)]
            fn vmax(self, rhs: Self) -> Self {
                use core::arch::x86_64::*;
                unsafe { $name(_mm256_or_pd(_mm256_max_pd(rhs.0, self.0), _mm256_cmp_pd::<_CMP_UNORD_Q>(rhs.0, rhs.0))) }
            }
            #[inline(always)]
            fn vround(self) -> Self {
                use core::arch::x86_64::*;
                unsafe { $name(_mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) }
            }
            // Under lane order [0, 2, 1, 3], H=2 (unpack) and H=1 (permute2f128) are self-inverse.
            #[inline(always)]
            fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
                use core::arch::x86_64::*;
                unsafe {
                    match H {
                        1 => ($name(_mm256_permute2f128_pd(a.0, b.0, 0x20)), $name(_mm256_permute2f128_pd(a.0, b.0, 0x31))),
                        2 => ($name(_mm256_unpacklo_pd(a.0, b.0)), $name(_mm256_unpackhi_pd(a.0, b.0))),
                        _ => unreachable!(),
                    }
                }
            }
            #[inline(always)]
            unsafe fn narrow_radix4(x: *mut Complex, n: usize, inv: bool) -> bool {
                use core::arch::x86_64::*;
                debug_assert!(n.is_multiple_of(8));
                let sign = avx2_i_sign(inv);
                let mut p = x as *mut f64;
                let end = p.add(2 * n);
                while p < end {
                    if !inv {
                        let vs = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)), _mm256_loadu_pd(p.add(8)), _mm256_loadu_pd(p.add(12)));
                        avx2_pair_4_fwd(vs, sign, p);
                    } else {
                        let (y0, y1, y2, y3) = avx2_pair_4_inv(p, sign);
                        _mm256_storeu_pd(p, y0);
                        _mm256_storeu_pd(p.add(4), y1);
                        _mm256_storeu_pd(p.add(8), y2);
                        _mm256_storeu_pd(p.add(12), y3);
                    }
                    p = p.add(16);
                }
                true
            }
            // 4-limb SIMD scale, magic-bias round to unsigned 52-bit digits, 4x4 transpose, and carry.
            #[inline(always)]
            unsafe fn scale_and_accumulate_4<const MODE: u8>(
                coefs: *const f64,
                out: *mut u64,
                n_limbs: usize,
                inv_s: f64,
                carry: &mut i64,
                metric: &mut f64,
            ) -> bool {
                use core::arch::x86_64::*;
                use super::product::carry_limb;
                debug_assert!(n_limbs.is_multiple_of(4));
                let inv = Self::splat(inv_s);
                let magic = Self::splat(ROUND_MAGIC);
                let mask52 = _mm256_set1_epi64x((1i64 << 52) - 1);
                let mask16 = _mm256_set1_epi64x(0xFFFF);
                let mask32 = _mm256_set1_epi64x(0xFFFF_FFFF);
                // Bias of u_k = d_k + 2^51 is 2^51 + ((1<<3)+(1<<19)+(1<<35))*2^64.
                let bias_b = _mm256_set1_epi64x(1i64 << 19);
                let bias_hi = _mm256_set1_epi64x((1i64 << 3) | (1i64 << 19) | (1i64 << 35));

                #[repr(C, align(32))]
                struct Words<T>([T; 4]);
                let (mut los, mut his) = (Words([0u64; 4]), Words([0i64; 4]));
                let mut c = *carry;
                let mut k = 0;
                let sign = _mm256_set1_pd(-0.0);
                let mut dmax = _mm256_setzero_pd();
                while k < n_limbs {
                    let p = coefs.add(4 * k);
                    let (x0, x1, x2, x3) = (Self::load(p), Self::load(p.add(4)), Self::load(p.add(8)), Self::load(p.add(12)));
                    let (v0, v1, v2, v3) = (x0.fmadd(inv, magic), x1.fmadd(inv, magic), x2.fmadd(inv, magic), x3.fmadd(inv, magic));
                    if MODE == SCALE_DIST {
                        // `|x inv - (v - magic)|` per lane, written out: no closure on a `by_arch!` path.
                        let d0 = _mm256_andnot_pd(sign, x0.vmul(inv).vsub(v0.vsub(magic)).0);
                        let d1 = _mm256_andnot_pd(sign, x1.vmul(inv).vsub(v1.vsub(magic)).0);
                        let d2 = _mm256_andnot_pd(sign, x2.vmul(inv).vsub(v2.vsub(magic)).0);
                        let d3 = _mm256_andnot_pd(sign, x3.vmul(inv).vsub(v3.vsub(magic)).0);
                        dmax = _mm256_max_pd(_mm256_max_pd(dmax, _mm256_max_pd(d0, d1)), _mm256_max_pd(d2, d3));
                    } else if MODE == SCALE_GUARD {
                        // NaN-propagating `max |x|` across all 16 lanes, written out with no closures.
                        let m01 = x0.vabs().vmax(x1.vabs());
                        let m23 = x2.vabs().vmax(x3.vabs());
                        dmax = Self(dmax).vmax(m01.vmax(m23)).0;
                    }
                    let r0 = _mm256_and_si256(_mm256_castpd_si256(v0.0), mask52);
                    let r1 = _mm256_and_si256(_mm256_castpd_si256(v1.0), mask52);
                    let r2 = _mm256_and_si256(_mm256_castpd_si256(v2.0), mask52);
                    let r3 = _mm256_and_si256(_mm256_castpd_si256(v3.0), mask52);

                    let t0 = _mm256_unpacklo_epi64(r0, r1);
                    let t1 = _mm256_unpackhi_epi64(r0, r1);
                    let t2 = _mm256_unpacklo_epi64(r2, r3);
                    let t3 = _mm256_unpackhi_epi64(r2, r3);
                    let u0 = _mm256_permute2x128_si256::<0x20>(t0, t2);
                    let u1 = _mm256_permute2x128_si256::<0x20>(t1, t3);
                    let u2 = _mm256_permute2x128_si256::<0x31>(t0, t2);
                    let u3 = _mm256_permute2x128_si256::<0x31>(t1, t3);

                    let a = _mm256_add_epi64(u0, _mm256_slli_epi64::<16>(_mm256_and_si256(u1, mask16)));
                    let b = _mm256_sub_epi64(
                        _mm256_add_epi64(
                            _mm256_add_epi64(u2, _mm256_srli_epi64::<16>(u1)),
                            _mm256_slli_epi64::<16>(_mm256_and_si256(u3, mask16)),
                        ),
                        bias_b,
                    );
                    let b2 = _mm256_add_epi64(b, _mm256_srli_epi64::<32>(a));
                    let lo_v = _mm256_or_si256(_mm256_and_si256(a, mask32), _mm256_slli_epi64::<32>(b2));
                    let hi_v = _mm256_sub_epi64(
                        _mm256_add_epi64(_mm256_srli_epi64::<16>(u3), _mm256_srli_epi64::<32>(b2)),
                        bias_hi,
                    );

                    // Two vector stores and eight scalar loads (forwarded from the stores) feed the
                    // carry chain: load ports, not the `vextracti128` / `vpextrq` shuffles on p0/p5
                    // the transpose above already crowds (PERF2-L1). The loads are volatile, or LLVM
                    // folds them back into those extracts.
                    _mm256_store_si256(los.0.as_mut_ptr() as *mut __m256i, lo_v);
                    _mm256_store_si256(his.0.as_mut_ptr() as *mut __m256i, hi_v);
                    let (lp, hp) = (los.0.as_ptr(), his.0.as_ptr());
                    let word = |i: usize| (lp.add(i).read_volatile(), hp.add(i).read_volatile());
                    let dst = out.add(k);
                    *dst = carry_limb(word(0), &mut c);
                    *dst.add(1) = carry_limb(word(1), &mut c);
                    *dst.add(2) = carry_limb(word(2), &mut c);
                    *dst.add(3) = carry_limb(word(3), &mut c);
                    k += 4;
                }
                *carry = c;
                if MODE == SCALE_DIST {
                    let mut lanes = [0.0f64; 4];
                    _mm256_storeu_pd(lanes.as_mut_ptr(), dmax);
                    *metric = lanes.iter().fold(*metric, |m, &x| m.max(x));
                } else if MODE == SCALE_GUARD {
                    let mut lanes = [0.0f64; 4];
                    _mm256_storeu_pd(lanes.as_mut_ptr(), dmax);
                    *metric = max_nan(*metric, max_nan(max_nan(lanes[0], lanes[1]), max_nan(lanes[2], lanes[3])));
                }
                true
            }
            $($($extra)*)?
        }
    };
}

#[cfg(target_arch = "x86_64")]
impl_avx2_lanes!(Avx2NoFma);

// Shared interleaved AoS radix-2 pair loop for `Avx2::{single_layer_fast, pair_fast}`.
// Processes two pairs (64 B of twiddles) per iteration, as in `quad_fast`: the first reads its
// twiddles via two load-port `vmovddup`s inside one 64 B cache line (`len` a multiple of 4,
// twiddle sub-tables 64-byte aligned), while the second uses the single 32 B load (`SAFE = true`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_pair_aos<const IN_PLACE: bool, const ZP: bool>(
    src: [*const Complex; 2],
    dst: [*mut Complex; 2],
    tw: *const Complex,
    len: usize,
    inv: bool,
) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn step<const SAFE: bool, const IN_PLACE: bool, const ZP: bool>(
        (sa, sb): (*const f64, *const f64),
        (da, db): (*mut f64, *mut f64),
        wp: *const f64,
        inv: bool,
    ) {
        let a = _mm256_loadu_pd(sa);
        if ZP {
            if !IN_PLACE {
                _mm256_storeu_pd(da, a);
            }
            _mm256_storeu_pd(db, avx2_cmul_aos::<SAFE>(a, wp, false));
            return;
        }
        let b = _mm256_loadu_pd(sb);
        if !inv {
            _mm256_storeu_pd(da, _mm256_add_pd(a, b));
            _mm256_storeu_pd(db, avx2_cmul_aos::<SAFE>(_mm256_sub_pd(a, b), wp, false));
        } else {
            let bw = avx2_cmul_aos::<SAFE>(b, wp, true);
            _mm256_storeu_pd(da, _mm256_add_pd(a, bw));
            _mm256_storeu_pd(db, _mm256_sub_pd(a, bw));
        }
    }

    let (sa, sb) = (src[0] as *const f64, src[1] as *const f64);
    let (da, db) = (dst[0] as *mut f64, dst[1] as *mut f64);
    let tw_f = tw as *const f64;
    let end = 2 * len;
    let mut off = 0;
    while off < end {
        step::<false, IN_PLACE, ZP>((sa.add(off), sb.add(off)), (da.add(off), db.add(off)), tw_f.add(off), inv);
        let off2 = off + 4;
        step::<true, IN_PLACE, ZP>((sa.add(off2), sb.add(off2)), (da.add(off2), db.add(off2)), tw_f.add(off2), inv);
        off += 8;
    }
}

#[cfg(target_arch = "x86_64")]
impl_avx2_lanes!(Avx2, {
    const HAS_FMA: bool = true;
    // The interleaved `top_pass_8_fast` (8 of 16 ymm hold data, no spills). Reach 2 (with the x86
    // `leaf_log` 10: cores to `2^13` points, 128 KiB) keeps the fused sweep's 15 power-of-two-strided
    // streams L2-resident on every AVX2 part, where the sweep it saves is L2 traffic; NEON's reach 4
    // ends at the same kind of cache boundary (its L2). From `q = 16` (128 points): at 32 the
    // halves' top radix-4 layer is inside `leaf_16_fast`'s one sweep, so fusing saves no sweep and
    // would trade `leaf_16_fast` for `narrow_tail`. AVX2 without FMA keeps the default: the generic
    // SoA `top_pass_8` spills on 16 ymm and is unmeasured. On the i7-8750H the fused pass measured
    // 2-3.4% faster on products of 128 and 6000 limbs and on limb middle products, neutral elsewhere.
    const TOP_RADIX8: bool = true;
    const TOP_RADIX8_REACH: u32 = 2;
    const TOP_RADIX8_MIN_Q: usize = 16;
    // Fused radix-9 (`pass_9_fast`): measured on x86 for PERF2-M1 and left off; in production only
    // while `AVX2_PASS9` is set (below). Its limits
    // come from the cache geometry (an i7-8750H: 32 KiB 8-way L1d of 64 sets of 64 B, so a 4 KiB set
    // period; 256 KiB L2; 9 MiB L3) and NEON's measurements, each on the side of fusing less:
    // - `PASS9_MIN_H` 512: fusing saves one sweep of the data, which pays only once the 9 legs
    //   (`144 h` bytes) are out of L1d. Up to `h = 192` (27 KiB) they fit it; NEON's AoS fused pass
    //   measured 1-7% slower while its legs fit its L1d (its `PASS9_MIN_H` 1024 is 144 KiB). Of
    //   the legs past L1d, 256 (36 KiB) is barely out and 384 spreads the data over two set phases,
    //   which `pass9_apart` does not model; from 512 (72 KiB) each leg is a whole number of set
    //   periods (the `const` check below).
    // - `PASS9_MAX_H` `2^12` (data 576 KiB, tables 512 KiB, both inside L3): a quarter of NEON's
    //   `2^14`, past which the M1 measured the fused pass slower as its streams left the caches;
    //   x86's L2 is far smaller.
    // - So (with the placement below) these transforms fuse: `h = 2^k` or `3 * 2^k` from 512 to
    //   4096, that is 9 * 2^9..2^12 (4608..36,864 points), 27 * 2^8..2^10 (6912..27,648) and
    //   45 * 2^9..2^12 (23,040..184,320; the pair is stages 1 and 2). Products on them (x86 keeps the
    //   least size): 1025 limbs (4608 points, `h = 512`), 2049 (9216, 1024), 4097 (18,432, 2048),
    //   6401 (27,648, 3072) and 10,753 (46,080 = 45 * 2^10, 1024), among others.
    // - `PASS9_FREE_H` 0, `PASS9_SET_SPAN` 4 KiB, `PASS9_GAP` 512: from 512 the 9 data legs, `16 h`
    //   bytes apart, map to one L1d set (9 lines in 8 ways: the risk the x86 bench must weigh;
    //   `avx2_pass9_step` stores in reverse leg order to hold it to about 12 misses per 9 lines), the
    //   6 outer twiddle legs to one set and the 2 inner ones to one set. A table on the data's set
    //   would put 15-17 lines in 8 ways (on the M1, 6-58% slower), so every fused pass needs both
    //   tables at least 512 bytes (8 sets; the M1's gap is an eighth of its span too) from the data
    //   modulo 4 KiB. Cached tables (`TABLE_SKEW`, half a page) sit about 2 KiB from page-aligned
    //   data and fuse; lent tables fuse wherever they land apart (3/4 of placements). The gate does
    //   not place the tables against each other: cached stage tables all start at `TABLE_SKEW`, and
    //   from `h = 512` a lent outer table (`96 h` bytes) is a whole number of set periods, so the 6
    //   outer and 2 inner twiddle lines share one set and fill its 8 ways exactly (no room for a
    //   spilled register's line). If x86 shows twiddle misses, model that distance in `pass9_apart`
    //   or offset the inner table by a line.
    const PASS9_MIN_H: usize = if AVX2_PASS9 { 512 } else { usize::MAX };
    const PASS9_MAX_H: usize = 1 << 12;
    const PASS9_FREE_H: usize = 0;
    const PASS9_SET_SPAN: usize = 1 << 12;
    const PASS9_GAP: usize = 512;
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_fmadd_pd(self.0, b.0, c.0)) }
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Avx2(core::arch::x86_64::_mm256_fnmadd_pd(self.0, b.0, c.0)) }
    }
    // Interleaved AoS radix-2 top layer (zero split loads; `ZP` writes `b = a * w` in place).
    #[inline(always)]
    unsafe fn single_layer_fast<const ZP: bool>(
        x: *mut Complex,
        h: usize,
        tw: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        debug_assert!(
            h >= 4 && h.is_multiple_of(4) && from <= to && to <= h && from.is_multiple_of(4) && to.is_multiple_of(4) && (!ZP || !inv)
        );
        let (a, b) = (x.add(from), x.add(h + from));
        avx2_pair_aos::<true, ZP>([a, b], [a, b], tw.add(from), to - from, inv);
        true
    }
    // Interleaved AoS radix-2 pair pass (`src -> dst`, bit-identical to `single_layer_fast`).
    #[inline(always)]
    unsafe fn pair_fast<const ZP: bool>(
        src: [*const Complex; 2],
        dst: [*mut Complex; 2],
        tw: *const Complex,
        len: usize,
        inv: bool,
    ) -> bool {
        debug_assert!(len >= 4 && len.is_multiple_of(4) && (!ZP || !inv));
        avx2_pair_aos::<false, ZP>(src, dst, tw, len, inv);
        true
    }
    // Interleaved AoS radix-4 butterflies (`vfmaddsub`/`vfmsubadd` + load-port `vmovddup`).
    #[inline(always)]
    unsafe fn quad_fast<const ZP: bool>(
        src: [*const Complex; 4],
        dst: [*mut Complex; 4],
        w: [*const Complex; 3],
        len: usize,
        inv: bool,
    ) -> bool {
        use core::arch::x86_64::*;
        debug_assert!(len >= 4 && len.is_multiple_of(4) && (!ZP || !inv));

        #[inline(always)]
        unsafe fn step<const SAFE: bool, const ZP: bool>(
            (s0, s1, s2, s3): (*const f64, *const f64, *const f64, *const f64),
            (p0, p1, p2, p3): (*mut f64, *mut f64, *mut f64, *mut f64),
            (w1, w2, w3): (*const f64, *const f64, *const f64),
            sign: __m256d,
            inv: bool,
        ) {
            if !inv {
                let (x0, x1) = (_mm256_loadu_pd(s0), _mm256_loadu_pd(s1));
                let ((t0, t2), (t1, d)) = if ZP {
                    ((x0, x0), (x1, x1))
                } else {
                    let (x2, x3) = (_mm256_loadu_pd(s2), _mm256_loadu_pd(s3));
                    ((_mm256_add_pd(x0, x2), _mm256_sub_pd(x0, x2)), (_mm256_add_pd(x1, x3), _mm256_sub_pd(x1, x3)))
                };
                let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
                _mm256_storeu_pd(p0, _mm256_add_pd(t0, t1));
                _mm256_storeu_pd(p1, avx2_cmul_aos::<SAFE>(_mm256_sub_pd(t0, t1), w2, false));
                _mm256_storeu_pd(p2, avx2_cmul_aos::<SAFE>(_mm256_add_pd(t2, t3), w1, false));
                _mm256_storeu_pd(p3, avx2_cmul_aos::<SAFE>(_mm256_sub_pd(t2, t3), w3, false));
            } else {
                let x0 = _mm256_loadu_pd(s0);
                let a1 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(s1), w2, true);
                let a2 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(s2), w1, true);
                let a3 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(s3), w3, true);
                let (t0, t1) = (_mm256_add_pd(x0, a1), _mm256_sub_pd(x0, a1));
                let (t2, d) = (_mm256_add_pd(a2, a3), _mm256_sub_pd(a2, a3));
                let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
                _mm256_storeu_pd(p0, _mm256_add_pd(t0, t2));
                _mm256_storeu_pd(p1, _mm256_add_pd(t1, t3));
                _mm256_storeu_pd(p2, _mm256_sub_pd(t0, t2));
                _mm256_storeu_pd(p3, _mm256_sub_pd(t1, t3));
            }
        }

        let sign = avx2_i_sign(inv);
        let (s, p, w) = (src.map(|p| p as *const f64), dst.map(|p| p as *mut f64), w.map(|p| p as *const f64));
        let at = |off: usize| {
            (
                (s[0].add(off), s[1].add(off), s[2].add(off), s[3].add(off)),
                (p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off)),
                (w[0].add(off), w[1].add(off), w[2].add(off)),
            )
        };
        let mut off = 0;
        // Two pairs (64 B) per iter: first uses load-port vmovddup; second uses 32 B load (zero splits/OOB).
        while off < 2 * len {
            let (s, p, w) = at(off);
            step::<false, ZP>(s, p, w, sign, inv);
            let (s, p, w) = at(off + 4);
            step::<true, ZP>(s, p, w, sign, inv);
            off += 8;
        }
        true
    }
    // Fused radix-8 top pass: per 32 B column, `single_layer_fast`'s radix-2 step then
    // `quad_fast`'s radix-4 step on each half (backward: the reverse), op for op, so it is
    // bit-identical to those two passes with one load and one store of each point. Each step keeps
    // eight data ymm live (two complex points from each of the eight streams) plus the `i` sign.
    #[inline(always)]
    unsafe fn top_pass_8_fast<const ZP: bool>(
        x: *mut Complex,
        q: usize,
        top_rad2: *const Complex,
        core_even: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        use core::arch::x86_64::*;
        debug_assert!(
            q >= 4 && q.is_multiple_of(4) && from <= to && to <= q && from.is_multiple_of(4) && to.is_multiple_of(4) && (!ZP || !inv)
        );
        type Four = (__m256d, __m256d, __m256d, __m256d);

        // `quad_fast`'s forward step on `(x0, x1, x2, x3)`, stored at `p`.
        #[inline(always)]
        unsafe fn fwd4<const SAFE: bool>(
            (x0, x1, x2, x3): Four,
            p: [*mut f64; 4],
            (w1, w2, w3): (*const f64, *const f64, *const f64),
            sign: __m256d,
        ) {
            let (t0, t2) = (_mm256_add_pd(x0, x2), _mm256_sub_pd(x0, x2));
            let (t1, d) = (_mm256_add_pd(x1, x3), _mm256_sub_pd(x1, x3));
            let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
            _mm256_storeu_pd(p[0], _mm256_add_pd(t0, t1));
            _mm256_storeu_pd(p[1], avx2_cmul_aos::<SAFE>(_mm256_sub_pd(t0, t1), w2, false));
            _mm256_storeu_pd(p[2], avx2_cmul_aos::<SAFE>(_mm256_add_pd(t2, t3), w1, false));
            _mm256_storeu_pd(p[3], avx2_cmul_aos::<SAFE>(_mm256_sub_pd(t2, t3), w3, false));
        }
        // `quad_fast`'s backward step on the points at `p`.
        #[inline(always)]
        unsafe fn inv4<const SAFE: bool>(
            p: [*mut f64; 4],
            (w1, w2, w3): (*const f64, *const f64, *const f64),
            sign: __m256d,
        ) -> Four {
            let x0 = _mm256_loadu_pd(p[0]);
            let a1 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(p[1]), w2, true);
            let a2 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(p[2]), w1, true);
            let a3 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(p[3]), w3, true);
            let (t0, t1) = (_mm256_add_pd(x0, a1), _mm256_sub_pd(x0, a1));
            let (t2, d) = (_mm256_add_pd(a2, a3), _mm256_sub_pd(a2, a3));
            let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
            (_mm256_add_pd(t0, t2), _mm256_add_pd(t1, t3), _mm256_sub_pd(t0, t2), _mm256_sub_pd(t1, t3))
        }
        // `single_layer_fast`'s forward step: `(a + b, (a - b) w)`; `ZP` (`b == 0`): `(a, a w)`.
        #[inline(always)]
        unsafe fn dif2<const SAFE: bool, const ZP: bool>(pa: *const f64, pb: *const f64, wp: *const f64) -> (__m256d, __m256d) {
            let a = _mm256_loadu_pd(pa);
            if ZP {
                return (a, avx2_cmul_aos::<SAFE>(a, wp, false));
            }
            let b = _mm256_loadu_pd(pb);
            (_mm256_add_pd(a, b), avx2_cmul_aos::<SAFE>(_mm256_sub_pd(a, b), wp, false))
        }
        // `single_layer_fast`'s backward step: `a +- b w*`, stored at `(pa, pb)`.
        #[inline(always)]
        unsafe fn dit2<const SAFE: bool>(a: __m256d, b: __m256d, (pa, pb): (*mut f64, *mut f64), wp: *const f64) {
            let bw = avx2_cmul_aos::<SAFE>(b, wp, true);
            _mm256_storeu_pd(pa, _mm256_add_pd(a, bw));
            _mm256_storeu_pd(pb, _mm256_sub_pd(a, bw));
        }
        // One 32 B column at `off` of the eight `stride`-apart streams. `SAFE` as in
        // `avx2_cmul_aos`: the first column of each 64 B pair reads its twiddles with
        // `vmovddup` loads (`wp + 1` stays inside the second column), the second with one load.
        #[inline(always)]
        unsafe fn step<const SAFE: bool, const ZP: bool>(
            (x, r, w): (*mut f64, *const f64, *const f64),
            stride: usize,
            off: usize,
            sign: __m256d,
            inv: bool,
        ) {
            let p = |k: usize| x.add(k * stride + off);
            let rk = |k: usize| r.add(k * stride + off);
            let ws = (w.add(off), w.add(stride + off), w.add(2 * stride + off));
            let (lo_p, hi_p) = ([p(0), p(1), p(2), p(3)], [p(4), p(5), p(6), p(7)]);
            if !inv {
                let (l0, h0) = dif2::<SAFE, ZP>(p(0), p(4), rk(0));
                let (l1, h1) = dif2::<SAFE, ZP>(p(1), p(5), rk(1));
                let (l2, h2) = dif2::<SAFE, ZP>(p(2), p(6), rk(2));
                let (l3, h3) = dif2::<SAFE, ZP>(p(3), p(7), rk(3));
                fwd4::<SAFE>((l0, l1, l2, l3), lo_p, ws, sign);
                fwd4::<SAFE>((h0, h1, h2, h3), hi_p, ws, sign);
            } else {
                let lo = inv4::<SAFE>(lo_p, ws, sign);
                let hi = inv4::<SAFE>(hi_p, ws, sign);
                dit2::<SAFE>(lo.0, hi.0, (p(0), p(4)), rk(0));
                dit2::<SAFE>(lo.1, hi.1, (p(1), p(5)), rk(1));
                dit2::<SAFE>(lo.2, hi.2, (p(2), p(6)), rk(2));
                dit2::<SAFE>(lo.3, hi.3, (p(3), p(7)), rk(3));
            }
        }

        let sign = avx2_i_sign(inv);
        let stride = 2 * q;
        let ptrs = (x as *mut f64, top_rad2 as *const f64, core_even.add(q - 4) as *const f64);
        let mut off = 2 * from;
        let end = 2 * to;
        while off < end {
            step::<false, ZP>(ptrs, stride, off, sign, inv);
            step::<true, ZP>(ptrs, stride, off + 4, sign, inv);
            off += 8;
        }
        true
    }
    // Fused radix-16 leaf: `pass_4(q=4)` + 4-point butterflies with compile-time roots.
    #[inline(always)]
    unsafe fn leaf_16_fast(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::x86_64::*;
        use super::transform::{COS_PI_8, SIN_PI_8, SQRT1_2 as R};
        debug_assert!(n.is_multiple_of(16));

        #[inline(always)]
        unsafe fn wi_alt(im0: f64, im1: f64, inv: bool) -> __m256d {
            let (a, b) = if inv { (-im0, -im1) } else { (im0, im1) };
            _mm256_set_pd(b, -b, a, -a)
        }
        #[inline(always)]
        unsafe fn cmul_k(z: __m256d, wr: __m256d, wi: __m256d) -> __m256d {
            _mm256_fmadd_pd(z, wr, _mm256_mul_pd(_mm256_permute_pd::<0x5>(z), wi))
        }
        #[inline(always)]
        unsafe fn bfly4_fwd_k(
            p: *const f64,
            (w1r, w1i, w2r, w2i, w3r, w3i): (__m256d, __m256d, __m256d, __m256d, __m256d, __m256d),
            sign: __m256d,
        ) -> (__m256d, __m256d, __m256d, __m256d) {
            let (a0, a1) = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(8)));
            let (a2, a3) = (_mm256_loadu_pd(p.add(16)), _mm256_loadu_pd(p.add(24)));
            let (t0, t2) = (_mm256_add_pd(a0, a2), _mm256_sub_pd(a0, a2));
            let (t1, d) = (_mm256_add_pd(a1, a3), _mm256_sub_pd(a1, a3));
            let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
            (
                _mm256_add_pd(t0, t1),
                cmul_k(_mm256_sub_pd(t0, t1), w2r, w2i),
                cmul_k(_mm256_add_pd(t2, t3), w1r, w1i),
                cmul_k(_mm256_sub_pd(t2, t3), w3r, w3i),
            )
        }
        #[inline(always)]
        unsafe fn bfly4_inv_k(
            (u0, u1, u2, u3): (__m256d, __m256d, __m256d, __m256d),
            (w1r, w1i, w2r, w2i, w3r, w3i): (__m256d, __m256d, __m256d, __m256d, __m256d, __m256d),
            sign: __m256d,
            p: *mut f64,
        ) {
            let (q1, q2, q3) = (cmul_k(u1, w2r, w2i), cmul_k(u2, w1r, w1i), cmul_k(u3, w3r, w3i));
            let (t0, t1) = (_mm256_add_pd(u0, q1), _mm256_sub_pd(u0, q1));
            let (t2, d) = (_mm256_add_pd(q2, q3), _mm256_sub_pd(q2, q3));
            let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
            _mm256_storeu_pd(p, _mm256_add_pd(t0, t2));
            _mm256_storeu_pd(p.add(8), _mm256_add_pd(t1, t3));
            _mm256_storeu_pd(p.add(16), _mm256_sub_pd(t0, t2));
            _mm256_storeu_pd(p.add(24), _mm256_sub_pd(t1, t3));
        }

        let sign = avx2_i_sign(inv);
        let wa = (
            _mm256_set_pd(COS_PI_8, COS_PI_8, 1.0, 1.0),
            wi_alt(0.0, -SIN_PI_8, inv),
            _mm256_set_pd(R, R, 1.0, 1.0),
            wi_alt(0.0, -R, inv),
            _mm256_set_pd(SIN_PI_8, SIN_PI_8, 1.0, 1.0),
            wi_alt(0.0, -COS_PI_8, inv),
        );
        let wb = (
            _mm256_set_pd(SIN_PI_8, SIN_PI_8, R, R),
            wi_alt(-R, -COS_PI_8, inv),
            _mm256_set_pd(-R, -R, 0.0, 0.0),
            wi_alt(-1.0, -R, inv),
            _mm256_set_pd(-COS_PI_8, -COS_PI_8, -R, -R),
            wi_alt(-R, SIN_PI_8, inv),
        );
        let mut p = x as *mut f64;
        let end = p.add(2 * n);
        while p < end {
            if !inv {
                let (u0a, u1a, u2a, u3a) = bfly4_fwd_k(p, wa, sign);
                let (u0b, u1b, u2b, u3b) = bfly4_fwd_k(p.add(4), wb, sign);
                avx2_pair_4_fwd((u0a, u0b, u1a, u1b), sign, p);
                avx2_pair_4_fwd((u2a, u2b, u3a, u3b), sign, p.add(16));
            } else {
                let (u0a, u0b, u1a, u1b) = avx2_pair_4_inv(p, sign);
                let (u2a, u2b, u3a, u3b) = avx2_pair_4_inv(p.add(16), sign);
                bfly4_inv_k((u0a, u1a, u2a, u3a), wa, sign, p);
                bfly4_inv_k((u0b, u1b, u2b, u3b), wb, sign, p.add(4));
            }
            p = p.add(32);
        }
        true
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_odd_fast<const R: usize, const ZP: bool>(
        buf: *mut Complex,
        total: usize,
        len: usize,
        leg: usize,
        tw: *const Complex,
        whole: usize,
        inv: bool,
        prefetch: Option<usize>,
    ) -> bool {
        debug_assert!(whole.is_multiple_of(4) && (!ZP || (!inv && total == len)));
        // `ZP` only runs forward (asserted above), so the inverse arms need no zero-padded copy.
        match (inv, prefetch) {
            (false, Some(pa)) => avx2_odd_loop::<R, ZP, true, false>(buf, total, len, leg, tw, whole, pa),
            (false, None) => avx2_odd_loop::<R, ZP, false, false>(buf, total, len, leg, tw, whole, 0),
            (true, Some(pa)) => avx2_odd_loop::<R, false, true, true>(buf, total, len, leg, tw, whole, pa),
            (true, None) => avx2_odd_loop::<R, false, false, true>(buf, total, len, leg, tw, whole, 0),
        }
        true
    }
    // `transform::pass_9`, two AoS points per register (`avx2_pass9_step`): each butterfly is
    // `avx2_odd_step::<3>`'s (`avx2_bfly3_aos`), so the result is bit-identical to two
    // `pass_odd_fast::<3>` passes. The generic `pass_9` must never run on this backend: it fuses
    // the generic `pass_3`'s op graph, which rounds unlike `pass_odd_fast::<3>`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_9_fast<const ZP: bool>(
        buf: *mut Complex,
        total: usize,
        len: usize,
        leg: usize,
        tw: *const Complex,
        tw_in: *const Complex,
        range: (usize, usize),
        inv: bool,
    ) -> bool {
        debug_assert!(
            leg.is_multiple_of(3) && (leg / 3).is_multiple_of(4) && range.0 <= range.1 && range.1 <= leg / 3
                && range.0.is_multiple_of(4) && range.1.is_multiple_of(4) && (!ZP || (!inv && total == len))
        );
        avx2_pass9_loop::<ZP>(buf, total, len, leg, tw, tw_in, range, inv);
        true
    }
});

// Whether AVX2+FMA fuses radix-9 pairs in production (`Avx2::PASS9_MIN_H`). Off, no inner leg is
// within its limits, but `pass_9_fast` stays built and audited, and `PairsMode::Always` (which
// ignores the limits) still runs it in the bit-identity tests. Measured on the i7-8750H (PERF2-M1,
// `scripts/x86-gate.sh`) and left off: products of 6401 and 10753 limbs ran 2-4% faster, but
// complex transforms of 9216 and 27648 points 11.5% and 7.2% slower.
#[cfg(target_arch = "x86_64")]
pub(crate) const AVX2_PASS9: bool = false;

// `Avx2`'s `pass9_apart` models the data as one set phase (its 9 legs, `16 h` bytes apart, a whole
// number of `PASS9_SET_SPAN`s), so every inner leg it fuses past `PASS9_FREE_H` must be one. A fused
// `h` is `2^k` or `3 * 2^k` (odd parts 9, 27, 45 over a power-of-two core) and at least
// `PASS9_MIN_H`; the largest such `h` whose `16 h` is not a multiple of the span is
// `3 * (span / 32)` (384 for 4 KiB: `16 h` is 1.5 spans), so `PASS9_MIN_H` must exceed it.
#[cfg(target_arch = "x86_64")]
const _: () = {
    let (min_h, span) = (<Avx2 as Lanes>::PASS9_MIN_H, <Avx2 as Lanes>::PASS9_SET_SPAN);
    assert!(min_h > 3 * (span / 32) && <Avx2 as Lanes>::PASS9_FREE_H < min_h);
};

// --- x86-64 AVX-512F backend (8 f64 lanes, lane order [0, 4, 1, 5, 2, 6, 3, 7]) ---

// --- O3: Shared AoS 512-bit complex multiply and sign helpers ---

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_i_sign(inv: bool) -> core::arch::x86_64::__m512i {
    let (e, o) = if !inv { (0i64, i64::MIN) } else { (i64::MIN, 0i64) };
    core::arch::x86_64::_mm512_set_epi64(o, e, o, e, o, e, o, e)
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_cmul_aos<const SAFE: bool>(
    z: core::arch::x86_64::__m512d,
    wp: *const f64,
    inv: bool,
) -> core::arch::x86_64::__m512d {
    use core::arch::x86_64::*;
    let (wr, wi) = if SAFE {
        let w = _mm512_loadu_pd(wp);
        (_mm512_movedup_pd(_mm512_loadu_pd(wp)), _mm512_unpackhi_pd(w, w))
    } else {
        (_mm512_movedup_pd(_mm512_loadu_pd(wp)), _mm512_movedup_pd(_mm512_loadu_pd(wp.add(1))))
    };
    let prod = _mm512_mul_pd(_mm512_permute_pd::<0x55>(z), wi);
    if !inv { _mm512_fmaddsub_pd(z, wr, prod) } else { _mm512_fmsubadd_pd(z, wr, prod) }
}

// --- O4: Shared AoS 512-bit radix-2 pair loop for Avx512::{single_layer_fast, pair_fast} ---

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_pair_aos<const IN_PLACE: bool, const ZP: bool>(
    src: [*const Complex; 2],
    dst: [*mut Complex; 2],
    tw: *const Complex,
    len: usize,
    inv: bool,
) {
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn step<const SAFE: bool, const IN_PLACE: bool, const ZP: bool>(
        (sa, sb): (*const f64, *const f64),
        (da, db): (*mut f64, *mut f64),
        wp: *const f64,
        inv: bool,
    ) {
        let a = _mm512_loadu_pd(sa);
        if ZP {
            if !IN_PLACE {
                _mm512_storeu_pd(da, a);
            }
            _mm512_storeu_pd(db, avx512_cmul_aos::<SAFE>(a, wp, false));
            return;
        }
        let b = _mm512_loadu_pd(sb);
        if !inv {
            _mm512_storeu_pd(da, _mm512_add_pd(a, b));
            _mm512_storeu_pd(db, avx512_cmul_aos::<SAFE>(_mm512_sub_pd(a, b), wp, false));
        } else {
            let bw = avx512_cmul_aos::<SAFE>(b, wp, true);
            _mm512_storeu_pd(da, _mm512_add_pd(a, bw));
            _mm512_storeu_pd(db, _mm512_sub_pd(a, bw));
        }
    }

    let (sa, sb) = (src[0] as *const f64, src[1] as *const f64);
    let (da, db) = (dst[0] as *mut f64, dst[1] as *mut f64);
    let tw_f = tw as *const f64;
    let end = 2 * len;
    let mut off = 0;
    while off < end {
        step::<false, IN_PLACE, ZP>((sa.add(off), sb.add(off)), (da.add(off), db.add(off)), tw_f.add(off), inv);
        let off2 = off + 8;
        step::<true, IN_PLACE, ZP>((sa.add(off2), sb.add(off2)), (da.add(off2), db.add(off2)), tw_f.add(off2), inv);
        off += 16;
    }
}

// --- O5: AoS 512-bit odd-radix (3, 5, 7) helpers ---

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_alt_sign(v: f64, inv: bool) -> core::arch::x86_64::__m512d {
    let x = if inv { v } else { -v };
    core::arch::x86_64::_mm512_set_pd(x, -x, x, -x, x, -x, x, -x)
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_odd_pair<const SAFE: bool, const ZP: bool, const INV: bool>(
    pa: *const f64,
    pb: *const f64,
    wa: *const f64,
    wb: *const f64,
) -> (core::arch::x86_64::__m512d, core::arch::x86_64::__m512d) {
    use core::arch::x86_64::*;
    let mut xa = _mm512_loadu_pd(pa);
    if ZP {
        return (xa, xa);
    }
    let mut xb = _mm512_loadu_pd(pb);
    if INV {
        xa = avx512_cmul_aos::<SAFE>(xa, wa, true);
        xb = avx512_cmul_aos::<SAFE>(xb, wb, true);
    }
    (_mm512_add_pd(xa, xb), _mm512_sub_pd(xa, xb))
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_odd_finish<const SAFE: bool, const INV: bool>(
    a: core::arch::x86_64::__m512d,
    b: core::arch::x86_64::__m512d,
    wa: *const f64,
    wb: *const f64,
) -> (core::arch::x86_64::__m512d, core::arch::x86_64::__m512d) {
    use core::arch::x86_64::*;
    let (mut ya, mut yb) = (_mm512_add_pd(a, b), _mm512_sub_pd(a, b));
    if !INV {
        ya = avx512_cmul_aos::<SAFE>(ya, wa, false);
        yb = avx512_cmul_aos::<SAFE>(yb, wb, false);
    }
    (ya, yb)
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_bfly3_aos<const SAFE: bool, const ZP: bool>(
    x: [core::arch::x86_64::__m512d; 3],
    w: *const f64,
    stride: usize,
    inv: bool,
) -> [core::arch::x86_64::__m512d; 3] {
    use super::transform::R3_S1;
    use core::arch::x86_64::*;
    let (w1, w2) = (w, w.add(stride));
    let (t1, t2) = if ZP {
        (x[1], x[1])
    } else {
        let (mut xa, mut xb) = (x[1], x[2]);
        if inv {
            xa = avx512_cmul_aos::<SAFE>(xa, w1, true);
            xb = avx512_cmul_aos::<SAFE>(xb, w2, true);
        }
        (_mm512_add_pd(xa, xb), _mm512_sub_pd(xa, xb))
    };
    let y0 = _mm512_add_pd(x[0], t1);
    let m1 = _mm512_fnmadd_pd(_mm512_set1_pd(0.5), t1, x[0]);
    let m2 = _mm512_mul_pd(_mm512_permute_pd::<0x55>(t2), avx512_alt_sign(R3_S1, inv));
    let (mut ya, mut yb) = (_mm512_add_pd(m1, m2), _mm512_sub_pd(m1, m2));
    if !inv {
        ya = avx512_cmul_aos::<SAFE>(ya, w1, false);
        yb = avx512_cmul_aos::<SAFE>(yb, w2, false);
    }
    [y0, ya, yb]
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
unsafe fn avx512_odd_step<const R: usize, const SAFE: bool, const ZP: bool, const INV: bool>(
    base: *mut f64,
    tw: *const f64,
    stride: usize,
    off: usize,
) {
    use core::arch::x86_64::*;
    use super::transform::{R5_C2, R5_S1, R5_S2, R7_C1, R7_C2, R7_C3, R7_S1, R7_S2, R7_S3};
    let p0 = base.add(off);
    let x0 = _mm512_loadu_pd(p0);
    match R {
        3 => {
            let (p1, p2) = (base.add(stride + off), base.add(2 * stride + off));
            let x1 = _mm512_loadu_pd(p1);
            let x2 = if ZP { x1 } else { _mm512_loadu_pd(p2) };
            let [y0, y1, y2] = avx512_bfly3_aos::<SAFE, ZP>([x0, x1, x2], tw.add(off), stride, INV);
            _mm512_storeu_pd(p0, y0);
            _mm512_storeu_pd(p1, y1);
            _mm512_storeu_pd(p2, y2);
        }
        5 => {
            let (p1, p2) = (base.add(stride + off), base.add(2 * stride + off));
            let (p3, p4) = (base.add(3 * stride + off), base.add(4 * stride + off));
            let (w1, w2) = (tw.add(off), tw.add(stride + off));
            let (w3, w4) = (tw.add(2 * stride + off), tw.add(3 * stride + off));
            let (t1, t3) = avx512_odd_pair::<SAFE, ZP, INV>(p1, p4, w1, w4);
            let (t2, t4) = avx512_odd_pair::<SAFE, ZP, INV>(p2, p3, w2, w3);
            let t5 = _mm512_add_pd(t1, t2);
            let y0 = _mm512_add_pd(x0, t5);
            let m1 = _mm512_fnmadd_pd(_mm512_set1_pd(0.25), t5, x0);
            let m2 = _mm512_mul_pd(_mm512_set1_pd(R5_C2), _mm512_sub_pd(t1, t2));
            let (a1, a2) = (_mm512_add_pd(m1, m2), _mm512_sub_pd(m1, m2));
            let (t3s, t4s) = (_mm512_permute_pd::<0x55>(t3), _mm512_permute_pd::<0x55>(t4));
            let (s1, s2) = (avx512_alt_sign(R5_S1, INV), avx512_alt_sign(R5_S2, INV));
            let ib1 = _mm512_fmadd_pd(s2, t4s, _mm512_mul_pd(s1, t3s));
            let ib2 = _mm512_fnmadd_pd(s1, t4s, _mm512_mul_pd(s2, t3s));
            let (y1, y4) = avx512_odd_finish::<SAFE, INV>(a1, ib1, w1, w4);
            let (y2, y3) = avx512_odd_finish::<SAFE, INV>(a2, ib2, w2, w3);
            _mm512_storeu_pd(p0, y0);
            _mm512_storeu_pd(p1, y1);
            _mm512_storeu_pd(p2, y2);
            _mm512_storeu_pd(p3, y3);
            _mm512_storeu_pd(p4, y4);
        }
        7 => {
            let (p1, p2, p3) = (base.add(stride + off), base.add(2 * stride + off), base.add(3 * stride + off));
            let (p4, p5, p6) = (base.add(4 * stride + off), base.add(5 * stride + off), base.add(6 * stride + off));
            let (w1, w2, w3) = (tw.add(off), tw.add(stride + off), tw.add(2 * stride + off));
            let (w4, w5, w6) = (tw.add(3 * stride + off), tw.add(4 * stride + off), tw.add(5 * stride + off));
            let (u1, v1) = avx512_odd_pair::<SAFE, ZP, INV>(p1, p6, w1, w6);
            let (u2, v2) = avx512_odd_pair::<SAFE, ZP, INV>(p2, p5, w2, w5);
            let (u3, v3) = avx512_odd_pair::<SAFE, ZP, INV>(p3, p4, w3, w4);
            let y0 = _mm512_add_pd(_mm512_add_pd(x0, u1), _mm512_add_pd(u2, u3));
            let (c1, c2, c3) = (_mm512_set1_pd(R7_C1), _mm512_set1_pd(R7_C2), _mm512_set1_pd(R7_C3));
            let r1 = _mm512_fmadd_pd(c3, u3, _mm512_fmadd_pd(c2, u2, _mm512_fmadd_pd(c1, u1, x0)));
            let r2 = _mm512_fmadd_pd(c1, u3, _mm512_fmadd_pd(c3, u2, _mm512_fmadd_pd(c2, u1, x0)));
            let r3 = _mm512_fmadd_pd(c2, u3, _mm512_fmadd_pd(c1, u2, _mm512_fmadd_pd(c3, u1, x0)));
            let (v1s, v2s, v3s) = (
                _mm512_permute_pd::<0x55>(v1),
                _mm512_permute_pd::<0x55>(v2),
                _mm512_permute_pd::<0x55>(v3),
            );
            let (s1, s2, s3) = (avx512_alt_sign(R7_S1, INV), avx512_alt_sign(R7_S2, INV), avx512_alt_sign(R7_S3, INV));
            let iq1 = _mm512_fmadd_pd(s3, v3s, _mm512_fmadd_pd(s2, v2s, _mm512_mul_pd(s1, v1s)));
            let iq2 = _mm512_fnmadd_pd(s1, v3s, _mm512_fnmadd_pd(s3, v2s, _mm512_mul_pd(s2, v1s)));
            let iq3 = _mm512_fmadd_pd(s2, v3s, _mm512_fnmadd_pd(s1, v2s, _mm512_mul_pd(s3, v1s)));
            let (y1, y6) = avx512_odd_finish::<SAFE, INV>(r1, iq1, w1, w6);
            let (y2, y5) = avx512_odd_finish::<SAFE, INV>(r2, iq2, w2, w5);
            let (y3, y4) = avx512_odd_finish::<SAFE, INV>(r3, iq3, w3, w4);
            _mm512_storeu_pd(p0, y0);
            _mm512_storeu_pd(p1, y1);
            _mm512_storeu_pd(p2, y2);
            _mm512_storeu_pd(p3, y3);
            _mm512_storeu_pd(p4, y4);
            _mm512_storeu_pd(p5, y5);
            _mm512_storeu_pd(p6, y6);
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512_odd_loop<const R: usize, const ZP: bool, const PF: bool, const INV: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    whole: usize,
    pa: usize,
) {
    let (stride, end, pa_f, tw_f) = (2 * leg, 2 * whole, 2 * pa, tw as *const f64);
    let mut block = 0;
    while block < total {
        let base = buf.add(block) as *mut f64;
        let mut off = 0;
        while off < end {
            if PF {
                let at = off + pa_f;
                for k in 0..R {
                    ahead(base.wrapping_add(k * stride + at));
                    if k + 1 < R {
                        ahead(tw_f.wrapping_add(k * stride + at));
                    }
                }
            }
            avx512_odd_step::<R, false, ZP, INV>(base, tw_f, stride, off);
            avx512_odd_step::<R, true, ZP, INV>(base, tw_f, stride, off + 8);
            off += 16;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

// --- O11b: Experimental fused radix-9 outer pass (`pass_9_fast`) for AVX-512 ---
//
// One 64 B column of `transform::pass_9` at `p` (four AoS points per ZMM): `x[b][a]` at
// `p + b * 3 s + a * s` `f64`s (`s = 2 h`), using `avx512_bfly3_aos` op for op so the output is
// bit-identical to two `pass_odd_fast::<3>` passes. With 32 ZMM registers (9 data ZMMs live),
// the entire column stays in registers with zero spills; stores run in reverse leg order to avoid
// thrashing 8-way L1d AVX-512 cores (Zen 4/5, Skylake-X) as well as 12-way Emerald Rapids.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn avx512_pass9_step<const SAFE: bool, const ZP: bool, const INV: bool>(
    p: *mut f64,
    (w, w_in): (*const f64, *const f64),
    s: usize,
) {
    use core::arch::x86_64::*;
    let leg = 3 * s;
    let mut x = [[_mm512_setzero_pd(); 3]; 3];
    for (b, row) in x.iter_mut().enumerate() {
        if !ZP || b < 2 {
            for (a, v) in row.iter_mut().enumerate() {
                *v = _mm512_loadu_pd(p.add(b * leg + a * s));
            }
        }
    }
    if INV {
        for row in &mut x {
            *row = avx512_bfly3_aos::<SAFE, false>(*row, w_in, s, true);
        }
    }
    for a in 0..3 {
        let col = avx512_bfly3_aos::<SAFE, ZP>([x[0][a], x[1][a], x[2][a]], w.add(a * s), leg, INV);
        (x[0][a], x[1][a], x[2][a]) = (col[0], col[1], col[2]);
    }
    if !INV {
        for row in &mut x {
            *row = avx512_bfly3_aos::<SAFE, false>(*row, w_in, s, false);
        }
    }
    for (b, row) in x.iter().enumerate().rev() {
        for (a, v) in row.iter().enumerate().rev() {
            _mm512_storeu_pd(p.add(b * leg + a * s), *v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx512_pass9_loop<const ZP: bool, const INV: bool>(
    buf: *mut Complex,
    total: usize,
    len: usize,
    leg: usize,
    tw: *const Complex,
    tw_in: *const Complex,
    (from, to): (usize, usize),
) {
    let s = 2 * (leg / 3);
    let (w, w_in) = (tw as *const f64, tw_in as *const f64);
    let (start, end) = (2 * from, 2 * to);
    let mut block = 0;
    while block < total {
        let base = buf.add(block) as *mut f64;
        let mut off = start;
        while off < end {
            avx512_pass9_step::<false, ZP, INV>(base.add(off), (w.add(off), w_in.add(off)), s);
            avx512_pass9_step::<true, ZP, INV>(base.add(off + 8), (w.add(off + 8), w_in.add(off + 8)), s);
            off += 16;
        }
        if ZP {
            break;
        }
        block += len;
    }
}

// Experimental production gate for AVX-512 fused radix-9 (`Avx512::PASS9_MIN_H`). Kept on its
// own commit (`avx512-O11b`) for direct A/B verification on 12-way L1d Emerald Rapids and 8-way
// Zen 4/5 hardware.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const AVX512_PASS9: bool = true;

// --- O11a: AVX-512F vs AVX-512F+DQ+VL ops (FP-domain vxorpd/vandnotpd & hardware vcvtqq2pd) ---

#[cfg(target_arch = "x86_64")]
pub(crate) trait Avx512Ops: Copy {
    unsafe fn xor_sign(v: core::arch::x86_64::__m512d, s: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512d;
    unsafe fn vabs(v: core::arch::x86_64::__m512d) -> core::arch::x86_64::__m512d;
    unsafe fn load_i64_vec(src: *const i64) -> (core::arch::x86_64::__m512d, u64);
}

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) struct Avx512FOnly;

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) struct Avx512WithDq;

#[cfg(target_arch = "x86_64")]
impl Avx512Ops for Avx512FOnly {
    #[inline(always)]
    unsafe fn xor_sign(v: core::arch::x86_64::__m512d, s: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512d {
        use core::arch::x86_64::*;
        _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(v), s))
    }
    #[inline(always)]
    unsafe fn vabs(v: core::arch::x86_64::__m512d) -> core::arch::x86_64::__m512d {
        use core::arch::x86_64::*;
        let mask = _mm512_set1_epi64(i64::MAX);
        _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), mask))
    }
    #[inline(always)]
    unsafe fn load_i64_vec(src: *const i64) -> (core::arch::x86_64::__m512d, u64) {
        use core::arch::x86_64::*;
        const EXP_2_52: i64 = 0x4330_0000_0000_0000;
        let v = _mm512_loadu_si512(src as *const _);
        let shifted = _mm512_add_epi64(v, _mm512_set1_epi64(1i64 << 51));
        if _mm512_test_epi64_mask(shifted, _mm512_set1_epi64(!((1i64 << 52) - 1))) == 0 {
            let biased = _mm512_castsi512_pd(_mm512_or_si512(shifted, _mm512_set1_epi64(EXP_2_52)));
            let magic = _mm512_set1_pd(f64::from_bits(EXP_2_52 as u64) + (1u64 << 51) as f64);
            let hint = u64::from(_mm512_test_epi64_mask(v, v) != 0);
            return (_mm512_sub_pd(biased, magic), hint);
        }
        let mut tmp = [0.0f64; 8];
        let mut or_abs = 0u64;
        let mut j = 0;
        while j < 8 {
            let x = *src.add(j);
            or_abs |= x.unsigned_abs();
            tmp[j] = x as f64;
            j += 1;
        }
        (_mm512_loadu_pd(tmp.as_ptr()), or_abs)
    }
}

#[cfg(target_arch = "x86_64")]
impl Avx512Ops for Avx512WithDq {
    #[inline(always)]
    unsafe fn xor_sign(v: core::arch::x86_64::__m512d, s: core::arch::x86_64::__m512i) -> core::arch::x86_64::__m512d {
        use core::arch::x86_64::*;
        _mm512_xor_pd(v, _mm512_castsi512_pd(s))
    }
    #[inline(always)]
    unsafe fn vabs(v: core::arch::x86_64::__m512d) -> core::arch::x86_64::__m512d {
        use core::arch::x86_64::*;
        _mm512_andnot_pd(_mm512_set1_pd(-0.0), v)
    }
    #[inline(always)]
    unsafe fn load_i64_vec(src: *const i64) -> (core::arch::x86_64::__m512d, u64) {
        use core::arch::x86_64::*;
        let v = _mm512_loadu_si512(src as *const _);
        let f = _mm512_cvtepi64_pd(v);
        let abs_v = _mm512_abs_epi64(v);
        let big = _mm512_cmpgt_epu64_mask(abs_v, _mm512_set1_epi64(1i64 << 53));
        let nz = _mm512_test_epi64_mask(v, v);
        let hint = if big != 0 { (1u64 << 53) + 1 } else { u64::from(nz != 0) };
        (f, hint)
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx512<O: Avx512Ops = Avx512FOnly>(core::arch::x86_64::__m512d, core::marker::PhantomData<O>);

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(crate) type Avx512Dq = Avx512<Avx512WithDq>;

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
impl<O: Avx512Ops> Avx512<O> {
    const SPLIT_1: [[u64; 8]; 2] = lanes_512(1, false);
    const SPLIT_2: [[u64; 8]; 2] = lanes_512(2, false);
    const JOIN_1: [[u64; 8]; 2] = lanes_512(1, true);
    const JOIN_2: [[u64; 8]; 2] = lanes_512(2, true);

    #[inline(always)]
    fn new(v: core::arch::x86_64::__m512d) -> Self {
        Self(v, core::marker::PhantomData)
    }

    #[inline(always)]
    fn permute2(a: Self, b: Self, table: &[[u64; 8]; 2]) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            let first = _mm512_loadu_si512(table[0].as_ptr() as *const _);
            let second = _mm512_loadu_si512(table[1].as_ptr() as *const _);
            (Self::new(_mm512_permutex2var_pd(a.0, first, b.0)), Self::new(_mm512_permutex2var_pd(a.0, second, b.0)))
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl<O: Avx512Ops> Lanes for Avx512<O> {
    const N: usize = 8;
    const HAS_FMA: bool = true;
    const TOP_RADIX8: bool = true;
    const TOP_RADIX8_REACH: u32 = 2;
    const TOP_RADIX8_MIN_Q: usize = 16;
    // Experimental fused radix-9 limits for x86 AVX-512 (4 KiB L1d set span, 48 KiB 12-way L1d
    // and 2 MiB L2 on Emerald Rapids; 32 KiB 8-way L1d and 1 MiB L2 on Zen 4/5). At `h = 512`,
    // 9 legs = 72 KiB > 48 KiB L1d and `16 h = 8 KiB` is a whole multiple of the 4 KiB set span;
    // at `h = 4096`, data (576 KiB) + twiddles (512 KiB) stay inside L2.
    const PASS9_MIN_H: usize = if AVX512_PASS9 { 512 } else { usize::MAX };
    const PASS9_MAX_H: usize = 1 << 12;
    const PASS9_FREE_H: usize = 0;
    const PASS9_SET_SPAN: usize = 1 << 12;
    const PASS9_GAP: usize = 512;
    #[inline(always)]
    fn splat(x: f64) -> Self {
        unsafe { Self::new(core::arch::x86_64::_mm512_set1_pd(x)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const f64) -> Self {
        Self::new(core::arch::x86_64::_mm512_loadu_pd(src))
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut f64) {
        core::arch::x86_64::_mm512_storeu_pd(dst, self.0)
    }
    // In-lane unpack: order [0, 4, 1, 5, 2, 6, 3, 7], zero cross-lane permutes.
    #[inline(always)]
    unsafe fn load_complex(src: *const Complex) -> (Self, Self) {
        use core::arch::x86_64::*;
        let p = src as *const f64;
        let (a, b) = (_mm512_loadu_pd(p), _mm512_loadu_pd(p.add(8)));
        (Self::new(_mm512_unpacklo_pd(a, b)), Self::new(_mm512_unpackhi_pd(a, b)))
    }
    #[inline(always)]
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::x86_64::*;
        let p = dst as *mut f64;
        _mm512_storeu_pd(p, _mm512_unpacklo_pd(re.0, im.0));
        _mm512_storeu_pd(p.add(8), _mm512_unpackhi_pd(re.0, im.0));
    }
    #[inline(always)]
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self) {
        use core::arch::x86_64::*;
        let p = src as *const f64;
        let (a, b) = (_mm512_loadu_pd(p.sub(6)), _mm512_loadu_pd(p.sub(14)));
        let (lo, hi) = (_mm512_unpacklo_pd(a, b), _mm512_unpackhi_pd(a, b));
        (Self::new(_mm512_shuffle_f64x2::<0x1B>(lo, lo)), Self::new(_mm512_shuffle_f64x2::<0x1B>(hi, hi)))
    }
    #[inline(always)]
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::x86_64::*;
        let p = dst as *mut f64;
        let (lo, hi) = (_mm512_unpacklo_pd(re.0, im.0), _mm512_unpackhi_pd(re.0, im.0));
        _mm512_storeu_pd(p.sub(6), _mm512_shuffle_f64x2::<0x1B>(lo, lo));
        _mm512_storeu_pd(p.sub(14), _mm512_shuffle_f64x2::<0x1B>(hi, hi));
    }
    // --- O7: Pure 512-bit memory-order real->complex store and 8-wide i64 loader ---
    // Two masked `vpermpd {k1}{z}` write 8 real lanes as 8 `Complex { re, im: +0.0 }` via two 64 B
    // ZMM stores (no 256-bit extracts or splits).
    #[inline(always)]
    unsafe fn store_real_as_complex(dst: *mut Complex, re: Self) {
        use core::arch::x86_64::*;
        let p = dst as *mut f64;
        let idx0 = _mm512_set_epi64(0, 3, 0, 2, 0, 1, 0, 0);
        let idx1 = _mm512_set_epi64(0, 7, 0, 6, 0, 5, 0, 4);
        _mm512_storeu_pd(p, _mm512_maskz_permutexvar_pd(0x55, idx0, re.0));
        _mm512_storeu_pd(p.add(8), _mm512_maskz_permutexvar_pd(0x55, idx1, re.0));
    }
    #[inline(always)]
    unsafe fn load_i64_vec(src: *const i64) -> (Self, u64) {
        let (f, hint) = O::load_i64_vec(src);
        (Self::new(f), hint)
    }
    // --- O9: Pure 512-bit store_quads (8 x 64 B ZMM stores, zero 256-bit extracts) ---
    // `store_complex`'s unpacks give points `[0 | 1 | 2 | 3]` and `[4 | 5 | 6 | 7]` by 128-bit
    // lane; each point's 4-point quadrant `[z, -z, -i z, +i z]` fits one full 64 B ZMM store.
    #[inline(always)]
    unsafe fn store_quads(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::x86_64::*;

        #[inline(always)]
        unsafe fn store_4_quads<O: Avx512Ops>(
            p: *mut f64,
            zv: __m512d,
            wv: __m512d,
            sign: __m512i,
            (idx_q0, idx_q1): (__m512i, __m512i),
        ) {
            let a01 = _mm512_shuffle_f64x2::<0x44>(zv, wv);
            let a23 = _mm512_shuffle_f64x2::<0xEE>(zv, wv);
            let na01 = O::xor_sign(a01, sign);
            let na23 = O::xor_sign(a23, sign);
            _mm512_storeu_pd(p, _mm512_permutex2var_pd(a01, idx_q0, na01));
            _mm512_storeu_pd(p.add(8), _mm512_permutex2var_pd(a01, idx_q1, na01));
            _mm512_storeu_pd(p.add(16), _mm512_permutex2var_pd(a23, idx_q0, na23));
            _mm512_storeu_pd(p.add(24), _mm512_permutex2var_pd(a23, idx_q1, na23));
        }

        let p = dst as *mut f64;
        let sign = _mm512_set1_epi64(i64::MIN);
        let idxs = (
            _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0),
            _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2),
        );
        let nre = re.vneg().0;
        let (z_lo, z_hi) = (_mm512_unpacklo_pd(re.0, im.0), _mm512_unpackhi_pd(re.0, im.0));
        let (w_lo, w_hi) = (_mm512_unpacklo_pd(im.0, nre), _mm512_unpackhi_pd(im.0, nre));
        store_4_quads::<O>(p, z_lo, w_lo, sign, idxs);
        store_4_quads::<O>(p.add(32), z_hi, w_hi, sign, idxs);
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Self::new(core::arch::x86_64::_mm512_add_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Self::new(core::arch::x86_64::_mm512_sub_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vmul(self, rhs: Self) -> Self {
        unsafe { Self::new(core::arch::x86_64::_mm512_mul_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vneg(self) -> Self {
        use core::arch::x86_64::*;
        unsafe { Self::new(O::xor_sign(self.0, _mm512_set1_epi64(i64::MIN))) }
    }
    #[inline(always)]
    fn vabs(self) -> Self {
        unsafe { Self::new(O::vabs(self.0)) }
    }
    // `MAXPD(rhs, self)` returns `self` on unordered lanes, keeping a NaN `self`; lanes where
    // `rhs` is NaN keep `rhs` through the write mask.
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            let ordered = _mm512_cmp_pd_mask::<_CMP_ORD_Q>(rhs.0, rhs.0);
            Self::new(_mm512_mask_max_pd(rhs.0, ordered, rhs.0, self.0))
        }
    }
    #[inline(always)]
    fn vround(self) -> Self {
        use core::arch::x86_64::*;
        unsafe { Self::new(_mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) }
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self::new(core::arch::x86_64::_mm512_fmadd_pd(self.0, b.0, c.0)) }
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Self::new(core::arch::x86_64::_mm512_fnmadd_pd(self.0, b.0, c.0)) }
    }
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        match H {
            1 => Self::permute2(a, b, &Self::SPLIT_1),
            2 => Self::permute2(a, b, &Self::SPLIT_2),
            4 => unsafe { (Self::new(_mm512_unpacklo_pd(a.0, b.0)), Self::new(_mm512_unpackhi_pd(a.0, b.0))) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        match H {
            1 => Self::permute2(x, y, &Self::JOIN_1),
            2 => Self::permute2(x, y, &Self::JOIN_2),
            4 => unsafe { (Self::new(_mm512_unpacklo_pd(x.0, y.0)), Self::new(_mm512_unpackhi_pd(x.0, y.0))) },
            _ => unreachable!(),
        }
    }
    // --- O1: 8-limb AVX-512 scale, magic-bias round, 8x4 transpose, and carry ---
    #[inline(always)]
    unsafe fn scale_and_accumulate_4<const MODE: u8>(
        coefs: *const f64,
        out: *mut u64,
        n_limbs: usize,
        inv_s: f64,
        carry: &mut i64,
        metric: &mut f64,
    ) -> bool {
        use core::arch::x86_64::*;
        use super::product::carry_limb;
        debug_assert!(n_limbs.is_multiple_of(4));
        let inv = Self::splat(inv_s);
        let magic = Self::splat(ROUND_MAGIC);
        let mask52 = _mm512_set1_epi64((1i64 << 52) - 1);
        let mask16 = _mm512_set1_epi64(0xFFFF);
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
        // Bias of u_k = d_k + 2^51 is 2^51 + ((1<<3)+(1<<19)+(1<<35))*2^64.
        let bias_b = _mm512_set1_epi64(1i64 << 19);
        let bias_hi = _mm512_set1_epi64((1i64 << 3) | (1i64 << 19) | (1i64 << 35));

        #[repr(C, align(64))]
        struct Words<T>([T; 8]);
        let (mut los, mut his) = (Words([0u64; 8]), Words([0i64; 8]));
        let mut c = *carry;
        let mut k = 0;
        let mut dmax = Self::new(_mm512_setzero_pd());
        while k + 8 <= n_limbs {
            let p = coefs.add(4 * k);
            let (x0, x1, x2, x3) = (Self::load(p), Self::load(p.add(8)), Self::load(p.add(16)), Self::load(p.add(24)));
            let (v0, v1, v2, v3) = (x0.fmadd(inv, magic), x1.fmadd(inv, magic), x2.fmadd(inv, magic), x3.fmadd(inv, magic));
            if MODE == SCALE_DIST {
                let d0 = x0.vmul(inv).vsub(v0.vsub(magic)).vabs().0;
                let d1 = x1.vmul(inv).vsub(v1.vsub(magic)).vabs().0;
                let d2 = x2.vmul(inv).vsub(v2.vsub(magic)).vabs().0;
                let d3 = x3.vmul(inv).vsub(v3.vsub(magic)).vabs().0;
                dmax = Self::new(_mm512_max_pd(_mm512_max_pd(dmax.0, _mm512_max_pd(d0, d1)), _mm512_max_pd(d2, d3)));
            } else if MODE == SCALE_GUARD {
                let m01 = x0.vabs().vmax(x1.vabs());
                let m23 = x2.vabs().vmax(x3.vabs());
                dmax = dmax.vmax(m01.vmax(m23));
            }
            let r0 = _mm512_and_si512(_mm512_castpd_si512(v0.0), mask52);
            let r1 = _mm512_and_si512(_mm512_castpd_si512(v1.0), mask52);
            let r2 = _mm512_and_si512(_mm512_castpd_si512(v2.0), mask52);
            let r3 = _mm512_and_si512(_mm512_castpd_si512(v3.0), mask52);

            // Transpose 8 limbs x 4 digits in 8 shuffles; limb order in u0..u3 is [0, 2, 1, 3, 4, 6, 5, 7].
            let t0 = _mm512_unpacklo_epi64(r0, r1);
            let t1 = _mm512_unpackhi_epi64(r0, r1);
            let t2 = _mm512_unpacklo_epi64(r2, r3);
            let t3 = _mm512_unpackhi_epi64(r2, r3);
            let u0 = _mm512_shuffle_i64x2::<0x88>(t0, t2);
            let u2 = _mm512_shuffle_i64x2::<0xDD>(t0, t2);
            let u1 = _mm512_shuffle_i64x2::<0x88>(t1, t3);
            let u3 = _mm512_shuffle_i64x2::<0xDD>(t1, t3);

            let a = _mm512_add_epi64(u0, _mm512_slli_epi64::<16>(_mm512_and_si512(u1, mask16)));
            let b = _mm512_sub_epi64(
                _mm512_add_epi64(
                    _mm512_add_epi64(u2, _mm512_srli_epi64::<16>(u1)),
                    _mm512_slli_epi64::<16>(_mm512_and_si512(u3, mask16)),
                ),
                bias_b,
            );
            let b2 = _mm512_add_epi64(b, _mm512_srli_epi64::<32>(a));
            let lo_v = _mm512_or_si512(_mm512_and_si512(a, mask32), _mm512_slli_epi64::<32>(b2));
            let hi_v = _mm512_sub_epi64(
                _mm512_add_epi64(_mm512_srli_epi64::<16>(u3), _mm512_srli_epi64::<32>(b2)),
                bias_hi,
            );

            // Store to aligned stack and read via volatile loads so the carry chain uses load ports
            // instead of Port-5 vector extracts.
            _mm512_store_si512(los.0.as_mut_ptr() as *mut _, lo_v);
            _mm512_store_si512(his.0.as_mut_ptr() as *mut _, hi_v);
            let (lp, hp) = (los.0.as_ptr(), his.0.as_ptr());
            let dst = out.add(k);
            *dst = carry_limb((lp.read_volatile(), hp.read_volatile()), &mut c);
            *dst.add(1) = carry_limb((lp.add(2).read_volatile(), hp.add(2).read_volatile()), &mut c);
            *dst.add(2) = carry_limb((lp.add(1).read_volatile(), hp.add(1).read_volatile()), &mut c);
            *dst.add(3) = carry_limb((lp.add(3).read_volatile(), hp.add(3).read_volatile()), &mut c);
            *dst.add(4) = carry_limb((lp.add(4).read_volatile(), hp.add(4).read_volatile()), &mut c);
            *dst.add(5) = carry_limb((lp.add(6).read_volatile(), hp.add(6).read_volatile()), &mut c);
            *dst.add(6) = carry_limb((lp.add(5).read_volatile(), hp.add(5).read_volatile()), &mut c);
            *dst.add(7) = carry_limb((lp.add(7).read_volatile(), hp.add(7).read_volatile()), &mut c);
            k += 8;
        }
        *carry = c;
        if MODE == SCALE_DIST {
            let mut lanes = [0.0f64; 8];
            _mm512_storeu_pd(lanes.as_mut_ptr(), dmax.0);
            let mut m = *metric;
            let mut i = 0;
            while i < 8 {
                m = m.max(lanes[i]);
                i += 1;
            }
            *metric = m;
        } else if MODE == SCALE_GUARD {
            let mut lanes = [0.0f64; 8];
            _mm512_storeu_pd(lanes.as_mut_ptr(), dmax.0);
            let mut m = *metric;
            let mut i = 0;
            while i < 8 {
                m = max_nan(m, lanes[i]);
                i += 1;
            }
            *metric = m;
        }
        if k < n_limbs {
            debug_assert_eq!(n_limbs - k, 4);
            <Avx2 as Lanes>::scale_and_accumulate_4::<MODE>(coefs.add(4 * k), out.add(k), 4, inv_s, carry, metric);
        }
        true
    }
    // --- O2: Fused AoS 512-bit radix-16 leaf (4 complex/ZMM, replaces narrow_run<8>) ---
    #[inline(always)]
    unsafe fn leaf_16_fast(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::x86_64::*;
        use super::transform::{COS_PI_8, SIN_PI_8, SQRT1_2 as R};
        debug_assert!(n.is_multiple_of(16));

        #[inline(always)]
        unsafe fn wi_alt4(i0: f64, i1: f64, i2: f64, i3: f64, inv: bool) -> __m512d {
            let (a, b, c, d) = if inv { (-i0, -i1, -i2, -i3) } else { (i0, i1, i2, i3) };
            _mm512_set_pd(d, -d, c, -c, b, -b, a, -a)
        }
        #[inline(always)]
        unsafe fn cmul_k(z: __m512d, wr: __m512d, wi: __m512d) -> __m512d {
            _mm512_fmadd_pd(z, wr, _mm512_mul_pd(_mm512_permute_pd::<0x55>(z), wi))
        }
        #[inline(always)]
        unsafe fn pair4_fwd<O: Avx512Ops>(
            a: __m512d,
            b: __m512d,
            sign_hi: __m512i,
            (idx_odd_rot, idx_fwd_lo, idx_fwd_hi): (__m512i, __m512i, __m512i),
        ) -> (__m512d, __m512d) {
            let a0 = _mm512_shuffle_f64x2::<0x44>(a, b);
            let a1 = _mm512_shuffle_f64x2::<0xEE>(a, b);
            let (s0, d0) = (_mm512_add_pd(a0, a1), _mm512_sub_pd(a0, a1));
            let v0 = _mm512_shuffle_f64x2::<0x88>(s0, d0);
            let v1 = O::xor_sign(_mm512_permutex2var_pd(s0, idx_odd_rot, d0), sign_hi);
            let (p, q) = (_mm512_add_pd(v0, v1), _mm512_sub_pd(v0, v1));
            (_mm512_permutex2var_pd(p, idx_fwd_lo, q), _mm512_permutex2var_pd(p, idx_fwd_hi, q))
        }
        #[inline(always)]
        unsafe fn pair4_inv<O: Avx512Ops>(a: __m512d, b: __m512d, sign_hi: __m512i, idx_odd_rot: __m512i) -> (__m512d, __m512d) {
            let e = _mm512_shuffle_f64x2::<0x88>(a, b);
            let o = _mm512_shuffle_f64x2::<0xDD>(a, b);
            let (s, d) = (_mm512_add_pd(e, o), _mm512_sub_pd(e, o));
            let v0 = _mm512_shuffle_f64x2::<0x88>(s, d);
            let v1 = O::xor_sign(_mm512_permutex2var_pd(s, idx_odd_rot, d), sign_hi);
            let (p, q) = (_mm512_add_pd(v0, v1), _mm512_sub_pd(v0, v1));
            (_mm512_shuffle_f64x2::<0x88>(p, q), _mm512_shuffle_f64x2::<0xDD>(p, q))
        }

        let (e, o) = if !inv { (0i64, i64::MIN) } else { (i64::MIN, 0i64) };
        let sign = _mm512_set_epi64(o, e, o, e, o, e, o, e);
        let sign_hi = _mm512_set_epi64(o, e, o, e, 0, 0, 0, 0);
        let idx_odd_rot = _mm512_set_epi64(14, 15, 10, 11, 7, 6, 3, 2);
        let idx_fwd_lo = _mm512_set_epi64(13, 12, 5, 4, 9, 8, 1, 0);
        let idx_fwd_hi = _mm512_set_epi64(15, 14, 7, 6, 11, 10, 3, 2);
        let w1r = _mm512_set_pd(SIN_PI_8, SIN_PI_8, R, R, COS_PI_8, COS_PI_8, 1.0, 1.0);
        let w1i = wi_alt4(0.0, -SIN_PI_8, -R, -COS_PI_8, inv);
        let w2r = _mm512_set_pd(-R, -R, 0.0, 0.0, R, R, 1.0, 1.0);
        let w2i = wi_alt4(0.0, -R, -1.0, -R, inv);
        let w3r = _mm512_set_pd(-COS_PI_8, -COS_PI_8, -R, -R, SIN_PI_8, SIN_PI_8, 1.0, 1.0);
        let w3i = wi_alt4(0.0, -COS_PI_8, -R, SIN_PI_8, inv);

        let mut p = x as *mut f64;
        let end = p.add(2 * n);
        while p < end {
            let (r0, r1) = (_mm512_loadu_pd(p), _mm512_loadu_pd(p.add(8)));
            let (r2, r3) = (_mm512_loadu_pd(p.add(16)), _mm512_loadu_pd(p.add(24)));
            if !inv {
                let (t0, t2) = (_mm512_add_pd(r0, r2), _mm512_sub_pd(r0, r2));
                let (t1, d) = (_mm512_add_pd(r1, r3), _mm512_sub_pd(r1, r3));
                let t3 = O::xor_sign(_mm512_permute_pd::<0x55>(d), sign);
                let u0 = _mm512_add_pd(t0, t1);
                let u1 = cmul_k(_mm512_sub_pd(t0, t1), w2r, w2i);
                let u2 = cmul_k(_mm512_add_pd(t2, t3), w1r, w1i);
                let u3 = cmul_k(_mm512_sub_pd(t2, t3), w3r, w3i);
                let idxs = (idx_odd_rot, idx_fwd_lo, idx_fwd_hi);
                let (y0, y1) = pair4_fwd::<O>(u0, u1, sign_hi, idxs);
                let (y2, y3) = pair4_fwd::<O>(u2, u3, sign_hi, idxs);
                _mm512_storeu_pd(p, y0);
                _mm512_storeu_pd(p.add(8), y1);
                _mm512_storeu_pd(p.add(16), y2);
                _mm512_storeu_pd(p.add(24), y3);
            } else {
                let (u0, u1) = pair4_inv::<O>(r0, r1, sign_hi, idx_odd_rot);
                let (u2, u3) = pair4_inv::<O>(r2, r3, sign_hi, idx_odd_rot);
                let q1 = cmul_k(u1, w2r, w2i);
                let q2 = cmul_k(u2, w1r, w1i);
                let q3 = cmul_k(u3, w3r, w3i);
                let (t0, t1) = (_mm512_add_pd(u0, q1), _mm512_sub_pd(u0, q1));
                let (t2, d) = (_mm512_add_pd(q2, q3), _mm512_sub_pd(q2, q3));
                let t3 = O::xor_sign(_mm512_permute_pd::<0x55>(d), sign);
                _mm512_storeu_pd(p, _mm512_add_pd(t0, t2));
                _mm512_storeu_pd(p.add(8), _mm512_add_pd(t1, t3));
                _mm512_storeu_pd(p.add(16), _mm512_sub_pd(t0, t2));
                _mm512_storeu_pd(p.add(24), _mm512_sub_pd(t1, t3));
            }
            p = p.add(32);
        }
        true
    }
    // --- O3: Interleaved AoS 512-bit radix-4 butterflies (vfmaddsub/vfmsubadd + load-port vmovddup) ---
    #[inline(always)]
    unsafe fn quad_fast<const ZP: bool>(
        src: [*const Complex; 4],
        dst: [*mut Complex; 4],
        w: [*const Complex; 3],
        len: usize,
        inv: bool,
    ) -> bool {
        use core::arch::x86_64::*;
        debug_assert!(len >= 8 && len.is_multiple_of(8) && (!ZP || !inv));

        #[inline(always)]
        unsafe fn step<O: Avx512Ops, const SAFE: bool, const ZP: bool>(
            s: [*const f64; 4],
            p: [*mut f64; 4],
            w: [*const f64; 3],
            off: usize,
            sign: __m512i,
            inv: bool,
        ) {
            let (s0, s1, s2, s3) = (s[0].add(off), s[1].add(off), s[2].add(off), s[3].add(off));
            let (p0, p1, p2, p3) = (p[0].add(off), p[1].add(off), p[2].add(off), p[3].add(off));
            let (w1, w2, w3) = (w[0].add(off), w[1].add(off), w[2].add(off));
            if !inv {
                let (x0, x1) = (_mm512_loadu_pd(s0), _mm512_loadu_pd(s1));
                let ((t0, t2), (t1, d)) = if ZP {
                    ((x0, x0), (x1, x1))
                } else {
                    let (x2, x3) = (_mm512_loadu_pd(s2), _mm512_loadu_pd(s3));
                    ((_mm512_add_pd(x0, x2), _mm512_sub_pd(x0, x2)), (_mm512_add_pd(x1, x3), _mm512_sub_pd(x1, x3)))
                };
                let t3 = O::xor_sign(_mm512_permute_pd::<0x55>(d), sign);
                _mm512_storeu_pd(p0, _mm512_add_pd(t0, t1));
                _mm512_storeu_pd(p1, avx512_cmul_aos::<SAFE>(_mm512_sub_pd(t0, t1), w2, false));
                _mm512_storeu_pd(p2, avx512_cmul_aos::<SAFE>(_mm512_add_pd(t2, t3), w1, false));
                _mm512_storeu_pd(p3, avx512_cmul_aos::<SAFE>(_mm512_sub_pd(t2, t3), w3, false));
            } else {
                let x0 = _mm512_loadu_pd(s0);
                let a1 = avx512_cmul_aos::<SAFE>(_mm512_loadu_pd(s1), w2, true);
                let a2 = avx512_cmul_aos::<SAFE>(_mm512_loadu_pd(s2), w1, true);
                let a3 = avx512_cmul_aos::<SAFE>(_mm512_loadu_pd(s3), w3, true);
                let (t0, t1) = (_mm512_add_pd(x0, a1), _mm512_sub_pd(x0, a1));
                let (t2, d) = (_mm512_add_pd(a2, a3), _mm512_sub_pd(a2, a3));
                let t3 = O::xor_sign(_mm512_permute_pd::<0x55>(d), sign);
                _mm512_storeu_pd(p0, _mm512_add_pd(t0, t2));
                _mm512_storeu_pd(p1, _mm512_add_pd(t1, t3));
                _mm512_storeu_pd(p2, _mm512_sub_pd(t0, t2));
                _mm512_storeu_pd(p3, _mm512_sub_pd(t1, t3));
            }
        }

        let sign = avx512_i_sign(inv);
        let s = [src[0] as *const f64, src[1] as *const f64, src[2] as *const f64, src[3] as *const f64];
        let p = [dst[0] as *mut f64, dst[1] as *mut f64, dst[2] as *mut f64, dst[3] as *mut f64];
        let w = [w[0] as *const f64, w[1] as *const f64, w[2] as *const f64];
        let end = 2 * len;
        let mut off = 0;
        // Two 64 B steps (8 butterflies) per iter: first uses load-port vmovddup; second uses 64 B load (0 OOB).
        while off < end {
            step::<O, false, ZP>(s, p, w, off, sign, inv);
            step::<O, true, ZP>(s, p, w, off + 8, sign, inv);
            off += 16;
        }
        true
    }
    // --- O4: AoS 512-bit odd-log2 kernels (single_layer_fast, pair_fast, top_pass_8_fast) ---
    #[inline(always)]
    unsafe fn single_layer_fast<const ZP: bool>(
        x: *mut Complex,
        h: usize,
        tw: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        debug_assert!(
            h >= 8 && h.is_multiple_of(8) && from <= to && to <= h && from.is_multiple_of(8) && to.is_multiple_of(8) && (!ZP || !inv)
        );
        let (a, b) = (x.add(from), x.add(h + from));
        avx512_pair_aos::<true, ZP>([a, b], [a, b], tw.add(from), to - from, inv);
        true
    }
    #[inline(always)]
    unsafe fn pair_fast<const ZP: bool>(
        src: [*const Complex; 2],
        dst: [*mut Complex; 2],
        tw: *const Complex,
        len: usize,
        inv: bool,
    ) -> bool {
        debug_assert!(len >= 8 && len.is_multiple_of(8) && (!ZP || !inv));
        avx512_pair_aos::<false, ZP>(src, dst, tw, len, inv);
        true
    }
    #[inline(always)]
    unsafe fn top_pass_8_fast<const ZP: bool>(
        x: *mut Complex,
        q: usize,
        top_rad2: *const Complex,
        core_even: *const Complex,
        (from, to): (usize, usize),
        inv: bool,
    ) -> bool {
        use core::arch::x86_64::*;
        debug_assert!(
            q >= 8 && q.is_multiple_of(8) && from <= to && to <= q && from.is_multiple_of(8) && to.is_multiple_of(8) && (!ZP || !inv)
        );
        type Four = (__m512d, __m512d, __m512d, __m512d);

        #[inline(always)]
        unsafe fn fwd4<O: Avx512Ops, const SAFE: bool>(
            (x0, x1, x2, x3): Four,
            p: [*mut f64; 4],
            (w1, w2, w3): (*const f64, *const f64, *const f64),
            sign: __m512i,
        ) {
            let (t0, t2) = (_mm512_add_pd(x0, x2), _mm512_sub_pd(x0, x2));
            let (t1, d) = (_mm512_add_pd(x1, x3), _mm512_sub_pd(x1, x3));
            let t3 = O::xor_sign(_mm512_permute_pd::<0x55>(d), sign);
            _mm512_storeu_pd(p[0], _mm512_add_pd(t0, t1));
            _mm512_storeu_pd(p[1], avx512_cmul_aos::<SAFE>(_mm512_sub_pd(t0, t1), w2, false));
            _mm512_storeu_pd(p[2], avx512_cmul_aos::<SAFE>(_mm512_add_pd(t2, t3), w1, false));
            _mm512_storeu_pd(p[3], avx512_cmul_aos::<SAFE>(_mm512_sub_pd(t2, t3), w3, false));
        }
        #[inline(always)]
        unsafe fn inv4<O: Avx512Ops, const SAFE: bool>(
            p: [*mut f64; 4],
            (w1, w2, w3): (*const f64, *const f64, *const f64),
            sign: __m512i,
        ) -> Four {
            let x0 = _mm512_loadu_pd(p[0]);
            let a1 = avx512_cmul_aos::<SAFE>(_mm512_loadu_pd(p[1]), w2, true);
            let a2 = avx512_cmul_aos::<SAFE>(_mm512_loadu_pd(p[2]), w1, true);
            let a3 = avx512_cmul_aos::<SAFE>(_mm512_loadu_pd(p[3]), w3, true);
            let (t0, t1) = (_mm512_add_pd(x0, a1), _mm512_sub_pd(x0, a1));
            let (t2, d) = (_mm512_add_pd(a2, a3), _mm512_sub_pd(a2, a3));
            let t3 = O::xor_sign(_mm512_permute_pd::<0x55>(d), sign);
            (_mm512_add_pd(t0, t2), _mm512_add_pd(t1, t3), _mm512_sub_pd(t0, t2), _mm512_sub_pd(t1, t3))
        }
        #[inline(always)]
        unsafe fn dif2<const SAFE: bool, const ZP: bool>(pa: *const f64, pb: *const f64, wp: *const f64) -> (__m512d, __m512d) {
            let a = _mm512_loadu_pd(pa);
            if ZP {
                return (a, avx512_cmul_aos::<SAFE>(a, wp, false));
            }
            let b = _mm512_loadu_pd(pb);
            (_mm512_add_pd(a, b), avx512_cmul_aos::<SAFE>(_mm512_sub_pd(a, b), wp, false))
        }
        #[inline(always)]
        unsafe fn dit2<const SAFE: bool>(a: __m512d, b: __m512d, (pa, pb): (*mut f64, *mut f64), wp: *const f64) {
            let bw = avx512_cmul_aos::<SAFE>(b, wp, true);
            _mm512_storeu_pd(pa, _mm512_add_pd(a, bw));
            _mm512_storeu_pd(pb, _mm512_sub_pd(a, bw));
        }
        #[inline(always)]
        unsafe fn step<O: Avx512Ops, const SAFE: bool, const ZP: bool>(
            (x, r, w): (*mut f64, *const f64, *const f64),
            stride: usize,
            off: usize,
            sign: __m512i,
            inv: bool,
        ) {
            let p0 = x.add(off);
            let p1 = x.add(stride + off);
            let p2 = x.add(2 * stride + off);
            let p3 = x.add(3 * stride + off);
            let p4 = x.add(4 * stride + off);
            let p5 = x.add(5 * stride + off);
            let p6 = x.add(6 * stride + off);
            let p7 = x.add(7 * stride + off);
            let r0 = r.add(off);
            let r1 = r.add(stride + off);
            let r2 = r.add(2 * stride + off);
            let r3 = r.add(3 * stride + off);
            let ws = (w.add(off), w.add(stride + off), w.add(2 * stride + off));
            let (lo_p, hi_p) = ([p0, p1, p2, p3], [p4, p5, p6, p7]);
            if !inv {
                let (l0, h0) = dif2::<SAFE, ZP>(p0, p4, r0);
                let (l1, h1) = dif2::<SAFE, ZP>(p1, p5, r1);
                let (l2, h2) = dif2::<SAFE, ZP>(p2, p6, r2);
                let (l3, h3) = dif2::<SAFE, ZP>(p3, p7, r3);
                fwd4::<O, SAFE>((l0, l1, l2, l3), lo_p, ws, sign);
                fwd4::<O, SAFE>((h0, h1, h2, h3), hi_p, ws, sign);
            } else {
                let lo = inv4::<O, SAFE>(lo_p, ws, sign);
                let hi = inv4::<O, SAFE>(hi_p, ws, sign);
                dit2::<SAFE>(lo.0, hi.0, (p0, p4), r0);
                dit2::<SAFE>(lo.1, hi.1, (p1, p5), r1);
                dit2::<SAFE>(lo.2, hi.2, (p2, p6), r2);
                dit2::<SAFE>(lo.3, hi.3, (p3, p7), r3);
            }
        }

        let sign = avx512_i_sign(inv);
        let stride = 2 * q;
        let ptrs = (x as *mut f64, top_rad2 as *const f64, core_even.add(q - 4) as *const f64);
        let mut off = 2 * from;
        let end = 2 * to;
        while off < end {
            step::<O, false, ZP>(ptrs, stride, off, sign, inv);
            step::<O, true, ZP>(ptrs, stride, off + 8, sign, inv);
            off += 16;
        }
        true
    }
    // --- O5: Interleaved AoS 512-bit odd-radix (3, 5, 7) outer passes ---
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_odd_fast<const R: usize, const ZP: bool>(
        buf: *mut Complex,
        total: usize,
        len: usize,
        leg: usize,
        tw: *const Complex,
        whole: usize,
        inv: bool,
        prefetch: Option<usize>,
    ) -> bool {
        debug_assert!(whole.is_multiple_of(8) && (!ZP || (!inv && total == len)));
        match (inv, prefetch) {
            (false, Some(pa)) => avx512_odd_loop::<R, ZP, true, false>(buf, total, len, leg, tw, whole, pa),
            (false, None) => avx512_odd_loop::<R, ZP, false, false>(buf, total, len, leg, tw, whole, 0),
            (true, Some(pa)) => avx512_odd_loop::<R, false, true, true>(buf, total, len, leg, tw, whole, pa),
            (true, None) => avx512_odd_loop::<R, false, false, true>(buf, total, len, leg, tw, whole, 0),
        }
        true
    }
    // --- O11b: Interleaved AoS 512-bit fused radix-9 outer pass ---
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_9_fast<const ZP: bool>(
        buf: *mut Complex,
        total: usize,
        len: usize,
        leg: usize,
        tw: *const Complex,
        tw_in: *const Complex,
        range: (usize, usize),
        inv: bool,
    ) -> bool {
        debug_assert!(
            leg.is_multiple_of(3)
                && (leg / 3).is_multiple_of(8)
                && range.0 <= range.1
                && range.1 <= leg / 3
                && range.0.is_multiple_of(8)
                && range.1.is_multiple_of(8)
                && (!ZP || (!inv && total == len))
        );
        if !inv {
            avx512_pass9_loop::<ZP, false>(buf, total, len, leg, tw, tw_in, range);
        } else {
            avx512_pass9_loop::<false, true>(buf, total, len, leg, tw, tw_in, range);
        }
        true
    }
    // --- O8: Interleaved AoS 512-bit recombine_fast and cmul_scale_fast ---
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn recombine_fast<const SQR: bool, const TW: bool>(
        dst: *mut Complex,
        za: *const Complex,
        zb: *const Complex,
        tw: *const Complex,
        (fwd_off, rev_off, tw_off): (usize, usize, usize),
        len: usize,
        block_tw: Complex,
    ) -> bool {
        use core::arch::x86_64::*;
        debug_assert!(len.is_multiple_of(8));

        #[inline(always)]
        unsafe fn cmul_exact<O: Avx512Ops>(a: __m512d, b: __m512d, sign_re: __m512i) -> __m512d {
            let ar = _mm512_movedup_pd(a);
            let ai_alt = O::xor_sign(_mm512_unpackhi_pd(a, a), sign_re);
            _mm512_fmadd_pd(ai_alt, _mm512_permute_pd::<0x55>(b), _mm512_mul_pd(ar, b))
        }
        #[inline(always)]
        unsafe fn cmadd_exact<O: Avx512Ops>(c: __m512d, a: __m512d, b: __m512d, sign_re: __m512i) -> __m512d {
            let ar = _mm512_movedup_pd(a);
            let ai_alt = O::xor_sign(_mm512_unpackhi_pd(a, a), sign_re);
            let t = _mm512_fmadd_pd(ai_alt, _mm512_permute_pd::<0x55>(b), c);
            _mm512_fmadd_pd(ar, b, t)
        }
        #[inline(always)]
        unsafe fn csqr_exact(a: __m512d) -> __m512d {
            let ar = _mm512_movedup_pd(a);
            let ai = _mm512_unpackhi_pd(a, a);
            let re = _mm512_fnmadd_pd(ai, ai, _mm512_mul_pd(ar, ar));
            let im = _mm512_mul_pd(_mm512_add_pd(ar, ar), ai);
            _mm512_mask_blend_pd(0xAA, re, im)
        }
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn step<O: Avx512Ops, const SQR: bool, const TW: bool>(
            za_f: *const f64,
            za_r4: *const f64,
            zb_f: *const f64,
            zb_r4: *const f64,
            dst_f: *mut f64,
            dst_r4: *mut f64,
            tw_p: *const f64,
            bt: __m512d,
            (sign_im, sign_re): (__m512i, __m512i),
        ) {
            let zak = _mm512_loadu_pd(za_f);
            let zam_m = _mm512_loadu_pd(za_r4);
            let zam = _mm512_shuffle_f64x2::<0x1B>(zam_m, zam_m);
            let mut w = _mm512_loadu_pd(tw_p);
            if TW {
                w = cmul_exact::<O>(w, bt, sign_re);
            }
            let ea = _mm512_add_pd(zak, O::xor_sign(zam, sign_im));
            let oa = _mm512_add_pd(
                _mm512_permute_pd::<0x55>(zam),
                O::xor_sign(_mm512_permute_pd::<0x55>(zak), sign_im),
            );
            let (ec, oc) = if !SQR {
                let zbk = _mm512_loadu_pd(zb_f);
                let zbm_m = _mm512_loadu_pd(zb_r4);
                let zbm = _mm512_shuffle_f64x2::<0x1B>(zbm_m, zbm_m);
                let eb = _mm512_add_pd(zbk, O::xor_sign(zbm, sign_im));
                let ob = _mm512_add_pd(
                    _mm512_permute_pd::<0x55>(zbm),
                    O::xor_sign(_mm512_permute_pd::<0x55>(zbk), sign_im),
                );
                let ec = cmadd_exact::<O>(
                    cmul_exact::<O>(ea, eb, sign_re),
                    cmul_exact::<O>(oa, ob, sign_re),
                    w,
                    sign_re,
                );
                let oc = cmadd_exact::<O>(cmul_exact::<O>(ea, ob, sign_re), oa, eb, sign_re);
                (ec, oc)
            } else {
                let eo = cmul_exact::<O>(ea, oa, sign_re);
                let ec = cmadd_exact::<O>(csqr_exact(ea), csqr_exact(oa), w, sign_re);
                (ec, _mm512_add_pd(eo, eo))
            };
            let oc_swp = _mm512_permute_pd::<0x55>(oc);
            let at_k = _mm512_add_pd(ec, O::xor_sign(oc_swp, sign_re));
            let at_mk = _mm512_add_pd(oc_swp, O::xor_sign(ec, sign_im));
            _mm512_storeu_pd(dst_f, at_k);
            _mm512_storeu_pd(dst_r4, _mm512_shuffle_f64x2::<0x1B>(at_mk, at_mk));
        }

        let (za_f, za_r) = (za.add(fwd_off) as *const f64, za.add(rev_off) as *const f64);
        let (zb_f, zb_r) = if SQR {
            (za_f, za_r)
        } else {
            (zb.add(fwd_off) as *const f64, zb.add(rev_off) as *const f64)
        };
        let (dst_f, dst_r) = (dst.add(fwd_off) as *mut f64, dst.add(rev_off) as *mut f64);
        let tw_p = tw.add(tw_off) as *const f64;
        let bt = _mm512_set_pd(
            block_tw.im, block_tw.re, block_tw.im, block_tw.re,
            block_tw.im, block_tw.re, block_tw.im, block_tw.re,
        );
        let signs = (avx512_i_sign(false), avx512_i_sign(true));
        let end = 2 * len;
        let mut o = 0;
        while o < end {
            step::<O, SQR, TW>(
                za_f.add(o),
                za_r.sub(o + 6),
                zb_f.add(o),
                zb_r.sub(o + 6),
                dst_f.add(o),
                dst_r.sub(o + 6),
                tw_p.add(o),
                bt,
                signs,
            );
            step::<O, SQR, TW>(
                za_f.add(o + 8),
                za_r.sub(o + 14),
                zb_f.add(o + 8),
                zb_r.sub(o + 14),
                dst_f.add(o + 8),
                dst_r.sub(o + 14),
                tw_p.add(o + 8),
                bt,
                signs,
            );
            o += 16;
        }
        true
    }
    #[inline(always)]
    unsafe fn cmul_scale_fast(a: *mut Complex, b: *const Complex, len: usize, scale: f64) -> bool {
        use core::arch::x86_64::*;
        debug_assert!(len.is_multiple_of(8));
        let (ap, bp, sv) = (a as *mut f64, b as *const f64, _mm512_set1_pd(scale));
        let sign_re = avx512_i_sign(true);
        let end = 2 * len;
        let mut o = 0;
        while o < end {
            let (a0, b0) = (_mm512_loadu_pd(ap.add(o)), _mm512_loadu_pd(bp.add(o)));
            let ai0 = O::xor_sign(_mm512_unpackhi_pd(a0, a0), sign_re);
            let p0 = _mm512_fmadd_pd(ai0, _mm512_permute_pd::<0x55>(b0), _mm512_mul_pd(_mm512_movedup_pd(a0), b0));
            _mm512_storeu_pd(ap.add(o), _mm512_mul_pd(p0, sv));

            let (a1, b1) = (_mm512_loadu_pd(ap.add(o + 8)), _mm512_loadu_pd(bp.add(o + 8)));
            let ai1 = O::xor_sign(_mm512_unpackhi_pd(a1, a1), sign_re);
            let p1 = _mm512_fmadd_pd(ai1, _mm512_permute_pd::<0x55>(b1), _mm512_mul_pd(_mm512_movedup_pd(a1), b1));
            _mm512_storeu_pd(ap.add(o + 8), _mm512_mul_pd(p1, sv));
            o += 16;
        }
        true
    }
    // --- O9: 4-lane Avx2 half-width steps for s=4 twiddle doubling and 4..7 tails ---
    #[inline(always)]
    unsafe fn dd_products_half(
        hi: *const Complex,
        lo: *const Complex,
        a: DdC,
        dh: *mut Complex,
        dl: *mut Complex,
    ) -> bool {
        super::twiddles::mul_dd_lanes::<Avx2, true>(hi, lo, a, dh, dl);
        true
    }
    #[inline(always)]
    unsafe fn round_products_half<const QUAD: bool>(
        hi: *const Complex,
        lo: *const Complex,
        a: DdC,
        dst: *mut Complex,
    ) -> bool {
        let (bhr, bhi) = Avx2::load_complex(hi);
        let (blr, bli) = Avx2::load_complex(lo);
        let ((s, re_tail), (t, im_tail)) = super::twiddles::dd_product_parts_v(bhr, bhi, blr, bli, a);
        if QUAD {
            Avx2::store_quads(dst, s.vadd(re_tail), t.vadd(im_tail));
        } else {
            Avx2::store_complex(dst, s.vadd(re_tail), t.vadd(im_tail));
        }
        true
    }
    #[inline(always)]
    unsafe fn reflect_octant_half(src_rev: *const Complex, dst: *mut Complex) -> bool {
        let (re, im) = Avx2::load_complex_rev(src_rev);
        Avx2::store_complex(dst, im.vneg(), re.vneg());
        true
    }
    #[inline(always)]
    unsafe fn rotate_half(src: *const Complex, dst: *mut Complex) -> bool {
        let (re, im) = Avx2::load_complex(src);
        Avx2::store_complex(dst, im, re.vneg());
        true
    }
}

#[cfg(target_arch = "x86_64")]
const _: () = {
    let (min_h, span) = (<Avx512 as Lanes>::PASS9_MIN_H, <Avx512 as Lanes>::PASS9_SET_SPAN);
    assert!(min_h > 3 * (span / 32) && <Avx512 as Lanes>::PASS9_FREE_H < min_h);
};

// Compile-time / runtime architecture dispatch (`by_arch!`).
macro_rules! by_arch {
    (@emit $(#[$attr:meta])* $vis:vis fn $name:ident [$($decl:tt)*] [$($pass:tt)*] ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $kernel:ident) => {
        $(#[$attr])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name<$($decl)*>($($arg: $ty),*) $(-> $ret)? {
            // SAFETY: `Vector` is enabled at compile time on this target.
            #[cfg(not(any(all(test, feature = "std"), all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))))]
            unsafe {
                $kernel::<$crate::simd::Vector, $($pass)*>($($arg),*)
            }
            #[cfg(all(any(all(test, feature = "std"), all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma")))), target_arch = "x86_64"))]
            {
                #[cfg(all(target_feature = "avx512f", not(all(target_feature = "avx512dq", target_feature = "avx512vl"))))]
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512<$($decl)*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx512, $($pass)*>($($arg),*)
                }
                #[cfg(not(all(target_feature = "avx512f", not(all(target_feature = "avx512dq", target_feature = "avx512vl")))))]
                #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512<$($decl)*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx512Dq, $($pass)*>($($arg),*)
                }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2_fma<$($decl)*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx2, $($pass)*>($($arg),*)
                }
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2<$($decl)*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx2NoFma, $($pass)*>($($arg),*)
                }
                // SAFETY: `dispatch_mode` reports 8 only on an AVX-512F CPU, 4 only with AVX2+FMA, 3 only
                // with AVX2.
                match $crate::simd::dispatch_mode() {
                    8 => unsafe { avx512::<$($pass)*>($($arg),*) },
                    4 => unsafe { avx2_fma::<$($pass)*>($($arg),*) },
                    3 => unsafe { avx2::<$($pass)*>($($arg),*) },
                    _ => unsafe { $kernel::<f64, $($pass)*>($($arg),*) },
                }
            }
            #[cfg(all(test, feature = "std", not(target_arch = "x86_64")))]
            match $crate::simd::dispatch_mode() {
                1 => unsafe { $kernel::<f64, $($pass)*>($($arg),*) },
                _ => unsafe { $kernel::<$crate::simd::Vector, $($pass)*>($($arg),*) },
            }
        }
    };
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$(const $c:ident: $cty:ty),+>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $kernel:ident) => {
        $crate::simd::by_arch!(@emit $(#[$attr])* $vis fn $name [$(const $c: $cty),+] [$($c),+] ($($arg: $ty),*) $(-> $ret)? => $kernel);
    };
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$($g:ident: $bound:path),*>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $kernel:ident) => {
        $crate::simd::by_arch!(@emit $(#[$attr])* $vis fn $name [$($g: $bound),*] [$($g),*] ($($arg: $ty),*) $(-> $ret)? => $kernel);
    };
}
pub(crate) use by_arch;

// Align lent buffers/tables to 64 B (`ALIGN_WORDS` / `ALIGN_POINTS` cover the prefix skip).
pub(crate) const ALIGN: usize = 64;
pub(crate) const ALIGN_WORDS: usize = ALIGN / 8 - 1;
pub(crate) const ALIGN_POINTS: usize = ALIGN / 16 - 1;

#[inline(always)]
pub(crate) fn align_slice<T>(buf: &mut [T]) -> &mut [T] {
    let skip = ((buf.as_ptr() as usize).wrapping_neg() % ALIGN / size_of::<T>()).min(buf.len());
    &mut buf[skip..]
}

// Intel's store forwarding compares only an address's low 12 bits before the full address, so a
// load whose address matches a store still in flight mod `PAGE_BYTES` waits on it (4K aliasing).
pub(crate) const PAGE_BYTES: usize = 4096;

// Where a large transform's data starts against its tables, mod `PAGE_BYTES`: `skew_slice` puts it
// `DATA_SKEW` bytes past the `core_even` table. A radix-4 pass of quarter `q` on points `x` reads
// twiddle row `k` at point `core_even + q - 4 + k q + j` as it stores `x + (k + 1) q + j`, so the
// row trails quarter `k + 1` by `64` bytes plus the data's offset from the table, and once `16 q`
// is a multiple of `PAGE_BYTES` it trails every quarter (of every block) by that mod `PAGE_BYTES`.
// With the data co-aligned to the table each twiddle load 4K-aliases a store of an iteration or
// two before (PERF2-H1: 1.09-1.17x on products of 256 limbs and up, x86-64). Half a page puts the
// rows as far behind every store as a page allows.
pub(crate) const DATA_SKEW: usize = PAGE_BYTES / 2;
const _: () = assert!(DATA_SKEW.is_multiple_of(ALIGN) && DATA_SKEW < PAGE_BYTES);

// `buf` from its first 64-byte boundary `DATA_SKEW` bytes past `anchor` (rounded up to a 64-byte
// boundary) mod `PAGE_BYTES`: a skip of fewer than `PAGE_BYTES` bytes, so at most
// `PAGE_BYTES / size_of::<T>() - 1` elements (`SKEW_WORDS`, `SKEW_POINTS`). `anchor` is an address,
// or just its offset in a page. As with `align_slice`, a `Complex` view of words at an odd word
// cannot start on a boundary and stops 8 bytes short of it; a pure layout choice, never a value.
#[inline(always)]
pub(crate) fn skew_slice<T>(buf: &mut [T], anchor: usize) -> &mut [T] {
    let target = (anchor.wrapping_add(ALIGN - 1) & !(ALIGN - 1)).wrapping_add(DATA_SKEW);
    let skip = ((target.wrapping_sub(buf.as_ptr() as usize) & (PAGE_BYTES - 1)) / size_of::<T>()).min(buf.len());
    &mut buf[skip..]
}

#[inline(always)]
pub(crate) fn as_complex_mut(words: &mut [u64]) -> &mut [Complex] {
    debug_assert_eq!(words.as_ptr() as usize % align_of::<Complex>(), 0, "a `Complex` view of misaligned words");
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s (16 bytes, align 8), `u64` is 8 bytes align 8.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut Complex, words.len() / 2) }
}
