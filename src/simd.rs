//! Complex `f64` type, pure-`core` trigonometry and rounding, vector SIMD backends (`Lanes`),
//! runtime x86-64 CPU detection in `core`, and compile-time/runtime dispatch macros.

use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A complex number in double-precision floating point (`re + i * im`), laid out as two
/// consecutive `f64` values (`#[repr(C)]`, matching `[f64; 2]` and `num_complex::Complex<f64>`).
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

    /// `re + i * im`.
    #[inline(always)]
    pub const fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }

    /// Complex conjugate `re - i * im`.
    #[inline(always)]
    pub const fn conj(self) -> Self {
        Complex { re: self.re, im: -self.im }
    }

    /// Real scalar multiple `(re * s) + i * (im * s)`.
    #[inline(always)]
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

// Pure-core absolute value (available in `no_std`).
#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !(1u64 << 63))
}

// Pure-core IEEE-754 round-to-nearest-even (available in `no_std`, bit-identical to
// `f64::round_ties_even` for every finite value).
#[inline(always)]
pub(crate) fn round_ties_even(x: f64) -> f64 {
    let bits = x.to_bits();
    let sign = bits & (1u64 << 63);
    let abs = bits & !(1u64 << 63);
    // |x| >= 2^52, infinity, or NaN: already an integer or non-finite.
    if abs >= (1023 + 52) << 52 {
        return x;
    }
    let exp = (abs >> 52) as i32 - 1023;
    if exp < 0 {
        // |x| < 1.0: ties at exact 0.5 round to 0.0 (even).
        return f64::from_bits(sign | if abs > (1022u64 << 52) { 1023u64 << 52 } else { 0 });
    }
    let frac_bits = 52 - exp as u32;
    let half = 1u64 << (frac_bits - 1);
    let mask = (1u64 << frac_bits) - 1;
    let frac = abs & mask;
    let mut out = abs & !mask;
    if frac > half || (frac == half && (out & (1u64 << frac_bits)) != 0) {
        out += 1u64 << frac_bits;
    }
    f64::from_bits(sign | out)
}

// Pure-core directed-upward arithmetic and classification helpers for `bound.rs` (`no_std`).

/// Rigorous upper bound on `a + b` for non-negative `a, b` (`+Inf` on non-finite/negative).
#[inline(always)]
pub(crate) fn up_add(a: f64, b: f64) -> f64 {
    if !(a >= 0.0 && b >= 0.0 && a.is_finite() && b.is_finite()) {
        return f64::INFINITY;
    }
    let s = a + b;
    if !s.is_finite() {
        return f64::INFINITY;
    }
    if s == 0.0 { 0.0 } else { f64::from_bits(s.to_bits() + 1) }
}

/// Rigorous upper bound on `a * b` for non-negative `a, b` (`+Inf` on non-finite/negative).
#[inline(always)]
pub(crate) fn up_mul(a: f64, b: f64) -> f64 {
    if !(a >= 0.0 && b >= 0.0 && a.is_finite() && b.is_finite()) {
        return f64::INFINITY;
    }
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let p = a * b;
    if !p.is_finite() {
        return f64::INFINITY;
    }
    // Even if `p` underflowed to `+0.0`, `to_bits() + 1 == 1` (`2^-1074 >= exact a * b`).
    f64::from_bits(p.to_bits() + 1)
}

/// Rigorous upper bound on `a / b` for `a >= 0, b > 0` (`+Inf` on non-finite/invalid).
#[inline(always)]
pub(crate) fn up_div(a: f64, b: f64) -> f64 {
    if !(a >= 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return f64::INFINITY;
    }
    if a == 0.0 {
        return 0.0;
    }
    let q = a / b;
    if !q.is_finite() {
        return f64::INFINITY;
    }
    f64::from_bits(q.to_bits() + 1)
}

/// Pure-`core` rigorous upper bound on `sqrt(x)` for non-negative `x`, certified via exact
/// Dekker `two_prod(r, r) >= x` (within 1 ULP for every positive finite `f64`).
pub(crate) fn up_sqrt(x: f64) -> f64 {
    if !(x >= 0.0 && x.is_finite()) {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 0.0;
    }
    // Keep `r` inside `[2^-450, 2^450]` so `two_prod(r, r)` never overflows or underflows.
    const LO_THRESH: f64 = f64::from_bits((1023 - 900) << 52);
    const HI_THRESH: f64 = f64::from_bits((1023 + 900) << 52);
    const UP_256: f64 = f64::from_bits((1023 + 256) << 52);
    const DN_256: f64 = f64::from_bits((1023 - 256) << 52);
    const UP_128: f64 = f64::from_bits((1023 + 128) << 52);
    const DN_128: f64 = f64::from_bits((1023 - 128) << 52);
    let (y, unscale) = if x < LO_THRESH {
        (x * UP_256, DN_128)
    } else if x > HI_THRESH {
        (x * DN_256, UP_128)
    } else {
        (x, 1.0)
    };
    let mut r = f64::from_bits((y.to_bits() >> 1) + (1023u64 << 51));
    for _ in 0..6 {
        r = 0.5 * (r + y / r);
    }
    loop {
        let (p, e) = two_prod(r, r);
        if p > y || (p == y && e >= 0.0) {
            return r * unscale;
        }
        r = f64::from_bits(r.to_bits() + 1);
    }
}

/// Whether `x` is a finite exact integer in `f64`.
#[inline(always)]
pub(crate) fn is_exact_int(x: f64) -> bool {
    x.is_finite() && x == round_ties_even(x)
}

/// Whether multiplying by `x` is exact (zero or an exact signed power of two).
#[inline(always)]
pub(crate) fn is_exact_pow2(x: f64) -> bool {
    if x == 0.0 {
        return true;
    }
    if !x.is_finite() {
        return false;
    }
    let abs = abs_f64(x).to_bits();
    let exp = abs >> 52;
    let frac = abs & ((1u64 << 52) - 1);
    if exp == 0 { frac.is_power_of_two() } else { frac == 0 }
}

// High/low split of pi/4 (~106 bits).
#[cfg(test)]
const FRAC_PI_4_HI: f64 = core::f64::consts::FRAC_PI_4;
#[cfg(test)]
const FRAC_PI_4_LO: f64 = 3.061_616_997_868_383e-17;

// Octant-reduced (sin(2 pi k / n), cos(2 pi k / n)) in `core`: exact on axes, <= 1 ULP elsewhere.
#[cfg(test)]
#[inline(always)]
pub(crate) fn sin_cos_turn(k: usize, n: usize) -> (f64, f64) {
    debug_assert!(n > 0);
    let pow2 = n.is_power_of_two() && (n as u64) <= (1u64 << 60);
    let (oct, rem) = if pow2 {
        let mask = (n - 1) as u64;
        let t = ((k as u64) & mask) << 3;
        ((t >> n.trailing_zeros()) as u32, t & mask)
    } else if (n as u64) < (1u64 << 60) {
        let t = ((if k < n { k } else { k % n }) as u64) << 3;
        ((t / n as u64) as u32, t % n as u64)
    } else {
        let t = ((if k < n { k } else { k % n }) as u128) << 3;
        ((t / n as u128) as u32, (t % n as u128) as u64)
    };
    if rem == 0 && (oct & 1) == 0 {
        return match oct {
            0 => (0.0, 1.0),
            2 => (1.0, 0.0),
            4 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
    }
    let r = if (oct & 1) == 1 { n as u64 - rem } else { rem };
    let q = if pow2 { (r as f64) * (1.0 / (n as f64)) } else { (r as f64) / (n as f64) };
    let (hi, lo) = (q * FRAC_PI_4_HI, q * FRAC_PI_4_LO);
    let x2 = hi * hi;
    let s_poly = x2
        * (-1.0 / 6.0
            + x2 * (1.0 / 120.0
                + x2 * (-1.0 / 5_040.0
                    + x2 * (1.0 / 362_880.0
                        + x2 * (-1.0 / 39_916_800.0
                            + x2 * (1.0 / 6_227_020_800.0
                                + x2 * (-1.0 / 1_307_674_368_000.0 + x2 * (1.0 / 355_687_428_096_000.0))))))));
    let s0 = hi + hi * s_poly;
    let c_poly = x2
        * x2
        * (1.0 / 24.0
            + x2 * (-1.0 / 720.0
                + x2 * (1.0 / 40_320.0
                    + x2 * (-1.0 / 3_628_800.0
                        + x2 * (1.0 / 479_001_600.0
                            + x2 * (-1.0 / 87_178_291_200.0 + x2 * (1.0 / 20_922_789_888_000.0)))))));
    let c0 = 1.0 - 0.5 * x2 + c_poly;
    let (s, c) = (s0 + lo * c0, c0 - lo * s0);
    match oct {
        0 => (s, c),
        1 => (c, s),
        2 => (c, -s),
        3 => (s, -c),
        4 => (-s, -c),
        5 => (-c, -s),
        6 => (-c, s),
        _ => (-s, c),
    }
}

/// Forward primitive root power `w_n^k = e^(-2 pi i k / n) = cos(2 pi k / n) - i sin(2 pi k / n)`.
#[cfg(test)]
#[inline(always)]
pub(crate) fn unit_root(k: usize, n: usize) -> Complex {
    let (s, c) = sin_cos_turn(k, n);
    Complex { re: c, im: -s }
}

// -----------------------------------------------------------------------------
// Double-double arithmetic for twiddle tables (pure `core`, error-free transformations)
// -----------------------------------------------------------------------------
//
// Every operation here is an IEEE-754 binary64 `+`, `-`, `*` or `/` (round to nearest, no
// contraction), so results are bit-identical on every target. `two_sum` and `two_prod` are exact
// (Knuth; Dekker 1971) away from overflow and underflow, which unit roots and their products never
// reach.

// `(s, e)` with `s = fl(a + b)` and `a + b = s + e` exactly.
#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

// `two_sum` for `|a| >= |b|` (or `a == 0`).
#[inline(always)]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

// Veltkamp's split: `a = hi + lo` with `hi` and `lo` of at most 26 significant bits.
const DEKKER_SPLIT: f64 = 134_217_729.0; // 2^27 + 1

// `(p, e)` with `p = fl(a * b)` and `a * b = p + e` exactly (Dekker's product, no FMA needed).
#[inline(always)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ta, tb) = (DEKKER_SPLIT * a, DEKKER_SPLIT * b);
    let (ah, bh) = (ta - (ta - a), tb - (tb - b));
    let (al, bl) = (a - ah, b - bh);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// A double-double `hi + lo` (`hi = fl(hi + lo)`), about 106 significant bits.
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

    // Accurate sum (relative error <= 3 * 2^-106 when no cancellation, absolute <= 2^-105 * |a| + |b| otherwise).
    #[inline(always)]
    pub(crate) fn add(self, o: Dd) -> Dd {
        let (s, e) = two_sum(self.hi, o.hi);
        let (t, f) = two_sum(self.lo, o.lo);
        let (s, e) = fast_two_sum(s, e + t);
        Dd::norm(s, e + f)
    }

    #[inline(always)]
    pub(crate) fn sub(self, o: Dd) -> Dd {
        self.add(o.neg())
    }

    // Product (relative error <= 7 * 2^-106, dropping only `lo * lo`).
    #[inline(always)]
    pub(crate) fn mul(self, o: Dd) -> Dd {
        let (p, e) = two_prod(self.hi, o.hi);
        Dd::norm(p, e + (self.hi * o.lo + self.lo * o.hi))
    }

    // Quotient by a nonzero `f64` exact integer (relative error <= 4 * 2^-106).
    #[inline(always)]
    fn div_f64(self, d: f64) -> Dd {
        let q1 = self.hi / d;
        let (p, e) = two_prod(q1, d);
        let r = ((self.hi - p) - e) + self.lo;
        Dd::norm(q1, r / d)
    }
}

/// A double-double complex number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DdC {
    pub(crate) re: Dd,
    pub(crate) im: Dd,
}

impl DdC {
    pub(crate) const ONE: DdC = DdC { re: Dd::ONE, im: Dd::ZERO };

    // Complex product: for unit-modulus factors the absolute error is below `2^-101`.
    #[inline(always)]
    pub(crate) fn mul(self, o: DdC) -> DdC {
        DdC {
            re: self.re.mul(o.re).sub(self.im.mul(o.im)),
            im: self.re.mul(o.im).add(self.im.mul(o.re)),
        }
    }

    // The nearest `Complex` (each part is `hi`, the rounded value of `hi + lo`).
    #[inline(always)]
    pub(crate) fn round(self) -> Complex {
        Complex { re: self.re.hi, im: self.im.hi }
    }
}

// pi/4 as an unevaluated sum of three `f64`s (~160 bits).
const PI4_DD: Dd = Dd { hi: core::f64::consts::FRAC_PI_4, lo: 3.061_616_997_868_383e-17 };
const PI4_LO3: f64 = -7.486_924_524_295_849e-34;

// `(sin(2 pi k / n), cos(2 pi k / n))` as double-doubles: absolute error below `2^-100`.
//
// The octant reduction is the exact integer one of `sin_cos_turn`; `q = r / n` is formed as a
// double-double through Dekker's exact remainder; `x = q * pi/4 in [0, pi/4]` carries a three-term
// pi/4; and the nested Taylor series stop at `x^27 / 27!` (sine) and `x^28 / 28!` (cosine), whose
// remainders are below `2^-112`. Each of the 14 nested steps adds at most `~2^-103` relative error.
pub(crate) fn sin_cos_dd(k: usize, n: usize) -> (Dd, Dd) {
    debug_assert!(n > 0 && (n as u64) < (1u64 << 53));
    let t = ((if k < n { k } else { k % n }) as u128) << 3;
    let (oct, rem) = ((t / n as u128) as u32, (t % n as u128) as u64);
    if rem == 0 && (oct & 1) == 0 {
        let (s, c) = match oct {
            0 => (0.0, 1.0),
            2 => (1.0, 0.0),
            4 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
        return (Dd { hi: s, lo: 0.0 }, Dd { hi: c, lo: 0.0 });
    }
    let r = if (oct & 1) == 1 { n as u64 - rem } else { rem };
    let (rf, nf) = (r as f64, n as f64);
    let q_hi = rf / nf;
    let (p, e) = two_prod(q_hi, nf);
    let q = Dd::norm(q_hi, ((rf - p) - e) / nf);
    let x = {
        let m = q.mul(PI4_DD);
        Dd::norm(m.hi, m.lo + q.hi * PI4_LO3)
    };
    let x2 = x.mul(x);
    let mut s = Dd::ONE;
    let mut j = 13.0;
    while j >= 1.0 {
        s = Dd::ONE.sub(x2.mul(s).div_f64((2.0 * j) * (2.0 * j + 1.0)));
        j -= 1.0;
    }
    let s = x.mul(s);
    let mut c = Dd::ONE;
    let mut j = 14.0;
    while j >= 1.0 {
        c = Dd::ONE.sub(x2.mul(c).div_f64((2.0 * j - 1.0) * (2.0 * j)));
        j -= 1.0;
    }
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

/// `w_n^k` as a double-double complex (absolute error below `2^-100`).
pub(crate) fn root_dd(k: usize, n: usize) -> DdC {
    let (s, c) = sin_cos_dd(k, n);
    DdC { re: c, im: s.neg() }
}

// Lane-wise `two_sum`.
#[inline(always)]
pub(crate) fn two_sum_v<V: Lanes>(a: V, b: V) -> (V, V) {
    let s = a.vadd(b);
    let v = s.vsub(a);
    (s, a.vsub(s.vsub(v)).vadd(b.vsub(v)))
}

// Maximum SIMD f64 lanes across all supported targets (AVX-512F = 8).
pub(crate) const MAX_LANES: usize = 8;

// A hint to read the line at `ptr` into L1 cache: `prfm` on AArch64, `prefetcht0` on x86-64,
// nothing elsewhere.
#[inline(always)]
pub(crate) fn ahead<T>(ptr: *const T) {
    // SAFETY: a prefetch faults on no address and writes nothing.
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

// f64 vector lanes for FFT kernels. `f64` is the 1-lane scalar backend; NEON and Wasm simd128 have
// 2 lanes, AVX2 has 4, AVX-512F has 8.
pub(crate) trait Lanes: Copy {
    const N: usize;
    fn splat(x: f64) -> Self;
    unsafe fn load(src: *const f64) -> Self;
    unsafe fn store(self, dst: *mut f64);
    // Load/store N consecutive Complex values as (re, im) in this backend's native lane order.
    unsafe fn load_complex(src: *const Complex) -> (Self, Self);
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self);
    // Load/store N Complex values descending from `src` (`src`, `src-1`, ..., `src-(N-1)`) in the
    // exact same lane order as `load_complex`, for real-FFT conjugate mirror pairs.
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self);
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self);
    fn vadd(self, rhs: Self) -> Self;
    fn vsub(self, rhs: Self) -> Self;
    fn vmul(self, rhs: Self) -> Self;
    fn vneg(self) -> Self;
    fn vabs(self) -> Self;
    fn vmax(self, rhs: Self) -> Self;
    fn vround(self) -> Self;
    fn fmadd(self, b: Self, c: Self) -> Self;
    fn fnmadd(self, b: Self, c: Self) -> Self;
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self);
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self);
    // Error-free product `(p, e)`: `p = fl(a * b)` and `a * b = p + e` exactly. Dekker's split by
    // default; a fused `fmadd` where the backend's `fmadd` is a hardware FMA. Both are exact, so
    // every backend returns the same bits.
    #[inline(always)]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let c = Self::splat(DEKKER_SPLIT);
        let p = a.vmul(b);
        let (ta, tb) = (c.vmul(a), c.vmul(b));
        let (ah, bh) = (ta.vsub(ta.vsub(a)), tb.vsub(tb.vsub(b)));
        let (al, bl) = (a.vsub(ah), b.vsub(bh));
        (p, ah.vmul(bh).vsub(p).vadd(ah.vmul(bl)).vadd(al.vmul(bh)).vadd(al.vmul(bl)))
    }
    // Whether an odd-log2 core fuses its radix-2 top layer and the radix-4 pass under it into one
    // radix-8 pass (8 points and 7 twiddles live at once): on backends with 32 vector registers.
    const TOP_RADIX8: bool = false;
    #[inline(always)]
    unsafe fn narrow_radix4(_x: *mut Complex, _n: usize, _inv: bool) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn leaf_16_fast(_x: *mut Complex, _n: usize, _inv: bool) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn single_layer_fast(_x: *mut Complex, _m: usize, _h: usize, _tw: *const Complex, _inv: bool) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn single_layer_zp_fast(_x: *mut Complex, _h: usize, _tw: *const Complex) -> bool {
        false
    }
    #[inline(always)]
    unsafe fn pass_4_fast<const ZP: bool>(_x: *mut Complex, _q: usize, _core_even: *const Complex, _inv: bool) -> bool {
        false
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_3_fast<const ZP: bool>(
        _buf: *mut Complex,
        _total: usize,
        _len: usize,
        _leg: usize,
        _tw: *const Complex,
        _whole: usize,
        _inv: bool,
    ) -> bool {
        false
    }
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_5_fast<const ZP: bool>(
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
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pass_7_fast<const ZP: bool>(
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
    #[inline(always)]
    unsafe fn scale_and_accumulate_4<const CHECK: bool>(
        _coefs: *const f64,
        _out: *mut u64,
        _n_limbs: usize,
        _inv: f64,
        _carry: &mut i64,
        _dist: &mut f64,
    ) -> bool {
        false
    }
}

// Complex arithmetic helpers over `V: Lanes`.
#[inline(always)]
pub(crate) fn cadd<V: Lanes>((ar, ai): (V, V), (br, bi): (V, V)) -> (V, V) {
    (ar.vadd(br), ai.vadd(bi))
}

#[inline(always)]
pub(crate) fn csub<V: Lanes>((ar, ai): (V, V), (br, bi): (V, V)) -> (V, V) {
    (ar.vsub(br), ai.vsub(bi))
}

// (ar + i ai) * (wr + i wi) = (ar wr - ai wi) + i (ar wi + ai wr)
#[inline(always)]
pub(crate) fn cmul<V: Lanes>((ar, ai): (V, V), (wr, wi): (V, V)) -> (V, V) {
    (ai.fnmadd(wi, ar.vmul(wr)), ai.fmadd(wr, ar.vmul(wi)))
}

// (cr + i ci) + (ar + i ai) * (br + i bi)
#[inline(always)]
pub(crate) fn cmadd<V: Lanes>((cr, ci): (V, V), (ar, ai): (V, V), (br, bi): (V, V)) -> (V, V) {
    (ar.fmadd(br, ai.fnmadd(bi, cr)), ar.fmadd(bi, ai.fmadd(br, ci)))
}

// (ar + i ai) * (wr - i wi) = (ar wr + ai wi) + i (ai wr - ar wi)
#[inline(always)]
pub(crate) fn cmul_conj<V: Lanes>((ar, ai): (V, V), (wr, wi): (V, V)) -> (V, V) {
    (ai.fmadd(wi, ar.vmul(wr)), ar.fnmadd(wi, ai.vmul(wr)))
}

// (ar + i ai)^2 = (ar^2 - ai^2) + i (2 ar ai)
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
pub(crate) const fn split_lanes_512(h: usize) -> [[u64; 8]; 2] {
    let mut out = [[0u64; 8]; 2];
    let (mut point, mut lane) = (0, 0);
    while point < 16 {
        if point % (2 * h) < h {
            let mut k = 0;
            while k < 16 {
                let p = (k & 8) + AVX512_ORDER[k & 7];
                if p == point {
                    out[0][lane] = k as u64;
                } else if p == point + h {
                    out[1][lane] = k as u64;
                }
                k += 1;
            }
            lane += 1;
        }
        point += 1;
    }
    out
}

#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const fn join_lanes_512(h: usize) -> [[u64; 8]; 2] {
    let mut out = [[0u64; 8]; 2];
    let mut lane = 0;
    while lane < 16 {
        let point = (lane & 8) + AVX512_ORDER[lane & 7];
        let idx = point / (2 * h) * h + point % h;
        let from = if point % (2 * h) < h { idx } else { 8 + idx };
        out[lane / 8][lane % 8] = from as u64;
        lane += 1;
    }
    out
}

// Compile-time vector type selection. Only x86-64 built without both AVX2 and FMA uses runtime
// CPUID detection (`simd::cpu`), and test builds may cap lanes via `cap_lanes`.
#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
pub(crate) type Vector = Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(dead_code)]
pub(crate) type Vector = Wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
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

// Runtime CPU feature detection on x86-64 using `core` alone (CPUID + XCR0), bit-for-bit aligned
// with `std`'s `is_x86_feature_detected!`. Used on generic x86-64 builds (and `+avx2` without
// `+fma`) in both `std` and `no_std`.
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
pub(crate) mod cpu {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicU8, Ordering};

    const ASKED: u8 = 1;
    pub(crate) const AVX2: u8 = 2;
    pub(crate) const AVX2_FMA: u8 = 4;
    pub(crate) const AVX512F: u8 = 8;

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

    // Check OSXSAVE and XCR0 before trusting YMM/ZMM bits. `#[target_feature(enable = "avx512f")]`
    // implies FMA and F16C in rustc, so AVX-512F counts only with both present. Under SGX, CPUID
    // faults in an enclave, so fall back to scalar.
    #[allow(unused_unsafe)]
    fn features() -> u8 {
        if cfg!(target_env = "sgx") {
            return 0;
        }
        // SAFETY: every x86-64 CPU has CPUID.
        let (most, one) = unsafe { (__cpuid(0).eax, __cpuid(1).ecx) };
        let (xsave, osxsave) = (one & (1 << 26) != 0, one & (1 << 27) != 0);
        if most < 7 || !xsave || !osxsave {
            return 0;
        }
        // SAFETY: OSXSAVE says the OS enabled XGETBV.
        let (saved, seven) = unsafe { (_xgetbv(0), __cpuid_count(7, 0).ebx) };
        if saved & 0x6 != 0x6 {
            return 0;
        }
        let mut found = 0;
        let (fma, f16c) = (one & (1 << 12) != 0, one & (1 << 29) != 0);
        if seven & (1 << 5) != 0 {
            found |= AVX2;
            if fma {
                found |= AVX2_FMA;
            }
        }
        if saved & 0xe0 == 0xe0 && fma && f16c && seven & (1 << 16) != 0 {
            found |= AVX512F;
        }
        found
    }
}

// Active dispatch mode: 8 = AVX-512F, 4 = AVX2+FMA, 3 = AVX2 unfused, 2 = NEON/Wasm, 1 = scalar.
#[inline(always)]
pub(crate) fn dispatch_mode() -> usize {
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    let mode = match cpu::found() {
        found if found & cpu::AVX512F != 0 => 8,
        found if found & cpu::AVX2_FMA != 0 => 4,
        found if found & cpu::AVX2 != 0 => 3,
        _ => 1,
    };
    #[cfg(not(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma")))))]
    let mode = Vector::N;
    #[cfg(all(test, feature = "std"))]
    let mode = capped(mode);
    mode
}

/// The number of `f64` lanes the FFT kernels run in: 8 with AVX-512F, 4 with AVX2, 2 with NEON or
/// WebAssembly `simd128`, 1 otherwise (and on generic x86-64 builds, what the CPU supports).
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

#[cfg(all(test, feature = "std"))]
pub(crate) fn cap_lanes(cap: usize) {
    LANES_CAP.with(|c| c.set(cap));
}

#[cfg(all(test, feature = "std"))]
fn capped(mode: usize) -> usize {
    let cap = LANES_CAP.with(|c| c.get());
    let lanes = if mode == 3 { 4 } else { mode };
    if lanes <= cap {
        mode
    } else if lanes == 8 && cap >= 4 {
        4
    } else {
        1
    }
}

// -----------------------------------------------------------------------------
// Scalar backend (1 f64 lane)
// -----------------------------------------------------------------------------

impl Lanes for f64 {
    const N: usize = 1;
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
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        self.max(rhs)
    }
    #[inline(always)]
    fn vround(self) -> Self {
        round_ties_even(self)
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        self * b + c
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        c - self * b
    }
    fn split<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("no layer is narrower than one lane")
    }
    fn join<const H: usize>(_: Self, _: Self) -> (Self, Self) {
        unreachable!("no layer is narrower than one lane")
    }
}

// -----------------------------------------------------------------------------
// AArch64 NEON backend (2 f64 lanes, hardware FMA)
// -----------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct Neon(core::arch::aarch64::float64x2_t);

#[cfg(target_arch = "aarch64")]
impl Lanes for Neon {
    const N: usize = 2;
    const TOP_RADIX8: bool = true;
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
        // vfmsq_f64(acc, a, b) = acc - a * b.
        unsafe { Neon(core::arch::aarch64::vfmsq_f64(c.0, self.0, b.0)) }
    }
    // Hardware FMA: `e = fma(a, b, -p)` is exact.
    #[inline(always)]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let p = a.vmul(b);
        (p, a.fmadd(b, p.vneg()))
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
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        Self::split::<H>(x, y)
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
}

// -----------------------------------------------------------------------------
// WebAssembly simd128 backend (2 f64 lanes)
// -----------------------------------------------------------------------------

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
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::f64x2_pmax(self.0, rhs.0))
    }
    #[inline(always)]
    fn vround(self) -> Self {
        Wasm(core::arch::wasm32::f64x2_nearest(self.0))
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        self.vmul(b).vadd(c)
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        c.vsub(self.vmul(b))
    }
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::wasm32::*;
        match H {
            1 => (Wasm(i64x2_shuffle::<0, 2>(a.0, b.0)), Wasm(i64x2_shuffle::<1, 3>(a.0, b.0))),
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        Self::split::<H>(x, y)
    }
    #[inline(always)]
    unsafe fn narrow_radix4(x: *mut Complex, n: usize, inv: bool) -> bool {
        use core::arch::wasm32::*;
        debug_assert!(n.is_multiple_of(4));
        let sign = if !inv { f64x2(0.0, -0.0) } else { f64x2(-0.0, 0.0) };
        let mut p = x as *mut v128;
        let end = p.add(n);
        while p < end {
            let x0 = v128_load(p);
            let x1 = v128_load(p.add(1));
            let x2 = v128_load(p.add(2));
            let x3 = v128_load(p.add(3));
            if !inv {
                let t0 = f64x2_add(x0, x2);
                let t2 = f64x2_sub(x0, x2);
                let t1 = f64x2_add(x1, x3);
                let d = f64x2_sub(x1, x3);
                let t3 = v128_xor(i64x2_shuffle::<1, 0>(d, d), sign);
                v128_store(p, f64x2_add(t0, t1));
                v128_store(p.add(1), f64x2_sub(t0, t1));
                v128_store(p.add(2), f64x2_add(t2, t3));
                v128_store(p.add(3), f64x2_sub(t2, t3));
            } else {
                let t0 = f64x2_add(x0, x1);
                let t1 = f64x2_sub(x0, x1);
                let t2 = f64x2_add(x2, x3);
                let d = f64x2_sub(x2, x3);
                let t3 = v128_xor(i64x2_shuffle::<1, 0>(d, d), sign);
                v128_store(p, f64x2_add(t0, t2));
                v128_store(p.add(1), f64x2_add(t1, t3));
                v128_store(p.add(2), f64x2_sub(t0, t2));
                v128_store(p.add(3), f64x2_sub(t1, t3));
            }
            p = p.add(4);
        }
        true
    }
}

// -----------------------------------------------------------------------------
// x86-64 AVX2 backends (4 f64 lanes, lane order [0, 2, 1, 3])
// -----------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx512f", not(test)), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2(core::arch::x86_64::__m256d);

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma"), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2NoFma(core::arch::x86_64::__m256d);

#[cfg(target_arch = "x86_64")]
macro_rules! impl_avx2_lanes {
    ($name:ident, fma = $fma:tt) => {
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
                // Build `[z[r], z[r-1]]` and `[z[r-2], z[r-3]]` via 128-bit loads + `vinsertf128`
                // so LLVM does not lower `vperm2f128(vunpck)` into four 3-cycle `vpermpd`s.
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
            #[inline(always)]
            fn vmax(self, rhs: Self) -> Self {
                unsafe { $name(core::arch::x86_64::_mm256_max_pd(self.0, rhs.0)) }
            }
            #[inline(always)]
            fn vround(self) -> Self {
                use core::arch::x86_64::*;
                unsafe { $name(_mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) }
            }
            impl_avx2_fma!($name, $fma);
            // Under lane order [0, 2, 1, 3], H=2 is in-lane unpack and H=1 is permute2f128; both
            // are self-inverse.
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
            fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
                Self::split::<H>(x, y)
            }
            // Zero-multiply interleaved radix-4 over two 4-point blocks (8 Complex) per iteration.
            #[inline(always)]
            unsafe fn narrow_radix4(x: *mut Complex, n: usize, inv: bool) -> bool {
                use core::arch::x86_64::*;
                debug_assert!(n.is_multiple_of(8));
                let sign = if !inv {
                    _mm256_set_pd(-0.0, 0.0, -0.0, 0.0)
                } else {
                    _mm256_set_pd(0.0, -0.0, 0.0, -0.0)
                };
                let mut p = x as *mut f64;
                let end = p.add(2 * n);
                while p < end {
                    let v0 = _mm256_loadu_pd(p);
                    let v1 = _mm256_loadu_pd(p.add(4));
                    let v2 = _mm256_loadu_pd(p.add(8));
                    let v3 = _mm256_loadu_pd(p.add(12));
                    let (y0, y1, y2, y3) = if !inv {
                        let s0 = _mm256_add_pd(v0, v1);
                        let d0 = _mm256_sub_pd(v0, v1);
                        let s1 = _mm256_add_pd(v2, v3);
                        let d1 = _mm256_sub_pd(v2, v3);
                        let t0 = _mm256_permute2f128_pd::<0x20>(s0, s1);
                        let t1 = _mm256_permute2f128_pd::<0x31>(s0, s1);
                        let t2 = _mm256_permute2f128_pd::<0x20>(d0, d1);
                        let u3 = _mm256_permute2f128_pd::<0x31>(d0, d1);
                        let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(u3), sign);
                        (
                            _mm256_add_pd(t0, t1),
                            _mm256_sub_pd(t0, t1),
                            _mm256_add_pd(t2, t3),
                            _mm256_sub_pd(t2, t3),
                        )
                    } else {
                        let a0 = _mm256_permute2f128_pd::<0x20>(v0, v2);
                        let a1 = _mm256_permute2f128_pd::<0x31>(v0, v2);
                        let a2 = _mm256_permute2f128_pd::<0x20>(v1, v3);
                        let a3 = _mm256_permute2f128_pd::<0x31>(v1, v3);
                        let t0 = _mm256_add_pd(a0, a1);
                        let t1 = _mm256_sub_pd(a0, a1);
                        let t2 = _mm256_add_pd(a2, a3);
                        let u3 = _mm256_sub_pd(a2, a3);
                        let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(u3), sign);
                        (
                            _mm256_add_pd(t0, t2),
                            _mm256_add_pd(t1, t3),
                            _mm256_sub_pd(t0, t2),
                            _mm256_sub_pd(t1, t3),
                        )
                    };
                    _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(y0, y1));
                    _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd::<0x20>(y2, y3));
                    _mm256_storeu_pd(p.add(8), _mm256_permute2f128_pd::<0x31>(y0, y1));
                    _mm256_storeu_pd(p.add(12), _mm256_permute2f128_pd::<0x31>(y2, y3));
                    p = p.add(16);
                }
                true
            }
            // 4-limb SIMD scale, magic-bias round to unsigned 52-bit digits (u_k = d_k + 2^51),
            // 4x4 transpose, unbiased (lo: u64, hi: i64) split, and 1-carry-add/limb propagation.
            #[inline(always)]
            unsafe fn scale_and_accumulate_4<const CHECK: bool>(
                coefs: *const f64,
                out: *mut u64,
                n_limbs: usize,
                inv_s: f64,
                carry: &mut i64,
                dist: &mut f64,
            ) -> bool {
                use core::arch::x86_64::*;
                const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0;
                debug_assert!(n_limbs.is_multiple_of(4));
                let inv = Self::splat(inv_s);
                let magic = Self::splat(ROUND_MAGIC);
                let mask52 = _mm256_set1_epi64x((1i64 << 52) - 1);
                let mask16 = _mm256_set1_epi64x(0xFFFF);
                let mask32 = _mm256_set1_epi64x(0xFFFF_FFFF);
                // Bias of u_k = d_k + 2^51 is 2^51 + ((1<<3)+(1<<19)+(1<<35))*2^64;
                // subtracting 2^19 from `b` (weight 2^32) cancels 2^51 without underflow (u2 > 2^50).
                let bias_b = _mm256_set1_epi64x(1i64 << 19);
                let bias_hi = _mm256_set1_epi64x((1i64 << 3) | (1i64 << 19) | (1i64 << 35));

                let mut c = *carry;
                let mut k = 0;
                let sign = _mm256_set1_pd(-0.0);
                let mut dmax = _mm256_setzero_pd();
                while k < n_limbs {
                    let p = coefs.add(4 * k);
                    let (x0, x1, x2, x3) = (Self::load(p), Self::load(p.add(4)), Self::load(p.add(8)), Self::load(p.add(12)));
                    let (v0, v1, v2, v3) = (x0.fmadd(inv, magic), x1.fmadd(inv, magic), x2.fmadd(inv, magic), x3.fmadd(inv, magic));
                    if CHECK {
                        // `|x / scale - n|`: the scaled value against the integer it rounded to.
                        let d = |x: Self, v: Self| _mm256_andnot_pd(sign, x.vmul(inv).vsub(v.vsub(magic)).0);
                        dmax = _mm256_max_pd(_mm256_max_pd(dmax, _mm256_max_pd(d(x0, v0), d(x1, v1))), _mm256_max_pd(d(x2, v2), d(x3, v3)));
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

                    let lo01 = _mm256_castsi256_si128(lo_v);
                    let lo23 = _mm256_extracti128_si256::<1>(lo_v);
                    let hi01 = _mm256_castsi256_si128(hi_v);
                    let hi23 = _mm256_extracti128_si256::<1>(hi_v);
                    let dst = out.add(k);

                    #[inline(always)]
                    unsafe fn prop(lo: u64, hi: i64, dst: *mut u64, c: &mut i64) {
                        let prev = *c;
                        let (w, cf) = lo.carrying_add(prev as u64, false);
                        *dst = w;
                        *c = (hi as u64).carrying_add((prev >> 63) as u64, cf).0 as i64;
                    }
                    prop(_mm_cvtsi128_si64(lo01) as u64, _mm_cvtsi128_si64(hi01), dst, &mut c);
                    prop(_mm_extract_epi64::<1>(lo01) as u64, _mm_extract_epi64::<1>(hi01), dst.add(1), &mut c);
                    prop(_mm_cvtsi128_si64(lo23) as u64, _mm_cvtsi128_si64(hi23), dst.add(2), &mut c);
                    prop(_mm_extract_epi64::<1>(lo23) as u64, _mm_extract_epi64::<1>(hi23), dst.add(3), &mut c);
                    k += 4;
                }
                *carry = c;
                if CHECK {
                    let mut lanes = [0.0f64; 4];
                    _mm256_storeu_pd(lanes.as_mut_ptr(), dmax);
                    *dist = lanes.iter().fold(*dist, |m, &x| m.max(x));
                }
                true
            }
        }
    };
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
macro_rules! impl_avx2_fma {
    ($name:ident, true) => {
        #[inline(always)]
        fn fmadd(self, b: Self, c: Self) -> Self {
            unsafe { $name(core::arch::x86_64::_mm256_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn fnmadd(self, b: Self, c: Self) -> Self {
            unsafe { $name(core::arch::x86_64::_mm256_fnmadd_pd(self.0, b.0, c.0)) }
        }
        // Hardware FMA: `e = fma(a, b, -p)` is exact.
        #[inline(always)]
        fn two_prod(a: Self, b: Self) -> (Self, Self) {
            let p = a.vmul(b);
            (p, a.fmadd(b, p.vneg()))
        }
        // Interleaved AoS radix-2 top layer using single 32-byte twiddle loads (zero split loads).
        #[inline(always)]
        unsafe fn single_layer_fast(x: *mut Complex, m: usize, h: usize, tw: *const Complex, inv: bool) -> bool {
            use core::arch::x86_64::*;
            debug_assert!(h >= 4 && h.is_multiple_of(4));

            #[inline(always)]
            unsafe fn step(ap: *mut f64, bp: *mut f64, wp: *const f64, inv: bool) {
                let a = _mm256_loadu_pd(ap);
                let b = _mm256_loadu_pd(bp);
                if !inv {
                    let u = _mm256_add_pd(a, b);
                    let v = avx2_cmul_aos::<true>(_mm256_sub_pd(a, b), wp, false);
                    _mm256_storeu_pd(ap, u);
                    _mm256_storeu_pd(bp, v);
                } else {
                    let bw = avx2_cmul_aos::<true>(b, wp, true);
                    _mm256_storeu_pd(ap, _mm256_add_pd(a, bw));
                    _mm256_storeu_pd(bp, _mm256_sub_pd(a, bw));
                }
            }

            let tw_f = tw as *const f64;
            let end = 2 * h;
            let mut k = 0;
            while k < m {
                let a = x.add(k) as *mut f64;
                let b = x.add(k + h) as *mut f64;
                let mut off = 0;
                while off < end {
                    step(a.add(off), b.add(off), tw_f.add(off), inv);
                    let off2 = off + 4;
                    step(a.add(off2), b.add(off2), tw_f.add(off2), inv);
                    off += 8;
                }
                k += 2 * h;
            }
            true
        }
        // Zero-padded forward top radix-2 layer (`b == 0`): `a` stays unchanged, `b = a * w`.
        #[inline(always)]
        unsafe fn single_layer_zp_fast(x: *mut Complex, h: usize, tw: *const Complex) -> bool {
            use core::arch::x86_64::*;
            debug_assert!(h >= 4 && h.is_multiple_of(4));
            let a = x as *const f64;
            let b = x.add(h) as *mut f64;
            let tw_f = tw as *const f64;
            let end = 2 * h;
            let mut off = 0;
            while off < end {
                _mm256_storeu_pd(b.add(off), avx2_cmul_aos::<false>(_mm256_loadu_pd(a.add(off)), tw_f.add(off), false));
                let off2 = off + 4;
                _mm256_storeu_pd(b.add(off2), avx2_cmul_aos::<true>(_mm256_loadu_pd(a.add(off2)), tw_f.add(off2), false));
                off += 8;
            }
            true
        }
        // Interleaved AoS radix-4 pass (`vfmaddsub`/`vfmsubadd` + load-port `vmovddup`).
        #[inline(always)]
        unsafe fn pass_4_fast<const ZP: bool>(x: *mut Complex, q: usize, core_even: *const Complex, inv: bool) -> bool {
            use core::arch::x86_64::*;
            debug_assert!(q >= 4 && q.is_multiple_of(4));
            debug_assert!(!ZP || !inv);

            #[inline(always)]
            unsafe fn step<const SAFE: bool, const ZP: bool>(
                (p0, p1, p2, p3): (*mut f64, *mut f64, *mut f64, *mut f64),
                (w1, w2, w3): (*const f64, *const f64, *const f64),
                sign: __m256d,
                inv: bool,
            ) {
                if !inv {
                    let (x0, x1) = (_mm256_loadu_pd(p0), _mm256_loadu_pd(p1));
                    let ((t0, t2), (t1, d)) = if ZP {
                        ((x0, x0), (x1, x1))
                    } else {
                        let (x2, x3) = (_mm256_loadu_pd(p2), _mm256_loadu_pd(p3));
                        ((_mm256_add_pd(x0, x2), _mm256_sub_pd(x0, x2)), (_mm256_add_pd(x1, x3), _mm256_sub_pd(x1, x3)))
                    };
                    let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
                    _mm256_storeu_pd(p0, _mm256_add_pd(t0, t1));
                    _mm256_storeu_pd(p1, avx2_cmul_aos::<SAFE>(_mm256_sub_pd(t0, t1), w2, false));
                    _mm256_storeu_pd(p2, avx2_cmul_aos::<SAFE>(_mm256_add_pd(t2, t3), w1, false));
                    _mm256_storeu_pd(p3, avx2_cmul_aos::<SAFE>(_mm256_sub_pd(t2, t3), w3, false));
                } else {
                    let x0 = _mm256_loadu_pd(p0);
                    let a1 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(p1), w2, true);
                    let a2 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(p2), w1, true);
                    let a3 = avx2_cmul_aos::<SAFE>(_mm256_loadu_pd(p3), w3, true);
                    let (t0, t1) = (_mm256_add_pd(x0, a1), _mm256_sub_pd(x0, a1));
                    let (t2, d) = (_mm256_add_pd(a2, a3), _mm256_sub_pd(a2, a3));
                    let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
                    _mm256_storeu_pd(p0, _mm256_add_pd(t0, t2));
                    _mm256_storeu_pd(p1, _mm256_add_pd(t1, t3));
                    _mm256_storeu_pd(p2, _mm256_sub_pd(t0, t2));
                    _mm256_storeu_pd(p3, _mm256_sub_pd(t1, t3));
                }
            }

            let sign = if !inv {
                _mm256_set_pd(-0.0, 0.0, -0.0, 0.0)
            } else {
                _mm256_set_pd(0.0, -0.0, 0.0, -0.0)
            };
            let w1_base = core_even.add(q - 4) as *const f64;
            let stride = 2 * q;
            let w2_base = w1_base.add(stride);
            let w3_base = w2_base.add(stride);
            let p0_base = x as *mut f64;
            let p1_base = p0_base.add(stride);
            let p2_base = p1_base.add(stride);
            let p3_base = p2_base.add(stride);
            let mut off = 0;
            // Two pairs (4 Complex = 64 B) per iteration: first half uses load-port `vmovddup`
            // within bytes 0..40 of the 64-byte-aligned twiddle line; second half uses a single
            // 32-byte load over bytes 32..64 (zero cache-line splits, zero OOB, 14 p5 vs 15 FP cyc).
            while off < stride {
                step::<false, ZP>(
                    (p0_base.add(off), p1_base.add(off), p2_base.add(off), p3_base.add(off)),
                    (w1_base.add(off), w2_base.add(off), w3_base.add(off)),
                    sign,
                    inv,
                );
                let off2 = off + 4;
                step::<true, ZP>(
                    (p0_base.add(off2), p1_base.add(off2), p2_base.add(off2), p3_base.add(off2)),
                    (w1_base.add(off2), w2_base.add(off2), w3_base.add(off2)),
                    sign,
                    inv,
                );
                off += 8;
            }
            true
        }
        // Fused radix-16 leaf: `pass_4(q=4)` + 4-point XMM butterflies with compile-time roots.
        #[inline(always)]
        unsafe fn leaf_16_fast(x: *mut Complex, n: usize, inv: bool) -> bool {
            use core::arch::x86_64::*;
            const COS_PI_8: f64 = 0.923_879_532_511_286_7;
            const SIN_PI_8: f64 = 0.382_683_432_365_089_8;
            const R: f64 = core::f64::consts::FRAC_1_SQRT_2;
            debug_assert!(n.is_multiple_of(16));

            #[inline(always)]
            unsafe fn wi_alt(im0: f64, im1: f64, inv: bool) -> __m256d {
                if !inv {
                    _mm256_set_pd(im1, -im1, im0, -im0)
                } else {
                    _mm256_set_pd(-im1, im1, -im0, im0)
                }
            }

            #[inline(always)]
            unsafe fn cmul_k(z: __m256d, wr: __m256d, wi: __m256d) -> __m256d {
                _mm256_fmadd_pd(z, wr, _mm256_mul_pd(_mm256_permute_pd::<0x5>(z), wi))
            }

            #[inline(always)]
            unsafe fn pair_4_fwd(
                (v0, v1, v2, v3): (__m256d, __m256d, __m256d, __m256d),
                sign: __m256d,
                p: *mut f64,
            ) {
                let s0 = _mm256_add_pd(v0, v1);
                let d0 = _mm256_sub_pd(v0, v1);
                let s1 = _mm256_add_pd(v2, v3);
                let d1 = _mm256_sub_pd(v2, v3);
                let t0 = _mm256_permute2f128_pd::<0x20>(s0, s1);
                let t1 = _mm256_permute2f128_pd::<0x31>(s0, s1);
                let t2 = _mm256_permute2f128_pd::<0x20>(d0, d1);
                let u3 = _mm256_permute2f128_pd::<0x31>(d0, d1);
                let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(u3), sign);
                let (y0, y1) = (_mm256_add_pd(t0, t1), _mm256_sub_pd(t0, t1));
                let (y2, y3) = (_mm256_add_pd(t2, t3), _mm256_sub_pd(t2, t3));
                _mm256_storeu_pd(p, _mm256_permute2f128_pd::<0x20>(y0, y1));
                _mm256_storeu_pd(p.add(4), _mm256_permute2f128_pd::<0x20>(y2, y3));
                _mm256_storeu_pd(p.add(8), _mm256_permute2f128_pd::<0x31>(y0, y1));
                _mm256_storeu_pd(p.add(12), _mm256_permute2f128_pd::<0x31>(y2, y3));
            }

            #[inline(always)]
            unsafe fn pair_4_inv(p: *const f64, sign: __m256d) -> (__m256d, __m256d, __m256d, __m256d) {
                let (v0, v1) = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)));
                let (v2, v3) = (_mm256_loadu_pd(p.add(8)), _mm256_loadu_pd(p.add(12)));
                let a0 = _mm256_permute2f128_pd::<0x20>(v0, v2);
                let a1 = _mm256_permute2f128_pd::<0x31>(v0, v2);
                let a2 = _mm256_permute2f128_pd::<0x20>(v1, v3);
                let a3 = _mm256_permute2f128_pd::<0x31>(v1, v3);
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

            let sign = if !inv {
                _mm256_set_pd(-0.0, 0.0, -0.0, 0.0)
            } else {
                _mm256_set_pd(0.0, -0.0, 0.0, -0.0)
            };
            let w1a_r = _mm256_set_pd(COS_PI_8, COS_PI_8, 1.0, 1.0);
            let w1a_i = wi_alt(0.0, -SIN_PI_8, inv);
            let w2a_r = _mm256_set_pd(R, R, 1.0, 1.0);
            let w2a_i = wi_alt(0.0, -R, inv);
            let w3a_r = _mm256_set_pd(SIN_PI_8, SIN_PI_8, 1.0, 1.0);
            let w3a_i = wi_alt(0.0, -COS_PI_8, inv);
            let w1b_r = _mm256_set_pd(SIN_PI_8, SIN_PI_8, R, R);
            let w1b_i = wi_alt(-R, -COS_PI_8, inv);
            let w2b_r = _mm256_set_pd(-R, -R, 0.0, 0.0);
            let w2b_i = wi_alt(-1.0, -R, inv);
            let w3b_r = _mm256_set_pd(-COS_PI_8, -COS_PI_8, -R, -R);
            let w3b_i = wi_alt(-R, SIN_PI_8, inv);

            let mut p = x as *mut f64;
            let end = p.add(2 * n);
            if !inv {
                while p < end {
                    let (a0, a1) = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(8)));
                    let (a2, a3) = (_mm256_loadu_pd(p.add(16)), _mm256_loadu_pd(p.add(24)));
                    let (t0, t2) = (_mm256_add_pd(a0, a2), _mm256_sub_pd(a0, a2));
                    let (t1, d) = (_mm256_add_pd(a1, a3), _mm256_sub_pd(a1, a3));
                    let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
                    let u0a = _mm256_add_pd(t0, t1);
                    let u1a = cmul_k(_mm256_sub_pd(t0, t1), w2a_r, w2a_i);
                    let u2a = cmul_k(_mm256_add_pd(t2, t3), w1a_r, w1a_i);
                    let u3a = cmul_k(_mm256_sub_pd(t2, t3), w3a_r, w3a_i);

                    let (b0, b1) = (_mm256_loadu_pd(p.add(4)), _mm256_loadu_pd(p.add(12)));
                    let (b2, b3) = (_mm256_loadu_pd(p.add(20)), _mm256_loadu_pd(p.add(28)));
                    let (s0, s2) = (_mm256_add_pd(b0, b2), _mm256_sub_pd(b0, b2));
                    let (s1, e) = (_mm256_add_pd(b1, b3), _mm256_sub_pd(b1, b3));
                    let s3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(e), sign);
                    let u0b = _mm256_add_pd(s0, s1);
                    let u1b = cmul_k(_mm256_sub_pd(s0, s1), w2b_r, w2b_i);
                    let u2b = cmul_k(_mm256_add_pd(s2, s3), w1b_r, w1b_i);
                    let u3b = cmul_k(_mm256_sub_pd(s2, s3), w3b_r, w3b_i);

                    pair_4_fwd((u0a, u0b, u1a, u1b), sign, p);
                    pair_4_fwd((u2a, u2b, u3a, u3b), sign, p.add(16));
                    p = p.add(32);
                }
            } else {
                while p < end {
                    let (u0a, u0b, u1a, u1b) = pair_4_inv(p, sign);
                    let (u2a, u2b, u3a, u3b) = pair_4_inv(p.add(16), sign);

                    let q1a = cmul_k(u1a, w2a_r, w2a_i);
                    let q2a = cmul_k(u2a, w1a_r, w1a_i);
                    let q3a = cmul_k(u3a, w3a_r, w3a_i);
                    let (t0, t1) = (_mm256_add_pd(u0a, q1a), _mm256_sub_pd(u0a, q1a));
                    let (t2, d) = (_mm256_add_pd(q2a, q3a), _mm256_sub_pd(q2a, q3a));
                    let t3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(d), sign);
                    _mm256_storeu_pd(p, _mm256_add_pd(t0, t2));
                    _mm256_storeu_pd(p.add(8), _mm256_add_pd(t1, t3));
                    _mm256_storeu_pd(p.add(16), _mm256_sub_pd(t0, t2));
                    _mm256_storeu_pd(p.add(24), _mm256_sub_pd(t1, t3));

                    let q1b = cmul_k(u1b, w2b_r, w2b_i);
                    let q2b = cmul_k(u2b, w1b_r, w1b_i);
                    let q3b = cmul_k(u3b, w3b_r, w3b_i);
                    let (s0, s1) = (_mm256_add_pd(u0b, q1b), _mm256_sub_pd(u0b, q1b));
                    let (s2, e) = (_mm256_add_pd(q2b, q3b), _mm256_sub_pd(q2b, q3b));
                    let s3 = _mm256_xor_pd(_mm256_permute_pd::<0x5>(e), sign);
                    _mm256_storeu_pd(p.add(4), _mm256_add_pd(s0, s2));
                    _mm256_storeu_pd(p.add(12), _mm256_add_pd(s1, s3));
                    _mm256_storeu_pd(p.add(20), _mm256_sub_pd(s0, s2));
                    _mm256_storeu_pd(p.add(28), _mm256_sub_pd(s1, s3));
                    p = p.add(32);
                }
            }
            true
        }
        // Interleaved AoS radix-3 pass (3 data YMMs, zero spills, 8 Port-5 shuffles vs 16).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn pass_3_fast<const ZP: bool>(
            buf: *mut Complex,
            total: usize,
            len: usize,
            leg: usize,
            tw: *const Complex,
            whole: usize,
            inv: bool,
        ) -> bool {
            use core::arch::x86_64::*;
            const R3_S1: f64 = 0.866_025_403_784_438_6;
            debug_assert!(whole.is_multiple_of(4));
            debug_assert!(!ZP || (!inv && total == len));

            #[inline(always)]
            unsafe fn step<const SAFE: bool, const ZP: bool>(
                (p0, p1, p2): (*mut f64, *mut f64, *mut f64),
                (w1, w2): (*const f64, *const f64),
                half: __m256d,
                s1_alt: __m256d,
                inv: bool,
            ) {
                let x0 = _mm256_loadu_pd(p0);
                let mut x1 = _mm256_loadu_pd(p1);
                let (t1, t2) = if ZP {
                    (x1, x1)
                } else {
                    let mut x2 = _mm256_loadu_pd(p2);
                    if inv {
                        x1 = avx2_cmul_aos::<SAFE>(x1, w1, true);
                        x2 = avx2_cmul_aos::<SAFE>(x2, w2, true);
                    }
                    (_mm256_add_pd(x1, x2), _mm256_sub_pd(x1, x2))
                };
                let y0 = _mm256_add_pd(x0, t1);
                let m1 = _mm256_fnmadd_pd(half, t1, x0);
                let m2 = _mm256_mul_pd(_mm256_permute_pd::<0x5>(t2), s1_alt);
                let mut y1 = _mm256_add_pd(m1, m2);
                let mut y2 = _mm256_sub_pd(m1, m2);
                if !inv {
                    y1 = avx2_cmul_aos::<SAFE>(y1, w1, false);
                    y2 = avx2_cmul_aos::<SAFE>(y2, w2, false);
                }
                _mm256_storeu_pd(p0, y0);
                _mm256_storeu_pd(p1, y1);
                _mm256_storeu_pd(p2, y2);
            }

            let half = _mm256_set1_pd(0.5);
            let s1_alt = if inv {
                _mm256_set_pd(R3_S1, -R3_S1, R3_S1, -R3_S1)
            } else {
                _mm256_set_pd(-R3_S1, R3_S1, -R3_S1, R3_S1)
            };
            let stride = 2 * leg;
            let end = 2 * whole;
            let w1_base = tw as *const f64;
            let w2_base = w1_base.add(stride);
            let mut block = 0;
            while block < total {
                let p0_base = buf.add(block) as *mut f64;
                let p1_base = p0_base.add(stride);
                let p2_base = p1_base.add(stride);
                let mut off = 0;
                while off < end {
                    step::<false, ZP>(
                        (p0_base.add(off), p1_base.add(off), p2_base.add(off)),
                        (w1_base.add(off), w2_base.add(off)),
                        half,
                        s1_alt,
                        inv,
                    );
                    let off2 = off + 4;
                    step::<true, ZP>(
                        (p0_base.add(off2), p1_base.add(off2), p2_base.add(off2)),
                        (w1_base.add(off2), w2_base.add(off2)),
                        half,
                        s1_alt,
                        inv,
                    );
                    off += 8;
                }
                if ZP {
                    break;
                }
                block += len;
            }
            true
        }
        // Interleaved AoS radix-5 pass (Winograd, 5 data YMMs, zero YMM spills, 16 P5 vs 30).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn pass_5_fast<const ZP: bool>(
            buf: *mut Complex,
            total: usize,
            len: usize,
            leg: usize,
            tw: *const Complex,
            whole: usize,
            inv: bool,
            prefetch: Option<usize>,
        ) -> bool {
            use core::arch::x86_64::*;
            const R5_C2: f64 = 0.559_016_994_374_947_5;
            const R5_S1: f64 = 0.951_056_516_295_153_5;
            const R5_S2: f64 = 0.587_785_252_292_473_1;
            debug_assert!(whole.is_multiple_of(4));
            debug_assert!(!ZP || (!inv && total == len));

            #[inline(always)]
            unsafe fn step<const SAFE: bool, const ZP: bool>(
                base: *mut f64,
                tw: *const f64,
                stride: usize,
                off: usize,
                (quarter, c2, s1_alt, s2_alt): (__m256d, __m256d, __m256d, __m256d),
                inv: bool,
            ) {
                let p = |k: usize| base.add(k * stride + off);
                let w = |k: usize| tw.add((k - 1) * stride + off);
                let x0 = _mm256_loadu_pd(p(0));
                let mut x1 = _mm256_loadu_pd(p(1));
                let (t1, t3) = if ZP {
                    (x1, x1)
                } else {
                    let mut x4 = _mm256_loadu_pd(p(4));
                    if inv {
                        x1 = avx2_cmul_aos::<SAFE>(x1, w(1), true);
                        x4 = avx2_cmul_aos::<SAFE>(x4, w(4), true);
                    }
                    (_mm256_add_pd(x1, x4), _mm256_sub_pd(x1, x4))
                };
                let mut x2 = _mm256_loadu_pd(p(2));
                let (t2, t4) = if ZP {
                    (x2, x2)
                } else {
                    let mut x3 = _mm256_loadu_pd(p(3));
                    if inv {
                        x2 = avx2_cmul_aos::<SAFE>(x2, w(2), true);
                        x3 = avx2_cmul_aos::<SAFE>(x3, w(3), true);
                    }
                    (_mm256_add_pd(x2, x3), _mm256_sub_pd(x2, x3))
                };
                let t5 = _mm256_add_pd(t1, t2);
                let y0 = _mm256_add_pd(x0, t5);
                let m1 = _mm256_fnmadd_pd(quarter, t5, x0);
                let m2 = _mm256_mul_pd(c2, _mm256_sub_pd(t1, t2));
                let (a1, a2) = (_mm256_add_pd(m1, m2), _mm256_sub_pd(m1, m2));
                let (t3s, t4s) = (_mm256_permute_pd::<0x5>(t3), _mm256_permute_pd::<0x5>(t4));
                let ib1 = _mm256_fmadd_pd(s2_alt, t4s, _mm256_mul_pd(s1_alt, t3s));
                let ib2 = _mm256_fnmadd_pd(s1_alt, t4s, _mm256_mul_pd(s2_alt, t3s));
                let (mut y1, mut y4) = (_mm256_add_pd(a1, ib1), _mm256_sub_pd(a1, ib1));
                let (mut y2, mut y3) = (_mm256_add_pd(a2, ib2), _mm256_sub_pd(a2, ib2));
                if !inv {
                    y1 = avx2_cmul_aos::<SAFE>(y1, w(1), false);
                    y4 = avx2_cmul_aos::<SAFE>(y4, w(4), false);
                    y2 = avx2_cmul_aos::<SAFE>(y2, w(2), false);
                    y3 = avx2_cmul_aos::<SAFE>(y3, w(3), false);
                }
                _mm256_storeu_pd(p(0), y0);
                _mm256_storeu_pd(p(1), y1);
                _mm256_storeu_pd(p(4), y4);
                _mm256_storeu_pd(p(2), y2);
                _mm256_storeu_pd(p(3), y3);
            }

            let quarter = _mm256_set1_pd(0.25);
            let c2 = _mm256_set1_pd(R5_C2);
            let (s1_alt, s2_alt) = if inv {
                (
                    _mm256_set_pd(R5_S1, -R5_S1, R5_S1, -R5_S1),
                    _mm256_set_pd(R5_S2, -R5_S2, R5_S2, -R5_S2),
                )
            } else {
                (
                    _mm256_set_pd(-R5_S1, R5_S1, -R5_S1, R5_S1),
                    _mm256_set_pd(-R5_S2, R5_S2, -R5_S2, R5_S2),
                )
            };
            let consts = (quarter, c2, s1_alt, s2_alt);
            let stride = 2 * leg;
            let end = 2 * whole;
            let tw_f = tw as *const f64;
            let mut block = 0;
            if let Some(pa) = prefetch {
                let pa_f = 2 * pa;
                while block < total {
                    let base = buf.add(block) as *mut f64;
                    let mut off = 0;
                    while off < end {
                        let at = off + pa_f;
                        for k in 0..5 {
                            ahead(base.wrapping_add(k * stride + at));
                            if k < 4 {
                                ahead(tw_f.wrapping_add(k * stride + at));
                            }
                        }
                        step::<false, ZP>(base, tw_f, stride, off, consts, inv);
                        step::<true, ZP>(base, tw_f, stride, off + 4, consts, inv);
                        off += 8;
                    }
                    if ZP {
                        break;
                    }
                    block += len;
                }
            } else {
                while block < total {
                    let base = buf.add(block) as *mut f64;
                    let mut off = 0;
                    while off < end {
                        step::<false, ZP>(base, tw_f, stride, off, consts, inv);
                        step::<true, ZP>(base, tw_f, stride, off + 4, consts, inv);
                        off += 8;
                    }
                    if ZP {
                        break;
                    }
                    block += len;
                }
            }
            true
        }
        // Interleaved AoS radix-7 pass: keeps all 7 legs in 7 YMMs (zero YMM stack spills).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn pass_7_fast<const ZP: bool>(
            buf: *mut Complex,
            total: usize,
            len: usize,
            leg: usize,
            tw: *const Complex,
            whole: usize,
            inv: bool,
            prefetch: Option<usize>,
        ) -> bool {
            use core::arch::x86_64::*;
            const R7_C1: f64 = 0.623_489_801_858_733_5;
            const R7_C2: f64 = -0.222_520_933_956_314_4;
            const R7_C3: f64 = -0.900_968_867_902_419_1;
            const R7_S1: f64 = 0.781_831_482_468_029_8;
            const R7_S2: f64 = 0.974_927_912_181_823_6;
            const R7_S3: f64 = 0.433_883_739_117_558_1;
            debug_assert!(whole.is_multiple_of(4));
            debug_assert!(!ZP || (!inv && total == len));

            #[inline(always)]
            unsafe fn step<const SAFE: bool, const ZP: bool>(base: *mut f64, tw: *const f64, stride: usize, off: usize, inv: bool) {
                let p = |k: usize| base.add(k * stride + off);
                let w = |k: usize| tw.add((k - 1) * stride + off);
                let x0 = _mm256_loadu_pd(p(0));
                let mut x1 = _mm256_loadu_pd(p(1));
                let (u1, v1) = if ZP {
                    (x1, x1)
                } else {
                    let mut x6 = _mm256_loadu_pd(p(6));
                    if inv {
                        x1 = avx2_cmul_aos::<SAFE>(x1, w(1), true);
                        x6 = avx2_cmul_aos::<SAFE>(x6, w(6), true);
                    }
                    (_mm256_add_pd(x1, x6), _mm256_sub_pd(x1, x6))
                };
                let mut x2 = _mm256_loadu_pd(p(2));
                let (u2, v2) = if ZP {
                    (x2, x2)
                } else {
                    let mut x5 = _mm256_loadu_pd(p(5));
                    if inv {
                        x2 = avx2_cmul_aos::<SAFE>(x2, w(2), true);
                        x5 = avx2_cmul_aos::<SAFE>(x5, w(5), true);
                    }
                    (_mm256_add_pd(x2, x5), _mm256_sub_pd(x2, x5))
                };
                let mut x3 = _mm256_loadu_pd(p(3));
                let (u3, v3) = if ZP {
                    (x3, x3)
                } else {
                    let mut x4 = _mm256_loadu_pd(p(4));
                    if inv {
                        x3 = avx2_cmul_aos::<SAFE>(x3, w(3), true);
                        x4 = avx2_cmul_aos::<SAFE>(x4, w(4), true);
                    }
                    (_mm256_add_pd(x3, x4), _mm256_sub_pd(x3, x4))
                };

                let y0 = _mm256_add_pd(_mm256_add_pd(x0, u1), _mm256_add_pd(u2, u3));
                if !ZP {
                    _mm256_storeu_pd(p(0), y0);
                }

                let (c1, c2, c3) = (_mm256_set1_pd(R7_C1), _mm256_set1_pd(R7_C2), _mm256_set1_pd(R7_C3));
                let r1 = _mm256_fmadd_pd(c3, u3, _mm256_fmadd_pd(c2, u2, _mm256_fmadd_pd(c1, u1, x0)));
                let r2 = _mm256_fmadd_pd(c1, u3, _mm256_fmadd_pd(c3, u2, _mm256_fmadd_pd(c2, u1, x0)));
                let r3 = _mm256_fmadd_pd(c2, u3, _mm256_fmadd_pd(c1, u2, _mm256_fmadd_pd(c3, u1, x0)));

                let (v1s, v2s, v3s) = (
                    _mm256_permute_pd::<0x5>(v1),
                    _mm256_permute_pd::<0x5>(v2),
                    _mm256_permute_pd::<0x5>(v3),
                );
                let (s1, s2, s3) = if inv {
                    (
                        _mm256_set_pd(R7_S1, -R7_S1, R7_S1, -R7_S1),
                        _mm256_set_pd(R7_S2, -R7_S2, R7_S2, -R7_S2),
                        _mm256_set_pd(R7_S3, -R7_S3, R7_S3, -R7_S3),
                    )
                } else {
                    (
                        _mm256_set_pd(-R7_S1, R7_S1, -R7_S1, R7_S1),
                        _mm256_set_pd(-R7_S2, R7_S2, -R7_S2, R7_S2),
                        _mm256_set_pd(-R7_S3, R7_S3, -R7_S3, R7_S3),
                    )
                };
                let iq1 = _mm256_fmadd_pd(s3, v3s, _mm256_fmadd_pd(s2, v2s, _mm256_mul_pd(s1, v1s)));
                let iq2 = _mm256_fnmadd_pd(s1, v3s, _mm256_fnmadd_pd(s3, v2s, _mm256_mul_pd(s2, v1s)));
                let iq3 = _mm256_fmadd_pd(s2, v3s, _mm256_fnmadd_pd(s1, v2s, _mm256_mul_pd(s3, v1s)));

                let (mut y1, mut y6) = (_mm256_add_pd(r1, iq1), _mm256_sub_pd(r1, iq1));
                let (mut y2, mut y5) = (_mm256_add_pd(r2, iq2), _mm256_sub_pd(r2, iq2));
                let (mut y3, mut y4) = (_mm256_add_pd(r3, iq3), _mm256_sub_pd(r3, iq3));
                if !inv {
                    y1 = avx2_cmul_aos::<SAFE>(y1, w(1), false);
                    y6 = avx2_cmul_aos::<SAFE>(y6, w(6), false);
                    y2 = avx2_cmul_aos::<SAFE>(y2, w(2), false);
                    y5 = avx2_cmul_aos::<SAFE>(y5, w(5), false);
                    y3 = avx2_cmul_aos::<SAFE>(y3, w(3), false);
                    y4 = avx2_cmul_aos::<SAFE>(y4, w(4), false);
                }
                if ZP {
                    _mm256_storeu_pd(p(0), y0);
                }
                _mm256_storeu_pd(p(1), y1);
                _mm256_storeu_pd(p(6), y6);
                _mm256_storeu_pd(p(2), y2);
                _mm256_storeu_pd(p(5), y5);
                _mm256_storeu_pd(p(3), y3);
                _mm256_storeu_pd(p(4), y4);
            }

            let stride = 2 * leg;
            let end = 2 * whole;
            let tw_f = tw as *const f64;
            let mut block = 0;
            if let Some(pa) = prefetch {
                let pa_f = 2 * pa;
                while block < total {
                    let base = buf.add(block) as *mut f64;
                    let mut off = 0;
                    while off < end {
                        let at = off + pa_f;
                        for k in 0..7 {
                            ahead(base.wrapping_add(k * stride + at));
                            if k < 6 {
                                ahead(tw_f.wrapping_add(k * stride + at));
                            }
                        }
                        step::<false, ZP>(base, tw_f, stride, off, inv);
                        step::<true, ZP>(base, tw_f, stride, off + 4, inv);
                        off += 8;
                    }
                    if ZP {
                        break;
                    }
                    block += len;
                }
            } else {
                while block < total {
                    let base = buf.add(block) as *mut f64;
                    let mut off = 0;
                    while off < end {
                        step::<false, ZP>(base, tw_f, stride, off, inv);
                        step::<true, ZP>(base, tw_f, stride, off + 4, inv);
                        off += 8;
                    }
                    if ZP {
                        break;
                    }
                    block += len;
                }
            }
            true
        }
    };
    ($name:ident, false) => {
        #[inline(always)]
        fn fmadd(self, b: Self, c: Self) -> Self {
            self.vmul(b).vadd(c)
        }
        #[inline(always)]
        fn fnmadd(self, b: Self, c: Self) -> Self {
            c.vsub(self.vmul(b))
        }
    };
}

#[cfg(target_arch = "x86_64")]
impl_avx2_lanes!(Avx2, fma = true);
#[cfg(target_arch = "x86_64")]
impl_avx2_lanes!(Avx2NoFma, fma = false);

// -----------------------------------------------------------------------------
// x86-64 AVX-512F backend (8 f64 lanes, lane order [0, 4, 1, 5, 2, 6, 3, 7])
// -----------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct Avx512(core::arch::x86_64::__m512d);

#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
impl Avx512 {
    const SPLIT_1: [[u64; 8]; 2] = split_lanes_512(1);
    const SPLIT_2: [[u64; 8]; 2] = split_lanes_512(2);
    const JOIN_1: [[u64; 8]; 2] = join_lanes_512(1);
    const JOIN_2: [[u64; 8]; 2] = join_lanes_512(2);

    #[inline(always)]
    fn permute2(a: Self, b: Self, table: &[[u64; 8]; 2]) -> (Self, Self) {
        use core::arch::x86_64::*;
        unsafe {
            let first = _mm512_loadu_si512(table[0].as_ptr() as *const _);
            let second = _mm512_loadu_si512(table[1].as_ptr() as *const _);
            (Avx512(_mm512_permutex2var_pd(a.0, first, b.0)), Avx512(_mm512_permutex2var_pd(a.0, second, b.0)))
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Lanes for Avx512 {
    const N: usize = 8;
    const TOP_RADIX8: bool = true;
    #[inline(always)]
    fn splat(x: f64) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_set1_pd(x)) }
    }
    #[inline(always)]
    unsafe fn load(src: *const f64) -> Self {
        Avx512(core::arch::x86_64::_mm512_loadu_pd(src))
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
        (Avx512(_mm512_unpacklo_pd(a, b)), Avx512(_mm512_unpackhi_pd(a, b)))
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
        (Avx512(_mm512_shuffle_f64x2::<0x1B>(lo, lo)), Avx512(_mm512_shuffle_f64x2::<0x1B>(hi, hi)))
    }
    #[inline(always)]
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
        use core::arch::x86_64::*;
        let p = dst as *mut f64;
        let (lo, hi) = (_mm512_unpacklo_pd(re.0, im.0), _mm512_unpackhi_pd(re.0, im.0));
        _mm512_storeu_pd(p.sub(6), _mm512_shuffle_f64x2::<0x1B>(lo, lo));
        _mm512_storeu_pd(p.sub(14), _mm512_shuffle_f64x2::<0x1B>(hi, hi));
    }
    #[inline(always)]
    fn vadd(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_add_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vsub(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_sub_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vmul(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_mul_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vneg(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            // Integer-domain sign flip (AVX-512F lacks _mm512_xor_pd without DQ).
            let sign = _mm512_set1_epi64(i64::MIN);
            Avx512(_mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(self.0), sign)))
        }
    }
    #[inline(always)]
    fn vabs(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            // Integer-domain mask (AVX-512F lacks _mm512_andnot_pd without DQ).
            let mask = _mm512_set1_epi64(i64::MAX);
            Avx512(_mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(self.0), mask)))
        }
    }
    #[inline(always)]
    fn vmax(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_max_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vround(self) -> Self {
        use core::arch::x86_64::*;
        unsafe { Avx512(_mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(self.0)) }
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_fmadd_pd(self.0, b.0, c.0)) }
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_fnmadd_pd(self.0, b.0, c.0)) }
    }
    // Hardware FMA: `e = fma(a, b, -p)` is exact.
    #[inline(always)]
    fn two_prod(a: Self, b: Self) -> (Self, Self) {
        let p = a.vmul(b);
        (p, a.fmadd(b, p.vneg()))
    }
    #[inline(always)]
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        match H {
            1 => Self::permute2(a, b, &Self::SPLIT_1),
            2 => Self::permute2(a, b, &Self::SPLIT_2),
            4 => unsafe { (Avx512(_mm512_unpacklo_pd(a.0, b.0)), Avx512(_mm512_unpackhi_pd(a.0, b.0))) },
            _ => unreachable!(),
        }
    }
    #[inline(always)]
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self) {
        use core::arch::x86_64::*;
        match H {
            1 => Self::permute2(x, y, &Self::JOIN_1),
            2 => Self::permute2(x, y, &Self::JOIN_2),
            4 => unsafe { (Avx512(_mm512_unpacklo_pd(x.0, y.0)), Avx512(_mm512_unpackhi_pd(x.0, y.0))) },
            _ => unreachable!(),
        }
    }
}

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
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512<$($decl)*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx512, $($pass)*>($($arg),*)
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
                // SAFETY: `dispatch_mode` reports 8 only with AVX-512F, 4 only with AVX2+FMA, 3 only with AVX2.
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
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$(const $c:ident: bool),+>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $kernel:ident) => {
        $crate::simd::by_arch!(@emit $(#[$attr])* $vis fn $name [$(const $c: bool),+] [$($c),+] ($($arg: $ty),*) $(-> $ret)? => $kernel);
    };
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$($g:ident: $bound:path),*>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $kernel:ident) => {
        $crate::simd::by_arch!(@emit $(#[$attr])* $vis fn $name [$($g: $bound),*] [$($g),*] ($($arg: $ty),*) $(-> $ret)? => $kernel);
    };
}
pub(crate) use by_arch;

// Every lent working buffer and twiddle table starts on an `ALIGN`-byte boundary (a cache line and
// the widest vector): an unaligned start splits vector loads across cache lines, which costs a
// product 10-20%. Plans take at most `ALIGN_WORDS` `u64` words, or `ALIGN_POINTS` `Complex`
// points, more than their data so that any start the caller lends reaches one.
pub(crate) const ALIGN: usize = 64;
pub(crate) const ALIGN_WORDS: usize = ALIGN / 8 - 1;
pub(crate) const ALIGN_POINTS: usize = ALIGN / 16 - 1;

// `words` from its first `ALIGN`-byte boundary (skipping at most `ALIGN_WORDS`).
#[inline(always)]
pub(crate) fn align_words(words: &mut [u64]) -> &mut [u64] {
    let skip = ((words.as_ptr() as usize).wrapping_neg() % ALIGN / 8).min(words.len());
    &mut words[skip..]
}

// `points` from its first `ALIGN`-byte boundary (skipping at most `ALIGN_POINTS`), or from 8 bytes
// before it when `points` starts 8 bytes off a 16-byte boundary.
#[inline(always)]
pub(crate) fn align_points(points: &mut [Complex]) -> &mut [Complex] {
    let skip = ((points.as_ptr() as usize).wrapping_neg() % ALIGN / 16).min(points.len());
    &mut points[skip..]
}

#[inline(always)]
pub(crate) fn as_complex_mut(words: &mut [u64]) -> &mut [Complex] {
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s (16 bytes, align 8), `u64` is 8 bytes align 8.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut Complex, words.len() / 2) }
}
