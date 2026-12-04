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

// High/low split of pi / 4: FRAC_PI_4_HI + FRAC_PI_4_LO = pi/4 to ~106 bits.
const FRAC_PI_4_HI: f64 = core::f64::consts::FRAC_PI_4;
const FRAC_PI_4_LO: f64 = 3.061_616_997_868_383e-17;

// Evaluate (sin(theta), cos(theta)) for theta = hi + lo in [0, pi/4], accurate to < 1 ULP in pure
// `core` (zero external dependencies).
#[inline(always)]
fn sin_cos_octant(hi: f64, lo: f64) -> (f64, f64) {
    let x2 = hi * hi;
    // sin(hi) / hi - 1 via Horner's method through x^16 / 17!.
    let s_poly = x2
        * (-1.0 / 6.0
            + x2 * (1.0 / 120.0
                + x2 * (-1.0 / 5_040.0
                    + x2 * (1.0 / 362_880.0
                        + x2 * (-1.0 / 39_916_800.0
                            + x2 * (1.0 / 6_227_020_800.0
                                + x2 * (-1.0 / 1_307_674_368_000.0 + x2 * (1.0 / 355_687_428_096_000.0))))))));
    let s0 = hi + hi * s_poly;
    // cos(hi) - 1 + hi^2/2 via Horner's method through x^16 / 16!.
    let c_poly = x2
        * x2
        * (1.0 / 24.0
            + x2 * (-1.0 / 720.0
                + x2 * (1.0 / 40_320.0
                    + x2 * (-1.0 / 3_628_800.0
                        + x2 * (1.0 / 479_001_600.0
                            + x2 * (-1.0 / 87_178_291_200.0 + x2 * (1.0 / 20_922_789_888_000.0)))))));
    let c0 = 1.0 - 0.5 * x2 + c_poly;
    // First-order correction for `lo` (|lo| <= 3.1e-17).
    (s0 + lo * c0, c0 - lo * s0)
}

// Exact octant-reduced (sin(2 pi k / n), cos(2 pi k / n)) in pure `core`.
// Exact at every multiple of pi / 2; <= 1 ULP elsewhere.
#[inline(always)]
pub(crate) fn sin_cos_turn(k: usize, n: usize) -> (f64, f64) {
    debug_assert!(n > 0);
    let u = (k % n) as u128;
    let t = 8 * u;
    let n128 = n as u128;
    let oct = (t / n128) as u32;
    let rem = (t % n128) as u64;
    if rem == 0 && (oct & 1) == 0 {
        return match oct {
            0 => (0.0, 1.0),
            2 => (1.0, 0.0),
            4 => (0.0, -1.0),
            _ => (-1.0, 0.0),
        };
    }
    let r = if (oct & 1) == 1 { n as u64 - rem } else { rem };
    let q = (r as f64) / (n as f64);
    let hi = q * FRAC_PI_4_HI;
    let lo = q * FRAC_PI_4_LO;
    let (s, c) = sin_cos_octant(hi, lo);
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
#[inline(always)]
pub(crate) fn unit_root(k: usize, n: usize) -> Complex {
    let (s, c) = sin_cos_turn(k, n);
    Complex { re: c, im: -s }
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
    fn vdiv(self, rhs: Self) -> Self;
    fn vneg(self) -> Self;
    fn vabs(self) -> Self;
    fn vmax(self, rhs: Self) -> Self;
    fn vround(self) -> Self;
    fn hmax(self) -> f64;
    // self * b + c
    fn fmadd(self, b: Self, c: Self) -> Self;
    // c - self * b
    fn fnmadd(self, b: Self, c: Self) -> Self;
    // Narrow-layer shuffles for half-size H < N: two vectors of N complex components into every
    // block's first and second halves, and back.
    fn split<const H: usize>(a: Self, b: Self) -> (Self, Self);
    fn join<const H: usize>(x: Self, y: Self) -> (Self, Self);
    #[inline(always)]
    fn prefetch(_ptr: *const Complex) {}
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

// Multiply by -i: (re, im) -> (im, -re)
#[inline(always)]
pub(crate) fn cmul_neg_i<V: Lanes>((re, im): (V, V)) -> (V, V) {
    (im, re.vneg())
}

// Multiply by +i: (re, im) -> (-im, re)
#[inline(always)]
pub(crate) fn cmul_pos_i<V: Lanes>((re, im): (V, V)) -> (V, V) {
    (im.vneg(), re)
}

// Permute tables for AVX-512 `split`/`join` on its `load_complex` lane order
// `[0, 4, 1, 5, 2, 6, 3, 7]`. Checked by `test_shuffle_tables` on every target.
#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const AVX512_ORDER: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
const fn avx512_in_point(lane: usize) -> usize {
    if lane < 8 {
        AVX512_ORDER[lane]
    } else {
        8 + AVX512_ORDER[lane - 8]
    }
}

#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
const fn avx512_pos_of(point: usize) -> u64 {
    let mut lane = 0;
    while lane < 16 {
        if avx512_in_point(lane) == point {
            return lane as u64;
        }
        lane += 1;
    }
    unreachable!()
}

#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(all(target_feature = "avx2", target_feature = "fma", not(target_feature = "avx512f"), not(test)), allow(dead_code))]
pub(crate) const fn split_lanes_512(h: usize) -> [[u64; 8]; 2] {
    let mut out = [[0u64; 8]; 2];
    let (mut point, mut lane) = (0, 0);
    while point < 16 {
        if point % (2 * h) < h {
            out[0][lane] = avx512_pos_of(point);
            out[1][lane] = avx512_pos_of(point + h);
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
        let point = avx512_in_point(lane);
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
    fn vdiv(self, rhs: Self) -> Self {
        self / rhs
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
        if self > rhs {
            self
        } else {
            rhs
        }
    }
    #[inline(always)]
    fn vround(self) -> Self {
        round_ties_even(self)
    }
    #[inline(always)]
    fn hmax(self) -> f64 {
        self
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
    fn vdiv(self, rhs: Self) -> Self {
        unsafe { Neon(core::arch::aarch64::vdivq_f64(self.0, rhs.0)) }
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
    fn hmax(self) -> f64 {
        unsafe { core::arch::aarch64::vmaxvq_f64(self.0) }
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
    fn prefetch(ptr: *const Complex) {
        ahead(ptr)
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
    fn vdiv(self, rhs: Self) -> Self {
        Wasm(core::arch::wasm32::f64x2_div(self.0, rhs.0))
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
        Wasm(core::arch::wasm32::f64x2_max(self.0, rhs.0))
    }
    #[inline(always)]
    fn vround(self) -> Self {
        Wasm(core::arch::wasm32::f64x2_nearest(self.0))
    }
    #[inline(always)]
    fn hmax(self) -> f64 {
        use core::arch::wasm32::*;
        let a = f64x2_extract_lane::<0>(self.0);
        let b = f64x2_extract_lane::<1>(self.0);
        if a > b { a } else { b }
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
                let (a, b) = (_mm256_loadu_pd(p.sub(2)), _mm256_loadu_pd(p.sub(6)));
                let (re, im) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
                ($name(_mm256_permute2f128_pd(re, re, 0x01)), $name(_mm256_permute2f128_pd(im, im, 0x01)))
            }
            #[inline(always)]
            unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
                use core::arch::x86_64::*;
                let p = dst as *mut f64;
                let (lo, hi) = (_mm256_unpacklo_pd(re.0, im.0), _mm256_unpackhi_pd(re.0, im.0));
                _mm256_storeu_pd(p.sub(2), _mm256_permute2f128_pd(lo, lo, 0x01));
                _mm256_storeu_pd(p.sub(6), _mm256_permute2f128_pd(hi, hi, 0x01));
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
            fn vdiv(self, rhs: Self) -> Self {
                unsafe { $name(core::arch::x86_64::_mm256_div_pd(self.0, rhs.0)) }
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
                const MODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
                unsafe { $name(_mm256_round_pd::<MODE>(self.0)) }
            }
            #[inline(always)]
            fn hmax(self) -> f64 {
                use core::arch::x86_64::*;
                unsafe {
                    let hi = _mm256_extractf128_pd::<1>(self.0);
                    let lo = _mm256_castpd256_pd128(self.0);
                    let m = _mm_max_pd(lo, hi);
                    let shuf = _mm_unpackhi_pd(m, m);
                    _mm_cvtsd_f64(_mm_max_sd(m, shuf))
                }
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
            #[inline(always)]
            fn prefetch(ptr: *const Complex) {
                ahead(ptr)
            }
        }
    };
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
    fn vdiv(self, rhs: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_div_pd(self.0, rhs.0)) }
    }
    #[inline(always)]
    fn vneg(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
            // Bitwise sign flip in integer domain (AVX-512F has no _mm512_xor_pd without DQ).
            let sign = _mm512_set1_epi64(i64::MIN);
            Avx512(_mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(self.0), sign)))
        }
    }
    #[inline(always)]
    fn vabs(self) -> Self {
        use core::arch::x86_64::*;
        unsafe {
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
        const MODE: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
        unsafe { Avx512(_mm512_roundscale_pd::<MODE>(self.0)) }
    }
    #[inline(always)]
    fn hmax(self) -> f64 {
        unsafe { core::arch::x86_64::_mm512_reduce_max_pd(self.0) }
    }
    #[inline(always)]
    fn fmadd(self, b: Self, c: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_fmadd_pd(self.0, b.0, c.0)) }
    }
    #[inline(always)]
    fn fnmadd(self, b: Self, c: Self) -> Self {
        unsafe { Avx512(core::arch::x86_64::_mm512_fnmadd_pd(self.0, b.0, c.0)) }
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
    #[inline(always)]
    fn prefetch(ptr: *const Complex) {
        ahead(ptr)
    }
}

// -----------------------------------------------------------------------------
// Compile-time / runtime architecture dispatch (`by_arch!`) & type-level flags
// -----------------------------------------------------------------------------

// `by_arch!(vis fn name<generics>(args) [-> Ret] => kernel)` dispatches to `kernel::<V, generics>`
// where `V` is the build's `Vector`, or on generic x86-64 builds (and tests) chosen via
// `dispatch_mode()` inside `#[target_feature]` wrappers.
macro_rules! by_arch {
    ($(#[$attr:meta])* $vis:vis fn $name:ident<$($g:ident: $bound:path),*>($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $kernel:ident) => {
        $(#[$attr])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name<$($g: $bound),*>($($arg: $ty),*) $(-> $ret)? {
            // SAFETY: `Vector` is enabled at compile time on this target.
            #[cfg(not(any(all(test, feature = "std"), all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))))]
            unsafe {
                $kernel::<$crate::simd::Vector, $($g),*>($($arg),*)
            }
            #[cfg(all(any(all(test, feature = "std"), all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma")))), target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx512<$($g: $bound),*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx512, $($g),*>($($arg),*)
                }
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2_fma<$($g: $bound),*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx2, $($g),*>($($arg),*)
                }
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2<$($g: $bound),*>($($arg: $ty),*) $(-> $ret)? {
                    $kernel::<$crate::simd::Avx2NoFma, $($g),*>($($arg),*)
                }
                // SAFETY: `dispatch_mode` reports 8 only with AVX-512F, 4 only with AVX2+FMA, 3 only with AVX2.
                match $crate::simd::dispatch_mode() {
                    8 => unsafe { avx512::<$($g),*>($($arg),*) },
                    4 => unsafe { avx2_fma::<$($g),*>($($arg),*) },
                    3 => unsafe { avx2::<$($g),*>($($arg),*) },
                    _ => unsafe { $kernel::<f64, $($g),*>($($arg),*) },
                }
            }
            #[cfg(all(test, feature = "std", not(target_arch = "x86_64")))]
            match $crate::simd::dispatch_mode() {
                1 => unsafe { $kernel::<f64, $($g),*>($($arg),*) },
                _ => unsafe { $kernel::<$crate::simd::Vector, $($g),*>($($arg),*) },
            }
        }
    };
}
pub(crate) use by_arch;

// A flag as a type, so no hot loop branches on a runtime boolean.
pub(crate) trait Flag {
    const ON: bool;
}
pub(crate) struct On;
pub(crate) struct Off;
impl Flag for On {
    const ON: bool = true;
}
impl Flag for Off {
    const ON: bool = false;
}

macro_rules! typed {
    ($ty:ident = $flag:expr $(, $rest:ident = $more:expr)* => $body:expr) => {
        if $flag {
            type $ty = $crate::simd::On;
            $crate::simd::typed!($($rest = $more),* => $body)
        } else {
            type $ty = $crate::simd::Off;
            $crate::simd::typed!($($rest = $more),* => $body)
        }
    };
    (=> $body:expr) => {
        $body
    };
}
pub(crate) use typed;

// Reinterpret a `u64` buffer as `Complex` points (two `u64` words per `Complex`, identical 8-byte alignment).
#[inline(always)]
pub(crate) fn as_complex_mut(words: &mut [u64]) -> &mut [Complex] {
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s (16 bytes, align 8), `u64` is 8 bytes align 8.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut Complex, words.len() / 2) }
}
