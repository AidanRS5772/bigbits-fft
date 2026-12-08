//! Transform sizes (`o * 2^k` for `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`), `FftError`, and compile-time proved
//! linear bounds for every caller-lent buffer.

use super::simd::{ALIGN_POINTS, ALIGN_WORDS};
use super::twiddles::{ANCHOR_BLOCK, MAX_STAGES};

// Exclusive ceiling on the power-of-two exponent `twos` of a transform size `o * 2^twos` that the
// process-global table cache (`std`) holds tables for.
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) const MAX_TWOS: usize = 32;

// Base-64 digit levels of `RootOracle`: it builds roots of unity of every order `n <= ORACLE_MAX_SIZE`.
pub(crate) const ORACLE_LEVELS: usize = 6;

// The largest transform size whose roots `RootOracle` can build: `ANCHOR_BLOCK^ORACLE_LEVELS = 2^36`.
// `u64` so it is representable on 32-bit targets.
pub(crate) const ORACLE_MAX_SIZE: u64 = (ANCHOR_BLOCK as u64).pow(ORACLE_LEVELS as u32);

/// Supported odd parts of transform lengths: a complex transform length is one of these times a
/// power of two (radix-2 core under up to three outer radix-3, radix-5 and radix-7 stages).
pub const FFT_ODD_PARTS: [usize; 10] = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45];

/// Why a plan cannot be made. Every other mistake (a buffer of the wrong length, operands a plan
/// does not take, spectra of different plans) is the caller's and panics.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FftError {
    /// A transform of `coefficients` points exceeds what `usize` can address.
    TooLarge { coefficients: usize },
    /// A cyclic convolution of `n` points: not a supported transform size (`o * 2^k` with `o` in
    /// `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`; [`Convolution::cyclic_len`](crate::Convolution::cyclic_len) gives the
    /// least that is).
    NotASize { n: usize },
    /// A product of `len_a` and `len_b` limbs: past what `f64` transforms can keep exact even
    /// with a per-call check (`Product`'s worst-case error bound reaches 2). Multiply these with an
    /// NTT instead.
    Imprecise { len_a: usize, len_b: usize },
    /// A product of `len_a` and `len_b` limbs past `Product`'s a-priori guarantee whose operands
    /// the per-call check could not prove exact: their digits are too large. The output holds no
    /// product. Multiply these operands with an NTT instead.
    Unproven { len_a: usize, len_b: usize },
    /// An exact spectrum inversion of `len` coefficients could not be proven exact: its error
    /// bound (with any measured rounding distance) reached 1, an integer value exceeded exact
    /// `f64` integer precision, or a non-integer, non-real (for `invert_i64`), or non-finite
    /// operand/scale entered the spectrum. The output holds no verified result.
    UnprovenSpectrum { len: usize },
}

impl core::fmt::Display for FftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FftError::TooLarge { coefficients } => write!(f, "a transform of {coefficients} points exceeds what `usize` can address"),
            FftError::NotASize { n } => write!(
                f,
                "{n} points is not a supported transform size (`o * 2^k` with `o` in {{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}}; `Convolution::cyclic_len` gives the least that is)"
            ),
            FftError::Imprecise { len_a, len_b } => write!(
                f,
                "a product of {len_a} and {len_b} limbs is past what f64 transforms provably keep exact; use an NTT"
            ),
            FftError::Unproven { len_a, len_b } => write!(
                f,
                "a product of {len_a} and {len_b} limbs could not be proven exact for these operands; use an NTT"
            ),
            FftError::UnprovenSpectrum { len } => write!(
                f,
                "an exact spectrum inversion of {len} coefficients could not be proven exact; use an NTT"
            ),
        }
    }
}

impl core::error::Error for FftError {}

/// What a complex convolution or spectrum plan spans, and so how many coefficients it produces.
///
/// ```
/// use bigbits_fft::{Convolution, Shape, SpectrumPlan, Tuning};
///
/// let t = Tuning::default();
/// assert_eq!(Convolution::new(Shape::Linear { a: 5, b: 3 }, &t)?.len(), 7);
/// assert_eq!(Convolution::new(Shape::Linear { a: 0, b: 3 }, &t)?.len(), 0);
/// assert_eq!(SpectrumPlan::new(Shape::Span { len: 10 }, &t)?.len(), 10);
/// assert_eq!(SpectrumPlan::new(Shape::Cyclic { n: 12 }, &t)?.len(), 12);
/// # Ok::<(), bigbits_fft::FftError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Linear convolution/spectrum of sequences of `a` and `b` points: `a + b - 1` coefficients
    /// (none where either is empty), coefficient `k` = sum of `x[i] * y[j]` over `i + j = k`.
    Linear { a: usize, b: usize },
    /// Linear spectrum/convolution spanning `len` coefficients (0 when `len == 0`), for batches of
    /// shifted/scaled sums, chained products, or middle products.
    Span { len: usize },
    /// Cyclic convolution/spectrum mod `z^n - 1` of sequences of at most `n` points: `n`
    /// coefficients, coefficient `k` = sum of `x[i] * y[j]` over `i + j = k (mod n)`. `n` must be
    /// a supported transform size (`o * 2^k` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`;
    /// [`Convolution::cyclic_len`] and [`SpectrumPlan::cyclic_len`](crate::SpectrumPlan::cyclic_len)
    /// give the least at or above a length).
    Cyclic { n: usize },
}

// Validate `shape` and return `(transform_size, output_len)` (both `0` for an empty linear shape).
pub(crate) fn plan_shape(shape: Shape) -> Result<(usize, usize), FftError> {
    let len = match shape {
        Shape::Linear { a, b } if a == 0 || b == 0 => 0,
        Shape::Linear { a, b } => a.checked_add(b).map(|s| s - 1).ok_or(FftError::TooLarge { coefficients: usize::MAX })?,
        Shape::Span { len } => len,
        Shape::Cyclic { n } => return if size_parts(n).is_some() { Ok((n, n)) } else { Err(FftError::NotASize { n }) },
    };
    if len == 0 {
        return Ok((0, 0));
    }
    Ok((find_fft_size(len).ok_or(FftError::TooLarge { coefficients: len })?, len))
}

// Valid transform size's `(odd_part_index, twos)`, or `None`.
#[inline(always)]
pub(crate) const fn size_parts(size: usize) -> Option<(usize, usize)> {
    if size == 0 {
        return None;
    }
    let twos = size.trailing_zeros() as usize;
    let odd = size >> twos;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        if FFT_ODD_PARTS[part] == odd {
            return Some((part, twos));
        }
        part += 1;
    }
    None
}

// Least `(odd << twos, twos)` with `odd << twos >= target` (requires `odd >= 1`, `target >= 1`).
#[inline(always)]
pub(crate) const fn next_part_size(target: usize, odd: usize) -> Option<(usize, u32)> {
    let twos = usize::BITS - target.div_ceil(odd).saturating_sub(1).leading_zeros();
    if twos <= odd.leading_zeros() { Some((odd << twos, twos)) } else { None }
}

/// The least supported complex transform size `o * 2^k >= min` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}` (1
/// when `min == 0`). `None` only on `usize` overflow.
pub const fn find_fft_size(min: usize) -> Option<usize> {
    let target = if min == 0 { 1 } else { min };
    let mut best = usize::MAX;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        if let Some((size, _)) = next_part_size(target, FFT_ODD_PARTS[part]) {
            if size < best {
                best = size;
            }
        }
        part += 1;
    }
    if best == usize::MAX { None } else { Some(best) }
}

/// The least 16-bit digit transform size `4 * o * 2^a >= min_digits` (so its half-length packed
/// complex transform `m = N / 2 = 2 * o * 2^a` is always even). `None` only on `usize` overflow.
pub const fn find_product_digits(min_digits: usize) -> Option<usize> {
    let Some(base) = find_fft_size(min_digits.div_ceil(4)) else {
        return None;
    };
    base.checked_mul(4)
}

// Recombine root count for packed complex length `m = 2 * o * 2^a`: `core / 2` if pow2, else `core`.
pub(crate) const fn recombine_tw_len(m: usize) -> usize {
    let core = 1usize << m.trailing_zeros();
    if m == core { core / 2 } else { core }
}

// Lent tables start every sub-table (each outer stage, the radix-2 top and the even core) on an
// `ALIGN`-byte boundary, past a start of their own that may take `ALIGN_POINTS` points to reach.
pub(crate) const FFT_TABLE_PAD: usize = ALIGN_POINTS * (MAX_STAGES + 3);

// `Complex` points of lent twiddle tables for an `n`-point transform: its `n - 1` roots, aligned.
pub(crate) const fn fft_table_points(n: usize) -> usize {
    if n <= 1 { 0 } else { (n - 1).saturating_add(FFT_TABLE_PAD) }
}

// `u64` words of lent twiddle tables for `Product` (`digits = 2 * m`): complex tables for `m`
// points, then the recombine roots on a boundary of their own, all from an aligned start.
pub(crate) const fn product_table_words(digits: usize) -> Option<usize> {
    if digits == 0 {
        return Some(0);
    }
    let m = digits / 2;
    let Some(points) = fft_table_points(m).checked_add(ALIGN_POINTS + recombine_tw_len(m)) else {
        return None;
    };
    let Some(words) = points.checked_mul(2) else {
        return None;
    };
    words.checked_add(ALIGN_WORDS)
}

// `u64` words of lent scratch for `Product`: both operands' `digits` real digits, aligned.
pub(crate) const fn product_scratch_words(digits: usize) -> Option<usize> {
    if digits == 0 {
        return Some(0);
    }
    let Some(words) = digits.checked_mul(2) else {
        return None;
    };
    words.checked_add(ALIGN_WORDS)
}

// `Complex` points of `Convolution` scratch (two operands) and of one spectrum, aligned.
pub(crate) const fn complex_scratch_points(n: usize) -> usize {
    if n == 0 { 0 } else { n.saturating_mul(2).saturating_add(ALIGN_POINTS) }
}
pub(crate) const fn spectrum_points(n: usize) -> usize {
    if n == 0 { 0 } else { n.saturating_add(ALIGN_POINTS) }
}

// Compile-time proved linear buffer bounds `(slope_in_L, extra)`.
pub(crate) const COMPLEX_TABLE_LINE: (usize, usize) = (2, FFT_TABLE_PAD);
pub(crate) const COMPLEX_SCRATCH_LINE: (usize, usize) = (3, ALIGN_POINTS);
pub(crate) const COMPLEX_SPECTRUM_LINE: (usize, usize) = (2, 1 + ALIGN_POINTS);

pub(crate) const PRODUCT_TABLE_LINE: (usize, usize) = (7, ALIGN_WORDS + 2 * (FFT_TABLE_PAD + ALIGN_POINTS));
pub(crate) const PRODUCT_SCRATCH_LINE: (usize, usize) = (10, ALIGN_WORDS);

const fn check_bounds_at(l: usize) -> bool {
    let l128 = l as u128;
    if let Some(n) = find_fft_size(l) {
        let (tables, spectrum) = (fft_table_points(n) as u128, spectrum_points(n) as u128);
        let scratch = complex_scratch_points(n) as u128;
        let ok = tables <= COMPLEX_TABLE_LINE.0 as u128 * l128 + COMPLEX_TABLE_LINE.1 as u128
            && spectrum <= COMPLEX_SPECTRUM_LINE.0 as u128 * l128 + COMPLEX_SPECTRUM_LINE.1 as u128
            && (l == 0 || scratch <= COMPLEX_SCRATCH_LINE.0 as u128 * l128 + COMPLEX_SCRATCH_LINE.1 as u128);
        if !ok {
            return false;
        }
    }
    if l >= 2 {
        if let Some(min_digits) = l.checked_mul(4) {
            if let Some(digits) = find_product_digits(min_digits) {
                if let (Some(tw), Some(sw)) = (product_table_words(digits), product_scratch_words(digits)) {
                    if (tw as u128) > PRODUCT_TABLE_LINE.0 as u128 * l128 + PRODUCT_TABLE_LINE.1 as u128
                        || (sw as u128) > PRODUCT_SCRATCH_LINE.0 as u128 * l128 + PRODUCT_SCRATCH_LINE.1 as u128
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

const _: () = {
    assert!(ORACLE_MAX_SIZE == 1 << 36);
    assert!(check_bounds_at(0) && check_bounds_at(1) && check_bounds_at(2));
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let mut twos = 0u32;
        while twos <= odd.leading_zeros() {
            let size = odd << twos;
            assert!(check_bounds_at(size), "bound broken at size");
            if size < usize::MAX {
                assert!(check_bounds_at(size + 1), "bound broken past size");
            }
            twos += 1;
        }
        part += 1;
    }
};
