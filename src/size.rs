//! Transform sizes (`o * 2^k` for `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`), `FftError`, and compile-time proved
//! linear bounds for every caller-lent buffer.

use super::bound::{max_checked_norm_product, norm_product};
use super::simd::{align_slice, skew_slice, Complex, ALIGN_POINTS, ALIGN_WORDS, PAGE_BYTES};
use super::twiddles::{ANCHOR_BLOCK, MAX_STAGES};

// Exclusive ceiling on the power-of-two exponent `twos` of every transform size `o * 2^twos`: the
// process-global table cache (`std`) has a slot for each `twos` below it, and lent plans keep the
// same ceiling so that a size plans alike with and without `std`.
pub(crate) const MAX_TWOS: usize = 32;

// Base-64 digit levels of `RootOracle`: it builds roots of unity of every order `n <= ORACLE_MAX_SIZE`.
pub(crate) const ORACLE_LEVELS: usize = 6;

// The largest transform size whose roots `RootOracle` can build: `ANCHOR_BLOCK^ORACLE_LEVELS = 2^36`.
// `u64` so it is representable on 32-bit targets.
pub(crate) const ORACLE_MAX_SIZE: u64 = (ANCHOR_BLOCK as u64).pow(ORACLE_LEVELS as u32);

// The most `Complex` points and `u64` words a buffer can hold: Rust's allocations and slices stop at
// `isize::MAX` bytes.
const MAX_POINTS: usize = isize::MAX as usize / core::mem::size_of::<Complex>();
const MAX_WORDS: usize = isize::MAX as usize / core::mem::size_of::<u64>();

// The most points of a transform this crate plans: `ORACLE_MAX_SIZE`, or less where `isize::MAX`
// bytes cannot hold every buffer a complex plan of that many points asks for (tables,
// `Convolution` scratch, one spectrum). The scratch, twice a spectrum, binds first; each count only
// grows with `n`, and the const block below proves all three fit at this size (and so below it) and
// that past it either the oracle or the scratch ends. `Convolution` and `SpectrumPlan` share this
// one ceiling, and so `cyclic_len` answers for both.
const MAX_FIT_POINTS: usize = {
    let scratch_most = (MAX_POINTS - SKEW_POINTS) / 2;
    if ORACLE_MAX_SIZE < scratch_most as u64 { ORACLE_MAX_SIZE as usize } else { scratch_most }
};

// Whether this crate plans transforms of `n = o * 2^twos >= 1` points: `twos < MAX_TWOS` and `n <=
// MAX_FIT_POINTS`. Two compares: plans and `Product::new` ask it for every candidate size.
#[inline(always)]
const fn fits(n: usize, twos: usize) -> bool {
    twos < MAX_TWOS && n <= MAX_FIT_POINTS
}

/// Supported odd parts of transform lengths: a complex transform length is one of these times a
/// power of two (radix-2 core under up to three outer radix-3, radix-5 and radix-7 stages).
pub const FFT_ODD_PARTS: [usize; 10] = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45];

/// Why a plan cannot be made ([`TooLarge`](Self::TooLarge), [`NotASize`](Self::NotASize),
/// [`Imprecise`](Self::Imprecise)), or why a call could not certify its result
/// ([`Unproven`](Self::Unproven), [`VerificationFailed`](Self::VerificationFailed),
/// [`UnprovenSpectrum`](Self::UnprovenSpectrum)). Every other mistake (a buffer of the wrong
/// length, operands a plan does not take, spectra of different plans) is the caller's and panics.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FftError {
    /// A request for `coefficients` coefficients needs a transform past the largest this crate
    /// plans. A transform has at most `2^36` points, a power-of-two part below `2^32`, and every
    /// buffer its plan asks for (tables, scratch, a spectrum) within `isize::MAX` bytes. Every
    /// plan constructor, `table_len` and `cyclic_len` returns this rather than a size it cannot
    /// build tables for. A `Product` is `TooLarge` when no such transform within its linear buffer
    /// bounds ([`TABLE_SLOPE`](crate::Product::TABLE_SLOPE),
    /// [`SCRATCH_SLOPE`](crate::Product::SCRATCH_SLOPE)) holds its limbs, and
    /// [`Imprecise`](Self::Imprecise) when one does but the arithmetic limit refuses it. A linear
    /// [`limb::SpectrumPlan`](crate::limb::SpectrumPlan) is also `TooLarge`, whatever its weight
    /// budget, when every such transform that holds its limbs needs tables or a spectrum past the
    /// plan's linear bounds ([`TABLE_SLOPE`](crate::limb::SpectrumPlan::TABLE_SLOPE),
    /// [`SPECTRUM_SLOPE`](crate::limb::SpectrumPlan::SPECTRUM_SLOPE); only far out, first at
    /// `15 * 2^30` limbs on 64-bit targets).
    ///
    /// `coefficients` counts what the request asks for, always in coefficients, saturating at
    /// `usize::MAX` where the count itself overflows: `a + b - 1` for [`Shape::Linear`], `len` for
    /// [`Shape::Span`], `n` for [`Shape::Cyclic`], `min` for `cyclic_len(min)`, for a
    /// `Product` of `len_a` and `len_b` limbs its `len_a + len_b - 1` product limbs, and for a
    /// `limb::SpectrumPlan` its limbs: `min_len` (`new`, `new_in`, `table_len`), `m` (`cyclic`,
    /// `cyclic_in`, `cyclic_table_len`) or `min` (`cyclic_len`).
    TooLarge { coefficients: usize },
    /// A cyclic convolution or spectrum of `n` points: not a supported transform size (`o * 2^k`
    /// with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`;
    /// [`Convolution::cyclic_len`](crate::Convolution::cyclic_len) and
    /// [`SpectrumPlan::cyclic_len`](crate::SpectrumPlan::cyclic_len) give the least that is).
    /// From [`limb::SpectrumPlan::cyclic_in`](crate::limb::SpectrumPlan::cyclic_in) (and `cyclic`,
    /// `cyclic_table_len`), `n` is the plan's `m` limbs, whose `2 m` points are not a size
    /// ([`limb::SpectrumPlan::cyclic_len`](crate::limb::SpectrumPlan::cyclic_len) gives the least
    /// `m` that is).
    NotASize { n: usize },
    /// A product of `len_a` and `len_b` limbs: past what `f64` 16-bit-digit transforms can safely
    /// carry without exceeding the `2^50` coefficient-magnitude limit (`min(len_a, len_b) > 262,143`
    /// or worst-case error past headroom). Multiply these with an NTT instead.
    ///
    /// From a [`limb::SpectrumPlan`](crate::limb::SpectrumPlan), `len_b` is not a length: the plan
    /// of `len_a` limbs (`min_len`, or `m` for a cyclic plan) has a weight budget `len_b` (its
    /// `terms`, saturated to `usize::MAX`) past what even a per-call check can reach on any
    /// transform it could take (`K^2 terms^2` reaches `2^80`).
    Imprecise { len_a: usize, len_b: usize },
    /// A product of `len_a` and `len_b` limbs past `Product`'s a-priori guarantee whose operands
    /// the formal per-call check could not prove exact under
    /// [`Verification::Exact`](crate::Verification::Exact). The output holds no product: its first
    /// `len_a + len_b - 1` limbs are untouched when the check fails before the transforms (from
    /// the digit norms) and unspecified when it fails after them (from the rounding distance).
    /// Multiply these operands with an NTT, or opt into probabilistic
    /// [`Verification`](crate::Verification).
    ///
    /// From a [`limb::SpectrumPlan`](crate::limb::SpectrumPlan) inversion (`invert`,
    /// `invert_band`, `invert_carried`), `len_a` and `len_b` are the operand lengths of the
    /// spectrum's heaviest term, and the cause is the spectrum's whole error bound: a sum of
    /// terms, a shifted term or large digits. The band asked for (`out`, or `lo`, `mid` and `hi`)
    /// is untouched when the bound alone refuses it, before any transform, and unspecified when
    /// the check fails after the backward transform.
    Unproven { len_a: usize, len_b: usize },
    /// A product of `len_a` and `len_b` limbs under a probabilistic
    /// [`Verification`](crate::Verification) tier whose FFT candidate failed verification (either
    /// a scaled coefficient exceeded the safe `2^50` carry limit or left a nonzero top carry, or a
    /// random prime residue check detected a mismatch). The first `len_a + len_b - 1` limbs of
    /// `out` are unspecified; limbs past them are untouched. Multiply these operands with an NTT.
    VerificationFailed { len_a: usize, len_b: usize },
    /// An exact spectrum inversion of `len` coefficients could not be proven exact: its error
    /// bound (with any measured rounding distance) reached 1, an integer value exceeded exact
    /// `f64` integer precision, or a non-integer, non-real (for `invert_i64`), or non-finite
    /// operand/scale entered the spectrum. The output holds no verified result: it is untouched
    /// when the inversion is refused before the backward FFT, and unspecified when the check fails
    /// after it.
    UnprovenSpectrum { len: usize },
}

impl core::fmt::Display for FftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FftError::TooLarge { coefficients } => write!(
                f,
                "{coefficients} coefficients need a transform past the largest planned (at most 2^36 points, a power-of-two part below 2^32, every buffer within `isize::MAX` bytes)"
            ),
            FftError::NotASize { n } => write!(
                f,
                "{n} points is not a supported transform size (`o * 2^k` with `o` in {{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}}; `Convolution::cyclic_len` or `SpectrumPlan::cyclic_len` gives the least that is)"
            ),
            FftError::Imprecise { len_a, len_b } => write!(
                f,
                "a product of {len_a} and {len_b} limbs is past what f64 transforms safely represent; use an NTT"
            ),
            FftError::Unproven { len_a, len_b } => write!(
                f,
                "a product of {len_a} and {len_b} limbs could not be proven exact for these operands; use an NTT"
            ),
            FftError::VerificationFailed { len_a, len_b } => write!(
                f,
                "a product of {len_a} and {len_b} limbs failed probabilistic verification; retry with an NTT"
            ),
            FftError::UnprovenSpectrum { len } => write!(
                f,
                "an exact spectrum inversion of {len} coefficients could not be proven exact: its error bound, plus the measured rounding distance where checked, reached 1, an integer value reached 2^53, or a non-integer, non-real or non-finite value entered (an NTT helps only with exact integer inputs)"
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// Linear convolution/spectrum of sequences of `a` and `b` points: `a + b - 1` coefficients
    /// (none where either is empty), coefficient `k` = sum of `x[i] * y[j]` over `i + j = k`.
    Linear { a: usize, b: usize },
    /// Linear spectrum/convolution spanning `len` coefficients (0 when `len == 0`), for batches of
    /// shifted/scaled sums, chained products, or middle products. An alias of
    /// `Linear { a: len, b: 1 }`: it plans, takes and produces exactly what that shape does.
    Span { len: usize },
    /// Cyclic convolution/spectrum mod `z^n - 1` of sequences of at most `n` points: `n`
    /// coefficients, coefficient `k` = sum of `x[i] * y[j]` over `i + j = k (mod n)`. `n` must be
    /// a supported transform size (`o * 2^k` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`;
    /// [`Convolution::cyclic_len`](crate::Convolution::cyclic_len) and
    /// [`SpectrumPlan::cyclic_len`](crate::SpectrumPlan::cyclic_len) give the least at or above a
    /// length).
    Cyclic { n: usize },
}

// Validate `shape` and return `(transform_size, output_len)` (both `0` for an empty linear shape).
// The one gate every complex plan and `table_len` passes: past it, every buffer size is in range.
pub(crate) fn plan_shape(shape: Shape) -> Result<(usize, usize), FftError> {
    let len = match shape {
        Shape::Linear { a, b } if a == 0 || b == 0 => 0,
        Shape::Linear { a, b } => (a - 1).checked_add(b).ok_or(FftError::TooLarge { coefficients: usize::MAX })?,
        Shape::Span { len } => len,
        Shape::Cyclic { n } => {
            return match size_parts(n) {
                None => Err(FftError::NotASize { n }),
                Some((_, twos)) if fits(n, twos) => Ok((n, n)),
                Some(_) => Err(FftError::TooLarge { coefficients: n }),
            };
        }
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
/// when `min == 0`) that this crate plans: at most `2^36` points, `k < 32`, and every buffer of a
/// complex plan of that size within `isize::MAX` bytes. `None` when there is none.
pub const fn find_fft_size(min: usize) -> Option<usize> {
    let target = if min == 0 { 1 } else { min };
    let mut best = usize::MAX;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        // A larger size of the same odd part has more twos and more points: only the least can fit.
        if let Some((size, twos)) = next_part_size(target, FFT_ODD_PARTS[part]) {
            if size < best && fits(size, twos as usize) {
                best = size;
            }
        }
        part += 1;
    }
    if best == usize::MAX { None } else { Some(best) }
}

/// The least 16-bit digit transform size `4 * o * 2^a >= min_digits` (so its half-length packed
/// complex transform `m = N / 2 = 2 * o * 2^a` is always even) that this crate plans: `m` within
/// [`find_fft_size`]'s limits and `Product`'s tables and scratch within `isize::MAX` bytes. `None`
/// when there is none.
pub const fn find_product_digits(min_digits: usize) -> Option<usize> {
    let target = if min_digits == 0 { 1 } else { min_digits.div_ceil(4) };
    let mut best = usize::MAX;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        if let Some((size, _)) = next_part_size(target, FFT_ODD_PARTS[part]) {
            if let Some(digits) = size.checked_mul(4) {
                if digits < best && product_words(digits).is_some() {
                    best = digits;
                }
            }
        }
        part += 1;
    }
    if best == usize::MAX { None } else { Some(best) }
}

// Recombine root count for packed complex length `m = 2 * o * 2^a`: `core / 2` if pow2, else `core`.
pub(crate) const fn recombine_tw_len(m: usize) -> usize {
    let core = 1usize << m.trailing_zeros();
    if m == core { core / 2 } else { core }
}

// Lent tables start every sub-table (each outer stage, the radix-2 top and the even core) on an
// `ALIGN`-byte boundary, past a start of their own that may take `ALIGN_POINTS` points to reach.
pub(crate) const FFT_TABLE_PAD: usize = ALIGN_POINTS * (MAX_STAGES + 3);

// The data buffers of a transform of at least `SKEW_FROM` points (`Product`'s operands, a spectrum,
// `Convolution`'s scratch) start `DATA_SKEW` bytes past their plan's tables mod `PAGE_BYTES`
// (`simd::skew_slice`), which takes a skip of up to `SKEW_POINTS` points or `SKEW_WORDS` words;
// smaller ones start on their first 64-byte boundary (`ALIGN_POINTS`, `ALIGN_WORDS`). From
// `SKEW_FROM` points (a 256-limb `Product`) the aliasing was measured (PERF2-H1) and the complex
// lines' slopes absorb the skip, so only `Product`'s scratch line grows; smaller transforms run a
// few short passes, and their buffers stay as small as before.
pub(crate) const SKEW_FROM: usize = 1024;
pub(crate) const SKEW_POINTS: usize = PAGE_BYTES / size_of::<Complex>() - 1;
pub(crate) const SKEW_WORDS: usize = PAGE_BYTES / size_of::<u64>() - 1;

// The points a data buffer of an `n`-point transform may skip to start where it should.
#[inline(always)]
pub(crate) const fn lead_points(n: usize) -> usize {
    if n >= SKEW_FROM { SKEW_POINTS } else { ALIGN_POINTS }
}

// Where a data buffer of an `n`-point transform on tables at `anchor` (`twiddles::table_anchor`)
// starts in `buf`: `DATA_SKEW` past them mod `PAGE_BYTES` from `SKEW_FROM` points, else on `buf`'s
// first 64-byte boundary. It skips at most `lead_points(n)` points (or the lead words of
// `product_scratch_words`), so a buffer of the length the plan asks for always holds the data.
#[inline(always)]
pub(crate) fn place_data<T>(buf: &mut [T], n: usize, anchor: usize) -> &mut [T] {
    if n >= SKEW_FROM { skew_slice(buf, anchor) } else { align_slice(buf) }
}

// `count` if it computed without overflow and is at most `most` (`MAX_POINTS` or `MAX_WORDS`).
const fn within(count: Option<usize>, most: usize) -> Option<usize> {
    match count {
        Some(count) if count <= most => Some(count),
        _ => None,
    }
}

// `Complex` points of lent twiddle tables for an `n`-point transform: its `n - 1` roots, aligned.
const fn fft_table_points_within(n: usize) -> Option<usize> {
    if n <= 1 { Some(0) } else { within((n - 1).checked_add(FFT_TABLE_PAD), MAX_POINTS) }
}

// `Complex` points of `Convolution` scratch (two operands) and of one spectrum, placed.
const fn complex_scratch_points_within(n: usize) -> Option<usize> {
    if n == 0 {
        return Some(0);
    }
    match n.checked_mul(2) {
        Some(two_n) => within(two_n.checked_add(lead_points(n)), MAX_POINTS),
        None => None,
    }
}
const fn spectrum_points_within(n: usize) -> Option<usize> {
    if n == 0 { Some(0) } else { within(n.checked_add(lead_points(n)), MAX_POINTS) }
}

// The counts for a size that passed `plan_shape` / `find_fft_size` (`fits`), so always in range:
// past that gate they cannot overflow, and they panic rather than saturate if ever asked otherwise.
pub(crate) const fn fft_table_points(n: usize) -> usize {
    match fft_table_points_within(n) {
        Some(points) => points,
        None => panic!("no transform's tables have that many points"),
    }
}
pub(crate) const fn complex_scratch_points(n: usize) -> usize {
    match complex_scratch_points_within(n) {
        Some(points) => points,
        None => panic!("no convolution's scratch has that many points"),
    }
}
pub(crate) const fn spectrum_points(n: usize) -> usize {
    match spectrum_points_within(n) {
        Some(points) => points,
        None => panic!("no spectrum has that many points"),
    }
}

// `u64` words of `Product`'s lent tables and scratch for `digits = 2 * m` 16-bit digits, or `None`
// unless `m` `fits` and both buffers fit in `isize::MAX` bytes. `m` must be a supported transform
// size (every caller's candidates come from `next_part_size` or a plan; checked in debug builds).
// Tables: complex tables for `m` points, then the recombine roots on a boundary of their own, all
// from an aligned start. Scratch: both operands' `digits` real digits, placed.
#[inline(always)]
const fn product_words(digits: usize) -> Option<(usize, usize)> {
    if digits == 0 {
        return Some((0, 0));
    }
    let m = digits / 2;
    if !digits.is_multiple_of(2) || !fits(m, m.trailing_zeros() as usize) {
        return None;
    }
    debug_assert!(size_parts(m).is_some(), "not a packed transform size");
    // `fits` holds `2 m + SKEW_POINTS <= MAX_POINTS`, so the table count cannot overflow: it is
    // under `3 * MAX_POINTS + ALIGN_WORDS` (`recombine_tw_len(m) <= m / 2`).
    let tables = 2 * (fft_table_points(m) + ALIGN_POINTS + recombine_tw_len(m)) + ALIGN_WORDS;
    match product_scratch_words(digits) {
        Some(scratch) if tables <= MAX_WORDS => Some((tables, scratch)),
        _ => None,
    }
}
// The table words, and the one check of every `Product` limit: a `digits` it returns `Some` for
// plans (its scratch fits too). `find_product_plan_for` and `find_product_digits` ask it.
pub(crate) const fn product_table_words(digits: usize) -> Option<usize> {
    match product_words(digits) {
        Some((tables, _)) => Some(tables),
        None => None,
    }
}
// The scratch words alone, for a `digits` that passed `product_table_words` (every plan's did): a
// count with overflow and `isize::MAX`-byte checks, not the plan's limits, so `scratch_len` (and
// the length assert on every `mul`/`sqr`) stays a multiply, a compare and an add. The operands'
// `digits` points start as any data buffer of an `m = digits / 2`-point transform does.
pub(crate) const fn product_scratch_words(digits: usize) -> Option<usize> {
    if digits == 0 {
        return Some(0);
    }
    let lead = if digits / 2 >= SKEW_FROM { SKEW_WORDS } else { ALIGN_WORDS };
    match digits.checked_mul(2) {
        Some(words) => within(words.checked_add(lead), MAX_WORDS),
        None => None,
    }
}
// The scratch words the plan search holds within `PRODUCT_DIGIT_LINE`: the operands' digits and a
// 64-byte boundary's skip, without the skew's (`product_scratch_words` less at most
// `SKEW_WORDS - ALIGN_WORDS`), so that the skew moves no plan.
pub(crate) const fn product_digit_words(digits: usize) -> Option<usize> {
    if digits == 0 {
        return Some(0);
    }
    match digits.checked_mul(2) {
        Some(words) => within(words.checked_add(ALIGN_WORDS), MAX_WORDS),
        None => None,
    }
}

// Compile-time proved linear buffer bounds `(slope_in_L, extra)`.
pub(crate) const COMPLEX_TABLE_LINE: (usize, usize) = (2, FFT_TABLE_PAD);
pub(crate) const COMPLEX_SCRATCH_LINE: (usize, usize) = (3, ALIGN_POINTS);
pub(crate) const COMPLEX_SPECTRUM_LINE: (usize, usize) = (2, 1 + ALIGN_POINTS);

pub(crate) const PRODUCT_TABLE_LINE: (usize, usize) = (7, ALIGN_WORDS + 2 * (FFT_TABLE_PAD + ALIGN_POINTS));
// Every `Product` plan and limb spectrum plan takes a size whose `product_digit_words` are within
// `PRODUCT_DIGIT_LINE` of its limbs (`bound.rs`'s plan search), so its scratch is within
// `PRODUCT_SCRATCH_LINE`: the same slope, and room for the skew's further skip.
pub(crate) const PRODUCT_DIGIT_LINE: (usize, usize) = (10, ALIGN_WORDS);
pub(crate) const PRODUCT_SCRATCH_LINE: (usize, usize) = (PRODUCT_DIGIT_LINE.0, PRODUCT_DIGIT_LINE.1 + SKEW_WORDS - ALIGN_WORDS);

// No `Product` of more than `PRODUCT_REACH` limbs in all is ever planned: even the most lopsided
// pair of them (one limb by the rest) is past the checked bound of every transform that holds them
// (proved below). Past it the coarser sizes left under `MAX_TWOS` can break `PRODUCT_*_LINE`, so
// the lines are proved only up to it. Limb plans with a light weight budget are made past it:
// `find_product_plan_for` keeps them within `PRODUCT_*_LINE` by taking only sizes within the lines
// (`within_lines`), and a linear limb plan none of whose sizes is within them is `TooLarge`.
const PRODUCT_REACH: usize = 1 << 27;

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
    if l >= 2 && l <= PRODUCT_REACH {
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
    // `fits`: every buffer of a complex plan of `MAX_FIT_POINTS` points (and so of fewer) fits in
    // `isize::MAX` bytes, and past it the oracle or the scratch ends.
    assert!(MAX_FIT_POINTS as u64 <= ORACLE_MAX_SIZE);
    assert!(fft_table_points_within(MAX_FIT_POINTS).is_some());
    assert!(complex_scratch_points_within(MAX_FIT_POINTS).is_some());
    assert!(spectrum_points_within(MAX_FIT_POINTS).is_some());
    assert!(MAX_FIT_POINTS as u64 == ORACLE_MAX_SIZE || complex_scratch_points_within(MAX_FIT_POINTS + 1).is_none());
    assert!(check_bounds_at(0) && check_bounds_at(1) && check_bounds_at(2));
    // The skew's skip is at least the alignment's, and the scratch line is the digit line plus the
    // difference (checked for every size below).
    assert!(SKEW_POINTS >= ALIGN_POINTS && SKEW_WORDS >= ALIGN_WORDS);
    assert!(PRODUCT_SCRATCH_LINE.0 == PRODUCT_DIGIT_LINE.0);
    assert!(PRODUCT_SCRATCH_LINE.1 - PRODUCT_DIGIT_LINE.1 == SKEW_WORDS - ALIGN_WORDS);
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
            // A transform holding more than `PRODUCT_REACH` limbs cannot prove the cheapest pair.
            if let Some(digits) = size.checked_mul(4) {
                // Its scratch is its digit words plus at most the skew's further skip.
                if let (Some(scratch), Some(words)) = (product_scratch_words(digits), product_digit_words(digits)) {
                    assert!(scratch - words <= SKEW_WORDS - ALIGN_WORDS, "scratch past the digit words");
                }
                if size > PRODUCT_REACH {
                    assert!(norm_product(1, PRODUCT_REACH) > max_checked_norm_product(digits), "product past reach");
                }
            }
            twos += 1;
        }
        part += 1;
    }
};
