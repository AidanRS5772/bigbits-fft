//! Complex linear and cyclic convolutions over `Complex` sequences.

use super::simd::{align_points, by_arch, cmul, csqr, Complex, Lanes};
use super::size::{
    complex_scratch_points, fft_table_points, find_fft_size, size_parts, FftError, COMPLEX_SCRATCH_LINE, COMPLEX_TABLE_LINE,
};
use super::transform::transform;
use super::twiddles::{with_tables, FftBackward, FftForward, FftTwiddles, SliceFftTwiddles};
use super::Tuning;

// Pointwise `a[i] *= b[i]` (`!SQR`) or `a[i] = a[i]^2` (`SQR`), optionally `* scale` (`SCALE`).
#[inline(always)]
unsafe fn pointwise_on<V: Lanes, const SCALE: bool, const SQR: bool>(a: &mut [Complex], b: &[Complex], scale: f64) {
    let len = a.len();
    debug_assert!(SQR || b.len() >= len);
    let whole = len - len % V::N;
    let (ap, bp) = (a.as_mut_ptr(), b.as_ptr());
    let sv = V::splat(scale);
    let mut i = 0;
    while i < whole {
        let x = V::load_complex(ap.add(i));
        let p = if SQR { csqr(x) } else { cmul(x, V::load_complex(bp.add(i))) };
        let (re, im) = if SCALE { (p.0.vmul(sv), p.1.vmul(sv)) } else { p };
        V::store_complex(ap.add(i), re, im);
        i += V::N;
    }
    while i < len {
        let x = *ap.add(i);
        let p = if SQR { x * x } else { x * *bp.add(i) };
        *ap.add(i) = if SCALE { p.scale(scale) } else { p };
        i += 1;
    }
}

by_arch!(pub(crate) fn pointwise_run<const SCALE: bool, const SQR: bool>(a: &mut [Complex], b: &[Complex], scale: f64) => pointwise_on);

// Load `src` into `dst`, zero-padding the tail.
#[inline(always)]
pub(crate) fn load_complex_padded(src: &[Complex], dst: &mut [Complex]) {
    debug_assert!(src.len() <= dst.len());
    dst[..src.len()].copy_from_slice(src);
    dst[src.len()..].fill(Complex::ZERO);
}

/// Low-level cyclic complex convolution of `a` and `b` at `res.len()` points (for `dev`).
pub fn fft_convolution(
    a: &[Complex],
    b: &[Complex],
    res: &mut [Complex],
    tw: &impl FftTwiddles,
    scratch: &mut [Complex],
    tuning: &Tuning,
) {
    convolve_raw(a, Some(b), res, tw, scratch, tuning);
}

/// Low-level cyclic complex self-convolution (square) of `a` at `res.len()` points (for `dev`).
pub fn fft_sqr_convolution(a: &[Complex], res: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning) {
    convolve_raw(a, None, res, tw, &mut [], tuning);
}

fn convolve_raw(
    a: &[Complex],
    b: Option<&[Complex]>,
    res: &mut [Complex],
    tw: &impl FftTwiddles,
    scratch: &mut [Complex],
    tuning: &Tuning,
) {
    let n = res.len();
    if n == 0 {
        return;
    }
    load_complex_padded(a, res);
    transform::<FftForward>(res, tw, tuning);
    match b {
        Some(b) => {
            debug_assert!(scratch.len() >= n);
            let s = &mut scratch[..n];
            load_complex_padded(b, s);
            transform::<FftForward>(s, tw, tuning);
            pointwise_run::<true, false>(res, s, 1.0 / n as f64);
        }
        None => pointwise_run::<true, true>(res, &[], 1.0 / n as f64),
    }
    transform::<FftBackward>(res, tw, tuning);
}

/// What a complex convolution is of, and so how many coefficients it produces.
///
/// ```
/// use bigbits_fft::{Convolution, Shape, Tuning};
///
/// let t = Tuning::default();
/// assert_eq!(Convolution::new(Shape::Linear { a: 5, b: 3 }, &t)?.len(), 7);
/// assert_eq!(Convolution::new(Shape::Linear { a: 0, b: 3 }, &t)?.len(), 0);
/// assert_eq!(Convolution::new(Shape::Cyclic { n: 12 }, &t)?.len(), 12);
/// # Ok::<(), bigbits_fft::FftError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Linear convolution of sequences of `a` and `b` points: `a + b - 1` coefficients (none where
    /// either is empty), coefficient `k` = sum of `x[i] * y[j]` over `i + j = k`.
    Linear { a: usize, b: usize },
    /// Cyclic convolution mod `z^n - 1` of sequences of at most `n` points: `n` coefficients,
    /// coefficient `k` = sum of `x[i] * y[j]` over `i + j = k (mod n)`. `n` must be a supported
    /// transform size (`o * 2^k` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`; [`Convolution::cyclic_len`] gives
    /// the least at or above a length).
    Cyclic { n: usize },
}

/// A linear or cyclic convolution of two [`Complex`] sequences (or of one with itself) via
/// double-precision FFTs.
///
/// ```
/// use bigbits_fft::{Complex, Convolution, Shape, Tuning};
///
/// let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0), Complex::new(3.0, 0.0)];
/// let y = [Complex::new(4.0, 0.0), Complex::new(5.0, 0.0)];
/// let conv = Convolution::new(Shape::Linear { a: x.len(), b: y.len() }, &Tuning::default())?;
/// let mut out = vec![Complex::ZERO; conv.len()];
/// let mut scratch = vec![Complex::ZERO; conv.scratch_len()];
/// conv.mul(&x, &y, &mut out, &mut scratch);
/// let expected = [4.0, 13.0, 22.0, 15.0];
/// for (got, want) in out.iter().zip(expected) {
///     assert!((got.re - want).abs() < 1e-12 && got.im.abs() < 1e-12);
/// }
/// # Ok::<(), bigbits_fft::FftError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Convolution<'t> {
    shape: Shape,
    // Transform length `n`, or `0` for an empty linear shape.
    size: usize,
    len: usize,
    lent: Option<SliceFftTwiddles<'t>>,
    tuning: Tuning,
}

fn plan_shape(shape: Shape) -> Result<(usize, usize), FftError> {
    match shape {
        Shape::Linear { a, b } => {
            if a == 0 || b == 0 {
                return Ok((0, 0));
            }
            let len = a.checked_add(b).map(|s| s - 1).ok_or(FftError::TooLarge { len: usize::MAX })?;
            let size = find_fft_size(len).ok_or(FftError::TooLarge { len })?;
            Ok((size, len))
        }
        Shape::Cyclic { n } => {
            if size_parts(n).is_some() { Ok((n, n)) } else { Err(FftError::NotASize { n }) }
        }
    }
}

impl Convolution<'static> {
    /// Plan a convolution on the process's cached twiddle tables (`std` feature; without `std`, use
    /// [`Convolution::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(shape: Shape, tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        Ok(Convolution { shape, size, len, lent: None, tuning: *tuning })
    }

    /// The `Complex` entries of twiddle tables [`new_in`](Convolution::new_in) requires for `shape`:
    /// `n - 1` roots for a transform of `n` points, and a few to start each table on a 64-byte
    /// boundary.
    pub fn table_len(shape: Shape) -> Result<usize, FftError> {
        Ok(fft_table_points(plan_shape(shape)?.0))
    }

    /// The least supported cyclic length `n >= min` (`o * 2^k` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`).
    pub fn cyclic_len(min: usize) -> Result<usize, FftError> {
        find_fft_size(min).ok_or(FftError::TooLarge { len: min })
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on [`table_len`](Self::table_len):
    /// `TABLE_SLOPE * N + TABLE_EXTRA` `Complex` entries hold tables for operands of at most `N`
    /// points each (or `2 N` cyclic points). The slope is even: `TABLE_SLOPE * L / 2 + TABLE_EXTRA`
    /// for `L = a + b` (linear) or `L = n` (cyclic). Proved at compile time.
    pub const TABLE_SLOPE: usize = 2 * COMPLEX_TABLE_LINE.0;
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = COMPLEX_TABLE_LINE.1;

    /// With [`SCRATCH_EXTRA`](Self::SCRATCH_EXTRA), the linear upper bound on [`scratch_len`](Self::scratch_len):
    /// `SCRATCH_SLOPE * N + SCRATCH_EXTRA` `Complex` entries hold scratch for operands of at most
    /// `N` points each (or `2 N` cyclic points). Proved at compile time.
    pub const SCRATCH_SLOPE: usize = 2 * COMPLEX_SCRATCH_LINE.0;
    /// See [`SCRATCH_SLOPE`](Self::SCRATCH_SLOPE).
    pub const SCRATCH_EXTRA: usize = COMPLEX_SCRATCH_LINE.1;
}

impl<'t> Convolution<'t> {
    /// Plan a convolution with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](Convolution::table_len) `Complex` entries, which need not be zeroed). Never
    /// touches the process cache and allocates nothing. Panics if `tables` is too short.
    pub fn new_in(shape: Shape, tables: &'t mut [Complex], tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        let lent = (size > 0).then(|| SliceFftTwiddles::build(size, tables));
        Ok(Convolution { shape, size, len, lent, tuning: *tuning })
    }

    /// The shape this plan was built for.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Number of output coefficients produced (`a + b - 1` for linear, `n` for cyclic).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the plan produces no coefficients (an empty linear shape).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The `Complex` entries of scratch a call requires: `2 * n` where `n` is the transform size,
    /// and up to 3 to start them on a 64-byte boundary wherever `scratch` starts.
    pub fn scratch_len(&self) -> usize {
        complex_scratch_points(self.size)
    }

    /// Whether this plan convolves sequences of `x` and `y` points: for cyclic shapes, `x <= n && y <= n`;
    /// for linear shapes, empty sequences or any pair with `x + y - 1 <= self.len()`.
    pub fn takes(&self, x: usize, y: usize) -> bool {
        match self.shape {
            Shape::Linear { .. } => x == 0 || y == 0 || x.saturating_add(y) - 1 <= self.len,
            Shape::Cyclic { n } => x <= n && y <= n,
        }
    }

    /// Convolve `x` and `y` into `out` (length [`len`](Self::len)), using `scratch` (at least
    /// [`scratch_len`](Self::scratch_len); neither needs to be zeroed).
    pub fn mul(&self, x: &[Complex], y: &[Complex], out: &mut [Complex], scratch: &mut [Complex]) {
        assert!(self.takes(x.len(), y.len()), "a convolution of {:?} does not take sequences of {} and {}", self.shape, x.len(), y.len());
        self.run(x, Some(y), out, scratch);
    }

    /// Convolve `x` with itself into `out` (length [`len`](Self::len)), using `scratch` (at least
    /// [`scratch_len`](Self::scratch_len); a square touches only the transform size of it).
    pub fn sqr(&self, x: &[Complex], out: &mut [Complex], scratch: &mut [Complex]) {
        assert!(self.takes(x.len(), x.len()), "a convolution of {:?} does not take a square of {}", self.shape, x.len());
        self.run(x, None, out, scratch);
    }

    fn run(&self, x: &[Complex], y: Option<&[Complex]>, out: &mut [Complex], scratch: &mut [Complex]) {
        assert!(out.len() == self.len, "a convolution of {} coefficients was given {} to write", self.len, out.len());
        assert!(scratch.len() >= self.scratch_len(), "a convolution takes {} scratch points and was given {}", self.scratch_len(), scratch.len());
        if self.size == 0 {
            return;
        }
        if x.is_empty() || y.is_some_and(|y| y.is_empty()) {
            out.fill(Complex::ZERO);
            return;
        }
        let n = self.size;
        let scratch = align_points(scratch);
        with_tables!(self.lent, n, |tw| {
            if self.len == n {
                convolve_raw(x, y, out, tw, &mut scratch[..n], &self.tuning);
            } else {
                let (buf_a, rest) = scratch.split_at_mut(n);
                convolve_raw(x, y, buf_a, tw, &mut rest[..n], &self.tuning);
                out.copy_from_slice(&buf_a[..self.len]);
            }
        });
    }
}
