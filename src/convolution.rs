//! Complex linear and cyclic convolutions over `Complex` sequences.

use super::par::{self, PAR_SLAB_ALIGN};
use super::simd::{by_arch, cmul, csqr, Complex, Lanes};
use super::size::{
    complex_scratch_points, fft_table_points, find_fft_size, place_data, plan_shape, FftError, Shape, COMPLEX_SCRATCH_LINE,
    COMPLEX_TABLE_LINE,
};
use super::transform::{core_2_forward_oop_par, core_2_par, pow2_zp_cutoff, transform_par, transform_with_tables_par, StageTables};
use super::twiddles::{table_anchor, with_tables, FftBackward, FftForward, FftTwiddles, SliceFftTwiddles};
use super::Tuning;

// Pointwise `a[i] = (a[i] * b[i]) * scale` (`!SQR`) or `a[i] = a[i]^2 * scale` (`SQR`).
#[inline(always)]
unsafe fn pointwise_on<V: Lanes, const SQR: bool>(a: &mut [Complex], b: &[Complex], scale: f64) {
    let len = a.len();
    debug_assert!(SQR || b.len() >= len);
    let whole = len - len % V::N;
    let (ap, bp) = (a.as_mut_ptr(), b.as_ptr());
    let sv = V::splat(scale);
    let mut i = if !SQR && V::cmul_scale_fast(ap, bp, whole, scale) { whole } else { 0 };
    while i < whole {
        let x = V::load_complex(ap.add(i));
        let p = if SQR { csqr(x) } else { cmul(x, V::load_complex(bp.add(i))) };
        V::store_complex(ap.add(i), p.0.vmul(sv), p.1.vmul(sv));
        i += V::N;
    }
    while i < len {
        let x = *ap.add(i);
        let p = if SQR {
            let (re, im) = csqr::<f64>((x.re, x.im));
            Complex { re, im }
        } else {
            x * *bp.add(i)
        };
        *ap.add(i) = p.scale(scale);
        i += 1;
    }
}

by_arch!(fn pointwise_run<const SQR: bool>(a: &mut [Complex], b: &[Complex], scale: f64) => pointwise_on);

fn pointwise_run_par<const SQR: bool>(a: &mut [Complex], b: &[Complex], scale: f64, tuning: &Tuning, budget: usize) {
    let workers = par::linear_workers(a.len(), budget, tuning);
    par::for_each_slab_mut(a, PAR_SLAB_ALIGN, workers, |start, a_sub| {
        let b_sub = if SQR { &[] } else { &b[start..start + a_sub.len()] };
        pointwise_run::<SQR>(a_sub, b_sub, scale);
    });
}

// Copy `src` into `dst` and zero `dst[src.len()..zero_to]` (the points a zero-padded forward
// transform still reads; it reads none at or past its cutoff).
fn load_complex_padded_par(src: &[Complex], dst: &mut [Complex], zero_to: usize, tuning: &Tuning, budget: usize) {
    debug_assert!(src.len() <= zero_to && zero_to <= dst.len());
    let workers = par::linear_workers(zero_to, budget, tuning);
    let src_len = src.len();
    par::for_each_slab_mut(&mut dst[..zero_to], PAR_SLAB_ALIGN, workers, |start, out| {
        let copy_end = (start + out.len()).min(src_len);
        if start < copy_end {
            let n_copy = copy_end - start;
            out[..n_copy].copy_from_slice(&src[start..copy_end]);
            out[n_copy..].fill(Complex::ZERO);
        } else {
            out.fill(Complex::ZERO);
        }
    });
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
    convolve_raw_into(a, Some(b), res, tw, scratch, None, tuning);
}

/// Low-level cyclic complex self-convolution (square) of `a` at `res.len()` points (for `dev`).
pub fn fft_sqr_convolution(a: &[Complex], res: &mut [Complex], tw: &impl FftTwiddles, tuning: &Tuning) {
    convolve_raw_into(a, None, res, tw, &mut [], None, tuning);
}

fn copy_complex_par(src: &[Complex], dst: &mut [Complex], tuning: &Tuning, budget: usize) {
    debug_assert_eq!(src.len(), dst.len());
    let workers = par::linear_workers(src.len(), budget, tuning);
    par::for_each_slab_mut(dst, PAR_SLAB_ALIGN, workers, |start, out| {
        out.copy_from_slice(&src[start..start + out.len()]);
    });
}

// Cyclic convolution at `res.len()` points. An operand no longer than the forward transform's
// zero-padding cutoff runs the zero-padded top pass (as `Product` and `SpectrumPlan` do), so only
// `cutoff` points are loaded or zeroed and the top pass reads none of the known zeros past them.
// On power-of-two parallel transforms whose operand matches `n` or `cutoff`, Stage 0 reads directly
// from `src` into `dst` (skipping `load_complex_padded_par`'s full-buffer copy and barrier).
// When `linear_out` is `Some(dst)`, copies `&res[..dst.len()]` into `dst` inside the same `par::enter`.
fn convolve_raw_into(
    a: &[Complex],
    b: Option<&[Complex]>,
    res: &mut [Complex],
    tw: &impl FftTwiddles,
    scratch: &mut [Complex],
    linear_out: Option<&mut [Complex]>,
    tuning: &Tuning,
) {
    let n = res.len();
    if n == 0 {
        return;
    }
    let budget = par::effective_threads(tuning);
    // A transform of one point is the identity (`pow2_zp_cutoff(1) == 0`), and its `tw` need hold
    // no tables.
    let pow2 = n.is_power_of_two();
    let cutoff = if pow2 { pow2_zp_cutoff(n) } else { StageTables::of(n, tw).zp_cutoff() };
    // Each branch passes `zp` as a constant: one transform call taking it at run time inlines a
    // single network with both top passes behind the flag, and that measured 7% slower on cyclic
    // 1024-point convolutions (NEON). Branching on `pow2`, not on an `Option` of the stage tables
    // `cutoff` read, measured 6% faster on linear 1024-point ones, so the non-power-of-two
    // zero-padded path fetches its tables again.
    let forward = |src: &[Complex], dst: &mut [Complex], sub_budget: usize| {
        if cutoff > 0 && src.len() <= cutoff {
            if pow2 {
                if core_2_forward_oop_par(src, dst, tw.top_rad2(), tw.core_even(), tuning, true, sub_budget) {
                    return;
                }
                load_complex_padded_par(src, dst, cutoff, tuning, sub_budget);
                core_2_par::<FftForward>(dst, tw.top_rad2(), tw.core_even(), tuning, true, sub_budget);
            } else {
                load_complex_padded_par(src, dst, cutoff, tuning, sub_budget);
                transform_with_tables_par::<FftForward>(dst, &StageTables::of(n, tw), tuning, true, sub_budget);
            }
        } else {
            if pow2 && core_2_forward_oop_par(src, dst, tw.top_rad2(), tw.core_even(), tuning, false, sub_budget) {
                return;
            }
            load_complex_padded_par(src, dst, n, tuning, sub_budget);
            transform_par::<FftForward>(dst, tw, tuning, sub_budget);
        }
    };
    let want_enter = budget >= 2
        && ((b.is_some() && par::may_pair(n, budget, tuning))
            || par::fft_workers_for(n, budget, tuning, true) >= 2
            || par::linear_workers(n, budget, tuning) >= 2);
    let active_budget = if want_enter { budget } else { 1 };
    par::enter(want_enter, || {
        match b {
            Some(b) => {
                debug_assert!(scratch.len() >= n);
                let s = &mut scratch[..n];
                if active_budget >= 2 && par::may_pair(n, active_budget, tuning) {
                    let (ta, tb) = (active_budget / 2, active_budget - active_budget / 2);
                    par::join(true, || forward(a, res, ta), || forward(b, s, tb));
                } else {
                    forward(a, res, active_budget);
                    forward(b, s, active_budget);
                }
                pointwise_run_par::<false>(res, s, 1.0 / n as f64, tuning, active_budget);
            }
            None => {
                forward(a, res, active_budget);
                pointwise_run_par::<true>(res, &[], 1.0 / n as f64, tuning, active_budget);
            }
        }
        transform_par::<FftBackward>(res, tw, tuning, active_budget);
        if let Some(out) = linear_out {
            copy_complex_par(&res[..out.len()], out, tuning, active_budget);
        }
    });
}

/// A linear or cyclic convolution of two [`Complex`] sequences (or of one with itself) via
/// double-precision FFTs.
///
/// The [`Shape`] picks the kind: [`Shape::Linear`] (`a + b - 1` coefficients), [`Shape::Span`]
/// (`len` coefficients; an alias of `Linear { a: len, b: 1 }`, planned and run the same way), or
/// [`Shape::Cyclic`] (`n` coefficients, wrapping modulo `n`).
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
    // Transform length `n`, or `0` for an empty linear or span shape.
    size: usize,
    len: usize,
    lent: Option<SliceFftTwiddles<'t>>,
    tuning: Tuning,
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
        find_fft_size(min).ok_or(FftError::TooLarge { coefficients: min })
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on [`table_len`](Self::table_len):
    /// `TABLE_SLOPE * N + TABLE_EXTRA` `Complex` entries hold tables for operands of at most `N`
    /// points each (or `2 N` cyclic points). The slope is even: `TABLE_SLOPE * L / 2 + TABLE_EXTRA`
    /// for `L = a + b` (linear; `L = len + 1` for `Span { len }`, its alias `Linear { a: len, b: 1 }`)
    /// or `L = n` (cyclic). Proved at compile time.
    pub const TABLE_SLOPE: usize = 2 * COMPLEX_TABLE_LINE.0;
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = COMPLEX_TABLE_LINE.1;

    /// With [`SCRATCH_EXTRA`](Self::SCRATCH_EXTRA), the linear upper bound on [`scratch_len`](Self::scratch_len):
    /// `SCRATCH_SLOPE * N + SCRATCH_EXTRA` `Complex` entries hold scratch for operands of at most
    /// `N` points each (or `2 N` cyclic points; `Span { len }` counts as `Linear { a: len, b: 1 }`).
    /// Proved at compile time.
    pub const SCRATCH_SLOPE: usize = 2 * COMPLEX_SCRATCH_LINE.0;
    /// See [`SCRATCH_SLOPE`](Self::SCRATCH_SLOPE).
    pub const SCRATCH_EXTRA: usize = COMPLEX_SCRATCH_LINE.1;
}

impl<'t> Convolution<'t> {
    /// Plan a convolution with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](Convolution::table_len) `Complex` entries, which need not be zeroed). Never
    /// touches the process cache and allocates nothing. See [`Complex`] on lending `u64` words.
    ///
    /// # Panics
    ///
    /// If `shape` plans and `tables` is shorter than its [`table_len`](Convolution::table_len).
    pub fn new_in(shape: Shape, tables: &'t mut [Complex], tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        let lent = (size > 0).then(|| SliceFftTwiddles::build(size, tables));
        Ok(Convolution { shape, size, len, lent, tuning: *tuning })
    }

    /// The shape this plan was built for.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Number of output coefficients produced (`a + b - 1` for `Linear { a, b }`, `len` for
    /// `Span { len }`, `n` for `Cyclic { n }`).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the plan produces no coefficients (a `Linear` shape with an empty side, or
    /// `Span { len: 0 }`).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The `Complex` entries of scratch a call requires: `2 * n` where `n` is the transform size,
    /// and room to start them on a 64-byte boundary wherever `scratch` starts: up to 3, or from
    /// 1024 points up to 255, to start them half a 4 KiB page from the plan's tables (see
    /// [`Product::scratch_len`](crate::Product::scratch_len)). The start is chosen from where the
    /// scratch and the tables are, and the results never depend on it. A plan whose
    /// [`len`](Self::len) is its transform size (every cyclic one) transforms `x` in `out` itself,
    /// where it lies.
    pub fn scratch_len(&self) -> usize {
        complex_scratch_points(self.size)
    }

    // Where a call starts its work in `scratch` (`size::place_data`).
    #[inline(always)]
    pub(crate) fn place_scratch<'s>(&self, scratch: &'s mut [Complex]) -> &'s mut [Complex] {
        place_data(scratch, self.size, table_anchor(self.lent.as_ref()))
    }

    // The address of the `core_even` table this plan's transforms read: lent, or fetched from the cache.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn core_even_at(&self) -> usize {
        use super::twiddles::Tables;
        match &self.lent {
            Some(lent) => lent.core_even().as_ptr() as usize,
            None => super::twiddles::dyn_fft_table(self.size).core_even().as_ptr() as usize,
        }
    }

    /// Whether this plan convolves sequences of `x` and `y` points: for cyclic shapes, `x <= n && y <= n`;
    /// for linear and span shapes, empty sequences or any pair with `x + y - 1 <= self.len()`.
    pub fn takes(&self, x: usize, y: usize) -> bool {
        match self.shape {
            Shape::Linear { .. } | Shape::Span { .. } => x == 0 || y == 0 || x.saturating_add(y) - 1 <= self.len,
            Shape::Cyclic { n } => x <= n && y <= n,
        }
    }

    /// Convolve `x` and `y` into `out` (length [`len`](Self::len)), using `scratch` (at least
    /// [`scratch_len`](Self::scratch_len); neither needs to be zeroed). A linear or span plan given
    /// shorter sequences writes exact zeros to `out[x.len() + y.len() - 1..]` (all of `out` when
    /// either is empty).
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len(), y.len())`, `out` has exactly `len()` entries and
    /// `scratch` at least `scratch_len()`.
    pub fn mul(&self, x: &[Complex], y: &[Complex], out: &mut [Complex], scratch: &mut [Complex]) {
        assert!(self.takes(x.len(), y.len()), "a convolution of {:?} does not take sequences of {} and {}", self.shape, x.len(), y.len());
        self.run(x, Some(y), out, scratch);
    }

    /// Convolve `x` with itself into `out` (length [`len`](Self::len)), using `scratch`: it must
    /// hold at least [`scratch_len`](Self::scratch_len) entries, as for [`mul`](Self::mul), though a
    /// square uses at most the transform size of them (none when `len()` is the transform size), and
    /// neither needs to be zeroed. A linear or span plan writes exact zeros to
    /// `out[2 * x.len() - 1..]` (all of `out` when `x` is empty).
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len(), x.len())`, `out` has exactly `len()` entries and
    /// `scratch` at least `scratch_len()`.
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
        // The coefficients the convolution can make non-zero: all of a cyclic one, `x + y - 1` of a
        // linear one (`takes` holds them within `len`); the rest are written as exact zeros.
        let used = match self.shape {
            Shape::Cyclic { .. } => self.len,
            Shape::Linear { .. } | Shape::Span { .. } => x.len() + y.map_or(x.len(), <[Complex]>::len) - 1,
        };
        debug_assert!(used <= self.len && self.len <= n);
        let scratch = self.place_scratch(scratch);
        with_tables!(self.lent, n, |tw| {
            if self.len == n {
                convolve_raw_into(x, y, out, tw, &mut scratch[..n], None, &self.tuning);
            } else {
                let (buf_a, rest) = scratch.split_at_mut(n);
                convolve_raw_into(x, y, buf_a, tw, &mut rest[..n], Some(&mut out[..used]), &self.tuning);
            }
        });
        out[used..].fill(Complex::ZERO);
    }
}
