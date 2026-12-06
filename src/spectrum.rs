//! Reusable complex spectra for batches of products, linear combinations, and middle products:
//! each operand transformed once, operations accumulated in stages' order with dynamic error
//! tracking, and inverted once (approximately or with exact integer certification).

use super::bound::{transform_rhos, SpectrumError, NORM_BLOCK, U_F64};
use super::simd::{
    abs_f64, align_points, by_arch, cmul, cmul_conj, csqr, is_exact_int, root_dd, up_mul, up_sqrt, Complex, Dd, DdC,
    Lanes, MAX_LANES,
};
use super::size::{
    fft_table_points, find_fft_size, plan_shape, size_parts, spectrum_points, FftError, Shape, COMPLEX_SPECTRUM_LINE,
    COMPLEX_TABLE_LINE, FFT_ODD_PARTS,
};
use super::transform::{
    core_2, transform, transform_with_tables_fwd_zp, turned_bits, StageTables, BLOCK_RESIDUES, ODD_MAX,
};
use super::twiddles::{
    doubled_roots, round_products_on, with_tables, DdRoots, FftBackward, FftForward, SliceFftTwiddles, Tables,
    ANCHOR_BLOCK,
};
use super::Tuning;

/// Whether a term adds to or subtracts from a spectrum accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

/// Reusable complex spectra for batches of convolutions, shifted/scaled linear combinations,
/// cyclic spectra, and middle products.
///
/// Unified around [`Shape`]:
/// - [`Shape::Linear`] and [`Shape::Span`] plan linear (non-wrapping) spectra over `len`
///   coefficients (transforming at the least supported size `n >= len`).
/// - [`Shape::Cyclic`] plans cyclic spectra modulo `z^n - 1` at an exact supported size `n`.
///
/// Each spectrum lives in caller-lent [`SpectrumStorage`] of [`spectrum_len`](Self::spectrum_len)
/// `Complex` entries in stages' order (no reordering) and tracks a rigorous upper bound on its
/// floating-point error ([`Spectrum::error_bound`]). Integer-valued and Gaussian-integer spectra
/// can be inverted with an exactness proof via [`invert_exact`](Self::invert_exact),
/// [`invert_band_exact`](Self::invert_band_exact), [`invert_i64`](Self::invert_i64), and
/// [`invert_band_i64`](Self::invert_band_i64).
///
/// ```
/// use bigbits_fft::{Complex, Shape, Sign, SpectrumPlan, Tuning};
///
/// // (1 + 2z) * (3 + 4z) - 2 * z * (3 + 4z)^2
/// let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
/// let y = [Complex::new(3.0, 0.0), Complex::new(4.0, 0.0)];
/// let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &Tuning::default())?;
/// let mut store = vec![Complex::ZERO; 3 * plan.spectrum_len()];
/// let (xs, rest) = store.split_at_mut(plan.spectrum_len());
/// let (ys, acc) = rest.split_at_mut(plan.spectrum_len());
/// let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
/// let mut sum = plan.zeroed(acc);
/// sum.mul_add(&sx, &sy);
/// sum.sqr_add_shifted(&sy, 1, 2.0, Sign::Minus);
/// assert!(sum.error_bound() < 1e-12);
/// let mut out = [0i64; 4];
/// plan.invert_i64(sum, &mut out)?;
/// assert_eq!(out, [3, -8, -40, -32]);
/// # Ok::<(), bigbits_fft::FftError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SpectrumPlan<'t> {
    shape: Shape,
    // Transform length `n`, or `0` for an empty linear shape.
    size: usize,
    len: usize,
    lent: Option<SliceFftTwiddles<'t>>,
    tuning: Tuning,
}

impl SpectrumPlan<'static> {
    /// Plan spectra of `shape` on the process's cached twiddle tables (`std` feature; without
    /// `std`, use [`SpectrumPlan::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(shape: Shape, tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        Ok(SpectrumPlan { shape, size, len, lent: None, tuning: *tuning })
    }

    /// The `Complex` entries of twiddle tables [`new_in`](SpectrumPlan::new_in) requires for `shape`.
    pub fn table_len(shape: Shape) -> Result<usize, FftError> {
        Ok(fft_table_points(plan_shape(shape)?.0))
    }

    /// The least supported cyclic length `n >= min` (`o * 2^k` with `o` in
    /// `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`).
    pub fn cyclic_len(min: usize) -> Result<usize, FftError> {
        find_fft_size(min).ok_or(FftError::TooLarge { len: min })
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on [`table_len`](Self::table_len):
    /// `TABLE_SLOPE * N + TABLE_EXTRA` `Complex` entries hold tables for a plan of `2 N`
    /// coefficients (`TABLE_SLOPE * len / 2 + TABLE_EXTRA`). Proved at compile time.
    pub const TABLE_SLOPE: usize = 2 * COMPLEX_TABLE_LINE.0;
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = COMPLEX_TABLE_LINE.1;

    /// With [`SPECTRUM_EXTRA`](Self::SPECTRUM_EXTRA), the linear upper bound on
    /// [`spectrum_len`](Self::spectrum_len): `SPECTRUM_SLOPE * N + SPECTRUM_EXTRA` `Complex`
    /// entries hold one spectrum for a plan of `2 N` coefficients. Proved at compile time.
    pub const SPECTRUM_SLOPE: usize = 2 * COMPLEX_SPECTRUM_LINE.0;
    /// See [`SPECTRUM_SLOPE`](Self::SPECTRUM_SLOPE).
    pub const SPECTRUM_EXTRA: usize = COMPLEX_SPECTRUM_LINE.1;
}

impl<'t> SpectrumPlan<'t> {
    /// Plan spectra of `shape` with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](SpectrumPlan::table_len) `Complex` entries, which need not be zeroed). Never
    /// touches the process cache and allocates nothing. Panics if `tables` is too short.
    pub fn new_in(shape: Shape, tables: &'t mut [Complex], tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        let lent = (size > 0).then(|| SliceFftTwiddles::build(size, tables));
        Ok(SpectrumPlan { shape, size, len, lent, tuning: *tuning })
    }

    /// The shape this plan was built for.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// The coefficient span this plan produces (`a + b - 1` for linear, `len` for span, `n` for cyclic).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the plan produces no coefficients (an empty linear or span shape).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether this plan accepts an input sequence of `len` elements (`len <= self.len()`).
    pub fn takes(&self, len: usize) -> bool {
        len <= self.len
    }

    /// The `Complex` entries one spectrum occupies in storage: the internal transform size, and up
    /// to 3 to start it on a 64-byte boundary wherever the storage starts (0 for an empty plan).
    pub fn spectrum_len(&self) -> usize {
        spectrum_points(self.size)
    }

    /// Forward transform relative 2-norm error factor `rho_f` for this plan's transform size.
    pub fn forward_error_factor(&self) -> f64 {
        transform_rhos(self.size).0
    }

    /// Backward transform relative componentwise/1-norm error factor `rho_b` for this plan's size.
    pub fn backward_error_factor(&self) -> f64 {
        transform_rhos(self.size).1
    }

    #[inline(always)]
    fn is_cyclic(&self) -> bool {
        matches!(self.shape, Shape::Cyclic { .. })
    }

    /// An empty accumulator spectrum in `storage`: touches no memory until its first term.
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let words = self.slice_storage(storage.points());
        Spectrum { plan: self, points: words, reach: 0, err: SpectrumError::ZERO }
    }

    /// Transform complex sequence `x` (`self.takes(x.len())`) into `storage`.
    pub fn forward<'a>(&'a self, x: &[Complex], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let mut s = self.zeroed(storage);
        self.forward_into(x, &mut s);
        s
    }

    /// Transform complex sequence `x` (`self.takes(x.len())`), overwriting existing spectrum `dst`.
    pub fn forward_into(&self, x: &[Complex], dst: &mut Spectrum<'_>) {
        self.check_plan(dst);
        assert!(
            self.takes(x.len()),
            "a spectrum plan of {} coefficients was given {} inputs",
            self.len,
            x.len()
        );
        if x.is_empty() {
            dst.clear();
            return;
        }
        let (norm2, norm1, exact_int, exact_real, all_zero) = load_complex_and_norms(x, dst.points);
        if all_zero {
            dst.clear();
            return;
        }
        self.run_forward(dst.points, x.len());
        dst.reach = x.len();
        dst.err = SpectrumError::from_forward(self.size, norm2, norm1, 0.0, 0.0, exact_int, exact_real);
    }

    /// Transform real `f64` sequence `x` (`self.takes(x.len())`) into `storage`.
    pub fn forward_real<'a>(&'a self, x: &[f64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let mut s = self.zeroed(storage);
        self.forward_real_into(x, &mut s);
        s
    }

    /// Transform real `f64` sequence `x` (`self.takes(x.len())`), overwriting existing spectrum `dst`.
    pub fn forward_real_into(&self, x: &[f64], dst: &mut Spectrum<'_>) {
        self.check_plan(dst);
        assert!(
            self.takes(x.len()),
            "a spectrum plan of {} coefficients was given {} inputs",
            self.len,
            x.len()
        );
        if x.is_empty() {
            dst.clear();
            return;
        }
        let (norm2, norm1, exact_int, all_zero) = load_real_and_norms(x, dst.points);
        if all_zero {
            dst.clear();
            return;
        }
        self.run_forward(dst.points, x.len());
        dst.reach = x.len();
        dst.err = SpectrumError::from_forward(self.size, norm2, norm1, 0.0, 0.0, exact_int, true);
    }

    /// Transform signed integer sequence `x` (`self.takes(x.len())`) into `storage`.
    /// Values with `|v| <= 2^53` load exactly and keep `is_exact_int() == true`.
    pub fn forward_i64<'a>(&'a self, x: &[i64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let mut s = self.zeroed(storage);
        self.forward_i64_into(x, &mut s);
        s
    }

    /// Transform signed integer sequence `x` (`self.takes(x.len())`), overwriting existing spectrum `dst`.
    pub fn forward_i64_into(&self, x: &[i64], dst: &mut Spectrum<'_>) {
        self.check_plan(dst);
        assert!(
            self.takes(x.len()),
            "a spectrum plan of {} coefficients was given {} inputs",
            self.len,
            x.len()
        );
        if x.is_empty() {
            dst.clear();
            return;
        }
        let (norm2, norm1, quant2, quant1, exact_int, all_zero) = load_i64_and_norms(x, dst.points);
        if all_zero {
            dst.clear();
            return;
        }
        self.run_forward(dst.points, x.len());
        dst.reach = x.len();
        dst.err = SpectrumError::from_forward(self.size, norm2, norm1, quant2, quant1, exact_int, true);
    }

    /// Invert `s` into `out` (at most [`len`](Self::len) elements, starting from coefficient 0).
    /// On linear/span plans, panics if any term wraps onto `[0..out.len())`.
    pub fn invert(&self, s: Spectrum<'_>, out: &mut [Complex]) {
        self.invert_band(s, 0, out);
    }

    /// Invert `s` and read coefficients `[from..from + out.len())`: exact on linear/span plans
    /// where `from + out.len() <= self.len()` and no term reaches `self.len()` past `from` (what
    /// wraps lands below `from`), and on cyclic plans for any `[from..from + out.len())` within
    /// `0..n`.
    pub fn invert_band(&self, s: Spectrum<'_>, from: usize, out: &mut [Complex]) {
        self.check_invert(&s, from, out.len());
        if s.fresh() || out.is_empty() {
            out.fill(Complex::ZERO);
            return;
        }
        let points = s.points;
        with_tables!(self.lent, self.size, |tw| {
            transform::<FftBackward>(points, tw, &self.tuning);
        });
        scale_copy_band(&points[from..from + out.len()], out, 1.0 / self.size as f64);
    }

    /// Invert `s` into `out` and round every coefficient to its exact Gaussian integer, proving
    /// exactness via [`Spectrum::error_bound`] (and measuring rounding distance when the bound is
    /// in `[0.5, 1)`). Returns [`FftError::UnprovenSpectrum`] before running the backward FFT if
    /// the spectrum is non-integer, non-finite, or has `error_bound() >= 1.0`.
    pub fn invert_exact(&self, s: Spectrum<'_>, out: &mut [Complex]) -> Result<(), FftError> {
        self.invert_band_exact(s, 0, out)
    }

    /// Band version of [`invert_exact`](Self::invert_exact), reading `[from..from + out.len())`.
    pub fn invert_band_exact(&self, s: Spectrum<'_>, from: usize, out: &mut [Complex]) -> Result<(), FftError> {
        self.check_invert(&s, from, out.len());
        let bound = s.error_bound();
        let can_prove = s.err.exact_int && bound < 1.0;
        if !can_prove {
            return Err(FftError::UnprovenSpectrum { len: self.len });
        }
        if s.fresh() || out.is_empty() {
            out.fill(Complex::ZERO);
            return Ok(());
        }
        let points = s.points;
        with_tables!(self.lent, self.size, |tw| {
            transform::<FftBackward>(points, tw, &self.tuning);
        });
        let inv = 1.0 / self.size as f64;
        let slice = &points[from..from + out.len()];
        let (max_dist, max_abs) = if bound < 0.5 {
            scale_round_complex::<false>(slice, out, inv)
        } else {
            scale_round_complex::<true>(slice, out, inv)
        };
        const MAX_EXACT_INT: f64 = (1u64 << 53) as f64;
        let proven = max_abs < MAX_EXACT_INT && (bound < 0.5 || bound + max_dist < 1.0);
        if !proven {
            return Err(FftError::UnprovenSpectrum { len: self.len });
        }
        Ok(())
    }

    /// Invert a real integer-valued spectrum `s` into `out` (`&mut [i64]`), proving exactness.
    /// Returns [`FftError::UnprovenSpectrum`] before running the backward FFT if the spectrum is
    /// non-real, non-integer, non-finite, or has `error_bound() >= 1.0`.
    pub fn invert_i64(&self, s: Spectrum<'_>, out: &mut [i64]) -> Result<(), FftError> {
        self.invert_band_i64(s, 0, out)
    }

    /// Band version of [`invert_i64`](Self::invert_i64), reading `[from..from + out.len())`.
    pub fn invert_band_i64(&self, s: Spectrum<'_>, from: usize, out: &mut [i64]) -> Result<(), FftError> {
        self.check_invert(&s, from, out.len());
        let bound = s.error_bound();
        let can_prove = s.err.exact_int && s.err.exact_real && bound < 1.0;
        if !can_prove {
            return Err(FftError::UnprovenSpectrum { len: self.len });
        }
        if s.fresh() || out.is_empty() {
            out.fill(0);
            return Ok(());
        }
        let points = s.points;
        with_tables!(self.lent, self.size, |tw| {
            transform::<FftBackward>(points, tw, &self.tuning);
        });
        let inv = 1.0 / self.size as f64;
        let slice = &points[from..from + out.len()];
        let (max_dist, max_abs) = if bound < 0.5 {
            scale_round_i64::<false>(slice, out, inv)
        } else {
            scale_round_i64::<true>(slice, out, inv)
        };
        const MAX_EXACT_INT: f64 = (1u64 << 53) as f64;
        let proven = max_abs < MAX_EXACT_INT && (bound < 0.5 || bound + max_dist < 1.0);
        if !proven {
            return Err(FftError::UnprovenSpectrum { len: self.len });
        }
        Ok(())
    }

    fn run_forward(&self, words: &mut [Complex], input_len: usize) {
        let n = self.size;
        if n < 2 {
            return;
        }
        with_tables!(self.lent, n, |tw| {
            if n.is_power_of_two() {
                let cutoff = if n >= 64 || (n >= 16 && !n.trailing_zeros().is_multiple_of(2)) { n / 2 } else { 0 };
                let zp = input_len <= cutoff;
                let fill = if zp { cutoff } else { n };
                words[input_len..fill].fill(Complex::ZERO);
                core_2::<FftForward>(words, tw.top_rad2(), tw.core_even(), &self.tuning, zp);
            } else {
                let tables = StageTables::of(n, tw);
                let cutoff = tables.zp_cutoff();
                let zp = input_len <= cutoff;
                let fill = if zp { cutoff } else { n };
                words[input_len..fill].fill(Complex::ZERO);
                transform_with_tables_fwd_zp(words, &tables, &self.tuning, zp);
            }
        });
    }

    fn check_plan(&self, s: &Spectrum<'_>) {
        assert!(
            s.plan.size == self.size && s.plan.is_cyclic() == self.is_cyclic(),
            "a spectrum used with another plan than its own"
        );
    }

    fn check_invert(&self, s: &Spectrum<'_>, from: usize, len: usize) {
        self.check_plan(s);
        let end = from.checked_add(len).expect("band end overflows usize");
        assert!(end <= self.len, "coefficients {from} to {end} are past the plan's {}", self.len);
        assert!(
            self.is_cyclic() || from.saturating_add(self.len) >= s.reach,
            "coefficients from {from} take what wraps from {} on, and a term reaches {}",
            from.saturating_add(self.len),
            s.reach
        );
    }

    fn slice_storage<'a>(&self, storage: &'a mut [Complex]) -> &'a mut [Complex] {
        let need = self.spectrum_len();
        assert!(storage.len() >= need, "a spectrum takes {need} Complex points and was lent {}", storage.len());
        if self.size == 0 {
            return &mut [];
        }
        &mut align_points(storage)[..self.size]
    }
}

/// Storage a spectrum lives in: `&mut [Complex]`, `&mut [Complex; N]`, or (`std` feature)
/// `&mut Vec<Complex>` of at least [`SpectrumPlan::spectrum_len`] entries. Sealed.
pub trait SpectrumStorage<'a>: storage::Lent<'a> {}

mod storage {
    use super::Complex;
    pub trait Lent<'a> {
        fn points(self) -> &'a mut [Complex];
    }
}

impl<'a> storage::Lent<'a> for &'a mut [Complex] {
    fn points(self) -> &'a mut [Complex] {
        self
    }
}

impl<'a, const N: usize> storage::Lent<'a> for &'a mut [Complex; N] {
    fn points(self) -> &'a mut [Complex] {
        self
    }
}

#[cfg(feature = "std")]
impl<'a> storage::Lent<'a> for &'a mut std::vec::Vec<Complex> {
    fn points(self) -> &'a mut [Complex] {
        self
    }
}

impl<'a, T: storage::Lent<'a>> SpectrumStorage<'a> for T {}

/// One spectrum belonging to a [`SpectrumPlan`]: an operand's forward transform or an accumulated
/// combination in stages' order, carrying a rigorous upper bound on its floating-point error.
pub struct Spectrum<'a> {
    plan: &'a SpectrumPlan<'a>,
    points: &'a mut [Complex],
    // One past the highest linear coefficient a term can reach; 0 for a zero spectrum, whose
    // points are stale and overwritten by its next accumulation.
    reach: usize,
    err: SpectrumError,
}

impl core::fmt::Debug for Spectrum<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Spectrum {{ size: {}, reach: {}, fresh: {}, error_bound: {:e} }}",
            self.plan.size,
            self.reach,
            self.fresh(),
            self.error_bound()
        )
    }
}

impl Spectrum<'_> {
    #[inline(always)]
    fn fresh(&self) -> bool {
        self.reach == 0
    }

    /// One past the highest linear coefficient index any accumulated term reaches (0 when zero).
    pub fn reach(&self) -> usize {
        self.reach
    }

    /// Whether this spectrum is identically zero (fresh / cleared).
    pub fn is_zero(&self) -> bool {
        self.fresh()
    }

    /// Rigorous uniform upper bound `B` on `max_k |out[k] - exact[k]|` if this spectrum were
    /// inverted now (`+Inf` if any non-finite input/scale or overflow-risk magnitude entered).
    pub fn error_bound(&self) -> f64 {
        self.err.invert_bound(self.plan.size)
    }

    /// Rigorous upper bound on `max_k |exact[k]|` (from `||Z||_1 / n`).
    pub fn norm_bound(&self) -> f64 {
        self.err.a1
    }

    /// Whether the exact mathematical inverse is guaranteed to have integer real and imaginary parts.
    pub fn is_exact_int(&self) -> bool {
        self.err.exact_int
    }

    /// Whether the exact mathematical inverse is guaranteed to be purely real (`im == 0`).
    pub fn is_exact_real(&self) -> bool {
        self.err.exact_real
    }

    /// Whether inverting a band starting at `from` would suffer wraparound on a linear/span plan
    /// (always `false` on cyclic plans).
    pub fn will_wrap(&self, from: usize) -> bool {
        !self.plan.is_cyclic() && from.saturating_add(self.plan.len) < self.reach
    }

    /// Reset this spectrum to zero without touching its buffer, ready for reuse as an accumulator.
    pub fn clear(&mut self) {
        self.reach = 0;
        self.err = SpectrumError::ZERO;
    }

    /// Copy `src`'s spectrum and error state into `self` (`O(n)`, avoids re-running `forward`).
    pub fn copy_from(&mut self, src: &Spectrum<'_>) {
        self.same(src);
        if src.fresh() {
            self.reach = 0;
            self.err = src.err;
            return;
        }
        self.points.copy_from_slice(src.points);
        self.reach = src.reach;
        self.err = src.err;
    }

    /// `self = -self` (exact, zero rounding error).
    pub fn neg(&mut self) {
        if !self.fresh() {
            neg_run(self.points);
        }
    }

    /// `self = conj(self)` (zero rounding error; corresponds to cyclic time-reversal + conjugation
    /// `x[-j mod n]`). Panics on non-cyclic plans when `self.reach() > 1`.
    pub fn conj(&mut self) {
        assert!(
            self.plan.is_cyclic() || self.reach <= 1,
            "conjugation wraps modulo the transform size; use `Shape::Cyclic`"
        );
        if !self.fresh() {
            conj_run(self.points);
        }
    }

    /// `self *= scale` (exact for powers of two and `0.0`).
    pub fn scale(&mut self, scale: f64) {
        if scale == 0.0 {
            if !self.err.is_finite() {
                if !self.fresh() {
                    scale_real_run(self.points, 0.0);
                }
                self.err = SpectrumError::POISON;
            } else {
                self.clear();
            }
            return;
        }
        if !scale.is_finite() {
            if !self.fresh() {
                scale_real_run(self.points, scale);
            }
            self.err = SpectrumError::POISON;
            return;
        }
        if self.fresh() {
            return;
        }
        if scale == -1.0 {
            neg_run(self.points);
            return;
        }
        if scale == 1.0 {
            return;
        }
        let (sum_sq, max_sq) = scale_real_run(self.points, scale);
        self.err.scale_real(self.plan.size, scale);
        self.err.tighten_measured(self.plan.size, sum_sq, max_sq);
    }

    /// `self *= scale` for a complex scalar `scale`.
    pub fn scale_complex(&mut self, scale: Complex) {
        if !(scale.re.is_finite() && scale.im.is_finite()) {
            if !self.fresh() {
                scale_complex_run(self.points, scale);
            }
            self.err = SpectrumError::POISON;
            return;
        }
        if scale.im == 0.0 {
            self.scale(scale.re);
            return;
        }
        if self.fresh() {
            return;
        }
        let (sum_sq, max_sq) = scale_complex_run(self.points, scale);
        self.err.scale_complex(self.plan.size, scale);
        self.err.tighten_measured(self.plan.size, sum_sq, max_sq);
    }

    /// `self = shift(self, shift)` (multiplies polynomial by `z^shift`, cyclically mod `n`).
    pub fn shift(&mut self, shift: usize) {
        if self.fresh() || self.plan.size == 0 {
            return;
        }
        let n = self.plan.size;
        let d = shift % n;
        if d != 0 {
            let run = self.plan.tuning.twist_run;
            let (sum_sq, max_sq) = shift_in_place(self.points, d, run);
            self.err.shift_in_place(n, sum_sq, max_sq);
        }
        self.reach = self.reach.saturating_add(shift);
    }

    /// `self += x`.
    pub fn add_assign(&mut self, x: &Spectrum<'_>) {
        self.add_shifted(x, 0, 1.0, Sign::Plus);
    }

    /// `self -= x`.
    pub fn sub_assign(&mut self, x: &Spectrum<'_>) {
        self.add_shifted(x, 0, 1.0, Sign::Minus);
    }

    /// `self ±= scale * shift(x, shift)` (degree-1 shifted/scaled signed accumulation).
    pub fn add_shifted(&mut self, x: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.same(x);
        if x.fresh() || scale == 0.0 {
            if !scale.is_finite() || !x.err.is_finite() {
                self.err = SpectrumError::POISON;
            }
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = x.reach.saturating_add(shift);
        let fresh = self.fresh();
        let (sum_sq, max_sq) = if d == 0 {
            if fresh {
                add_linear_plain::<true>(self.points, x.points, signed_scale)
            } else {
                add_linear_plain::<false>(self.points, x.points, signed_scale)
            }
        } else {
            let run = self.plan.tuning.twist_run;
            if fresh {
                add_linear_shifted::<true>(self.points, x.points, d, signed_scale, run)
            } else {
                add_linear_shifted::<false>(self.points, x.points, d, signed_scale, run)
            }
        };
        self.err = SpectrumError::add_linear(self.err, fresh, x.err, n, d != 0, signed_scale, sum_sq, max_sq);
        self.reach = self.reach.max(reach);
    }

    /// `self += x * y`.
    pub fn mul_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.mul_add_shifted(x, y, 0, 1.0, Sign::Plus);
    }

    /// `self -= x * y`.
    pub fn mul_sub(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.mul_add_shifted(x, y, 0, 1.0, Sign::Minus);
    }

    /// `self ±= scale * shift(x * y, shift)`, shifting the product up by `shift` elements
    /// (cyclically mod the plan's transform size) and multiplying by `+scale` or `-scale`.
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.same(x);
        self.same(y);
        if x.fresh() || y.fresh() || scale == 0.0 {
            if !scale.is_finite() || !x.err.is_finite() || !y.err.is_finite() {
                self.err = SpectrumError::POISON;
            }
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = x.reach.saturating_sub(1).saturating_add(y.reach).saturating_add(shift);
        let fresh = self.fresh();
        let (max_sq_x, max_sq_y, sum_sq, max_sq) = if d == 0 {
            if fresh {
                add_plain::<true, false>(self.points, x.points, y.points, signed_scale)
            } else {
                add_plain::<false, false>(self.points, x.points, y.points, signed_scale)
            }
        } else {
            let run = self.plan.tuning.twist_run;
            if fresh {
                add_shifted::<true, false>(self.points, x.points, y.points, d, signed_scale, run)
            } else {
                add_shifted::<false, false>(self.points, x.points, y.points, d, signed_scale, run)
            }
        };
        self.err = SpectrumError::mul_add_term(
            self.err,
            fresh,
            x.err,
            y.err,
            n,
            false,
            d != 0,
            signed_scale,
            max_sq_x,
            max_sq_y,
            sum_sq,
            max_sq,
        );
        self.reach = self.reach.max(reach);
    }

    /// `self += x^2` (single input stream, uses `csqr`).
    pub fn sqr_add(&mut self, x: &Spectrum<'_>) {
        self.sqr_add_shifted(x, 0, 1.0, Sign::Plus);
    }

    /// `self -= x^2` (single input stream, uses `csqr`).
    pub fn sqr_sub(&mut self, x: &Spectrum<'_>) {
        self.sqr_add_shifted(x, 0, 1.0, Sign::Minus);
    }

    /// `self ±= scale * shift(x^2, shift)` (single input stream, uses `csqr`).
    pub fn sqr_add_shifted(&mut self, x: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.same(x);
        if x.fresh() || scale == 0.0 {
            if !scale.is_finite() || !x.err.is_finite() {
                self.err = SpectrumError::POISON;
            }
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = x.reach.saturating_sub(1).saturating_mul(2).saturating_add(1).saturating_add(shift);
        let fresh = self.fresh();
        let (max_sq_x, _, sum_sq, max_sq) = if d == 0 {
            if fresh {
                add_plain::<true, true>(self.points, x.points, &[], signed_scale)
            } else {
                add_plain::<false, true>(self.points, x.points, &[], signed_scale)
            }
        } else {
            let run = self.plan.tuning.twist_run;
            if fresh {
                add_shifted::<true, true>(self.points, x.points, &[], d, signed_scale, run)
            } else {
                add_shifted::<false, true>(self.points, x.points, &[], d, signed_scale, run)
            }
        };
        self.err = SpectrumError::mul_add_term(
            self.err,
            fresh,
            x.err,
            x.err,
            n,
            true,
            d != 0,
            signed_scale,
            max_sq_x,
            max_sq_x,
            sum_sq,
            max_sq,
        );
        self.reach = self.reach.max(reach);
    }

    /// `self = self * y` (pointwise product in the spectrum = convolution).
    pub fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        if self.fresh() {
            if !self.err.is_finite() || !y.err.is_finite() {
                self.err = SpectrumError::POISON;
            }
            return;
        }
        if y.fresh() {
            if !self.err.is_finite() || !y.err.is_finite() {
                self.err = SpectrumError::POISON;
                self.reach = 0;
            } else {
                self.clear();
            }
            return;
        }
        let (max_sq_x, max_sq_y, sum_sq, max_sq) = pointwise_measured::<false, false>(self.points, y.points);
        self.err = SpectrumError::product(self.err, y.err, self.plan.size, false, max_sq_x, max_sq_y, sum_sq, max_sq);
        self.reach = self.reach.saturating_sub(1).saturating_add(y.reach);
    }

    /// `self = self^2` (pointwise square in the spectrum).
    pub fn square(&mut self) {
        if self.fresh() {
            return;
        }
        let (max_sq_x, _, sum_sq, max_sq) = pointwise_measured::<true, false>(self.points, &[]);
        self.err = SpectrumError::product(self.err, self.err, self.plan.size, true, max_sq_x, max_sq_x, sum_sq, max_sq);
        self.reach = self.reach.saturating_sub(1).saturating_mul(2).saturating_add(1);
    }

    /// `self = self * conj(y)` (cyclic cross-correlation). Panics on non-cyclic plans when `y.reach() > 1`.
    pub fn mul_conj_assign(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        assert!(
            self.plan.is_cyclic() || y.reach <= 1,
            "conjugate multiplication wraps modulo the transform size; use `Shape::Cyclic`"
        );
        if self.fresh() {
            if !self.err.is_finite() || !y.err.is_finite() {
                self.err = SpectrumError::POISON;
            }
            return;
        }
        if y.fresh() {
            if !self.err.is_finite() || !y.err.is_finite() {
                self.err = SpectrumError::POISON;
                self.reach = 0;
            } else {
                self.clear();
            }
            return;
        }
        let (max_sq_x, max_sq_y, sum_sq, max_sq) = pointwise_measured::<false, true>(self.points, y.points);
        self.err = SpectrumError::product(self.err, y.err, self.plan.size, false, max_sq_x, max_sq_y, sum_sq, max_sq);
        self.reach = self.reach.saturating_sub(1).saturating_add(y.reach);
    }

    /// `self += x * conj(y)` (cyclic cross-correlation accumulation). Panics on non-cyclic plans when `y.reach() > 1`.
    pub fn mul_conj_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.same(x);
        self.same(y);
        assert!(
            self.plan.is_cyclic() || y.reach <= 1,
            "conjugate multiplication wraps modulo the transform size; use `Shape::Cyclic`"
        );
        if x.fresh() || y.fresh() {
            if !x.err.is_finite() || !y.err.is_finite() {
                self.err = SpectrumError::POISON;
            }
            return;
        }
        let fresh = self.fresh();
        let (max_sq_x, max_sq_y, sum_sq, max_sq) = if fresh {
            add_plain_conj::<true>(self.points, x.points, y.points)
        } else {
            add_plain_conj::<false>(self.points, x.points, y.points)
        };
        let reach = x.reach.saturating_sub(1).saturating_add(y.reach);
        self.err = SpectrumError::mul_add_term(
            self.err,
            fresh,
            x.err,
            y.err,
            self.plan.size,
            false,
            false,
            1.0,
            max_sq_x,
            max_sq_y,
            sum_sq,
            max_sq,
        );
        self.reach = self.reach.max(reach);
    }

    fn same(&self, other: &Spectrum<'_>) {
        assert!(
            self.plan.size == other.plan.size && self.plan.is_cyclic() == other.plan.is_cyclic(),
            "spectra of different plans combined: {:?} and {:?}",
            self.plan.shape,
            other.plan.shape
        );
    }
}

// -----------------------------------------------------------------------------
// Input loading with fused norm / integrality / reality tracking
// -----------------------------------------------------------------------------

const EXTREME_HI: f64 = f64::from_bits((1023 + 400) << 52);
const EXTREME_LO: f64 = f64::from_bits((1023 - 400) << 52);

// Rescaled 2-norm upper bound when inputs lie outside `[2^-400, 2^400]` so squaring never
// spuriously overflows or underflows.
fn rescaled_norm2_complex(src: &[Complex], max_abs: f64) -> f64 {
    let inv = 1.0 / max_abs;
    let mut sum = Dd::ZERO;
    for chunk in src.chunks(NORM_BLOCK) {
        let mut s = 0.0f64;
        for &c in chunk {
            let (r, i) = (c.re * inv, c.im * inv);
            s += r * r + i * i;
        }
        sum = sum.add(Dd { hi: s, lo: 0.0 });
    }
    let factor = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;
    let raw = up_mul(sum.hi + sum.lo, factor);
    up_mul(max_abs, up_sqrt(raw))
}

fn rescaled_norm2_real(src: &[f64], max_abs: f64) -> f64 {
    let inv = 1.0 / max_abs;
    let mut sum = Dd::ZERO;
    for chunk in src.chunks(NORM_BLOCK) {
        let mut s = 0.0f64;
        for &v in chunk {
            let r = v * inv;
            s += r * r;
        }
        sum = sum.add(Dd { hi: s, lo: 0.0 });
    }
    let factor = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;
    let raw = up_mul(sum.hi + sum.lo, factor);
    up_mul(max_abs, up_sqrt(raw))
}

// Copy `src` into `dst[..src.len()]` while computing upper bounds on `||src||_2` and `||src||_1`,
// plus `exact_int`, `exact_real`, and `all_zero`.
fn load_complex_and_norms(src: &[Complex], dst: &mut [Complex]) -> (f64, f64, bool, bool, bool) {
    let mut sum_sq = Dd::ZERO;
    let mut sum_l1 = Dd::ZERO;
    let mut max_abs = 0.0f64;
    let mut exact_int = true;
    let mut exact_real = true;
    let mut finite = true;
    let mut off = 0;
    for chunk in src.chunks(NORM_BLOCK) {
        let mut bsq = 0.0f64;
        let mut bl1 = 0.0f64;
        for (i, &c) in chunk.iter().enumerate() {
            dst[off + i] = c;
            let (ar, ai) = (abs_f64(c.re), abs_f64(c.im));
            finite &= c.re.is_finite() && c.im.is_finite();
            exact_real &= c.im == 0.0;
            exact_int &= is_exact_int(c.re) && is_exact_int(c.im);
            max_abs = max_abs.max(ar).max(ai);
            bsq += c.re * c.re + c.im * c.im;
            bl1 += ar + ai;
        }
        sum_sq = sum_sq.add(Dd { hi: bsq, lo: 0.0 });
        sum_l1 = sum_l1.add(Dd { hi: bl1, lo: 0.0 });
        off += chunk.len();
    }
    if !finite {
        return (f64::INFINITY, f64::INFINITY, false, false, false);
    }
    if max_abs == 0.0 {
        return (0.0, 0.0, true, true, true);
    }
    let factor = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;
    let norm1 = up_mul(sum_l1.hi + sum_l1.lo, factor);
    let norm2 = if max_abs > EXTREME_HI || max_abs < EXTREME_LO {
        rescaled_norm2_complex(src, max_abs)
    } else {
        up_sqrt(up_mul(sum_sq.hi + sum_sq.lo, factor))
    };
    (norm2, norm1, exact_int, exact_real, false)
}

fn load_real_and_norms(src: &[f64], dst: &mut [Complex]) -> (f64, f64, bool, bool) {
    let mut sum_sq = Dd::ZERO;
    let mut sum_l1 = Dd::ZERO;
    let mut max_abs = 0.0f64;
    let mut exact_int = true;
    let mut finite = true;
    let mut off = 0;
    for chunk in src.chunks(NORM_BLOCK) {
        let mut bsq = 0.0f64;
        let mut bl1 = 0.0f64;
        for (i, &v) in chunk.iter().enumerate() {
            dst[off + i] = Complex { re: v, im: 0.0 };
            let av = abs_f64(v);
            finite &= v.is_finite();
            exact_int &= is_exact_int(v);
            max_abs = max_abs.max(av);
            bsq += v * v;
            bl1 += av;
        }
        sum_sq = sum_sq.add(Dd { hi: bsq, lo: 0.0 });
        sum_l1 = sum_l1.add(Dd { hi: bl1, lo: 0.0 });
        off += chunk.len();
    }
    if !finite {
        return (f64::INFINITY, f64::INFINITY, false, false);
    }
    if max_abs == 0.0 {
        return (0.0, 0.0, true, true);
    }
    let factor = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;
    let norm1 = up_mul(sum_l1.hi + sum_l1.lo, factor);
    let norm2 = if max_abs > EXTREME_HI || max_abs < EXTREME_LO {
        rescaled_norm2_real(src, max_abs)
    } else {
        up_sqrt(up_mul(sum_sq.hi + sum_sq.lo, factor))
    };
    (norm2, norm1, exact_int, false)
}

fn load_i64_and_norms(src: &[i64], dst: &mut [Complex]) -> (f64, f64, f64, f64, bool, bool) {
    const MAX_EXACT_U64: u64 = 1u64 << 53;
    let mut sum_sq = Dd::ZERO;
    let mut sum_l1 = Dd::ZERO;
    let mut q_sq = Dd::ZERO;
    let mut q_l1 = Dd::ZERO;
    let mut exact_int = true;
    let mut all_zero = true;
    let mut off = 0;
    for chunk in src.chunks(NORM_BLOCK) {
        let mut bsq = 0.0f64;
        let mut bl1 = 0.0f64;
        let mut bqsq = 0.0f64;
        let mut bql1 = 0.0f64;
        for (i, &v) in chunk.iter().enumerate() {
            let f = v as f64;
            dst[off + i] = Complex { re: f, im: 0.0 };
            if v != 0 {
                all_zero = false;
            }
            let av = v.unsigned_abs();
            if av > MAX_EXACT_U64 {
                exact_int = false;
                let q = (v as i128 - f as i128).unsigned_abs() as f64;
                bqsq += q * q;
                bql1 += q;
            }
            let af = abs_f64(f);
            bsq += f * f;
            bl1 += af;
        }
        sum_sq = sum_sq.add(Dd { hi: bsq, lo: 0.0 });
        sum_l1 = sum_l1.add(Dd { hi: bl1, lo: 0.0 });
        if bql1 != 0.0 {
            q_sq = q_sq.add(Dd { hi: bqsq, lo: 0.0 });
            q_l1 = q_l1.add(Dd { hi: bql1, lo: 0.0 });
        }
        off += chunk.len();
    }
    if all_zero {
        return (0.0, 0.0, 0.0, 0.0, true, true);
    }
    let factor = 1.0 + ((NORM_BLOCK + 16) as f64) * U_F64;
    let norm2 = up_sqrt(up_mul(sum_sq.hi + sum_sq.lo, factor));
    let norm1 = up_mul(sum_l1.hi + sum_l1.lo, factor);
    let quant2 = if exact_int { 0.0 } else { up_sqrt(up_mul(q_sq.hi + q_sq.lo, factor)) };
    let quant1 = if exact_int { 0.0 } else { up_mul(q_l1.hi + q_l1.lo, factor) };
    (norm2, norm1, quant2, quant1, exact_int, false)
}

// -----------------------------------------------------------------------------
// Fused blocked `(sum_sq, max_sq)` accumulator for SIMD kernels
// -----------------------------------------------------------------------------

struct NormAcc {
    sum: Dd,
    max_sq: f64,
}

impl NormAcc {
    #[inline(always)]
    fn new() -> Self {
        NormAcc { sum: Dd::ZERO, max_sq: 0.0 }
    }

    #[inline(always)]
    unsafe fn fold_vec<V: Lanes>(&mut self, sum_v: V, max_v: V) {
        let mut s_lanes = [0.0f64; MAX_LANES];
        let mut m_lanes = [0.0f64; MAX_LANES];
        sum_v.store(s_lanes.as_mut_ptr());
        max_v.store(m_lanes.as_mut_ptr());
        let mut s = 0.0f64;
        for &v in &s_lanes[..V::N] {
            s += v;
        }
        self.sum = self.sum.add(Dd { hi: s, lo: 0.0 });
        for &v in &m_lanes[..V::N] {
            self.max_sq = self.max_sq.max(v);
        }
    }

    #[inline(always)]
    fn push_scalar(&mut self, sq: f64) {
        self.sum = self.sum.add(Dd { hi: sq, lo: 0.0 });
        self.max_sq = self.max_sq.max(sq);
    }

    #[inline(always)]
    fn finish(self) -> (f64, f64) {
        (self.sum.hi + self.sum.lo, self.max_sq)
    }
}

#[inline(always)]
unsafe fn reduce_max_vec<V: Lanes>(v: V) -> f64 {
    let mut lanes = [0.0f64; MAX_LANES];
    v.store(lanes.as_mut_ptr());
    let mut m = 0.0f64;
    for &x in &lanes[..V::N] {
        m = m.max(x);
    }
    m
}

// -----------------------------------------------------------------------------
// SIMD unary, scaling, linear, pointwise, and inversion kernels
// -----------------------------------------------------------------------------

#[inline(always)]
unsafe fn neg_on<V: Lanes>(a: &mut [Complex]) {
    let ptr = a.as_mut_ptr() as *mut f64;
    let len = a.len() * 2;
    let whole = len - len % V::N;
    let mut i = 0;
    while i < whole {
        V::load(ptr.add(i)).vneg().store(ptr.add(i));
        i += V::N;
    }
    while i < len {
        *ptr.add(i) = -*ptr.add(i);
        i += 1;
    }
}

by_arch!(fn neg_run<>(a: &mut [Complex]) => neg_on);

#[inline(always)]
unsafe fn conj_on<V: Lanes>(a: &mut [Complex]) {
    let len = a.len();
    let whole = len - len % V::N;
    let ap = a.as_mut_ptr();
    let mut i = 0;
    while i < whole {
        let (re, im) = V::load_complex(ap.add(i));
        V::store_complex(ap.add(i), re, im.vneg());
        i += V::N;
    }
    while i < len {
        let c = *ap.add(i);
        *ap.add(i) = c.conj();
        i += 1;
    }
}

by_arch!(fn conj_run<>(a: &mut [Complex]) => conj_on);

#[inline(always)]
unsafe fn scale_real_on<V: Lanes>(a: &mut [Complex], scale: f64) -> (f64, f64) {
    let mut acc = NormAcc::new();
    let sv = V::splat(scale);
    for chunk in a.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let ap = chunk.as_mut_ptr();
        let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole {
            let (re, im) = V::load_complex(ap.add(i));
            let (re, im) = (re.vmul(sv), im.vmul(sv));
            V::store_complex(ap.add(i), re, im);
            let sq = re.fmadd(re, im.vmul(im));
            sum_v = sum_v.vadd(sq);
            max_v = max_v.vmax(sq);
            i += V::N;
        }
        acc.fold_vec(sum_v, max_v);
        while i < len {
            let p = (*ap.add(i)).scale(scale);
            *ap.add(i) = p;
            acc.push_scalar(p.norm_sqr());
            i += 1;
        }
    }
    acc.finish()
}

by_arch!(fn scale_real_run<>(a: &mut [Complex], scale: f64) -> (f64, f64) => scale_real_on);

#[inline(always)]
unsafe fn scale_complex_on_spec<V: Lanes>(a: &mut [Complex], scale: Complex) -> (f64, f64) {
    let mut acc = NormAcc::new();
    let sv = (V::splat(scale.re), V::splat(scale.im));
    for chunk in a.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let ap = chunk.as_mut_ptr();
        let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole {
            let (re, im) = cmul(V::load_complex(ap.add(i)), sv);
            V::store_complex(ap.add(i), re, im);
            let sq = re.fmadd(re, im.vmul(im));
            sum_v = sum_v.vadd(sq);
            max_v = max_v.vmax(sq);
            i += V::N;
        }
        acc.fold_vec(sum_v, max_v);
        while i < len {
            let p = *ap.add(i) * scale;
            *ap.add(i) = p;
            acc.push_scalar(p.norm_sqr());
            i += 1;
        }
    }
    acc.finish()
}

by_arch!(fn scale_complex_run<>(a: &mut [Complex], scale: Complex) -> (f64, f64) => scale_complex_on_spec);

// Fused pointwise `a = a * b` (`!SQR && !CONJ`), `a = a^2` (`SQR`), or `a = a * conj(b)` (`CONJ`),
// returning `(max_sq_a, max_sq_b, sum_sq_out, max_sq_out)`.
#[inline(always)]
unsafe fn pointwise_measured_on<V: Lanes, const SQR: bool, const CONJ: bool>(
    a: &mut [Complex],
    b: &[Complex],
) -> (f64, f64, f64, f64) {
    debug_assert!(SQR || b.len() == a.len());
    let mut acc = NormAcc::new();
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    let mut off = 0;
    for chunk in a.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let ap = chunk.as_mut_ptr();
        let bp = if SQR { ap as *const Complex } else { b.as_ptr().add(off) };
        let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
        let (mut mx_v, mut my_v) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole {
            let x = V::load_complex(ap.add(i));
            mx_v = mx_v.vmax(x.0.fmadd(x.0, x.1.vmul(x.1)));
            let (re, im) = if SQR {
                csqr(x)
            } else {
                let y = V::load_complex(bp.add(i));
                my_v = my_v.vmax(y.0.fmadd(y.0, y.1.vmul(y.1)));
                if CONJ { cmul_conj(x, y) } else { cmul(x, y) }
            };
            V::store_complex(ap.add(i), re, im);
            let sq = re.fmadd(re, im.vmul(im));
            sum_v = sum_v.vadd(sq);
            max_v = max_v.vmax(sq);
            i += V::N;
        }
        acc.fold_vec(sum_v, max_v);
        max_x = max_x.max(reduce_max_vec(mx_v));
        if !SQR {
            max_y = max_y.max(reduce_max_vec(my_v));
        }
        while i < len {
            let x = *ap.add(i);
            max_x = max_x.max(x.norm_sqr());
            let p = if SQR {
                let (re, im) = csqr::<f64>((x.re, x.im));
                Complex { re, im }
            } else {
                let y = *bp.add(i);
                max_y = max_y.max(y.norm_sqr());
                if CONJ { x * y.conj() } else { x * y }
            };
            *ap.add(i) = p;
            acc.push_scalar(p.norm_sqr());
            i += 1;
        }
        off += len;
    }
    let (sum_sq, max_sq) = acc.finish();
    (max_x, if SQR { max_x } else { max_y }, sum_sq, max_sq)
}

by_arch!(
    fn pointwise_measured<const SQR: bool, const CONJ: bool>(
        a: &mut [Complex],
        b: &[Complex],
    ) -> (f64, f64, f64, f64) => pointwise_measured_on
);

// Linear unshifted `acc = scale * x` (`FRESH`) or `acc += scale * x` (`!FRESH`).
#[inline(always)]
unsafe fn add_linear_plain_on<V: Lanes, const FRESH: bool>(acc: &mut [Complex], x: &[Complex], scale: f64) -> (f64, f64) {
    debug_assert!(x.len() == acc.len());
    let mut norm = NormAcc::new();
    let sv = V::splat(scale);
    let mut off = 0;
    for chunk in acc.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let (ap, xp) = (chunk.as_mut_ptr(), x.as_ptr().add(off));
        let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole {
            let xv = V::load_complex(xp.add(i));
            let (re, im) = if FRESH {
                (xv.0.vmul(sv), xv.1.vmul(sv))
            } else {
                let av = V::load_complex(ap.add(i));
                (xv.0.fmadd(sv, av.0), xv.1.fmadd(sv, av.1))
            };
            V::store_complex(ap.add(i), re, im);
            let sq = re.fmadd(re, im.vmul(im));
            sum_v = sum_v.vadd(sq);
            max_v = max_v.vmax(sq);
            i += V::N;
        }
        norm.fold_vec(sum_v, max_v);
        while i < len {
            let t = (*xp.add(i)).scale(scale);
            let p = if FRESH { t } else { *ap.add(i) + t };
            *ap.add(i) = p;
            norm.push_scalar(p.norm_sqr());
            i += 1;
        }
        off += len;
    }
    norm.finish()
}

by_arch!(fn add_linear_plain<const FRESH: bool>(acc: &mut [Complex], x: &[Complex], scale: f64) -> (f64, f64) => add_linear_plain_on);

// Plain (`d == 0`) bilinear/square accumulation with fused measurements.
#[inline(always)]
unsafe fn add_plain_on<V: Lanes, const FRESH: bool, const SQR: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    scale: f64,
) -> (f64, f64, f64, f64) {
    debug_assert!(x.len() == acc.len() && (SQR || y.len() == acc.len()));
    let mut norm = NormAcc::new();
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    let s = V::splat(scale);
    let mut off = 0;
    for chunk in acc.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let (ap, xp) = (chunk.as_mut_ptr(), x.as_ptr().add(off));
        let yp = if SQR { xp } else { y.as_ptr().add(off) };
        let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
        let (mut mx_v, mut my_v) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole {
            let xv = V::load_complex(xp.add(i));
            mx_v = mx_v.vmax(xv.0.fmadd(xv.0, xv.1.vmul(xv.1)));
            let p = if SQR {
                csqr(xv)
            } else {
                let yv = V::load_complex(yp.add(i));
                my_v = my_v.vmax(yv.0.fmadd(yv.0, yv.1.vmul(yv.1)));
                cmul(xv, yv)
            };
            let (re, im) = if FRESH {
                (p.0.vmul(s), p.1.vmul(s))
            } else {
                let a = V::load_complex(ap.add(i));
                (p.0.fmadd(s, a.0), p.1.fmadd(s, a.1))
            };
            V::store_complex(ap.add(i), re, im);
            let sq = re.fmadd(re, im.vmul(im));
            sum_v = sum_v.vadd(sq);
            max_v = max_v.vmax(sq);
            i += V::N;
        }
        norm.fold_vec(sum_v, max_v);
        max_x = max_x.max(reduce_max_vec(mx_v));
        if !SQR {
            max_y = max_y.max(reduce_max_vec(my_v));
        }
        while i < len {
            let xv = *xp.add(i);
            max_x = max_x.max(xv.norm_sqr());
            let prod = if SQR {
                let (re, im) = csqr::<f64>((xv.re, xv.im));
                Complex { re, im }
            } else {
                let yv = *yp.add(i);
                max_y = max_y.max(yv.norm_sqr());
                xv * yv
            };
            let p = prod.scale(scale);
            let out = if FRESH { p } else { *ap.add(i) + p };
            *ap.add(i) = out;
            norm.push_scalar(out.norm_sqr());
            i += 1;
        }
        off += len;
    }
    let (sum_sq, max_sq) = norm.finish();
    (max_x, if SQR { max_x } else { max_y }, sum_sq, max_sq)
}

by_arch!(
    fn add_plain<const FRESH: bool, const SQR: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        y: &[Complex],
        scale: f64,
    ) -> (f64, f64, f64, f64) => add_plain_on
);

// `acc += x * conj(y)` (or `acc = x * conj(y)` when `FRESH`).
#[inline(always)]
unsafe fn add_plain_conj_on<V: Lanes, const FRESH: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
) -> (f64, f64, f64, f64) {
    debug_assert!(x.len() == acc.len() && y.len() == acc.len());
    let mut norm = NormAcc::new();
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    let mut off = 0;
    for chunk in acc.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let (ap, xp, yp) = (chunk.as_mut_ptr(), x.as_ptr().add(off), y.as_ptr().add(off));
        let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
        let (mut mx_v, mut my_v) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole {
            let xv = V::load_complex(xp.add(i));
            let yv = V::load_complex(yp.add(i));
            mx_v = mx_v.vmax(xv.0.fmadd(xv.0, xv.1.vmul(xv.1)));
            my_v = my_v.vmax(yv.0.fmadd(yv.0, yv.1.vmul(yv.1)));
            let p = cmul_conj(xv, yv);
            let (re, im) = if FRESH {
                p
            } else {
                let a = V::load_complex(ap.add(i));
                (a.0.vadd(p.0), a.1.vadd(p.1))
            };
            V::store_complex(ap.add(i), re, im);
            let sq = re.fmadd(re, im.vmul(im));
            sum_v = sum_v.vadd(sq);
            max_v = max_v.vmax(sq);
            i += V::N;
        }
        norm.fold_vec(sum_v, max_v);
        max_x = max_x.max(reduce_max_vec(mx_v));
        max_y = max_y.max(reduce_max_vec(my_v));
        while i < len {
            let (xv, yv) = (*xp.add(i), *yp.add(i));
            max_x = max_x.max(xv.norm_sqr());
            max_y = max_y.max(yv.norm_sqr());
            let p = xv * yv.conj();
            let out = if FRESH { p } else { *ap.add(i) + p };
            *ap.add(i) = out;
            norm.push_scalar(out.norm_sqr());
            i += 1;
        }
        off += len;
    }
    let (sum_sq, max_sq) = norm.finish();
    (max_x, max_y, sum_sq, max_sq)
}

by_arch!(
    fn add_plain_conj<const FRESH: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        y: &[Complex],
    ) -> (f64, f64, f64, f64) => add_plain_conj_on
);

// -----------------------------------------------------------------------------
// Compensated double-double stages'-order twist roots (`<= BETA` per factor, `<= BETA_W` combined)
// -----------------------------------------------------------------------------

const MAX_TWIST_RUN: usize = 1024;
const DD_SCALE_LO: f64 = f64::from_bits((1023 - 500) << 52);
const DD_SCALE_HI: f64 = f64::from_bits((1023 + 500) << 52);

#[inline(always)]
fn dd_at(roots: &DdRoots, idx: usize) -> DdC {
    DdC {
        re: Dd { hi: roots.0[idx].re, lo: roots.1[idx].re },
        im: Dd { hi: roots.0[idx].im, lo: roots.1[idx].im },
    }
}

#[inline(always)]
fn scale_dd_round(unit: DdC, scale: f64) -> Complex {
    let a = abs_f64(scale);
    if a == 1.0 {
        let c = unit.round();
        return if scale < 0.0 { -c } else { c };
    }
    if (DD_SCALE_LO..=DD_SCALE_HI).contains(&a) {
        let s = Dd { hi: scale, lo: 0.0 };
        DdC { re: unit.re.mul(s), im: unit.im.mul(s) }.round()
    } else {
        unit.round().scale(scale)
    }
}

// Fill `t_run[l] = round(w_run^(d * rev_r(l)))` via bit-doubled compensated double-double
// products (every entry within `BETA` of exact, bit-identical across backends and `twist_run`),
// then pre-deinterleave `[0..whole]` for SIMD loads.
#[inline(always)]
unsafe fn fill_twist_run_dd<V: Lanes>(t_run: &mut [Complex], d: usize) {
    let run = t_run.len();
    if run <= 1 {
        if run == 1 {
            t_run[0] = Complex::ONE;
        }
        return;
    }
    let r = run.trailing_zeros();
    let r_mask = run - 1;
    let root_l = |e: usize| root_dd(d.wrapping_mul(turned_bits(e, r)) & r_mask, run);
    let bases = doubled_roots::<V>(run.min(ANCHOR_BLOCK), root_l);
    if run <= ANCHOR_BLOCK {
        round_products_on::<V>(&bases.0, &bases.1, DdC::ONE, t_run);
    } else {
        let chunks = run.div_ceil(ANCHOR_BLOCK);
        let steps = doubled_roots::<V>(chunks, |s| root_l(ANCHOR_BLOCK * s));
        for (c, dst_chunk) in t_run.chunks_mut(ANCHOR_BLOCK).enumerate() {
            round_products_on::<V>(&bases.0, &bases.1, dd_at(&steps, c), dst_chunk);
        }
    }
    let ptr = t_run.as_mut_ptr();
    let whole = run - run % V::N;
    let df = ptr as *mut f64;
    let mut i = 0;
    while i < whole {
        let (tr, ti) = V::load_complex(ptr.add(i));
        tr.store(df.add(2 * i));
        ti.store(df.add(2 * i + V::N));
        i += V::N;
    }
}

// Precomputed double-double factors for `w_n^(d * (odd * rev_{hi_bits}(h) + r_b))`:
// `block_dd[b] = w_n^(d * r_b)` and bit-doubled `h_low`/`h_mid` for `w_core^(d * rev_{hi_bits}(h))`.
struct ShiftBases {
    n: usize,
    odd: usize,
    core: usize,
    hi_bits: u32,
    runs_per_block: usize,
    d: usize,
    scale: f64,
    block_dd: [DdC; ODD_MAX],
    h_low: DdRoots,
    h_mid: DdRoots,
}

impl ShiftBases {
    #[inline(always)]
    unsafe fn new<V: Lanes>(n: usize, part: usize, twos: usize, run: usize, d: usize, scale: f64) -> Self {
        let odd = FFT_ODD_PARTS[part];
        let core = 1usize << twos;
        let r = run.trailing_zeros();
        let hi_bits = twos as u32 - r;
        let runs_per_block = core / run;
        let mut block_dd = [DdC::ONE; ODD_MAX];
        if odd > 1 {
            for (b, &r_b) in BLOCK_RESIDUES[part][..odd].iter().enumerate() {
                let idx = ((d as u128 * r_b as u128) % n as u128) as usize;
                block_dd[b] = root_dd(idx, n);
            }
        }
        let c_mask = core - 1;
        let root_h = |e: usize| root_dd(d.wrapping_mul(turned_bits(e, hi_bits)) & c_mask, core);
        let h_low = doubled_roots::<V>(runs_per_block.min(ANCHOR_BLOCK), root_h);
        let h_mid = doubled_roots::<V>((runs_per_block >> 6).clamp(1, ANCHOR_BLOCK), |s| root_h(s << 6));
        ShiftBases { n, odd, core, hi_bits, runs_per_block, d, scale, block_dd, h_low, h_mid }
    }

    #[inline(always)]
    fn base(&self, b: usize, h: usize) -> Complex {
        let h0 = h & (ANCHOR_BLOCK - 1);
        let h1 = (h >> 6) & (ANCHOR_BLOCK - 1);
        let h2 = h >> 12;
        let mut unit = self.block_dd[b];
        if h2 != 0 {
            let e = self.d.wrapping_mul(turned_bits(h2 << 12, self.hi_bits)) & (self.core - 1);
            unit = unit.mul(root_dd(e, self.core));
        }
        if h1 != 0 {
            unit = unit.mul(dd_at(&self.h_mid, h1));
        }
        if h0 != 0 {
            unit = unit.mul(dd_at(&self.h_low, h0));
        }
        let _ = self.n;
        scale_dd_round(unit, self.scale)
    }
}

// Compute the double-double shift root `w_n^(d * k)` at every stages'-order slot (for precision tests).
#[cfg(test)]
pub(crate) fn twist_factors_for_test(n: usize, d: usize, scale: f64, twist_run: usize) -> std::vec::Vec<Complex> {
    let (part, twos) = size_parts(n).expect("valid transform size");
    let core = 1usize << twos;
    let run = twist_run.min(core);
    let mut out = std::vec![Complex::ZERO; n];
    if run <= 256 {
        let mut buf = [Complex::ZERO; 256];
        fill_twist_test(&mut out, d, scale, part, twos, &mut buf[..run]);
    } else {
        let mut buf = [Complex::ZERO; MAX_TWIST_RUN];
        fill_twist_test(&mut out, d, scale, part, twos, &mut buf[..run]);
    }
    out
}

#[cfg(test)]
#[inline(always)]
unsafe fn fill_twist_test_on<V: Lanes>(
    out: &mut [Complex],
    d: usize,
    scale: f64,
    part: usize,
    twos: usize,
    t_run: &mut [Complex],
) {
    let n = out.len();
    let run = t_run.len();
    fill_twist_run_dd::<V>(t_run, d);
    let bases = ShiftBases::new::<V>(n, part, twos, run, d, scale);
    let whole = run - run % V::N;
    let tp = t_run.as_ptr();
    let tf = tp as *const f64;
    let op = out.as_mut_ptr();
    for b in 0..bases.odd {
        let block_off = b * bases.core;
        for h in 0..bases.runs_per_block {
            let base = bases.base(b, h);
            let bv = (V::splat(base.re), V::splat(base.im));
            let oo = op.add(block_off + h * run);
            let mut i = 0;
            while i < whole {
                let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
                V::store_complex(oo.add(i), w.0, w.1);
                i += V::N;
            }
            while i < run {
                *oo.add(i) = *tp.add(i) * base;
                i += 1;
            }
        }
    }
}

#[cfg(test)]
by_arch!(
    fn fill_twist_test<>(
        out: &mut [Complex],
        d: usize,
        scale: f64,
        part: usize,
        twos: usize,
        t_run: &mut [Complex],
    ) => fill_twist_test_on
);

// In-place shift `a[k] *= w_n^(d * k)`.
#[inline(always)]
unsafe fn shift_in_place_buf_on<V: Lanes>(
    a: &mut [Complex],
    d: usize,
    part: usize,
    twos: usize,
    t_run: &mut [Complex],
) -> (f64, f64) {
    let n = a.len();
    let run = t_run.len();
    fill_twist_run_dd::<V>(t_run, d);
    let bases = ShiftBases::new::<V>(n, part, twos, run, d, 1.0);
    let whole = run - run % V::N;
    let tp = t_run.as_ptr();
    let tf = tp as *const f64;
    let ap = a.as_mut_ptr();
    let mut norm = NormAcc::new();
    for b in 0..bases.odd {
        let block_off = b * bases.core;
        for h in 0..bases.runs_per_block {
            let base = bases.base(b, h);
            let bv = (V::splat(base.re), V::splat(base.im));
            let ao = ap.add(block_off + h * run);
            let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
            let mut i = 0;
            while i < whole {
                let av = V::load_complex(ao.add(i));
                let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
                let (re, im) = cmul(av, w);
                V::store_complex(ao.add(i), re, im);
                let sq = re.fmadd(re, im.vmul(im));
                sum_v = sum_v.vadd(sq);
                max_v = max_v.vmax(sq);
                i += V::N;
            }
            norm.fold_vec(sum_v, max_v);
            while i < run {
                let p = *ao.add(i) * (*tp.add(i) * base);
                *ao.add(i) = p;
                norm.push_scalar(p.norm_sqr());
                i += 1;
            }
        }
    }
    norm.finish()
}

by_arch!(
    fn shift_in_place_buf<>(
        a: &mut [Complex],
        d: usize,
        part: usize,
        twos: usize,
        t_run: &mut [Complex],
    ) -> (f64, f64) => shift_in_place_buf_on
);

fn shift_in_place(a: &mut [Complex], d: usize, twist_run: usize) -> (f64, f64) {
    let n = a.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let run = twist_run.min(1usize << twos);
    if run <= 256 {
        let mut buf = [Complex::ZERO; 256];
        shift_in_place_buf(a, d, part, twos, &mut buf[..run])
    } else {
        let mut buf = [Complex::ZERO; MAX_TWIST_RUN];
        shift_in_place_buf(a, d, part, twos, &mut buf[..run])
    }
}

// Shifted degree-1 linear accumulation: `acc += scale * w_n^(d * k) * x`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn add_linear_shifted_buf_on<V: Lanes, const FRESH: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    d: usize,
    scale: f64,
    part: usize,
    twos: usize,
    t_run: &mut [Complex],
) -> (f64, f64) {
    let n = acc.len();
    let run = t_run.len();
    fill_twist_run_dd::<V>(t_run, d);
    let bases = ShiftBases::new::<V>(n, part, twos, run, d, scale);
    let whole = run - run % V::N;
    let tp = t_run.as_ptr();
    let tf = tp as *const f64;
    let (ap, xp) = (acc.as_mut_ptr(), x.as_ptr());
    let mut norm = NormAcc::new();
    for b in 0..bases.odd {
        let block_off = b * bases.core;
        for h in 0..bases.runs_per_block {
            let base = bases.base(b, h);
            let bv = (V::splat(base.re), V::splat(base.im));
            let at = block_off + h * run;
            let (ao, xo) = (ap.add(at), xp.add(at));
            let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
            let mut i = 0;
            while i < whole {
                let p = V::load_complex(xo.add(i));
                let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
                let (re, im) = if FRESH {
                    cmul(p, w)
                } else {
                    let a = V::load_complex(ao.add(i));
                    (p.1.fnmadd(w.1, p.0.fmadd(w.0, a.0)), p.1.fmadd(w.0, p.0.fmadd(w.1, a.1)))
                };
                V::store_complex(ao.add(i), re, im);
                let sq = re.fmadd(re, im.vmul(im));
                sum_v = sum_v.vadd(sq);
                max_v = max_v.vmax(sq);
                i += V::N;
            }
            norm.fold_vec(sum_v, max_v);
            while i < run {
                let t = *xo.add(i) * (*tp.add(i) * base);
                let out = if FRESH { t } else { *ao.add(i) + t };
                *ao.add(i) = out;
                norm.push_scalar(out.norm_sqr());
                i += 1;
            }
        }
    }
    norm.finish()
}

by_arch!(
    fn add_linear_shifted_buf<const FRESH: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        d: usize,
        scale: f64,
        part: usize,
        twos: usize,
        t_run: &mut [Complex],
    ) -> (f64, f64) => add_linear_shifted_buf_on
);

fn add_linear_shifted<const FRESH: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    d: usize,
    scale: f64,
    twist_run: usize,
) -> (f64, f64) {
    let n = acc.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let run = twist_run.min(1usize << twos);
    if run <= 256 {
        let mut buf = [Complex::ZERO; 256];
        add_linear_shifted_buf::<FRESH>(acc, x, d, scale, part, twos, &mut buf[..run])
    } else {
        let mut buf = [Complex::ZERO; MAX_TWIST_RUN];
        add_linear_shifted_buf::<FRESH>(acc, x, d, scale, part, twos, &mut buf[..run])
    }
}

// Shifted bilinear (`!SQR`) or square (`SQR`) accumulation with fused measurements.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn add_shifted_with_buf_on<V: Lanes, const FRESH: bool, const SQR: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    d: usize,
    scale: f64,
    part: usize,
    twos: usize,
    t_run: &mut [Complex],
) -> (f64, f64, f64, f64) {
    let n = acc.len();
    let run = t_run.len();
    fill_twist_run_dd::<V>(t_run, d);
    let bases = ShiftBases::new::<V>(n, part, twos, run, d, scale);
    let whole = run - run % V::N;
    let tp = t_run.as_ptr();
    let tf = tp as *const f64;
    let (ap, xp) = (acc.as_mut_ptr(), x.as_ptr());
    let yp = if SQR { xp } else { y.as_ptr() };
    let mut norm = NormAcc::new();
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    for b in 0..bases.odd {
        let block_off = b * bases.core;
        for h in 0..bases.runs_per_block {
            let base = bases.base(b, h);
            let bv = (V::splat(base.re), V::splat(base.im));
            let at = block_off + h * run;
            let (ao, xo, yo) = (ap.add(at), xp.add(at), yp.add(at));
            let (mut sum_v, mut max_v) = (V::splat(0.0), V::splat(0.0));
            let (mut mx_v, mut my_v) = (V::splat(0.0), V::splat(0.0));
            let mut i = 0;
            while i < whole {
                let xv = V::load_complex(xo.add(i));
                mx_v = mx_v.vmax(xv.0.fmadd(xv.0, xv.1.vmul(xv.1)));
                let p = if SQR {
                    csqr(xv)
                } else {
                    let yv = V::load_complex(yo.add(i));
                    my_v = my_v.vmax(yv.0.fmadd(yv.0, yv.1.vmul(yv.1)));
                    cmul(xv, yv)
                };
                let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
                let (re, im) = if FRESH {
                    cmul(p, w)
                } else {
                    let a = V::load_complex(ao.add(i));
                    (p.1.fnmadd(w.1, p.0.fmadd(w.0, a.0)), p.1.fmadd(w.0, p.0.fmadd(w.1, a.1)))
                };
                V::store_complex(ao.add(i), re, im);
                let sq = re.fmadd(re, im.vmul(im));
                sum_v = sum_v.vadd(sq);
                max_v = max_v.vmax(sq);
                i += V::N;
            }
            norm.fold_vec(sum_v, max_v);
            max_x = max_x.max(reduce_max_vec(mx_v));
            if !SQR {
                max_y = max_y.max(reduce_max_vec(my_v));
            }
            while i < run {
                let xv = *xo.add(i);
                max_x = max_x.max(xv.norm_sqr());
                let prod = if SQR {
                    let (re, im) = csqr::<f64>((xv.re, xv.im));
                    Complex { re, im }
                } else {
                    let yv = *yo.add(i);
                    max_y = max_y.max(yv.norm_sqr());
                    xv * yv
                };
                let t = prod * (*tp.add(i) * base);
                let out = if FRESH { t } else { *ao.add(i) + t };
                *ao.add(i) = out;
                norm.push_scalar(out.norm_sqr());
                i += 1;
            }
        }
    }
    let (sum_sq, max_sq) = norm.finish();
    (max_x, if SQR { max_x } else { max_y }, sum_sq, max_sq)
}

by_arch!(
    fn add_shifted_with_buf<const FRESH: bool, const SQR: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        y: &[Complex],
        d: usize,
        scale: f64,
        part: usize,
        twos: usize,
        t_run: &mut [Complex],
    ) -> (f64, f64, f64, f64) => add_shifted_with_buf_on
);

fn add_shifted<const FRESH: bool, const SQR: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    d: usize,
    scale: f64,
    twist_run: usize,
) -> (f64, f64, f64, f64) {
    let n = acc.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let run = twist_run.min(1usize << twos);
    if run <= 256 {
        let mut buf = [Complex::ZERO; 256];
        add_shifted_with_buf::<FRESH, SQR>(acc, x, y, d, scale, part, twos, &mut buf[..run])
    } else {
        let mut buf = [Complex::ZERO; MAX_TWIST_RUN];
        add_shifted_with_buf::<FRESH, SQR>(acc, x, y, d, scale, part, twos, &mut buf[..run])
    }
}

// -----------------------------------------------------------------------------
// SIMD inversion scaling & certified rounding kernels
// -----------------------------------------------------------------------------

#[inline(always)]
unsafe fn scale_copy_band_on<V: Lanes>(src: &[Complex], dst: &mut [Complex], inv_s: f64) {
    debug_assert!(src.len() == dst.len());
    let len = src.len() * 2;
    let sp = src.as_ptr() as *const f64;
    let dp = dst.as_mut_ptr() as *mut f64;
    let inv = V::splat(inv_s);
    let step = 2 * V::N;
    let whole2 = len - len % step;
    let mut i = 0;
    while i < whole2 {
        V::load(sp.add(i)).vmul(inv).store(dp.add(i));
        V::load(sp.add(i + V::N)).vmul(inv).store(dp.add(i + V::N));
        i += step;
    }
    while i + V::N <= len {
        V::load(sp.add(i)).vmul(inv).store(dp.add(i));
        i += V::N;
    }
    while i < len {
        *dp.add(i) = *sp.add(i) * inv_s;
        i += 1;
    }
}

by_arch!(fn scale_copy_band<>(src: &[Complex], dst: &mut [Complex], inv_s: f64) => scale_copy_band_on);

// Scale `src` by `inv_s` (separately rounded multiply on every backend), round to nearest even,
// write to `dst`, and return `(max_dist, max_abs)` (with `max_dist == 0` when `!CHECK`).
#[inline(always)]
unsafe fn scale_round_complex_on<V: Lanes, const CHECK: bool>(
    src: &[Complex],
    dst: &mut [Complex],
    inv_s: f64,
) -> (f64, f64) {
    debug_assert!(src.len() == dst.len());
    let len = src.len() * 2;
    let sp = src.as_ptr() as *const f64;
    let dp = dst.as_mut_ptr() as *mut f64;
    let inv = V::splat(inv_s);
    let whole = len - len % V::N;
    let (mut dist_v, mut abs_v) = (V::splat(0.0), V::splat(0.0));
    let mut i = 0;
    while i < whole {
        let s = V::load(sp.add(i)).vmul(inv);
        let r = s.vround();
        abs_v = abs_v.vmax(r.vabs());
        if CHECK {
            dist_v = dist_v.vmax(s.vsub(r).vabs());
        }
        r.store(dp.add(i));
        i += V::N;
    }
    let mut max_dist = if CHECK { reduce_max_vec(dist_v) } else { 0.0 };
    let mut max_abs = reduce_max_vec(abs_v);
    while i < len {
        let s = *sp.add(i) * inv_s;
        let r = super::simd::round_ties_even(s);
        max_abs = max_abs.max(abs_f64(r));
        if CHECK {
            max_dist = max_dist.max(abs_f64(s - r));
        }
        *dp.add(i) = r;
        i += 1;
    }
    (max_dist, max_abs)
}

by_arch!(
    fn scale_round_complex<const CHECK: bool>(
        src: &[Complex],
        dst: &mut [Complex],
        inv_s: f64,
    ) -> (f64, f64) => scale_round_complex_on
);

// Scale real parts of `src` by `inv_s`, round to nearest even into `i64`, and when `CHECK`
// measure `max(|s_re - r_re|, |s_im|)` (proving imaginary residue rounds to 0 as well).
#[inline(always)]
unsafe fn scale_round_i64_on<V: Lanes, const CHECK: bool>(
    src: &[Complex],
    dst: &mut [i64],
    inv_s: f64,
) -> (f64, f64) {
    debug_assert!(src.len() == dst.len());
    let len = src.len();
    let sp = src.as_ptr();
    let inv = V::splat(inv_s);
    let whole = len - len % V::N;
    let (mut dist_v, mut abs_v) = (V::splat(0.0), V::splat(0.0));
    let mut ctmp = [Complex::ZERO; MAX_LANES];
    let mut i = 0;
    while i < whole {
        let (re, im) = V::load_complex(sp.add(i));
        let s_re = re.vmul(inv);
        let r_re = s_re.vround();
        abs_v = abs_v.vmax(r_re.vabs());
        if CHECK {
            let s_im = im.vmul(inv);
            dist_v = dist_v.vmax(s_re.vsub(r_re).vabs()).vmax(s_im.vabs());
        }
        // `store_complex` restores natural lane order from `load_complex` on every backend.
        V::store_complex(ctmp.as_mut_ptr(), r_re, r_re);
        for (j, c) in ctmp[..V::N].iter().enumerate() {
            dst[i + j] = c.re as i64;
        }
        i += V::N;
    }
    let mut max_dist = if CHECK { reduce_max_vec(dist_v) } else { 0.0 };
    let mut max_abs = reduce_max_vec(abs_v);
    while i < len {
        let c = *sp.add(i);
        let s_re = c.re * inv_s;
        let r_re = super::simd::round_ties_even(s_re);
        max_abs = max_abs.max(abs_f64(r_re));
        if CHECK {
            let s_im = c.im * inv_s;
            max_dist = max_dist.max(abs_f64(s_re - r_re)).max(abs_f64(s_im));
        }
        dst[i] = r_re as i64;
        i += 1;
    }
    (max_dist, max_abs)
}

by_arch!(
    fn scale_round_i64<const CHECK: bool>(
        src: &[Complex],
        dst: &mut [i64],
        inv_s: f64,
    ) -> (f64, f64) => scale_round_i64_on
);
