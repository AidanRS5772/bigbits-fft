//! Reusable complex spectra for batches of products, linear combinations, and middle products:
//! each operand transformed once, operations accumulated in stages' order with dynamic error
//! tracking, and inverted once (approximately or with exact integer certification).

use core::mem::MaybeUninit;

use super::bound::{is_prescaled, transform_rhos, SpectrumError, NORM_BLOCK, NORM_FACTOR};
use super::par::{self, SendMutPtr, SendPtr, PAR_SLAB_ALIGN};
use super::product::zero_complex_par;
use super::simd::{
    abs_f64, by_arch, cmul, cmul_conj, csqr, is_exact_int, magic_unbias_i64, max_nan, root_dd_on, round_ties_even,
    up_add_nonneg, up_mul_nonneg, up_sqrt, Complex, Dd, DdC, Lanes, MAX_LANES, ROUND_MAGIC,
};
use super::size::{
    fft_table_points, find_fft_size, place_data, plan_shape, size_parts, spectrum_points, FftError, Shape, COMPLEX_SPECTRUM_LINE,
    COMPLEX_TABLE_LINE, FFT_ODD_PARTS,
};
use super::transform::{
    core_2_par, pow2_zp_cutoff, transform_par, transform_with_tables_par, turned_bits, StageTables, BLOCK_RESIDUES, ODD_MAX,
};
use super::twiddles::{
    dd_at_ptr, dd_products_on, fill_dd_powers_on, round_products_raw_on, with_tables, FftBackward, FftForward,
    table_anchor, SliceFftTwiddles, Tables, ANCHOR_BLOCK,
};
use super::Tuning;

const MAX_EXACT_INT: f64 = (1u64 << 53) as f64;
const MAGIC_INT_LIMIT: f64 = (1u64 << 51) as f64;

/// Whether a term adds to or subtracts from a spectrum accumulator.
///
/// The `*_shifted` operations ([`Spectrum::add_shifted`], [`Spectrum::mul_add_shifted`],
/// [`Spectrum::sqr_add_shifted`]) multiply their term by `scale` for `Plus` and by `-scale` for
/// `Minus`, so the two signs compose: a negative `scale` with `Minus` adds. For example
/// `acc.add_shifted(&x, 0, -2.0, Sign::Minus)` is `acc += 2 x`. Pass the magnitude in `scale` and
/// the direction in `Sign`, or keep `Sign::Plus` and sign `scale` itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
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
    rho_f: f64,
    rho_b: f64,
    lent: Option<SliceFftTwiddles<'t>>,
    tuning: Tuning,
}

impl SpectrumPlan<'static> {
    /// Plan spectra of `shape` on the process's cached twiddle tables (`std` feature; without
    /// `std`, use [`SpectrumPlan::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(shape: Shape, tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        let (rho_f, rho_b) = transform_rhos(size);
        Ok(SpectrumPlan { shape, size, len, rho_f, rho_b, lent: None, tuning: *tuning })
    }

    /// The `Complex` entries of twiddle tables [`new_in`](SpectrumPlan::new_in) requires for `shape`.
    pub fn table_len(shape: Shape) -> Result<usize, FftError> {
        Ok(fft_table_points(plan_shape(shape)?.0))
    }

    /// The least supported cyclic length `n >= min` (`o * 2^k` with `o` in
    /// `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`).
    pub fn cyclic_len(min: usize) -> Result<usize, FftError> {
        find_fft_size(min).ok_or(FftError::TooLarge { coefficients: min })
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
    /// touches the process cache and allocates nothing. See [`Complex`] on lending `u64` words.
    ///
    /// # Panics
    ///
    /// If `shape` plans and `tables` is shorter than its [`table_len`](SpectrumPlan::table_len).
    pub fn new_in(shape: Shape, tables: &'t mut [Complex], tuning: &Tuning) -> Result<Self, FftError> {
        let (size, len) = plan_shape(shape)?;
        let (rho_f, rho_b) = transform_rhos(size);
        let lent = (size > 0).then(|| SliceFftTwiddles::build(size, tables));
        Ok(SpectrumPlan { shape, size, len, rho_f, rho_b, lent, tuning: *tuning })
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

    /// The `Complex` entries one spectrum occupies in storage: the internal transform size, and
    /// room to start it on a 64-byte boundary wherever the storage starts (0 for an empty plan):
    /// up to 3, or from 1024 points up to 255, to start it half a 4 KiB page from the plan's
    /// tables (see [`Product::scratch_len`](crate::Product::scratch_len)). The start is chosen
    /// from where the storage and the tables are, and the results never depend on it.
    pub fn spectrum_len(&self) -> usize {
        spectrum_points(self.size)
    }

    // Where a spectrum of this plan starts in its storage (`size::place_data`).
    #[inline(always)]
    pub(crate) fn place<'s>(&self, buf: &'s mut [Complex]) -> &'s mut [Complex] {
        place_data(buf, self.size, table_anchor(self.lent.as_ref()))
    }

    // The address of the `core_even` table this plan's transforms read: lent, or fetched from the cache.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn core_even_at(&self) -> usize {
        match &self.lent {
            Some(lent) => lent.core_even().as_ptr() as usize,
            None => super::twiddles::dyn_fft_table(self.size).core_even().as_ptr() as usize,
        }
    }

    #[inline(always)]
    fn is_cyclic(&self) -> bool {
        matches!(self.shape, Shape::Cyclic { .. })
    }

    /// An empty accumulator spectrum in `storage`: touches no memory until its first term.
    ///
    /// # Panics
    ///
    /// If `storage` holds fewer than [`spectrum_len`](Self::spectrum_len) points.
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let buf = storage.points();
        let need = self.spectrum_len();
        assert!(buf.len() >= need, "a spectrum takes {need} Complex points and was lent {}", buf.len());
        let points = if self.size == 0 { &mut [] } else { &mut self.place(buf)[..self.size] };
        Spectrum { plan: self, points, reach: 0, err: SpectrumError::ZERO, max_sq: MaxSq::unknown() }
    }

    /// Transform complex sequence `x` (`self.takes(x.len())`) into `storage`.
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len())`, or if `storage` holds fewer than
    /// [`spectrum_len`](Self::spectrum_len) points.
    pub fn forward<'a>(&'a self, x: &[Complex], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let mut s = self.zeroed(storage);
        self.forward_into(x, &mut s);
        s
    }

    /// Transform complex sequence `x` (`self.takes(x.len())`), overwriting existing spectrum `dst`.
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len())`, or if `dst` belongs to a plan that is not
    /// interchangeable with this one (see [`Spectrum`]).
    pub fn forward_into(&self, x: &[Complex], dst: &mut Spectrum<'_>) {
        let budget = par::effective_threads(&self.tuning);
        self.forward_with(x.len(), dst, budget, |pts| {
            let (n2, n1, ei, er, az) = load_complex_and_norms_par(x, pts, &self.tuning, budget);
            (n2, n1, 0.0, 0.0, ei, er, az)
        });
    }

    /// Transform real `f64` sequence `x` (`self.takes(x.len())`) into `storage`.
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len())`, or if `storage` holds fewer than
    /// [`spectrum_len`](Self::spectrum_len) points.
    pub fn forward_real<'a>(&'a self, x: &[f64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let mut s = self.zeroed(storage);
        self.forward_real_into(x, &mut s);
        s
    }

    /// Transform real `f64` sequence `x` (`self.takes(x.len())`), overwriting existing spectrum `dst`.
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len())`, or if `dst` belongs to a plan that is not
    /// interchangeable with this one (see [`Spectrum`]).
    pub fn forward_real_into(&self, x: &[f64], dst: &mut Spectrum<'_>) {
        let budget = par::effective_threads(&self.tuning);
        self.forward_with(x.len(), dst, budget, |pts| {
            let (n2, n1, ei, az) = load_real_and_norms_par(x, pts, &self.tuning, budget);
            (n2, n1, 0.0, 0.0, ei, true, az)
        });
    }

    /// Transform signed integer sequence `x` (`self.takes(x.len())`) into `storage`.
    /// Values that convert to `f64` exactly (every `|v| <= 2^53`, and larger multiples of their ulp
    /// such as `2^54` or `i64::MIN`) load exactly and keep `is_exact_int() == true`, as with
    /// [`forward_real`](Self::forward_real) on the same values. Others are rounded to the nearest
    /// `f64` and clear it; the rounding is counted in `error_bound()`.
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len())`, or if `storage` holds fewer than
    /// [`spectrum_len`](Self::spectrum_len) points.
    pub fn forward_i64<'a>(&'a self, x: &[i64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let mut s = self.zeroed(storage);
        self.forward_i64_into(x, &mut s);
        s
    }

    /// Transform signed integer sequence `x` (`self.takes(x.len())`), overwriting existing spectrum `dst`.
    ///
    /// # Panics
    ///
    /// Unless [`takes`](Self::takes)`(x.len())`, or if `dst` belongs to a plan that is not
    /// interchangeable with this one (see [`Spectrum`]).
    pub fn forward_i64_into(&self, x: &[i64], dst: &mut Spectrum<'_>) {
        let budget = par::effective_threads(&self.tuning);
        self.forward_with(x.len(), dst, budget, |pts| {
            let (n2, n1, q2, q1, ei, az) = load_i64_and_norms_par(x, pts, &self.tuning, budget);
            (n2, n1, q2, q1, ei, true, az)
        });
    }

    fn forward_with(
        &self,
        input_len: usize,
        dst: &mut Spectrum<'_>,
        budget: usize,
        load: impl FnOnce(&mut [Complex]) -> (f64, f64, f64, f64, bool, bool, bool) + Send,
    ) {
        self.check_plan(dst);
        dst.max_sq.forget();
        assert!(
            self.takes(input_len),
            "a spectrum plan of {} coefficients was given {} inputs",
            self.len,
            input_len
        );
        if input_len == 0 {
            dst.clear();
            return;
        }
        let n = self.size;
        let want_enter = budget >= 2
            && (par::fft_workers(n, budget, &self.tuning) >= 2
                || par::linear_workers(n, budget, &self.tuning) >= 2);
        let res = par::enter(want_enter, || {
            let (norm2, norm1, quant2, quant1, exact_int, exact_real, all_zero) = load(dst.points);
            if all_zero {
                return None;
            }
            if n >= 2 {
                with_tables!(self.lent, n, |tw| {
                    if n.is_power_of_two() {
                        let cutoff = pow2_zp_cutoff(n);
                        let zp = input_len <= cutoff;
                        let fill = if zp { cutoff } else { n };
                        zero_complex_par(&mut dst.points[input_len..fill], &self.tuning, budget);
                        core_2_par::<FftForward>(dst.points, tw.top_rad2(), tw.core_even(), &self.tuning, zp, budget);
                    } else {
                        let tables = StageTables::of(n, tw);
                        let cutoff = tables.zp_cutoff();
                        let zp = input_len <= cutoff;
                        let fill = if zp { cutoff } else { n };
                        zero_complex_par(&mut dst.points[input_len..fill], &self.tuning, budget);
                        transform_with_tables_par::<FftForward>(dst.points, &tables, &self.tuning, zp, budget);
                    }
                });
            }
            Some((norm2, norm1, quant2, quant1, exact_int, exact_real))
        });
        let Some((norm2, norm1, quant2, quant1, exact_int, exact_real)) = res else {
            dst.clear();
            return;
        };
        dst.reach = input_len;
        dst.err = SpectrumError::from_forward(
            n,
            self.rho_f,
            self.rho_b,
            norm2,
            norm1,
            quant2,
            quant1,
            exact_int,
            exact_real,
        );
    }

    /// Invert `s` into `out` (at most [`len`](Self::len) elements, starting from coefficient 0).
    ///
    /// `s` is taken by value because the backward FFT runs in place in its storage: once inverted,
    /// its points no longer hold a spectrum. To keep one, [`copy_from`](Spectrum::copy_from) it into
    /// other storage first. A zero spectrum writes zeros and runs no transform.
    ///
    /// # Panics
    ///
    /// See [`invert_band`](Self::invert_band) (with `from = 0`): on a linear or span plan this
    /// panics when any term reaches past [`len`](Self::len), even for an empty `out`.
    pub fn invert(&self, s: Spectrum<'_>, out: &mut [Complex]) {
        self.invert_band(s, 0, out);
    }

    /// Invert `s` and read coefficients `[from..from + out.len())`: exact on linear/span plans
    /// where `from + out.len() <= self.len()` and no term reaches `self.len()` past `from` (what
    /// wraps lands below `from`), and on cyclic plans for any `[from..from + out.len())` within
    /// `0..n`. A poisoned spectrum, one a non-finite input or scale or a magnitude that risks
    /// overflow entered (its [`error_bound`](Spectrum::error_bound) is `+Inf`), writes NaN when no
    /// term reaches it. One some term still reaches is inverted approximately: it may write finite
    /// values (a finite input past the overflow limit inverts close to its exact values) or
    /// non-finite ones.
    ///
    /// # Panics
    ///
    /// - if `s` belongs to a plan that is not interchangeable with this one (see [`Spectrum`]);
    /// - if `from + out.len()` is past [`len`](Self::len);
    /// - on a linear or span plan, if a term reaches past `from + len()`, so that it would wrap onto
    ///   the band ([`Spectrum::will_wrap`]`(from)`), whatever `out.len()` is, `0` included.
    pub fn invert_band(&self, s: Spectrum<'_>, from: usize, out: &mut [Complex]) {
        let nan = Complex::new(f64::NAN, f64::NAN);
        let budget = par::effective_threads(&self.tuning);
        self.invert_band_with(s, from, out, Complex::ZERO, nan, budget, |src, dst, inv| {
            scale_round_complex_par::<false, false, false>(src, dst, inv, &self.tuning, budget);
        });
    }

    /// Invert `s` into real `out` (at most [`len`](Self::len) elements, starting from coefficient
    /// 0): the real parts [`invert`](Self::invert) would write, with its panics. Nothing checks
    /// that the imaginary parts it drops are small.
    pub fn invert_real(&self, s: Spectrum<'_>, out: &mut [f64]) {
        self.invert_band_real(s, 0, out);
    }

    /// Band version of [`invert_real`](Self::invert_real), reading `[from..from + out.len())`: the
    /// real parts [`invert_band`](Self::invert_band) would write, with its panics.
    pub fn invert_band_real(&self, s: Spectrum<'_>, from: usize, out: &mut [f64]) {
        let budget = par::effective_threads(&self.tuning);
        self.invert_band_with(s, from, out, 0.0, f64::NAN, budget, |src, dst, inv| {
            scale_real_band_par(src, dst, inv, &self.tuning, budget);
        });
    }

    // The approximate inverse: a zero spectrum writes `zero` and a poisoned zero spectrum, whose
    // points are stale, writes `nan`; any other runs the backward FFT in its own points and
    // `write`s the band scaled by `1 / n`.
    #[allow(clippy::too_many_arguments)]
    fn invert_band_with<T: Copy + Send>(
        &self,
        s: Spectrum<'_>,
        from: usize,
        out: &mut [T],
        zero: T,
        nan: T,
        budget: usize,
        write: impl FnOnce(&[Complex], &mut [T], f64) + Send,
    ) {
        self.check_invert(&s, from, out.len());
        if out.is_empty() {
            return;
        }
        if s.reach == 0 {
            out.fill(if s.is_poisoned_zero() { nan } else { zero });
            return;
        }
        let points = s.points;
        let want_enter = budget >= 2
            && (par::fft_workers(self.size, budget, &self.tuning) >= 2
                || par::linear_workers(out.len(), budget, &self.tuning) >= 2);
        par::enter(want_enter, || {
            with_tables!(self.lent, self.size, |tw| {
                transform_par::<FftBackward>(points, tw, &self.tuning, budget);
            });
            write(&points[from..from + out.len()], out, 1.0 / self.size as f64);
        });
    }

    /// Invert `s` into `out` and round every coefficient to its exact Gaussian integer, proving
    /// exactness via [`Spectrum::error_bound`] (and measuring rounding distance when the bound is
    /// in `[0.5, 1)`).
    ///
    /// # Errors
    ///
    /// [`FftError::UnprovenSpectrum`], with `out.len()`, in two ways:
    /// - **before the backward FFT**, leaving `out` untouched, when the spectrum is not known to
    ///   invert to Gaussian integers, or is poisoned, or has `error_bound() >= 1.0`;
    /// - **after it**, when the bound is in `[0.5, 1)` and the bound plus the measured rounding
    ///   distance reaches 1, or a rounded value's magnitude reaches `2^53`. `out` has then been
    ///   written, and its contents are unspecified.
    ///
    /// Either way `s` is spent, as in [`invert`](Self::invert).
    ///
    /// # Panics
    ///
    /// As [`invert_band`](Self::invert_band) does, before any `Err`.
    pub fn invert_exact(&self, s: Spectrum<'_>, out: &mut [Complex]) -> Result<(), FftError> {
        self.invert_band_exact(s, 0, out)
    }

    /// Band version of [`invert_exact`](Self::invert_exact), reading `[from..from + out.len())`,
    /// with its errors and panics.
    pub fn invert_band_exact(&self, s: Spectrum<'_>, from: usize, out: &mut [Complex]) -> Result<(), FftError> {
        let budget = par::effective_threads(&self.tuning);
        self.invert_band_certified(s, from, out, Complex::ZERO, false, MAX_EXACT_INT, budget, |src, dst, inv, chk, abs| {
            match (chk, abs) {
                (false, false) => scale_round_complex_par::<true, false, false>(src, dst, inv, &self.tuning, budget),
                (false, true) => scale_round_complex_par::<true, false, true>(src, dst, inv, &self.tuning, budget),
                (true, false) => scale_round_complex_par::<true, true, false>(src, dst, inv, &self.tuning, budget),
                (true, true) => scale_round_complex_par::<true, true, true>(src, dst, inv, &self.tuning, budget),
            }
        })
    }

    /// Invert a real integer-valued spectrum `s` into `out` (`&mut [i64]`), proving exactness
    /// as [`invert_exact`](Self::invert_exact) does.
    ///
    /// # Errors
    ///
    /// [`FftError::UnprovenSpectrum`], with `out.len()`, in two ways:
    /// - **before the backward FFT**, leaving `out` untouched, when the spectrum is not known to
    ///   invert to real integers, or is poisoned, or has `error_bound() >= 1.0`;
    /// - **after it**, when the bound is in `[0.5, 1)` and the bound plus the measured rounding
    ///   distance reaches 1, or a rounded value's magnitude reaches `2^53`. `out` has then been
    ///   written, and its contents are unspecified.
    ///
    /// Either way `s` is spent, as in [`invert`](Self::invert).
    ///
    /// # Panics
    ///
    /// As [`invert_band`](Self::invert_band) does, before any `Err`.
    pub fn invert_i64(&self, s: Spectrum<'_>, out: &mut [i64]) -> Result<(), FftError> {
        self.invert_band_i64(s, 0, out)
    }

    /// Band version of [`invert_i64`](Self::invert_i64), reading `[from..from + out.len())`, with
    /// its errors and panics.
    pub fn invert_band_i64(&self, s: Spectrum<'_>, from: usize, out: &mut [i64]) -> Result<(), FftError> {
        let budget = par::effective_threads(&self.tuning);
        self.invert_band_certified(s, from, out, 0, true, MAGIC_INT_LIMIT, budget, |src, dst, inv, chk, abs| {
            match (chk, abs) {
                (false, false) => scale_round_i64_par::<false, false>(src, dst, inv, &self.tuning, budget),
                (false, true) => scale_round_i64_par::<false, true>(src, dst, inv, &self.tuning, budget),
                (true, false) => scale_round_i64_par::<true, false>(src, dst, inv, &self.tuning, budget),
                (true, true) => scale_round_i64_par::<true, true>(src, dst, inv, &self.tuning, budget),
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn invert_band_certified<T: Copy + Send>(
        &self,
        s: Spectrum<'_>,
        from: usize,
        out: &mut [T],
        zero: T,
        need_real: bool,
        abs_limit: f64,
        budget: usize,
        round_band: impl FnOnce(&[Complex], &mut [T], f64, bool, bool) -> (f64, f64) + Send,
    ) -> Result<(), FftError> {
        self.check_invert(&s, from, out.len());
        let bound = s.error_bound();
        if !(s.err.exact_int && (!need_real || s.err.exact_real) && bound < 1.0) {
            return Err(FftError::UnprovenSpectrum { len: out.len() });
        }
        // A poisoned spectrum has an infinite bound, so this zero is a true one.
        if s.reach == 0 || out.is_empty() {
            out.fill(zero);
            return Ok(());
        }
        let points = s.points;
        let inv = 1.0 / self.size as f64;
        // `|round(s_k)| <= |exact_k| + bound + 0.5 < a1 + bound + 1` proves `< abs_limit` a priori.
        let abs_ok = up_add_nonneg(up_add_nonneg(s.err.a1, bound), 1.0) < abs_limit;
        let want_enter = budget >= 2
            && (par::fft_workers(self.size, budget, &self.tuning) >= 2
                || par::linear_workers(out.len(), budget, &self.tuning) >= 2);
        let (max_dist, max_abs) = par::enter(want_enter, || {
            with_tables!(self.lent, self.size, |tw| {
                transform_par::<FftBackward>(points, tw, &self.tuning, budget);
            });
            round_band(&points[from..from + out.len()], out, inv, bound >= 0.5, !abs_ok)
        });
        if max_abs < MAX_EXACT_INT && (bound < 0.5 || bound + max_dist < 1.0) {
            Ok(())
        } else {
            Err(FftError::UnprovenSpectrum { len: out.len() })
        }
    }

    // Plans are interchangeable when they transform at the same size, both wrap or neither does,
    // and they produce the same length (so `Spectrum::will_wrap` answers for either).
    #[inline(always)]
    fn same_as(&self, other: &SpectrumPlan<'_>) -> bool {
        self.size == other.size && self.is_cyclic() == other.is_cyclic() && self.len == other.len
    }

    fn check_plan(&self, s: &Spectrum<'_>) {
        assert!(self.same_as(s.plan), "a spectrum of {:?} used with a plan of {:?}", s.plan.shape, self.shape);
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
}

/// The forward transform's relative 2-norm error factor `rho_f` at `plan`'s transform size.
pub fn forward_error_factor(plan: &SpectrumPlan<'_>) -> f64 {
    plan.rho_f
}

/// The backward transform's relative componentwise/1-norm error factor `rho_b` at `plan`'s size.
pub fn backward_error_factor(plan: &SpectrumPlan<'_>) -> f64 {
    plan.rho_b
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
///
/// # Panics
///
/// Spectra combine (every operation taking another `Spectrum`, and a plan's `*_into` and
/// `invert*`) only when their plans are interchangeable: the same transform size, both cyclic or
/// neither, and the same [`len`](SpectrumPlan::len). Plans made for equal shapes always are. Any
/// other pairing panics.
pub struct Spectrum<'a> {
    plan: &'a SpectrumPlan<'a>,
    points: &'a mut [Complex],
    // One past the highest linear coefficient a term can reach; 0 for a zero spectrum, whose
    // points are stale and overwritten by its next accumulation.
    reach: usize,
    err: SpectrumError,
    // Measured `max_k fl(|Z~_k|^2)` of `points`, while known.
    max_sq: MaxSq,
}

// The measured `max_k fl(re_k^2 + im_k^2)` of a spectrum's current points, once an operation has
// measured it (as an operand, or as the output it wrote), so later operations taking the spectrum as
// an operand skip re-measuring it (PERF-H3). `bound` reads it only through `meas_inf`, whose `4u`
// covers either kernel's evaluation (fused or not). Every write to the points replaces or forgets it,
// and only finite values are kept, so a NaN still reaches `bound` through a measure.
//
// A relaxed atomic, so an operand borrowed shared can keep what its first use measured: whichever
// thread stores, it stores the measure of the same unchanging points.
#[cfg(target_has_atomic = "64")]
struct MaxSq(core::sync::atomic::AtomicU64);

#[cfg(target_has_atomic = "64")]
impl MaxSq {
    // A NaN no measure is stored as.
    const UNKNOWN: u64 = u64::MAX;

    fn unknown() -> Self {
        MaxSq(core::sync::atomic::AtomicU64::new(Self::UNKNOWN))
    }

    #[inline(always)]
    fn get(&self) -> Option<f64> {
        let bits = self.0.load(core::sync::atomic::Ordering::Relaxed);
        if bits == Self::UNKNOWN { None } else { Some(f64::from_bits(bits)) }
    }

    // Keep `v`, just measured on the unchanged points of a shared operand.
    #[inline(always)]
    fn record(&self, v: f64) {
        if v.is_finite() {
            self.0.store(v.to_bits(), core::sync::atomic::Ordering::Relaxed);
        }
    }

    // The points were rewritten and `v` measured on them.
    #[inline(always)]
    fn set(&mut self, v: f64) {
        *self.0.get_mut() = if v.is_finite() { v.to_bits() } else { Self::UNKNOWN };
    }

    #[inline(always)]
    fn forget(&mut self) {
        *self.0.get_mut() = Self::UNKNOWN;
    }
}

// Without 64-bit atomics nothing is kept: every operation measures its operands.
#[cfg(not(target_has_atomic = "64"))]
struct MaxSq;

#[cfg(not(target_has_atomic = "64"))]
impl MaxSq {
    fn unknown() -> Self {
        MaxSq
    }

    #[inline(always)]
    fn get(&self) -> Option<f64> {
        None
    }

    #[inline(always)]
    fn record(&self, _: f64) {}

    #[inline(always)]
    fn set(&mut self, _: f64) {}

    #[inline(always)]
    fn forget(&mut self) {}
}

impl core::fmt::Debug for Spectrum<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Spectrum {{ size: {}, reach: {}, fresh: {}, error_bound: {:e} }}",
            self.plan.size,
            self.reach,
            self.is_zero(),
            self.error_bound()
        )
    }
}

impl Spectrum<'_> {
    /// One past the highest linear coefficient index any accumulated term reaches (0 when zero).
    ///
    /// It counts degrees as if nothing wrapped: a product adds its factors' reaches less one, a
    /// shift adds the shift. On a linear or span plan it decides whether a band can be inverted
    /// ([`will_wrap`](Self::will_wrap)). On a cyclic plan nothing is checked against it: it is not
    /// reduced modulo `n`, may exceed [`len`](SpectrumPlan::len), and saturates at `usize::MAX`
    /// (after repeated [`square`](Self::square), say); only whether it is 0 matters there.
    pub fn reach(&self) -> usize {
        self.reach
    }

    /// Whether this spectrum is identically zero (fresh or cleared). A poisoned spectrum, one a
    /// non-finite input or scale or a magnitude that risks overflow entered, is never zero, even
    /// when no term reaches it (say after adding it with scale `0.0`): its
    /// [`error_bound`](Self::error_bound) is `+Inf`, the exact inversions refuse it, and when no
    /// term reaches it [`SpectrumPlan::invert`] writes NaN.
    #[inline(always)]
    pub fn is_zero(&self) -> bool {
        self.reach == 0 && self.err.is_finite()
    }

    // No term reaches it, so its points are stale, but a non-finite input or scale or an
    // overflow-risk magnitude poisoned it:
    // every accumulation keeps it poisoned and inversion writes NaN.
    #[inline(always)]
    fn is_poisoned_zero(&self) -> bool {
        self.reach == 0 && !self.err.is_finite()
    }

    // Turn `self` into a poisoned zero: its points are stale from here on.
    #[inline(always)]
    fn poison(&mut self) {
        self.reach = 0;
        self.err = SpectrumError::POISON;
        self.max_sq.forget();
    }

    /// Rigorous uniform upper bound `B` on `max_k |out[k] - exact[k]|` if this spectrum were
    /// inverted now (`+Inf` if any non-finite input/scale or overflow-risk magnitude entered).
    pub fn error_bound(&self) -> f64 {
        self.err.invert_bound(self.plan.size, self.plan.rho_b)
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

    /// Reset this spectrum to zero, dropping any poison, without touching its buffer, ready for
    /// reuse as an accumulator.
    pub fn clear(&mut self) {
        self.reach = 0;
        self.err = SpectrumError::ZERO;
        self.max_sq.forget();
    }

    /// Copy `src`'s spectrum and error state into `self` (`O(n)`, avoids re-running `forward`).
    pub fn copy_from(&mut self, src: &Spectrum<'_>) {
        self.same(src);
        if src.reach != 0 {
            self.points.copy_from_slice(src.points);
        }
        self.reach = src.reach;
        self.err = src.err;
        match src.max_sq.get() {
            Some(m) => self.max_sq.set(m),
            None => self.max_sq.forget(),
        }
    }

    /// `self = -self` (exact, zero rounding error).
    pub fn neg(&mut self) {
        if self.reach != 0 {
            let budget = par::effective_threads(&self.plan.tuning);
            neg_run_par(self.points, &self.plan.tuning, budget);
        }
    }

    /// `self = conj(self)` (zero rounding error; corresponds to cyclic time-reversal + conjugation
    /// `x[-j mod n]`). Leaves [`reach`](Self::reach) as it is.
    ///
    /// # Panics
    ///
    /// On a linear or span plan when `self.reach() > 1`.
    pub fn conj(&mut self) {
        assert!(
            self.plan.is_cyclic() || self.reach <= 1,
            "conjugation wraps modulo the transform size; use `Shape::Cyclic`"
        );
        if self.reach != 0 {
            let budget = par::effective_threads(&self.plan.tuning);
            conj_run_par(self.points, &self.plan.tuning, budget);
        }
    }

    /// `self *= scale` (exact for powers of two and `0.0`).
    pub fn scale(&mut self, scale: f64) {
        let tuning = &self.plan.tuning;
        let budget = par::effective_threads(tuning);
        if scale == 0.0 || !scale.is_finite() {
            self.max_sq.forget();
        }
        if scale == 0.0 {
            if !self.err.is_finite() {
                if self.reach != 0 {
                    add_linear_plain_par::<true, false, true, false, false>(self.points, &[], Complex::ZERO, tuning, budget);
                }
                self.err = SpectrumError::POISON;
            } else {
                self.clear();
            }
            return;
        }
        if !scale.is_finite() {
            if self.reach != 0 {
                add_linear_plain_par::<true, false, true, false, false>(
                    self.points,
                    &[],
                    Complex::new(scale, 0.0),
                    tuning,
                    budget,
                );
            }
            self.err = SpectrumError::POISON;
            return;
        }
        if self.reach == 0 || scale == 1.0 {
            return;
        }
        if scale == -1.0 {
            neg_run_par(self.points, tuning, budget);
            return;
        }
        let (sum_sq, max_sq) = add_linear_plain_par::<true, false, true, false, false>(
            self.points,
            &[],
            Complex::new(scale, 0.0),
            tuning,
            budget,
        );
        self.max_sq.set(max_sq);
        self.err.scale_real(self.plan.size, scale);
        self.err.tighten_measured(self.plan.size, sum_sq, max_sq);
    }

    /// `self *= scale` for a complex scalar `scale`.
    pub fn scale_complex(&mut self, scale: Complex) {
        let tuning = &self.plan.tuning;
        let budget = par::effective_threads(tuning);
        if !(scale.re.is_finite() && scale.im.is_finite()) {
            if self.reach != 0 {
                add_linear_plain_par::<true, true, true, false, false>(self.points, &[], scale, tuning, budget);
            }
            self.err = SpectrumError::POISON;
            self.max_sq.forget();
            return;
        }
        if scale.im == 0.0 {
            self.scale(scale.re);
            return;
        }
        if self.reach == 0 {
            return;
        }
        let (sum_sq, max_sq) = add_linear_plain_par::<true, true, true, false, false>(self.points, &[], scale, tuning, budget);
        self.max_sq.set(max_sq);
        self.err.scale_complex(self.plan.size, scale);
        self.err.tighten_measured(self.plan.size, sum_sq, max_sq);
    }

    /// `self = shift(self, shift)` (multiplies polynomial by `z^shift`, cyclically mod `n`), adding
    /// `shift` to [`reach`](Self::reach).
    pub fn shift(&mut self, shift: usize) {
        if self.reach == 0 || self.plan.size == 0 {
            return;
        }
        let n = self.plan.size;
        let d = shift % n;
        if d != 0 {
            let tuning = &self.plan.tuning;
            let budget = par::effective_threads(tuning);
            let (_, _, sum_sq, max_sq) =
                add_shifted_par::<true, true, true, false, false>(self.points, &[], &[], d, 1.0, tuning, budget);
            self.max_sq.set(max_sq);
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
    ///
    /// [`Sign`] composes with the sign of `scale`: `(-2.0, Sign::Minus)` adds `+2` times the term.
    pub fn add_shifted(&mut self, x: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.same(x);
        if x.reach == 0 || scale == 0.0 {
            // The term is skipped, so its poison reaches no point: drop `self`'s points instead.
            if !scale.is_finite() || !x.err.is_finite() {
                self.poison();
            }
            return;
        }
        if self.is_poisoned_zero() {
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = x.reach.saturating_add(shift);
        let fresh = self.reach == 0;
        debug_assert!(!fresh || self.err.is_finite(), "a poisoned zero spectrum taken as fresh");
        let tuning = &self.plan.tuning;
        let budget = par::effective_threads(tuning);
        let (sum_sq, max_sq) = if d == 0 {
            let sc = Complex::new(signed_scale, 0.0);
            match (fresh, signed_scale == 1.0, signed_scale == -1.0) {
                (true, true, _) => add_linear_plain_par::<false, false, true, true, false>(self.points, x.points, sc, tuning, budget),
                (true, _, true) => add_linear_plain_par::<false, false, true, true, true>(self.points, x.points, sc, tuning, budget),
                (true, _, _) => add_linear_plain_par::<false, false, true, false, false>(self.points, x.points, sc, tuning, budget),
                (false, true, _) => add_linear_plain_par::<false, false, false, true, false>(self.points, x.points, sc, tuning, budget),
                (false, _, true) => add_linear_plain_par::<false, false, false, true, true>(self.points, x.points, sc, tuning, budget),
                (false, _, _) => add_linear_plain_par::<false, false, false, false, false>(self.points, x.points, sc, tuning, budget),
            }
        } else {
            let (_, _, s, m) = if fresh {
                add_shifted_par::<true, false, true, false, false>(self.points, x.points, &[], d, signed_scale, tuning, budget)
            } else {
                add_shifted_par::<true, false, false, false, false>(self.points, x.points, &[], d, signed_scale, tuning, budget)
            };
            (s, m)
        };
        self.max_sq.set(max_sq);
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
    ///
    /// [`Sign`] composes with the sign of `scale`: `(-2.0, Sign::Minus)` adds `+2` times the term.
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.bilinear_add::<false, false>(x, y, shift, scale, sign);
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
    ///
    /// [`Sign`] composes with the sign of `scale`: `(-2.0, Sign::Minus)` adds `+2` times the term.
    pub fn sqr_add_shifted(&mut self, x: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.bilinear_add::<true, false>(x, x, shift, scale, sign);
    }

    /// `self = self * y` (pointwise product in the spectrum = convolution).
    pub fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.mul_assign_impl::<false>(y);
    }

    /// `self = self^2` (pointwise square in the spectrum).
    pub fn square(&mut self) {
        if self.reach == 0 {
            return;
        }
        let tuning = &self.plan.tuning;
        let budget = par::effective_threads(tuning);
        let (max_sq_x, _, sum_sq, max_sq) = match self.max_sq.get() {
            Some(m) => {
                let (_, _, sum_sq, max_sq) =
                    add_plain_par::<true, true, true, false, true, false, false>(self.points, &[], &[], 1.0, tuning, budget);
                (m, m, sum_sq, max_sq)
            }
            None => add_plain_par::<true, true, true, false, true, false, true>(self.points, &[], &[], 1.0, tuning, budget),
        };
        self.max_sq.set(max_sq);
        self.err = SpectrumError::product(self.err, self.err, self.plan.size, true, max_sq_x, max_sq_x, sum_sq, max_sq);
        self.reach = self.reach.saturating_sub(1).saturating_mul(2).saturating_add(1);
    }

    /// `self = self * conj(y)` (cyclic cross-correlation).
    ///
    /// # Panics
    ///
    /// On a linear or span plan when `y.reach() > 1`.
    pub fn mul_conj_assign(&mut self, y: &Spectrum<'_>) {
        self.mul_assign_impl::<true>(y);
    }

    /// `self += x * conj(y)` (cyclic cross-correlation accumulation).
    ///
    /// # Panics
    ///
    /// On a linear or span plan when `y.reach() > 1`.
    pub fn mul_conj_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.bilinear_add::<false, true>(x, y, 0, 1.0, Sign::Plus);
    }

    fn mul_assign_impl<const CONJ: bool>(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        if CONJ {
            assert!(
                self.plan.is_cyclic() || y.reach <= 1,
                "conjugate multiplication wraps modulo the transform size; use `Shape::Cyclic`"
            );
        }
        if self.reach == 0 || y.reach == 0 {
            if !self.err.is_finite() || !y.err.is_finite() {
                self.poison();
            } else {
                self.clear();
            }
            return;
        }
        let tuning = &self.plan.tuning;
        let budget = par::effective_threads(tuning);
        let (max_sq_x, max_sq_y, sum_sq, max_sq) = match (self.max_sq.get(), y.max_sq.get()) {
            (Some(mx), Some(my)) => {
                let (_, _, sum_sq, max_sq) =
                    add_plain_par::<true, true, false, CONJ, true, false, false>(self.points, &[], y.points, 1.0, tuning, budget);
                (mx, my, sum_sq, max_sq)
            }
            _ => {
                let m = add_plain_par::<true, true, false, CONJ, true, false, true>(self.points, &[], y.points, 1.0, tuning, budget);
                y.max_sq.record(m.1);
                m
            }
        };
        self.max_sq.set(max_sq);
        self.err = SpectrumError::product(self.err, y.err, self.plan.size, false, max_sq_x, max_sq_y, sum_sq, max_sq);
        self.reach = self.reach.saturating_sub(1).saturating_add(y.reach);
    }

    fn bilinear_add<const SQR: bool, const CONJ: bool>(
        &mut self,
        x: &Spectrum<'_>,
        y: &Spectrum<'_>,
        shift: usize,
        scale: f64,
        sign: Sign,
    ) {
        self.same(x);
        if !SQR {
            self.same(y);
        }
        if CONJ {
            assert!(
                self.plan.is_cyclic() || y.reach <= 1,
                "conjugate multiplication wraps modulo the transform size; use `Shape::Cyclic`"
            );
        }
        if x.reach == 0 || (!SQR && y.reach == 0) || scale == 0.0 {
            // The term is skipped, so its poison reaches no point: drop `self`'s points instead.
            if !scale.is_finite() || !x.err.is_finite() || (!SQR && !y.err.is_finite()) {
                self.poison();
            }
            return;
        }
        if self.is_poisoned_zero() {
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = if SQR {
            x.reach.saturating_sub(1).saturating_mul(2).saturating_add(1)
        } else {
            x.reach.saturating_sub(1).saturating_add(y.reach)
        }
        .saturating_add(shift);
        let fresh = self.reach == 0;
        debug_assert!(!fresh || self.err.is_finite(), "a poisoned zero spectrum taken as fresh");
        let yp: &[Complex] = if SQR { &[] } else { y.points };
        let tuning = &self.plan.tuning;
        let budget = par::effective_threads(tuning);
        let known = (x.max_sq.get(), if SQR { x.max_sq.get() } else { y.max_sq.get() });
        let (max_sq_x, max_sq_y, sum_sq, max_sq) = match known {
            (Some(mx), Some(my)) => {
                let (_, _, sum_sq, max_sq) =
                    bilinear_kernel::<SQR, CONJ, false>(self.points, x.points, yp, fresh, d, signed_scale, tuning, budget);
                (mx, my, sum_sq, max_sq)
            }
            _ => {
                let m = bilinear_kernel::<SQR, CONJ, true>(self.points, x.points, yp, fresh, d, signed_scale, tuning, budget);
                x.max_sq.record(m.0);
                if !SQR {
                    y.max_sq.record(m.1);
                }
                m
            }
        };
        self.max_sq.set(max_sq);
        self.err = SpectrumError::mul_add_term(
            self.err,
            fresh,
            x.err,
            if SQR { x.err } else { y.err },
            n,
            SQR,
            d != 0,
            signed_scale,
            max_sq_x,
            max_sq_y,
            sum_sq,
            max_sq,
        );
        self.reach = self.reach.max(reach);
    }

    fn same(&self, other: &Spectrum<'_>) {
        assert!(
            self.plan.same_as(other.plan),
            "spectra of different plans combined: {:?} and {:?}",
            self.plan.shape,
            other.plan.shape
        );
    }
}

// The kernel of `bilinear_add`: `(max_sq_x, max_sq_y, sum_sq, max_sq)`, the operands' maxima only
// under `TRACK`. The shifted `TRACK = false` copies cost code size (about 70 KB per x86 backend) but
// were measured faster: skipping the operands' measure saves 3-16% of a shifted product on the M1
// from 256 points up.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bilinear_kernel<const SQR: bool, const CONJ: bool, const TRACK: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    fresh: bool,
    d: usize,
    signed_scale: f64,
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64, f64, f64) {
    if CONJ {
        if fresh {
            add_plain_par::<false, true, false, true, true, false, TRACK>(acc, x, y, 1.0, tuning, budget)
        } else {
            add_plain_par::<false, false, false, true, true, false, TRACK>(acc, x, y, 1.0, tuning, budget)
        }
    } else if d == 0 {
        let sc = signed_scale;
        match (fresh, sc == 1.0, sc == -1.0) {
            (true, true, _) => add_plain_par::<false, true, SQR, false, true, false, TRACK>(acc, x, y, sc, tuning, budget),
            (true, _, true) => add_plain_par::<false, true, SQR, false, true, true, TRACK>(acc, x, y, sc, tuning, budget),
            (true, _, _) => add_plain_par::<false, true, SQR, false, false, false, TRACK>(acc, x, y, sc, tuning, budget),
            (false, true, _) => add_plain_par::<false, false, SQR, false, true, false, TRACK>(acc, x, y, sc, tuning, budget),
            (false, _, true) => add_plain_par::<false, false, SQR, false, true, true, TRACK>(acc, x, y, sc, tuning, budget),
            (false, _, _) => add_plain_par::<false, false, SQR, false, false, false, TRACK>(acc, x, y, sc, tuning, budget),
        }
    } else if fresh {
        add_shifted_par::<false, false, true, SQR, TRACK>(acc, x, y, d, signed_scale, tuning, budget)
    } else {
        add_shifted_par::<false, false, false, SQR, TRACK>(acc, x, y, d, signed_scale, tuning, budget)
    }
}

/// `self += x`: [`Spectrum::add_assign`].
impl core::ops::AddAssign<&Spectrum<'_>> for Spectrum<'_> {
    fn add_assign(&mut self, x: &Spectrum<'_>) {
        self.add_shifted(x, 0, 1.0, Sign::Plus);
    }
}

/// `self -= x`: [`Spectrum::sub_assign`].
impl core::ops::SubAssign<&Spectrum<'_>> for Spectrum<'_> {
    fn sub_assign(&mut self, x: &Spectrum<'_>) {
        self.add_shifted(x, 0, 1.0, Sign::Minus);
    }
}

/// `self *= y`: [`Spectrum::mul_assign`].
impl core::ops::MulAssign<&Spectrum<'_>> for Spectrum<'_> {
    fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.mul_assign_impl::<false>(y);
    }
}

// -----------------------------------------------------------------------------
// Input loading with fused norm / integrality / reality tracking
// -----------------------------------------------------------------------------

const EXTREME_HI: f64 = f64::from_bits((1023 + 400) << 52);
const EXTREME_LO: f64 = f64::from_bits((1023 - 400) << 52);

// Finalize `(norm2, norm1, exact_int, all_zero)`, rescaling if `max_abs` lies outside `[2^-400, 2^400]`.
//
// The rescale is by an exact power of two, `2^600` below the window and `2^-600` above it, so the
// scaled maximum `m` lies in `[2^-474, 2^424]` (`1 / max_abs` overflows for `max_abs < 2^-1024`)
// and no square overflows. Scaling is exact except where it underflows (large branch, values
// below `2^-422`); underflowed scalings and squares add at most `2^-1075` per term, `n 2^-1075 <=
// 2^-1039` in all, which `NORM_FACTOR`'s `16u` slack absorbs on a sum `>= m^2 >= 2^-948`.
// `up_mul_nonneg` rounds the unscaled result upward (the small branch's may be subnormal).
fn finish_float_norms<T>(
    src: &[T],
    sum_sq: Dd,
    sum_l1: Dd,
    max_abs: f64,
    exact_int: bool,
    sq: impl Fn(&T, f64) -> f64,
) -> (f64, f64, bool, bool) {
    const UP_600: f64 = f64::from_bits((1023 + 600) << 52);
    const DN_600: f64 = f64::from_bits((1023 - 600) << 52);
    let l1_total = sum_l1.hi + sum_l1.lo;
    if !(l1_total.is_finite() && max_abs.is_finite()) {
        return (f64::INFINITY, f64::INFINITY, false, false);
    }
    if max_abs == 0.0 {
        return (0.0, 0.0, true, true);
    }
    let norm1 = up_mul_nonneg(l1_total, NORM_FACTOR);
    let norm2 = if !(EXTREME_LO..=EXTREME_HI).contains(&max_abs) {
        let (scale, unscale) = if max_abs < EXTREME_LO { (UP_600, DN_600) } else { (DN_600, UP_600) };
        let mut sum = Dd::ZERO;
        for chunk in src.chunks(NORM_BLOCK) {
            let mut s = 0.0f64;
            for c in chunk {
                s += sq(c, scale);
            }
            sum = sum.add(Dd { hi: s, lo: 0.0 });
        }
        up_mul_nonneg(unscale, up_sqrt(up_mul_nonneg(sum.hi + sum.lo, NORM_FACTOR)))
    } else {
        up_sqrt(up_mul_nonneg(sum_sq.hi + sum_sq.lo, NORM_FACTOR))
    };
    (norm2, norm1, exact_int, false)
}

#[inline(always)]
unsafe fn reduce_sum_vec<V: Lanes>(v: V) -> f64 {
    let mut lanes = [0.0f64; MAX_LANES];
    v.store(lanes.as_mut_ptr());
    let mut s = 0.0f64;
    for &x in &lanes[..V::N] {
        s += x;
    }
    s
}

#[inline(always)]
unsafe fn reduce_max_vec<V: Lanes>(v: V) -> f64 {
    let mut lanes = [0.0f64; MAX_LANES];
    v.store(lanes.as_mut_ptr());
    let mut m = 0.0f64;
    for &x in &lanes[..V::N] {
        m = max_nan(m, x);
    }
    m
}

// Copy `src` into `dst[..src.len()]` while accumulating blocked `(sum_sq, sum_l1, max_abs, exact_int, exact_real)`.
// The vector loop is specialised per block on `(exact_real, exact_int)`, so once either flag is
// false its lane checks (`vround` for integrality) stop running.
#[inline(always)]
unsafe fn load_complex_raw_on<V: Lanes>(src: &[Complex], dst: &mut [Complex]) -> (Dd, Dd, f64, bool, bool) {
    debug_assert!(dst.len() >= src.len());
    let (mut sum_sq, mut sum_l1, mut max_abs) = (Dd::ZERO, Dd::ZERO, 0.0f64);
    let (mut exact_int, mut exact_real) = (true, true);
    let mut off = 0;
    for chunk in src.chunks(NORM_BLOCK) {
        let len = chunk.len();
        let whole = len - len % V::N;
        let sp = chunk.as_ptr();
        let dp = dst.as_mut_ptr().add(off);
        let (sp_f, dp_f) = (sp as *const f64, dp as *mut f64);
        let (mut sq0, mut sq1) = (V::splat(0.0), V::splat(0.0));
        let (mut l1_0, mut l1_1) = (V::splat(0.0), V::splat(0.0));
        let (mut max0, mut max1) = (V::splat(0.0), V::splat(0.0));
        let (mut ni0, mut ni1) = (V::splat(0.0), V::splat(0.0));
        let mut im_v = V::splat(0.0);
        let mut i = 0;
        macro_rules! load_loop {
            ($check_im:expr, $check_int:expr) => {
                while i < whole {
                    let a = V::load(sp_f.add(2 * i));
                    let b = V::load(sp_f.add(2 * i + V::N));
                    a.store(dp_f.add(2 * i));
                    b.store(dp_f.add(2 * i + V::N));
                    if $check_im {
                        let (_, im) = V::load_complex(sp.add(i));
                        im_v = im_v.vmax(im.vabs());
                    }
                    let (aa, ab) = (a.vabs(), b.vabs());
                    sq0 = a.fmadd(a, sq0);
                    sq1 = b.fmadd(b, sq1);
                    l1_0 = l1_0.vadd(aa);
                    l1_1 = l1_1.vadd(ab);
                    max0 = max0.vmax(aa);
                    max1 = max1.vmax(ab);
                    if $check_int {
                        ni0 = ni0.vmax(a.vsub(a.vround()).vabs());
                        ni1 = ni1.vmax(b.vsub(b.vround()).vabs());
                    }
                    i += V::N;
                }
            };
        }
        match (exact_real, exact_int) {
            (true, true) => load_loop!(true, true),
            (true, false) => load_loop!(true, false),
            (false, true) => load_loop!(false, true),
            (false, false) => load_loop!(false, false),
        }
        // A NaN lane reads as `!= 0.0` and clears the flag.
        if exact_real && reduce_max_vec(im_v) != 0.0 {
            exact_real = false;
        }
        let mut bsq = reduce_sum_vec(sq0.vadd(sq1));
        let mut bl1 = reduce_sum_vec(l1_0.vadd(l1_1));
        max_abs = max_nan(max_abs, reduce_max_vec(max0.vmax(max1)));
        if exact_int && reduce_max_vec(ni0.vmax(ni1)) != 0.0 {
            exact_int = false;
        }
        while i < len {
            let c = *sp.add(i);
            *dp.add(i) = c;
            let (ar, ai) = (abs_f64(c.re), abs_f64(c.im));
            exact_real &= c.im == 0.0;
            exact_int = exact_int && is_exact_int(c.re) && is_exact_int(c.im);
            max_abs = max_nan(max_nan(max_abs, ar), ai);
            bsq += c.re * c.re + c.im * c.im;
            bl1 += ar + ai;
            i += 1;
        }
        sum_sq = sum_sq.add(Dd { hi: bsq, lo: 0.0 });
        sum_l1 = sum_l1.add(Dd { hi: bl1, lo: 0.0 });
        off += len;
    }
    (sum_sq, sum_l1, max_abs, exact_int, exact_real)
}

by_arch!(
    fn load_complex_raw<>(src: &[Complex], dst: &mut [Complex]) -> (Dd, Dd, f64, bool, bool) => load_complex_raw_on
);

#[cfg(all(test, feature = "std"))]
fn load_complex_and_norms(src: &[Complex], dst: &mut [Complex]) -> (f64, f64, bool, bool, bool) {
    let (sum_sq, sum_l1, max_abs, exact_int, exact_real) = load_complex_raw(src, dst);
    let (norm2, norm1, exact_int, all_zero) = finish_float_norms(src, sum_sq, sum_l1, max_abs, exact_int, |c, scale| {
        let (r, i) = (c.re * scale, c.im * scale);
        r * r + i * i
    });
    (norm2, norm1, exact_int, exact_real && norm2.is_finite(), all_zero)
}

fn load_complex_and_norms_par(
    src: &[Complex],
    dst: &mut [Complex],
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64, bool, bool, bool) {
    let n = src.len();
    let workers = par::linear_workers(n, budget, tuning);
    let (sum_sq, sum_l1, max_abs, exact_int, exact_real) = par::reduce_slab_mut(
        &mut dst[..n],
        NORM_BLOCK,
        workers,
        |start, out| load_complex_raw(&src[start..start + out.len()], out),
        |l, r| (l.0.add(r.0), l.1.add(r.1), max_nan(l.2, r.2), l.3 && r.3, l.4 && r.4),
    );
    let (norm2, norm1, exact_int, all_zero) = finish_float_norms(src, sum_sq, sum_l1, max_abs, exact_int, |c, scale| {
        let (r, i) = (c.re * scale, c.im * scale);
        r * r + i * i
    });
    (norm2, norm1, exact_int, exact_real && norm2.is_finite(), all_zero)
}

#[inline(always)]
unsafe fn load_real_raw_on<V: Lanes>(src: &[f64], dst: &mut [Complex]) -> (Dd, Dd, f64, bool) {
    debug_assert!(dst.len() >= src.len());
    let (mut sum_sq, mut sum_l1, mut max_abs, mut exact_int) = (Dd::ZERO, Dd::ZERO, 0.0f64, true);
    let mut off = 0;
    for chunk in src.chunks(NORM_BLOCK) {
        let len = chunk.len();
        let step = 2 * V::N;
        let whole2 = len - len % step;
        let sp = chunk.as_ptr();
        let dp = dst.as_mut_ptr().add(off);
        let (mut sq0, mut sq1) = (V::splat(0.0), V::splat(0.0));
        let (mut l1_0, mut l1_1) = (V::splat(0.0), V::splat(0.0));
        let (mut max0, mut max1) = (V::splat(0.0), V::splat(0.0));
        let (mut ni0, mut ni1) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        macro_rules! accum_vec {
            ($v:expr, $sq:ident, $l1:ident, $mx:ident, $ni:ident, $check_int:expr) => {{
                let av = $v.vabs();
                $sq = $v.fmadd($v, $sq);
                $l1 = $l1.vadd(av);
                $mx = $mx.vmax(av);
                if $check_int {
                    $ni = $ni.vmax($v.vsub($v.vround()).vabs());
                }
            }};
        }
        // Specialised per block on `exact_int`: `vround` stops once a non-integer was seen.
        macro_rules! real_loops {
            ($check_int:expr) => {
                while i < whole2 {
                    let v0 = V::load(sp.add(i));
                    let v1 = V::load(sp.add(i + V::N));
                    V::store_real_as_complex(dp.add(i), v0);
                    V::store_real_as_complex(dp.add(i + V::N), v1);
                    accum_vec!(v0, sq0, l1_0, max0, ni0, $check_int);
                    accum_vec!(v1, sq1, l1_1, max1, ni1, $check_int);
                    i += step;
                }
                while i + V::N <= len {
                    let v = V::load(sp.add(i));
                    V::store_real_as_complex(dp.add(i), v);
                    accum_vec!(v, sq0, l1_0, max0, ni0, $check_int);
                    i += V::N;
                }
            };
        }
        if exact_int {
            real_loops!(true);
        } else {
            real_loops!(false);
        }
        let mut bsq = reduce_sum_vec(sq0.vadd(sq1));
        let mut bl1 = reduce_sum_vec(l1_0.vadd(l1_1));
        max_abs = max_nan(max_abs, reduce_max_vec(max0.vmax(max1)));
        if exact_int && reduce_max_vec(ni0.vmax(ni1)) != 0.0 {
            exact_int = false;
        }
        while i < len {
            let v = *sp.add(i);
            *dp.add(i) = Complex { re: v, im: 0.0 };
            let av = abs_f64(v);
            exact_int = exact_int && is_exact_int(v);
            max_abs = max_nan(max_abs, av);
            bsq += v * v;
            bl1 += av;
            i += 1;
        }
        sum_sq = sum_sq.add(Dd { hi: bsq, lo: 0.0 });
        sum_l1 = sum_l1.add(Dd { hi: bl1, lo: 0.0 });
        off += len;
    }
    (sum_sq, sum_l1, max_abs, exact_int)
}

by_arch!(fn load_real_raw<>(src: &[f64], dst: &mut [Complex]) -> (Dd, Dd, f64, bool) => load_real_raw_on);

#[cfg(all(test, feature = "std"))]
fn load_real_and_norms(src: &[f64], dst: &mut [Complex]) -> (f64, f64, bool, bool) {
    let (sum_sq, sum_l1, max_abs, exact_int) = load_real_raw(src, dst);
    finish_float_norms(src, sum_sq, sum_l1, max_abs, exact_int, |&v, scale| {
        let r = v * scale;
        r * r
    })
}

fn load_real_and_norms_par(src: &[f64], dst: &mut [Complex], tuning: &Tuning, budget: usize) -> (f64, f64, bool, bool) {
    let n = src.len();
    let workers = par::linear_workers(n, budget, tuning);
    let (sum_sq, sum_l1, max_abs, exact_int) = par::reduce_slab_mut(
        &mut dst[..n],
        NORM_BLOCK,
        workers,
        |start, out| load_real_raw(&src[start..start + out.len()], out),
        |l, r| (l.0.add(r.0), l.1.add(r.1), max_nan(l.2, r.2), l.3 && r.3),
    );
    finish_float_norms(src, sum_sq, sum_l1, max_abs, exact_int, |&v, scale| {
        let r = v * scale;
        r * r
    })
}

// Load `src` as `v as f64` with blocked `(sum_sq, sum_l1, q_sq, q_l1, exact_int, all_zero)`.
#[inline(always)]
unsafe fn load_i64_raw_on<V: Lanes>(src: &[i64], dst: &mut [Complex]) -> (Dd, Dd, Dd, Dd, bool, bool) {
    const MAX_EXACT_U64: u64 = 1u64 << 53;
    debug_assert!(dst.len() >= src.len());
    let (mut sum_sq, mut sum_l1, mut q_sq, mut q_l1) = (Dd::ZERO, Dd::ZERO, Dd::ZERO, Dd::ZERO);
    let (mut exact_int, mut all_zero) = (true, true);
    let mut off = 0;
    for chunk in src.chunks(NORM_BLOCK) {
        let len = chunk.len();
        let step = 2 * V::N;
        let whole2 = len - len % step;
        let sp = chunk.as_ptr();
        let dp = dst.as_mut_ptr().add(off);
        let (mut sq0, mut sq1) = (V::splat(0.0), V::splat(0.0));
        let (mut l1_0, mut l1_1) = (V::splat(0.0), V::splat(0.0));
        // Magnitude hint (`Lanes::load_i64_vec`): 0 iff all zero, `> 2^53` if some `|v| > 2^53`.
        let mut or_abs = 0u64;
        let mut i = 0;
        while i < whole2 {
            let (fv0, h0) = V::load_i64_vec(sp.add(i));
            let (fv1, h1) = V::load_i64_vec(sp.add(i + V::N));
            or_abs |= h0 | h1;
            V::store_real_as_complex(dp.add(i), fv0);
            V::store_real_as_complex(dp.add(i + V::N), fv1);
            sq0 = fv0.fmadd(fv0, sq0);
            sq1 = fv1.fmadd(fv1, sq1);
            l1_0 = l1_0.vadd(fv0.vabs());
            l1_1 = l1_1.vadd(fv1.vabs());
            i += step;
        }
        while i + V::N <= len {
            let (fv, h) = V::load_i64_vec(sp.add(i));
            or_abs |= h;
            V::store_real_as_complex(dp.add(i), fv);
            sq0 = fv.fmadd(fv, sq0);
            l1_0 = l1_0.vadd(fv.vabs());
            i += V::N;
        }
        let mut bsq = reduce_sum_vec(sq0.vadd(sq1));
        let mut bl1 = reduce_sum_vec(l1_0.vadd(l1_1));
        while i < len {
            let v = *sp.add(i);
            or_abs |= v.unsigned_abs();
            let f = v as f64;
            *dp.add(i) = Complex { re: f, im: 0.0 };
            bsq += f * f;
            bl1 += abs_f64(f);
            i += 1;
        }
        if or_abs != 0 {
            all_zero = false;
        }
        sum_sq = sum_sq.add(Dd { hi: bsq, lo: 0.0 });
        sum_l1 = sum_l1.add(Dd { hi: bl1, lo: 0.0 });
        if or_abs > MAX_EXACT_U64 {
            let (mut bqsq, mut bql1) = (0.0f64, 0.0f64);
            for &v in chunk {
                if v.unsigned_abs() > MAX_EXACT_U64 {
                    // `|q| <= 2^9` (half the ulp of `[2^62, 2^63)`), so its `f64` is exact.
                    let q = (v as i128 - (v as f64) as i128).unsigned_abs() as f64;
                    bqsq += q * q;
                    bql1 += q;
                }
            }
            if bql1 != 0.0 {
                exact_int = false;
                q_sq = q_sq.add(Dd { hi: bqsq, lo: 0.0 });
                q_l1 = q_l1.add(Dd { hi: bql1, lo: 0.0 });
            }
        }
        off += len;
    }
    (sum_sq, sum_l1, q_sq, q_l1, exact_int, all_zero)
}

by_arch!(
    fn load_i64_raw<>(src: &[i64], dst: &mut [Complex]) -> (Dd, Dd, Dd, Dd, bool, bool) => load_i64_raw_on
);

#[inline(always)]
fn finish_i64_norms((sum_sq, sum_l1, q_sq, q_l1, exact_int, all_zero): (Dd, Dd, Dd, Dd, bool, bool)) -> (f64, f64, f64, f64, bool, bool) {
    if all_zero {
        return (0.0, 0.0, 0.0, 0.0, true, true);
    }
    let norm2 = up_sqrt(up_mul_nonneg(sum_sq.hi + sum_sq.lo, NORM_FACTOR));
    let norm1 = up_mul_nonneg(sum_l1.hi + sum_l1.lo, NORM_FACTOR);
    let quant2 = if exact_int { 0.0 } else { up_sqrt(up_mul_nonneg(q_sq.hi + q_sq.lo, NORM_FACTOR)) };
    let quant1 = if exact_int { 0.0 } else { up_mul_nonneg(q_l1.hi + q_l1.lo, NORM_FACTOR) };
    (norm2, norm1, quant2, quant1, exact_int, false)
}

#[cfg(all(test, feature = "std"))]
fn load_i64_and_norms(src: &[i64], dst: &mut [Complex]) -> (f64, f64, f64, f64, bool, bool) {
    finish_i64_norms(load_i64_raw(src, dst))
}

fn load_i64_and_norms_par(
    src: &[i64],
    dst: &mut [Complex],
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64, f64, f64, bool, bool) {
    let n = src.len();
    let workers = par::linear_workers(n, budget, tuning);
    let raw = par::reduce_slab_mut(
        &mut dst[..n],
        NORM_BLOCK,
        workers,
        |start, out| load_i64_raw(&src[start..start + out.len()], out),
        |l, r| (l.0.add(r.0), l.1.add(r.1), l.2.add(r.2), l.3.add(r.3), l.4 && r.4, l.5 && r.5),
    );
    finish_i64_norms(raw)
}

// Fused blocked `(sum_sq, max_sq)` accumulator for SIMD kernels.
struct NormAcc {
    sum: Dd,
    max_sq: f64,
}

impl NormAcc {
    const ZERO: Self = NormAcc { sum: Dd::ZERO, max_sq: 0.0 };

    #[inline(always)]
    unsafe fn fold_vec<V: Lanes>(&mut self, sum_v: V, max_v: V) {
        self.sum = self.sum.add(Dd { hi: reduce_sum_vec(sum_v), lo: 0.0 });
        self.max_sq = max_nan(self.max_sq, reduce_max_vec(max_v));
    }

    #[inline(always)]
    fn push_scalar(&mut self, sq: f64) {
        self.sum = self.sum.add(Dd { hi: sq, lo: 0.0 });
        self.max_sq = max_nan(self.max_sq, sq);
    }

    #[inline(always)]
    fn into_raw(self) -> (Dd, f64) {
        (self.sum, self.max_sq)
    }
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

fn neg_run_par(a: &mut [Complex], tuning: &Tuning, budget: usize) {
    let workers = par::linear_workers(a.len(), budget, tuning);
    par::for_each_slab_mut(a, PAR_SLAB_ALIGN, workers, |_, slice| neg_run(slice));
}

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

fn conj_run_par(a: &mut [Complex], tuning: &Tuning, budget: usize) {
    let workers = par::linear_workers(a.len(), budget, tuning);
    par::for_each_slab_mut(a, PAR_SLAB_ALIGN, workers, |_, slice| conj_run(slice));
}

// Combine `(p_re, p_im)` into `acc` under `FRESH`, `UNIT` (`|scale| == 1.0`), and `NEG` (`scale == -1.0`).
#[inline(always)]
unsafe fn combine_scaled<V: Lanes, const FRESH: bool, const UNIT: bool, const NEG: bool>(
    p: (V, V),
    sv: V,
    ap: *const Complex,
) -> (V, V) {
    if FRESH {
        if UNIT {
            if NEG { (p.0.vneg(), p.1.vneg()) } else { p }
        } else {
            (p.0.vmul(sv), p.1.vmul(sv))
        }
    } else {
        let a = V::load_complex(ap);
        if UNIT {
            if NEG { (a.0.vsub(p.0), a.1.vsub(p.1)) } else { (a.0.vadd(p.0), a.1.vadd(p.1)) }
        } else {
            (p.0.fmadd(sv, a.0), p.1.fmadd(sv, a.1))
        }
    }
}

// Plain (`d == 0`) in-place real/complex scaling (`IN_PLACE`) or linear accumulation (`!IN_PLACE`).
#[inline(always)]
unsafe fn add_linear_plain_on<
    V: Lanes,
    const IN_PLACE: bool,
    const COMPLEX_SCALE: bool,
    const FRESH: bool,
    const UNIT: bool,
    const NEG: bool,
>(
    acc: &mut [Complex],
    x: &[Complex],
    scale: Complex,
) -> (Dd, f64) {
    debug_assert!(IN_PLACE || x.len() == acc.len());
    let mut norm = NormAcc::ZERO;
    let sv = V::splat(scale.re);
    let sv_c = (sv, V::splat(scale.im));
    let step = 2 * V::N;
    let mut off = 0;
    for chunk in acc.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole2 = len - len % step;
        let whole = len - len % V::N;
        let ap = chunk.as_mut_ptr();
        let xp = if IN_PLACE { ap as *const Complex } else { x.as_ptr().add(off) };
        let (mut sum_v0, mut sum_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut max_v0, mut max_v1) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        macro_rules! step {
            ($idx:expr, $sum:ident, $max:ident) => {{
                let p = V::load_complex(xp.add($idx));
                let (re, im) = if COMPLEX_SCALE {
                    cmul(p, sv_c)
                } else {
                    combine_scaled::<V, FRESH, UNIT, NEG>(p, sv, ap.add($idx))
                };
                V::store_complex(ap.add($idx), re, im);
                let sq = re.fmadd(re, im.vmul(im));
                $sum = $sum.vadd(sq);
                $max = $max.vmax(sq);
            }};
        }
        while i < whole2 {
            step!(i, sum_v0, max_v0);
            step!(i + V::N, sum_v1, max_v1);
            i += step;
        }
        while i < whole {
            step!(i, sum_v0, max_v0);
            i += V::N;
        }
        norm.fold_vec(sum_v0.vadd(sum_v1), max_v0.vmax(max_v1));
        while i < len {
            let xv = *xp.add(i);
            let out = if COMPLEX_SCALE {
                xv * scale
            } else {
                let t = xv.scale(scale.re);
                if FRESH { t } else { *ap.add(i) + t }
            };
            *ap.add(i) = out;
            norm.push_scalar(out.norm_sqr());
            i += 1;
        }
        off += len;
    }
    norm.into_raw()
}

by_arch!(
    fn add_linear_plain_raw<const IN_PLACE: bool, const COMPLEX_SCALE: bool, const FRESH: bool, const UNIT: bool, const NEG: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        scale: Complex,
    ) -> (Dd, f64) => add_linear_plain_on
);

fn add_linear_plain_par<
    const IN_PLACE: bool,
    const COMPLEX_SCALE: bool,
    const FRESH: bool,
    const UNIT: bool,
    const NEG: bool,
>(
    acc: &mut [Complex],
    x: &[Complex],
    scale: Complex,
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64) {
    let workers = par::linear_workers(acc.len(), budget, tuning);
    let (sum, max_sq) = par::reduce_slab_mut(
        acc,
        NORM_BLOCK,
        workers,
        |start, a_sub| {
            let x_sub = if IN_PLACE { &[] } else { &x[start..start + a_sub.len()] };
            add_linear_plain_raw::<IN_PLACE, COMPLEX_SCALE, FRESH, UNIT, NEG>(a_sub, x_sub, scale)
        },
        |l, r| (l.0.add(r.0), max_nan(l.1, r.1)),
    );
    (sum.hi + sum.lo, max_sq)
}

// Plain (`d == 0`) pointwise (`IN_PLACE`) or bilinear/square/conjugate accumulation with fused norms:
// `(max_sq_x, max_sq_y, sum_sq_dd, max_sq)`, the operands' maxima measured only under `TRACK` (else 0).
#[inline(always)]
unsafe fn add_plain_on<
    V: Lanes,
    const IN_PLACE: bool,
    const FRESH: bool,
    const SQR: bool,
    const CONJ: bool,
    const UNIT: bool,
    const NEG: bool,
    const TRACK: bool,
>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    scale: f64,
) -> (f64, f64, Dd, f64) {
    debug_assert!((IN_PLACE || x.len() == acc.len()) && (SQR || y.len() == acc.len()));
    let mut norm = NormAcc::ZERO;
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    let s = V::splat(scale);
    let step = 2 * V::N;
    let mut off = 0;
    for chunk in acc.chunks_mut(NORM_BLOCK) {
        let len = chunk.len();
        let whole2 = len - len % step;
        let whole = len - len % V::N;
        let ap = chunk.as_mut_ptr();
        let xp = if IN_PLACE { ap as *const Complex } else { x.as_ptr().add(off) };
        let yp = if SQR { xp } else { y.as_ptr().add(off) };
        let (mut sum_v0, mut sum_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut max_v0, mut max_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut mx_v0, mut mx_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut my_v0, mut my_v1) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        macro_rules! step {
            ($idx:expr, $sum:ident, $max:ident, $mx:ident, $my:ident) => {{
                let xv = V::load_complex(xp.add($idx));
                if TRACK {
                    $mx = $mx.vmax(xv.0.fmadd(xv.0, xv.1.vmul(xv.1)));
                }
                let p = if SQR {
                    csqr(xv)
                } else {
                    let yv = V::load_complex(yp.add($idx));
                    if TRACK {
                        $my = $my.vmax(yv.0.fmadd(yv.0, yv.1.vmul(yv.1)));
                    }
                    if CONJ { cmul_conj(xv, yv) } else { cmul(xv, yv) }
                };
                let (re, im) = combine_scaled::<V, FRESH, UNIT, NEG>(p, s, ap.add($idx));
                V::store_complex(ap.add($idx), re, im);
                let sq = re.fmadd(re, im.vmul(im));
                $sum = $sum.vadd(sq);
                $max = $max.vmax(sq);
            }};
        }
        while i < whole2 {
            step!(i, sum_v0, max_v0, mx_v0, my_v0);
            step!(i + V::N, sum_v1, max_v1, mx_v1, my_v1);
            i += step;
        }
        while i < whole {
            step!(i, sum_v0, max_v0, mx_v0, my_v0);
            i += V::N;
        }
        norm.fold_vec(sum_v0.vadd(sum_v1), max_v0.vmax(max_v1));
        if TRACK {
            max_x = max_nan(max_x, reduce_max_vec(mx_v0.vmax(mx_v1)));
            if !SQR {
                max_y = max_nan(max_y, reduce_max_vec(my_v0.vmax(my_v1)));
            }
        }
        while i < len {
            let xv = *xp.add(i);
            if TRACK {
                max_x = max_nan(max_x, xv.norm_sqr());
            }
            let prod = if SQR {
                let (re, im) = csqr::<f64>((xv.re, xv.im));
                Complex { re, im }
            } else {
                let yv = *yp.add(i);
                if TRACK {
                    max_y = max_nan(max_y, yv.norm_sqr());
                }
                if CONJ { xv * yv.conj() } else { xv * yv }
            };
            let p = if UNIT {
                if NEG { -prod } else { prod }
            } else {
                prod.scale(scale)
            };
            let out = if FRESH { p } else { *ap.add(i) + p };
            *ap.add(i) = out;
            norm.push_scalar(out.norm_sqr());
            i += 1;
        }
        off += len;
    }
    let (sum_sq, max_sq) = norm.into_raw();
    (max_x, if SQR { max_x } else { max_y }, sum_sq, max_sq)
}

by_arch!(
    fn add_plain_raw<const IN_PLACE: bool, const FRESH: bool, const SQR: bool, const CONJ: bool, const UNIT: bool, const NEG: bool, const TRACK: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        y: &[Complex],
        scale: f64,
    ) -> (f64, f64, Dd, f64) => add_plain_on
);

#[cfg(all(test, feature = "std"))]
fn add_plain<
    const IN_PLACE: bool,
    const FRESH: bool,
    const SQR: bool,
    const CONJ: bool,
    const UNIT: bool,
    const NEG: bool,
    const TRACK: bool,
>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    scale: f64,
) -> (f64, f64, f64, f64) {
    let (mx, my, sum, msq) = add_plain_raw::<IN_PLACE, FRESH, SQR, CONJ, UNIT, NEG, TRACK>(acc, x, y, scale);
    (mx, my, sum.hi + sum.lo, msq)
}

#[allow(clippy::too_many_arguments)]
fn add_plain_par<
    const IN_PLACE: bool,
    const FRESH: bool,
    const SQR: bool,
    const CONJ: bool,
    const UNIT: bool,
    const NEG: bool,
    const TRACK: bool,
>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    scale: f64,
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64, f64, f64) {
    let workers = par::linear_workers(acc.len(), budget, tuning);
    let (mx, my, sum, msq) = par::reduce_slab_mut(
        acc,
        NORM_BLOCK,
        workers,
        |start, a_sub| {
            let len = a_sub.len();
            let x_sub = if IN_PLACE { &[] } else { &x[start..start + len] };
            let y_sub = if SQR { &[] } else { &y[start..start + len] };
            add_plain_raw::<IN_PLACE, FRESH, SQR, CONJ, UNIT, NEG, TRACK>(a_sub, x_sub, y_sub, scale)
        },
        |l, r| (max_nan(l.0, r.0), max_nan(l.1, r.1), l.2.add(r.2), max_nan(l.3, r.3)),
    );
    (mx, my, sum.hi + sum.lo, msq)
}

// -----------------------------------------------------------------------------
// Compensated double-double stages'-order twist roots (`<= BETA` per factor, `<= BETA_W` combined)
// -----------------------------------------------------------------------------

const MAX_TWIST_RUN: usize = 1024;
// Re-anchor squaring chains every 9 steps: max depth 8 keeps every bit root within `2^-91` of exact.
const SQ_REANCHOR: usize = 9;
const MAX_SQ_LEN: usize = 24;

// Bit-doubled double-double roots `(hi, lo)[..head]` using consecutive bit roots `sq[top], sq[top-1], ...`.
#[inline(always)]
unsafe fn double_roots_from_sq<V: Lanes>(
    head: usize,
    hi: *mut Complex,
    lo: *mut Complex,
    sq: &[MaybeUninit<DdC>; MAX_SQ_LEN],
    top: usize,
) {
    debug_assert!((1..=ANCHOR_BLOCK).contains(&head));
    *hi = Complex::ONE;
    *lo = Complex::ZERO;
    let (mut s, mut k) = (1usize, 0usize);
    while s < head {
        dd_products_on::<V>(s.min(head - s), (hi, lo), sq[top - k].assume_init(), (hi.add(s), lo.add(s)));
        s *= 2;
        k += 1;
    }
}

// Precomputed double-double factors for `seed * w_n^(d * (odd * rev_{hi_bits}(h) + r_b))`, with
// `seed = scale` when `prescaled` (`bound::is_prescaled`) and `1` otherwise: a scale outside
// `[2^-500, 2^500]` would round the twist into subnormals or overflow, so the kernels apply it after
// `cmul(p, w)` (`bound::SHIFT_POST_*`).
struct ShiftBases {
    odd: usize,
    core: usize,
    hi_bits: u32,
    runs_per_block: usize,
    d: usize,
    prescaled: bool,
    // `V::N` of the backend that pre-deinterleaved `t_run` (checked against the kernel's, `RunTwists::at`).
    lanes: usize,
    block_dd: [MaybeUninit<DdC>; ODD_MAX],
    h_low_hi: [MaybeUninit<Complex>; ANCHOR_BLOCK],
    h_low_lo: [MaybeUninit<Complex>; ANCHOR_BLOCK],
    h_mid_hi: [MaybeUninit<Complex>; ANCHOR_BLOCK],
    h_mid_lo: [MaybeUninit<Complex>; ANCHOR_BLOCK],
}

impl ShiftBases {
    // Initialize `t_run[..run]` (pre-deinterleaved for SIMD) and `out` in place from shared squarings.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn init<V: Lanes>(
        out: &mut MaybeUninit<ShiftBases>,
        n: usize,
        part: usize,
        twos: usize,
        t_run: &mut [MaybeUninit<Complex>],
        d: usize,
        scale: f64,
    ) {
        let odd = FFT_ODD_PARTS[part];
        let core = 1usize << twos;
        let run = t_run.len();
        let hi_bits = twos as u32 - run.trailing_zeros();
        let runs_per_block = core / run;

        // Fill `sq[i] = w_core^(d * 2^(p_start + i))` for `0 <= i < twos - p_start`.
        let p_start = (hi_bits as usize).saturating_sub(12);
        let len_sq = twos - p_start;
        let mut sq = [MaybeUninit::<DdC>::uninit(); MAX_SQ_LEN];
        let mask = core - 1;
        let mut i = 0;
        while i < len_sq {
            let val = if i == 0 || i.is_multiple_of(SQ_REANCHOR) {
                root_dd_on::<V>((d << (p_start + i)) & mask, core)
            } else {
                let prev = sq[i - 1].assume_init();
                prev.mul_on::<V>(prev)
            };
            sq[i].write(val);
            i += 1;
        }

        // Fill `t_run[..run]` and pre-deinterleave `[..whole]` in place. The anchor block's `hi` words are
        // built straight into `t_run[..ANCHOR_BLOCK]`: copying them from a scratch block (a libc `memcpy`
        // re-reading just-written vector stores) cost `mul_add_shifted` 7% at `n = 1024` on the M1.
        let tp = t_run.as_mut_ptr() as *mut Complex;
        let mut b_lo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
        let blp = b_lo.as_mut_ptr() as *mut Complex;
        if run == 1 {
            *tp = Complex::ONE;
        } else if run <= ANCHOR_BLOCK {
            double_roots_from_sq::<V>(run, tp, blp, &sq, len_sq - 1);
        } else {
            let mut s_hi = [MaybeUninit::<Complex>::uninit(); MAX_TWIST_RUN / ANCHOR_BLOCK];
            let mut s_lo = [MaybeUninit::<Complex>::uninit(); MAX_TWIST_RUN / ANCHOR_BLOCK];
            let (shp, slp) = (s_hi.as_mut_ptr() as *mut Complex, s_lo.as_mut_ptr() as *mut Complex);
            double_roots_from_sq::<V>(ANCHOR_BLOCK, tp, blp, &sq, len_sq - 1);
            let chunks = run.div_ceil(ANCHOR_BLOCK);
            debug_assert!(chunks <= s_hi.len());
            double_roots_from_sq::<V>(chunks, shp, slp, &sq, len_sq - 7);
            let mut c = 1;
            while c < chunks {
                let off = c * ANCHOR_BLOCK;
                round_products_raw_on::<V>(tp, blp, dd_at_ptr(shp, slp, c), tp.add(off), (run - off).min(ANCHOR_BLOCK));
                c += 1;
            }
        }
        let whole = run - run % V::N;
        let df = tp as *mut f64;
        let mut i = 0;
        while i < whole {
            let (tr, ti) = V::load_complex(tp.add(i));
            tr.store(df.add(2 * i));
            ti.store(df.add(2 * i + V::N));
            i += V::N;
        }

        let p = out.as_mut_ptr();
        (&raw mut (*p).odd).write(odd);
        (&raw mut (*p).core).write(core);
        (&raw mut (*p).hi_bits).write(hi_bits);
        (&raw mut (*p).runs_per_block).write(runs_per_block);
        (&raw mut (*p).d).write(d);
        (&raw mut (*p).lanes).write(V::N);

        let prescaled = is_prescaled(abs_f64(scale));
        (&raw mut (*p).prescaled).write(prescaled);
        let seed0 = if prescaled { DdC { re: Dd { hi: scale, lo: 0.0 }, im: Dd::ZERO } } else { DdC::ONE };

        let block_ptr = (&raw mut (*p).block_dd) as *mut DdC;
        if odd == 1 {
            *block_ptr = seed0;
        } else {
            let mut pows = [MaybeUninit::<DdC>::uninit(); ODD_MAX];
            fill_dd_powers_on::<V>(&mut pows[..odd], seed0, root_dd_on::<V>(d % n, n));
            for (b, &r_b) in BLOCK_RESIDUES[part][..odd].iter().enumerate() {
                *block_ptr.add(b) = pows[r_b as usize].assume_init();
            }
        }

        let hi_used = (hi_bits as usize).min(12);
        if runs_per_block > 1 {
            double_roots_from_sq::<V>(
                runs_per_block.min(ANCHOR_BLOCK),
                (&raw mut (*p).h_low_hi) as *mut Complex,
                (&raw mut (*p).h_low_lo) as *mut Complex,
                &sq,
                hi_used - 1,
            );
        }
        if runs_per_block > ANCHOR_BLOCK {
            double_roots_from_sq::<V>(
                (runs_per_block >> 6).min(ANCHOR_BLOCK),
                (&raw mut (*p).h_mid_hi) as *mut Complex,
                (&raw mut (*p).h_mid_lo) as *mut Complex,
                &sq,
                hi_used - 7,
            );
        }
    }

    // Unit-modulus twist base `seed * w^(...)` (times `scale` only when `prescaled`).
    #[inline(always)]
    unsafe fn base<V: Lanes>(&self, b: usize, h: usize) -> Complex {
        debug_assert!(b < self.odd && h < self.runs_per_block);
        let (h0, h1, h2) = (h & (ANCHOR_BLOCK - 1), (h >> 6) & (ANCHOR_BLOCK - 1), h >> 12);
        let mut unit = self.block_dd[b].assume_init();
        if h2 != 0 {
            let e = self.d.wrapping_mul(turned_bits(h2 << 12, self.hi_bits)) & (self.core - 1);
            unit = unit.mul_on::<V>(root_dd_on::<V>(e, self.core));
        }
        if h1 != 0 {
            unit = unit.mul_on::<V>(dd_at_ptr(
                self.h_mid_hi.as_ptr() as *const Complex,
                self.h_mid_lo.as_ptr() as *const Complex,
                h1,
            ));
        }
        if h0 != 0 {
            unit = unit.mul_on::<V>(dd_at_ptr(
                self.h_low_hi.as_ptr() as *const Complex,
                self.h_low_lo.as_ptr() as *const Complex,
                h0,
            ));
        }
        unit.round()
    }
}

#[inline(always)]
unsafe fn init_shift_bases_on<V: Lanes>(
    out: &mut MaybeUninit<ShiftBases>,
    n: usize,
    part: usize,
    twos: usize,
    t_run: &mut [MaybeUninit<Complex>],
    d: usize,
    scale: f64,
) {
    ShiftBases::init::<V>(out, n, part, twos, t_run, d, scale);
}

// One outlined copy per backend, not one per `add_shifted` monomorphization (PERF-M6).
by_arch!(
    #[inline(never)]
    fn init_shift_bases<>(
        out: &mut MaybeUninit<ShiftBases>,
        n: usize,
        part: usize,
        twos: usize,
        t_run: &mut [MaybeUninit<Complex>],
        d: usize,
        scale: f64,
    ) => init_shift_bases_on
);

#[cfg(test)]
pub(crate) fn twist_factors_for_test(n: usize, d: usize, scale: f64, twist_run: usize) -> std::vec::Vec<Complex> {
    let mut out = std::vec![Complex::ZERO; n];
    fill_twist_test(&mut out, d, scale, twist_run);
    out
}

#[cfg(test)]
#[inline(always)]
unsafe fn fill_twist_test_on<V: Lanes>(out: &mut [Complex], d: usize, scale: f64, twist_run: usize) {
    let n = out.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let run = twist_run.min(1usize << twos);
    let mut t_buf = AlignedTwistRun([MaybeUninit::<Complex>::uninit(); MAX_TWIST_RUN]);
    let t_run = &mut t_buf.0[..run];
    let mut bases_slot = MaybeUninit::<ShiftBases>::uninit();
    init_shift_bases(&mut bases_slot, n, part, twos, t_run, d, scale);
    let bases = bases_slot.assume_init_ref();
    debug_assert_eq!(bases.lanes, V::N);
    let whole = run - run % V::N;
    let tp = t_run.as_ptr() as *const Complex;
    let tf = tp as *const f64;
    let op = out.as_mut_ptr();
    let sv = V::splat(scale);
    for b in 0..bases.odd {
        let block_off = b * bases.core;
        for h in 0..bases.runs_per_block {
            let base = bases.base::<V>(b, h);
            let bv = (V::splat(base.re), V::splat(base.im));
            let oo = op.add(block_off + h * run);
            let mut i = 0;
            while i < whole {
                let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
                let w = if bases.prescaled { w } else { (w.0.vmul(sv), w.1.vmul(sv)) };
                V::store_complex(oo.add(i), w.0, w.1);
                i += V::N;
            }
            while i < run {
                let w = *tp.add(i) * base;
                *oo.add(i) = if bases.prescaled { w } else { w.scale(scale) };
                i += 1;
            }
        }
    }
}

#[cfg(test)]
by_arch!(fn fill_twist_test<>(out: &mut [Complex], d: usize, scale: f64, twist_run: usize) => fill_twist_test_on);

// 64-byte aligned twist run buffer so 512-bit ZMM loads avoid cache-line splits.
#[repr(C, align(64))]
struct AlignedTwistRun([MaybeUninit<Complex>; MAX_TWIST_RUN]);

// The twists of a shifted limb term (`limb.rs`, `product::recombine_shift`), by position: `scale *
// w_n^(d k)` at the stages'-order positions of `n` points, one of `ShiftBases`'s runs at a time, each
// run's the bits `twist_factors_for_test` has there (the same ops, `<= BETA_W` from exact). No table:
// the run last asked for is kept in `buf`. `scale` folds into the bases (`is_prescaled`).
pub(crate) struct RunTwists {
    bases: ShiftBases,
    run: usize,
    // The run held in `buf` (`usize::MAX`: none yet).
    filled: usize,
    t_run: AlignedTwistRun,
    buf: AlignedTwistRun,
}

// Per-worker cache of the last materialized twist run for parallel `&RunTwists::at_with`.
pub(crate) struct TwistCursor {
    filled: usize,
    buf: AlignedTwistRun,
}

impl TwistCursor {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        TwistCursor { filled: usize::MAX, buf: AlignedTwistRun([MaybeUninit::uninit(); MAX_TWIST_RUN]) }
    }
}

impl RunTwists {
    // The twists of `n` points for a shift of `d` points, `scale` folded in, in `out`. Built for the
    // backend `by_arch!` dispatches to now, which must read them (`at`).
    pub(crate) fn init(out: &mut MaybeUninit<RunTwists>, n: usize, d: usize, scale: f64, twist_run: usize) -> &mut RunTwists {
        assert!(is_prescaled(abs_f64(scale)), "a twist scale {scale} outside the prescaled range");
        let (part, twos) = size_parts(n).expect("valid transform size");
        let run = twist_run.min(1usize << twos);
        // `at` and `product::recombine_runs` keep every piece inside one run, and so inside `buf`,
        // only for a power-of-two run (`Tuning::with_twist_run` makes one).
        assert!(run.is_power_of_two() && run <= MAX_TWIST_RUN, "a twist run of {run} points");
        let p = out.as_mut_ptr();
        // SAFETY: every field is written before `assume_init_mut`, but `t_run[run..]` and `buf`, which
        // are `MaybeUninit`; `bases` is written in place through a `MaybeUninit` view of it.
        unsafe {
            let t_run = &mut (*p).t_run.0;
            let bases = &mut *((&raw mut (*p).bases) as *mut MaybeUninit<ShiftBases>);
            init_shift_bases(bases, n, part, twos, &mut t_run[..run], d, scale);
            (&raw mut (*p).run).write(run);
            (&raw mut (*p).filled).write(usize::MAX);
            out.assume_init_mut()
        }
    }

    // Points per run.
    #[inline(always)]
    pub(crate) fn run(&self) -> usize {
        self.run
    }

    #[inline(always)]
    unsafe fn fill_run<V: Lanes>(&self, run_idx: usize, dst: *mut Complex) {
        let run = self.run;
        let bases = &self.bases;
        assert_eq!(bases.lanes, V::N, "twists built for another backend");
        debug_assert!(bases.prescaled);
        let p = run_idx * run;
        let base = bases.base::<V>(p / bases.core, (p % bases.core) / run);
        let bv = (V::splat(base.re), V::splat(base.im));
        let tp = self.t_run.0.as_ptr() as *const Complex;
        let tf = tp as *const f64;
        let whole = run - run % V::N;
        let mut i = 0;
        while i < whole {
            let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
            V::store_complex(dst.add(i), w.0, w.1);
            i += V::N;
        }
        while i < run {
            *dst.add(i) = *tp.add(i) * base;
            i += 1;
        }
    }

    // The twist at position `p` and those after it to the end of its run, valid until the next call.
    #[inline(always)]
    pub(crate) unsafe fn at<V: Lanes>(&mut self, p: usize) -> *const Complex {
        let run = self.run;
        let run_idx = p / run;
        if run_idx != self.filled {
            let dst = self.buf.0.as_mut_ptr() as *mut Complex;
            self.fill_run::<V>(run_idx, dst);
            self.filled = run_idx;
        }
        (self.buf.0.as_ptr() as *const Complex).add(p % run)
    }

    // Shared-read variant of `at`, materializing into caller-owned `cursor` (for parallel workers).
    #[inline(always)]
    pub(crate) unsafe fn at_with<V: Lanes>(&self, cursor: &mut TwistCursor, p: usize) -> *const Complex {
        let run = self.run;
        let run_idx = p / run;
        if run_idx != cursor.filled {
            let dst = cursor.buf.0.as_mut_ptr() as *mut Complex;
            self.fill_run::<V>(run_idx, dst);
            cursor.filled = run_idx;
        }
        (cursor.buf.0.as_ptr() as *const Complex).add(p % run)
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn run_twist_test_on<V: Lanes>(twists: &mut RunTwists, p: usize) -> Complex {
    *twists.at::<V>(p)
}

// `RunTwists::at` on the backend `by_arch!` dispatches to, for tests.
#[cfg(test)]
by_arch!(pub(crate) fn run_twist_test<>(twists: &mut RunTwists, p: usize) -> Complex => run_twist_test_on);

// The twisted runs `run_range` of a shifted accumulation. `PRESCALED`: `scale` is folded into every
// base, and a fused `cmadd(p, w)` accumulates (`SHIFT_*`). `!PRESCALED`: the bases have unit modulus
// and `scale` multiplies `pw = cmul(p, w)`: fresh `pw * s`, accumulate `fma(pw, s, a)` (`SHIFT_POST_*`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn add_shifted_runs_on<
    V: Lanes,
    const LINEAR: bool,
    const IN_PLACE: bool,
    const FRESH: bool,
    const SQR: bool,
    const TRACK: bool,
    const PRESCALED: bool,
>(
    ap: *mut Complex,
    xp: *const Complex,
    yp: *const Complex,
    bases: &ShiftBases,
    tp: *const Complex,
    run: usize,
    scale: f64,
    (run_lo, run_hi): (usize, usize),
) -> (f64, f64, Dd, f64) {
    debug_assert_eq!(bases.lanes, V::N);
    let step = 2 * V::N;
    let whole2 = run - run % step;
    let whole = run - run % V::N;
    let tf = tp as *const f64;
    let sv = V::splat(scale);
    let xp = if IN_PLACE { ap as *const Complex } else { xp };
    let yp = if LINEAR || SQR { xp } else { yp };
    let rpb = bases.runs_per_block;
    let rpb_shift = rpb.trailing_zeros();
    let rpb_mask = rpb - 1;
    // NaN-propagating, so a NaN operand reaches `bound::mul_add_term` (COR-H1).
    use crate::simd::max_nan;
    let mut norm = NormAcc::ZERO;
    let (mut max_x, mut max_y) = (0.0f64, 0.0f64);
    for r in run_lo..run_hi {
        let b = r >> rpb_shift;
        let h = r & rpb_mask;
        let base = bases.base::<V>(b, h);
        let bv = (V::splat(base.re), V::splat(base.im));
        let at = b * bases.core + h * run;
        let (ao, xo, yo) = (ap.add(at), xp.add(at), yp.add(at));
        let (mut sum_v0, mut sum_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut max_v0, mut max_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut mx_v0, mut mx_v1) = (V::splat(0.0), V::splat(0.0));
        let (mut my_v0, mut my_v1) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        macro_rules! step {
            ($idx:expr, $sum:ident, $max:ident, $mx:ident, $my:ident) => {{
                let p = if LINEAR {
                    V::load_complex(xo.add($idx))
                } else {
                    let xv = V::load_complex(xo.add($idx));
                    if TRACK {
                        $mx = $mx.vmax(xv.0.fmadd(xv.0, xv.1.vmul(xv.1)));
                    }
                    if SQR {
                        csqr(xv)
                    } else {
                        let yv = V::load_complex(yo.add($idx));
                        if TRACK {
                            $my = $my.vmax(yv.0.fmadd(yv.0, yv.1.vmul(yv.1)));
                        }
                        cmul(xv, yv)
                    }
                };
                let w = cmul((V::load(tf.add(2 * $idx)), V::load(tf.add(2 * $idx + V::N))), bv);
                let (re, im) = if !PRESCALED {
                    combine_scaled::<V, FRESH, false, false>(cmul(p, w), sv, ao.add($idx))
                } else if FRESH {
                    cmul(p, w)
                } else {
                    let a = V::load_complex(ao.add($idx));
                    (p.1.fnmadd(w.1, p.0.fmadd(w.0, a.0)), p.1.fmadd(w.0, p.0.fmadd(w.1, a.1)))
                };
                V::store_complex(ao.add($idx), re, im);
                let sq = re.fmadd(re, im.vmul(im));
                $sum = $sum.vadd(sq);
                $max = $max.vmax(sq);
            }};
        }
        while i < whole2 {
            step!(i, sum_v0, max_v0, mx_v0, my_v0);
            step!(i + V::N, sum_v1, max_v1, mx_v1, my_v1);
            i += step;
        }
        while i < whole {
            step!(i, sum_v0, max_v0, mx_v0, my_v0);
            i += V::N;
        }
        norm.fold_vec(sum_v0.vadd(sum_v1), max_v0.vmax(max_v1));
        if !LINEAR && TRACK {
            max_x = max_nan(max_x, reduce_max_vec(mx_v0.vmax(mx_v1)));
            if !SQR {
                max_y = max_nan(max_y, reduce_max_vec(my_v0.vmax(my_v1)));
            }
        }
        while i < run {
            let prod = if LINEAR {
                *xo.add(i)
            } else {
                let xv = *xo.add(i);
                if TRACK {
                    max_x = max_nan(max_x, xv.norm_sqr());
                }
                if SQR {
                    let (re, im) = csqr::<f64>((xv.re, xv.im));
                    Complex { re, im }
                } else {
                    let yv = *yo.add(i);
                    if TRACK {
                        max_y = max_nan(max_y, yv.norm_sqr());
                    }
                    xv * yv
                }
            };
            let pw = prod * (*tp.add(i) * base);
            let t = if PRESCALED { pw } else { pw.scale(scale) };
            let out = if FRESH { t } else { *ao.add(i) + t };
            *ao.add(i) = out;
            norm.push_scalar(out.norm_sqr());
            i += 1;
        }
    }
    let (sum_sq, max_sq) = norm.into_raw();
    (max_x, if SQR { max_x } else { max_y }, sum_sq, max_sq)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn add_shifted_dispatch_on<
    V: Lanes,
    const LINEAR: bool,
    const IN_PLACE: bool,
    const FRESH: bool,
    const SQR: bool,
    const TRACK: bool,
>(
    ap: *mut Complex,
    xp: *const Complex,
    yp: *const Complex,
    bases: &ShiftBases,
    tp: *const Complex,
    run: usize,
    scale: f64,
    run_range: (usize, usize),
) -> (f64, f64, Dd, f64) {
    if bases.prescaled {
        add_shifted_runs_on::<V, LINEAR, IN_PLACE, FRESH, SQR, TRACK, true>(ap, xp, yp, bases, tp, run, scale, run_range)
    } else {
        add_shifted_runs_on::<V, LINEAR, IN_PLACE, FRESH, SQR, TRACK, false>(ap, xp, yp, bases, tp, run, scale, run_range)
    }
}

by_arch!(
    fn add_shifted_runs<const LINEAR: bool, const IN_PLACE: bool, const FRESH: bool, const SQR: bool, const TRACK: bool>(
        ap: *mut Complex,
        xp: *const Complex,
        yp: *const Complex,
        bases: &ShiftBases,
        tp: *const Complex,
        run: usize,
        scale: f64,
        run_range: (usize, usize),
    ) -> (f64, f64, Dd, f64) => add_shifted_dispatch_on
);

#[allow(clippy::too_many_arguments)]
fn add_shifted_par<
    const LINEAR: bool,
    const IN_PLACE: bool,
    const FRESH: bool,
    const SQR: bool,
    const TRACK: bool,
>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    d: usize,
    scale: f64,
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64, f64, f64) {
    let n = acc.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let run = tuning.twist_run.min(1usize << twos);
    let mut t_buf = AlignedTwistRun([MaybeUninit::<Complex>::uninit(); MAX_TWIST_RUN]);
    let t_run = &mut t_buf.0[..run];
    let mut bases_slot = MaybeUninit::<ShiftBases>::uninit();
    init_shift_bases(&mut bases_slot, n, part, twos, t_run, d, scale);
    // SAFETY: `init_shift_bases` initializes all fields of `bases_slot` and `t_run[..run]`.
    let bases = unsafe { bases_slot.assume_init_ref() };
    let total_runs = bases.odd * bases.runs_per_block;
    let (ap, xp, yp, tp) = (
        SendMutPtr(acc.as_mut_ptr()),
        SendPtr(x.as_ptr()),
        SendPtr(y.as_ptr()),
        SendPtr(t_run.as_ptr() as *const Complex),
    );
    let workers = par::linear_workers(n, budget, tuning);
    let (mx, my, sum, msq) = if workers <= 1 || total_runs < 2 {
        add_shifted_runs::<LINEAR, IN_PLACE, FRESH, SQR, TRACK>(
            ap.get(),
            xp.get(),
            yp.get(),
            bases,
            tp.get(),
            run,
            scale,
            (0, total_runs),
        )
    } else {
        par::reduce_range_grain(
            total_runs,
            workers,
            32,
            |lo, hi| {
                add_shifted_runs::<LINEAR, IN_PLACE, FRESH, SQR, TRACK>(
                    ap.get(),
                    xp.get(),
                    yp.get(),
                    bases,
                    tp.get(),
                    run,
                    scale,
                    (lo, hi),
                )
            },
            |l, r| (max_nan(l.0, r.0), max_nan(l.1, r.1), l.2.add(r.2), max_nan(l.3, r.3)),
        )
    };
    (mx, my, sum.hi + sum.lo, msq)
}

// -----------------------------------------------------------------------------
// SIMD inversion scaling & certified rounding kernels
// -----------------------------------------------------------------------------

// Scale `src` by `inv_s` into `dst`, optionally rounding to nearest-even (`ROUND`) and tracking
// `(max_dist, max_abs)` under `CHECK` / `CHECK_ABS`.
#[inline(always)]
unsafe fn scale_round_complex_on<V: Lanes, const ROUND: bool, const CHECK: bool, const CHECK_ABS: bool>(
    src: &[Complex],
    dst: &mut [Complex],
    inv_s: f64,
) -> (f64, f64) {
    debug_assert!(src.len() == dst.len());
    let len = src.len() * 2;
    let sp = src.as_ptr() as *const f64;
    let dp = dst.as_mut_ptr() as *mut f64;
    let inv = V::splat(inv_s);
    let step = 2 * V::N;
    let whole2 = len - len % step;
    let whole = len - len % V::N;
    let (mut dist_v0, mut dist_v1) = (V::splat(0.0), V::splat(0.0));
    let (mut abs_v0, mut abs_v1) = (V::splat(0.0), V::splat(0.0));
    let mut i = 0;
    macro_rules! step {
        ($idx:expr, $dist:ident, $abs:ident) => {{
            let s = V::load(sp.add($idx)).vmul(inv);
            let out = if ROUND {
                let r = s.vround();
                if CHECK_ABS {
                    $abs = $abs.vmax(r.vabs());
                }
                if CHECK {
                    $dist = $dist.vmax(s.vsub(r).vabs());
                }
                r
            } else {
                s
            };
            out.store(dp.add($idx));
        }};
    }
    while i < whole2 {
        step!(i, dist_v0, abs_v0);
        step!(i + V::N, dist_v1, abs_v1);
        i += step;
    }
    while i < whole {
        step!(i, dist_v0, abs_v0);
        i += V::N;
    }
    let mut max_dist = if CHECK { reduce_max_vec(dist_v0.vmax(dist_v1)) } else { 0.0 };
    let mut max_abs = if CHECK_ABS { reduce_max_vec(abs_v0.vmax(abs_v1)) } else { 0.0 };
    while i < len {
        let s = *sp.add(i) * inv_s;
        let out = if ROUND {
            let r = round_ties_even(s);
            if CHECK_ABS {
                max_abs = max_nan(max_abs, abs_f64(r));
            }
            if CHECK {
                max_dist = max_nan(max_dist, abs_f64(s - r));
            }
            r
        } else {
            s
        };
        *dp.add(i) = out;
        i += 1;
    }
    (max_dist, max_abs)
}

by_arch!(
    fn scale_round_complex<const ROUND: bool, const CHECK: bool, const CHECK_ABS: bool>(
        src: &[Complex],
        dst: &mut [Complex],
        inv_s: f64,
    ) -> (f64, f64) => scale_round_complex_on
);

fn scale_round_complex_par<const ROUND: bool, const CHECK: bool, const CHECK_ABS: bool>(
    src: &[Complex],
    dst: &mut [Complex],
    inv_s: f64,
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64) {
    debug_assert_eq!(src.len(), dst.len());
    let workers = par::linear_workers(src.len(), budget, tuning);
    par::reduce_slab_mut(
        dst,
        PAR_SLAB_ALIGN,
        workers,
        |start, out| scale_round_complex::<ROUND, CHECK, CHECK_ABS>(&src[start..start + out.len()], out, inv_s),
        |l, r| (max_nan(l.0, r.0), max_nan(l.1, r.1)),
    )
}

fn scale_real_band_par(src: &[Complex], dst: &mut [f64], inv_s: f64, tuning: &Tuning, budget: usize) {
    debug_assert_eq!(src.len(), dst.len());
    let workers = par::linear_workers(src.len(), budget, tuning);
    par::for_each_slab_mut(dst, PAR_SLAB_ALIGN, workers, |start, out| {
        let len = out.len();
        for (d, c) in out.iter_mut().zip(&src[start..start + len]) {
            *d = c.re * inv_s;
        }
    });
}

// Scale real parts of `src` by `inv_s`, round to nearest-even into `i64`, and when `CHECK`
// measure `max(|s_re - r_re|, |s_im|)` (NaN if any input is NaN or the scaled value is infinite).
// When `!CHECK_ABS`, `|s_re| < 2^51 - 1` is proven a priori, so `v = s_re + ROUND_MAGIC` rounds
// directly without `vround` or `max_abs`: `v` lies in `(2^52, 2^53)` where the ulp is 1 and
// `ROUND_MAGIC` is even, so `v` is `round_ties_even(s_re) + ROUND_MAGIC` exactly, and under `CHECK`
// `r_re = v - ROUND_MAGIC` (exact) is the very `vround(s_re)` up to the sign of a zero, giving the
// same `|s_re - r_re|` bit for bit. Under `CHECK_ABS` `vround` runs first, and if `max_abs`
// lands in `[2^51, 2^53)` (past the magic window) the vector part is redone exactly below.
#[inline(always)]
unsafe fn scale_round_i64_on<V: Lanes, const CHECK: bool, const CHECK_ABS: bool>(
    src: &[Complex],
    dst: &mut [i64],
    inv_s: f64,
) -> (f64, f64) {
    assert_eq!(src.len(), dst.len());
    let len = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let inv = V::splat(inv_s);
    let magic = V::splat(ROUND_MAGIC);
    let step = 2 * V::N;
    let whole2 = len - len % step;
    let whole = len - len % V::N;
    let (mut dist_v0, mut dist_v1) = (V::splat(0.0), V::splat(0.0));
    let (mut abs_v0, mut abs_v1) = (V::splat(0.0), V::splat(0.0));
    let mut ctmp = [Complex::ZERO; MAX_LANES];
    let mut i = 0;
    macro_rules! bias_vec {
        ($re:expr, $im:expr, $dist:ident, $abs:ident) => {{
            let s_re = $re.vmul(inv);
            if CHECK_ABS {
                let r_re = s_re.vround();
                $abs = $abs.vmax(r_re.vabs());
                if CHECK {
                    $dist = $dist.vmax(s_re.vsub(r_re).vabs()).vmax($im.vmul(inv).vabs());
                }
                r_re.vadd(magic)
            } else {
                let biased = s_re.vadd(magic);
                if CHECK {
                    let r_re = biased.vsub(magic);
                    $dist = $dist.vmax(s_re.vsub(r_re).vabs()).vmax($im.vmul(inv).vabs());
                }
                biased
            }
        }};
    }
    while i < whole2 {
        let (re0, im0) = V::load_complex(sp.add(i));
        let (re1, im1) = V::load_complex(sp.add(i + V::N));
        let m0 = bias_vec!(re0, im0, dist_v0, abs_v0);
        let m1 = bias_vec!(re1, im1, dist_v1, abs_v1);
        if !V::store_unbiased_i64_pair(dp.add(i), m0, m1) {
            V::store_complex(ctmp.as_mut_ptr(), m0, m1);
            let cp = ctmp.as_ptr();
            for j in 0..V::N {
                let c = *cp.add(j);
                *dp.add(i + j) = magic_unbias_i64(c.re);
                *dp.add(i + V::N + j) = magic_unbias_i64(c.im);
            }
        }
        i += step;
    }
    while i < whole {
        let (re, im) = V::load_complex(sp.add(i));
        let m = bias_vec!(re, im, dist_v0, abs_v0);
        V::store_complex(ctmp.as_mut_ptr(), m, m);
        let cp = ctmp.as_ptr();
        for j in 0..V::N {
            *dp.add(i + j) = magic_unbias_i64((*cp.add(j)).re);
        }
        i += V::N;
    }
    let mut max_dist = if CHECK { reduce_max_vec(dist_v0.vmax(dist_v1)) } else { 0.0 };
    let mut max_abs = if CHECK_ABS { reduce_max_vec(abs_v0.vmax(abs_v1)) } else { 0.0 };
    while i < len {
        let c = *sp.add(i);
        let s_re = c.re * inv_s;
        let r_re = round_ties_even(s_re);
        if CHECK_ABS {
            max_abs = max_nan(max_abs, abs_f64(r_re));
        }
        if CHECK {
            max_dist = max_nan(max_nan(max_dist, abs_f64(s_re - r_re)), abs_f64(c.im * inv_s));
        }
        *dp.add(i) = r_re as i64;
        i += 1;
    }
    if CHECK_ABS && (MAGIC_INT_LIMIT..MAX_EXACT_INT).contains(&max_abs) {
        let mut k = 0;
        while k < whole {
            *dp.add(k) = round_ties_even((*sp.add(k)).re * inv_s) as i64;
            k += 1;
        }
    }
    (max_dist, max_abs)
}

by_arch!(
    fn scale_round_i64<const CHECK: bool, const CHECK_ABS: bool>(
        src: &[Complex],
        dst: &mut [i64],
        inv_s: f64,
    ) -> (f64, f64) => scale_round_i64_on
);

fn scale_round_i64_par<const CHECK: bool, const CHECK_ABS: bool>(
    src: &[Complex],
    dst: &mut [i64],
    inv_s: f64,
    tuning: &Tuning,
    budget: usize,
) -> (f64, f64) {
    debug_assert_eq!(src.len(), dst.len());
    let workers = par::linear_workers(src.len(), budget, tuning);
    par::reduce_slab_mut(
        dst,
        PAR_SLAB_ALIGN,
        workers,
        |start, out| scale_round_i64::<CHECK, CHECK_ABS>(&src[start..start + out.len()], out, inv_s),
        |l, r| (max_nan(l.0, r.0), max_nan(l.1, r.1)),
    )
}

// -----------------------------------------------------------------------------
// Loader / NaN-hygiene tests (the kernels above on every dispatched backend vs scalar)
// -----------------------------------------------------------------------------

#[cfg(all(test, feature = "std"))]
mod loader_tests {
    use super::*;
    use crate::simd::cap_lanes;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    const CAPS: [usize; 2] = [1, usize::MAX];
    const LENS: [usize; 16] = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33, 1023, 1024, 1025, 2 * 1024 + 13];

    fn bits(c: &[Complex]) -> Vec<(u64, u64)> {
        c.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
    }

    fn close(a: f64, b: f64) -> bool {
        a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
    }

    // `(norm2, norm1)` must bound the plain `f64` norms from above (up to their own rounding).
    fn check_norms(what: &str, n2: f64, n1: f64, sq: f64, l1: f64) {
        assert!(n2 >= sq.sqrt() * (1.0 - 1e-13) && n1 >= l1 * (1.0 - 1e-13), "{what}: norms ({n2}, {n1}) below ({sq}, {l1})");
    }

    // Edge `i64`s for the AVX2 magic window `[-2^51, 2^51)`, `2^53` exactness and the ends of `i64`.
    fn i64_edges() -> Vec<i64> {
        let (p51, p53) = (1i64 << 51, 1i64 << 53);
        vec![
            0,
            1,
            -1,
            p51 - 1,
            -p51,
            p51,
            -p51 - 1,
            p51 + 1,
            p53 - 1,
            -(p53 - 1),
            p53,
            -p53,
            p53 + 1,
            -(p53 + 1),
            p53 + 2,
            1 << 54,
            -(1 << 62),
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
        ]
    }

    #[test]
    fn test_loaders_match_scalar_bit_for_bit() {
        let mut rng = StdRng::seed_from_u64(0x10ad);
        for &len in &LENS {
            // Real: all-integer, or a non-integer in the last lane / the middle / a later block.
            for frac_at in [None, Some(len - 1), Some(len / 2), Some(len.saturating_sub(3).min(1030))] {
                let mut x: Vec<f64> = (0..len).map(|_| rng.gen_range(-1000i32..1000) as f64).collect();
                if let Some(k) = frac_at {
                    x[k] += 0.25;
                }
                let want_int = x.iter().all(|&v| is_exact_int(v));
                let (sq, l1) = (x.iter().map(|v| v * v).sum::<f64>(), x.iter().map(|v| v.abs()).sum::<f64>());
                let mut runs = Vec::new();
                for cap in CAPS {
                    cap_lanes(cap);
                    let mut dst = vec![Complex::new(7.0, 7.0); len];
                    let (n2, n1, ei, az) = load_real_and_norms(&x, &mut dst);
                    let want: Vec<Complex> = x.iter().map(|&re| Complex::new(re, 0.0)).collect();
                    assert_eq!(bits(&dst), bits(&want), "real loader points, len {len}, cap {cap}");
                    assert_eq!((ei, az), (want_int, x.iter().all(|&v| v == 0.0)), "real flags, len {len}, cap {cap}");
                    check_norms("real", n2, n1, sq, l1);
                    runs.push((n2, n1));
                }
                assert!(close(runs[0].0, runs[1].0) && close(runs[0].1, runs[1].1), "real norms differ by backend: {runs:?}");

                // Complex: the same, plus a non-zero imaginary part somewhere.
                let mut c: Vec<Complex> = x.iter().map(|&re| Complex::new(re, 0.0)).collect();
                for im_at in [None, Some(len - 1), Some(len / 3)] {
                    if let Some(k) = im_at {
                        c[k].im = -3.0;
                    }
                    let want_real = c.iter().all(|c| c.im == 0.0);
                    let want_int = c.iter().all(|c| is_exact_int(c.re) && is_exact_int(c.im));
                    let mut runs = Vec::new();
                    for cap in CAPS {
                        cap_lanes(cap);
                        let mut dst = vec![Complex::new(7.0, 7.0); len];
                        let (n2, n1, ei, er, _) = load_complex_and_norms(&c, &mut dst);
                        assert_eq!(bits(&dst), bits(&c), "complex loader points, len {len}, cap {cap}");
                        assert_eq!((ei, er), (want_int, want_real), "complex flags, len {len}, cap {cap}");
                        runs.push((n2, n1));
                    }
                    assert!(close(runs[0].0, runs[1].0) && close(runs[0].1, runs[1].1), "complex norms differ: {runs:?}");
                }
            }

            // i64: random values with edge values dropped at random lanes.
            let edges = i64_edges();
            for round in 0..6 {
                let mut x: Vec<i64> = (0..len).map(|_| rng.gen_range(-(1i64 << 40)..(1i64 << 40))).collect();
                if round == 1 {
                    x.fill(0);
                }
                if round >= 2 {
                    for _ in 0..(1 + len / 64) {
                        let k = rng.gen_range(0..len);
                        x[k] = edges[rng.gen_range(0..edges.len())];
                    }
                }
                if round == 5 {
                    x.iter_mut().for_each(|v| *v = edges[rng.gen_range(0..edges.len())]);
                }
                let want: Vec<Complex> = x.iter().map(|&v| Complex::new(v as f64, 0.0)).collect();
                let want_int = x.iter().all(|&v| (v as f64) as i128 == v as i128);
                let want_zero = x.iter().all(|&v| v == 0);
                let mut runs = Vec::new();
                for cap in CAPS {
                    cap_lanes(cap);
                    let mut dst = vec![Complex::new(7.0, 7.0); len];
                    let (n2, n1, q2, q1, ei, az) = load_i64_and_norms(&x, &mut dst);
                    assert_eq!(bits(&dst), bits(&want), "i64 loader points, len {len}, cap {cap}, x {x:?}");
                    assert_eq!((ei, az), (want_int, want_zero), "i64 flags, len {len}, cap {cap}, x {x:?}");
                    assert_eq!(q2 == 0.0 && q1 == 0.0, want_int, "i64 quantization, len {len}, cap {cap}");
                    runs.push((n2, n1, q2, q1));
                }
                let (a, b) = (runs[0], runs[1]);
                assert!(close(a.0, b.0) && close(a.1, b.1) && close(a.2, b.2) && close(a.3, b.3), "i64 norms differ: {runs:?}");
            }
        }
        cap_lanes(usize::MAX);
    }

    // API-L2: an `i64` that converts to `f64` exactly is as exact as the same `f64` given to
    // `forward_real`; only a value that rounds (`2^53 + 1`, `i64::MAX`) loses `is_exact_int`.
    #[test]
    fn test_forward_i64_exact_int_matches_forward_real() {
        let t = Tuning::default();
        let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &t).unwrap();
        let w = plan.spectrum_len();
        let (mut a, mut b) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
        for x in [[1i64 << 54, 0], [i64::MIN, 3], [-(1i64 << 62), 1 << 60], [(1i64 << 53) + 2, -5], [1 << 53, 1]] {
            let xf = [x[0] as f64, x[1] as f64];
            let (si, sf) = (plan.forward_i64(&x, &mut a), plan.forward_real(&xf, &mut b));
            assert!(si.is_exact_int() && sf.is_exact_int(), "{x:?}: forward_i64 {} vs forward_real {}", si.is_exact_int(), sf.is_exact_int());
            assert_eq!(si.error_bound(), sf.error_bound(), "{x:?}");
        }
        for x in [[(1i64 << 53) + 1, 0], [i64::MAX, 0], [-(1i64 << 53) - 1, 7]] {
            let s = plan.forward_i64(&x, &mut a);
            assert!(!s.is_exact_int() && s.error_bound().is_finite(), "{x:?}");
            let mut out = [0i64; 4];
            assert!(plan.invert_i64(s, &mut out).is_err(), "{x:?}");
        }
        // Exact but past 2^53 on output: refused, never a wrong `Ok`.
        let mut out = [0i64; 4];
        assert!(plan.invert_i64(plan.forward_i64(&[1 << 54], &mut a), &mut out).is_err());
        // Values the bound can prove come back exactly.
        for v in [(1i64 << 45) + 3, -(1i64 << 45), 1 << 40] {
            let s = plan.forward_i64(&[v], &mut a);
            plan.invert_i64(s, &mut out).unwrap();
            assert_eq!(out, [v, 0, 0, 0]);
        }
    }

    // COR-M1: subnormal and huge inputs keep a finite, valid bound (no `1 / max_abs` overflow).
    #[test]
    fn test_subnormal_and_huge_inputs_keep_finite_bounds() {
        let t = Tuning::default();
        let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &t).unwrap();
        let w = plan.spectrum_len();
        let mut buf = vec![Complex::ZERO; w];
        let tiny = [f64::from_bits(1), f64::from_bits(3), 2f64.powi(-1024), 2f64.powi(-1023), 2f64.powi(-1022), 1e-310, 3e-200];
        // Above the `[2^-400, 2^400]` window but below the `2^500` ceiling where `SpectrumError` poisons.
        let huge = [2f64.powi(401), 3.0 * 2f64.powi(450), 2f64.powi(490), 1.5 * 2f64.powi(494)];
        for &v in tiny.iter().chain(&huge) {
            for x in [[v, 0.0, 0.0], [v, -v, 0.0], [0.0, v, v / 2.0]] {
                for cap in CAPS {
                    cap_lanes(cap);
                    let s = plan.forward_real(&x, &mut buf);
                    let bound = s.error_bound();
                    assert!(bound.is_finite(), "false poison for {x:?} (cap {cap})");
                    let mut out = [Complex::ZERO; 4];
                    plan.invert(s, &mut out);
                    for (k, o) in out.iter().enumerate() {
                        let want = x.get(k).copied().unwrap_or(0.0);
                        assert!((o.re - want).abs() <= bound && o.im.abs() <= bound, "{x:?}[{k}] = {o:?}, bound {bound}");
                    }
                    let c: Vec<Complex> = x.iter().map(|&v| Complex::new(v, -v)).collect();
                    assert!(plan.forward(&c, &mut buf).error_bound().is_finite(), "complex false poison for {x:?}");
                }
            }
        }
        cap_lanes(usize::MAX);
        // Past the ceiling (`f64::MAX`, whose norm bound overflows outright) the spectrum is refused.
        for v in [2f64.powi(501), 2f64.powi(1000), f64::MAX] {
            let s = plan.forward_real(&[v], &mut buf);
            let mut out = [Complex::ZERO; 4];
            assert!(!s.error_bound().is_finite() && plan.invert_exact(s, &mut out).is_err(), "{v:e}");
        }
    }

    // COR-H1, loaders end to end: a NaN/Inf anywhere (vector body, scalar tail, later block) poisons.
    #[test]
    fn test_nan_and_inf_inputs_poison_forward() {
        let t = Tuning::default();
        for &len in &[1usize, 3, 4, 9, 17, 1025, 2100] {
            let plan = SpectrumPlan::new(Shape::Span { len }, &t).unwrap();
            let w = plan.spectrum_len();
            let mut buf = vec![Complex::ZERO; w];
            for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for at in [0, len / 2, len - 1, len.min(1030) - 1] {
                    for cap in CAPS {
                        cap_lanes(cap);
                        let mut x: Vec<f64> = (0..len).map(|i| (i % 7) as f64).collect();
                        x[at] = bad;
                        let s = plan.forward_real(&x, &mut buf);
                        assert!(!s.error_bound().is_finite(), "real {bad} at {at}/{len} (cap {cap})");
                        let mut out = vec![0i64; len];
                        assert!(plan.invert_i64(s, &mut out).is_err());
                        let mut c: Vec<Complex> = (0..len).map(|i| Complex::new((i % 7) as f64, 0.0)).collect();
                        c[at].im = bad;
                        let s = plan.forward(&c, &mut buf);
                        assert!(!s.error_bound().is_finite(), "complex im {bad} at {at}/{len} (cap {cap})");
                        let mut out = vec![Complex::ZERO; len];
                        assert!(plan.invert_exact(s, &mut out).is_err());
                    }
                }
            }
        }
        cap_lanes(usize::MAX);
    }

    #[inline(always)]
    unsafe fn vmax_probe_on<V: Lanes>(a: &[f64], b: &[f64], out: &mut [f64]) -> f64 {
        let mut acc = V::splat(0.0);
        let mut i = 0;
        while i + V::N <= a.len() {
            let m = V::load(a.as_ptr().add(i)).vmax(V::load(b.as_ptr().add(i)));
            m.store(out.as_mut_ptr().add(i));
            acc = acc.vmax(m);
            i += V::N;
        }
        reduce_max_vec(acc)
    }

    by_arch!(fn vmax_probe<>(a: &[f64], b: &[f64], out: &mut [f64]) -> f64 => vmax_probe_on);

    // COR-H1, kernels: `vmax`, `reduce_max_vec`, `NormAcc`, `add_plain` and `scale_round_*` maxima keep NaN.
    #[test]
    fn test_nan_reaches_kernel_maxima() {
        let nan = f64::NAN;
        let pairs = [(nan, 1.0), (1.0, nan), (nan, nan), (2.0, 1.0), (1.0, 2.0), (f64::INFINITY, nan), (-nan, 0.0), (0.0, 0.0)];
        for cap in CAPS {
            cap_lanes(cap);
            // Each pair alone in an 8-lane vector of zeros, at every lane, both as a fresh value
            // and as the running accumulator.
            for &(x, y) in &pairs {
                for lane in 0..8 {
                    let (mut a, mut b, mut out) = ([0.0f64; 8], [0.0f64; 8], [0.0f64; 8]);
                    (a[lane], b[lane]) = (x, y);
                    let red = vmax_probe(&a, &b, &mut out);
                    let want_nan = x.is_nan() || y.is_nan();
                    assert_eq!(out[lane].is_nan(), want_nan, "vmax({x}, {y}) lane {lane} cap {cap}");
                    if !want_nan {
                        assert_eq!(out[lane], x.max(y));
                    }
                    assert_eq!(red.is_nan(), want_nan, "reduced vmax({x}, {y}) lane {lane} cap {cap}");
                }
            }

            for len in [1usize, 2, 5, 8, 9, 13, 1030] {
                for at in [0, len / 2, len - 1] {
                    // add_plain: NaN in x or in y reaches its input maximum and the output norms.
                    let base: Vec<Complex> = (0..len).map(|i| Complex::new(i as f64, 1.0)).collect();
                    for in_x in [true, false] {
                        let (mut x, mut y) = (base.clone(), base.clone());
                        if in_x {
                            x[at].im = nan;
                        } else {
                            y[at].re = nan;
                        }
                        let mut acc = vec![Complex::ZERO; len];
                        let (mx, my, sum, msq) = add_plain::<false, true, false, false, true, false, true>(&mut acc, &x, &y, 1.0);
                        assert!(if in_x { mx.is_nan() } else { my.is_nan() }, "add_plain input max, len {len} at {at} cap {cap}");
                        assert!(msq.is_nan() && sum.is_nan(), "add_plain output norms, len {len} at {at} cap {cap}");
                    }

                    // scale_round_*: NaN in the real or (checked i64) imaginary part.
                    let src: Vec<Complex> = (0..len).map(|i| Complex::new(i as f64 * 4.0 + 0.25, 0.0)).collect();
                    for im in [false, true] {
                        let mut s = src.clone();
                        if im {
                            s[at].im = nan;
                        } else {
                            s[at].re = nan;
                        }
                        let mut dc = vec![Complex::ZERO; len];
                        let (d, a) = scale_round_complex::<true, true, true>(&s, &mut dc, 0.25);
                        assert!(d.is_nan() && a.is_nan(), "scale_round_complex len {len} at {at} im {im} cap {cap}: {d} {a}");
                        let (d, _) = scale_round_complex::<true, true, false>(&s, &mut dc, 0.25);
                        assert!(d.is_nan(), "scale_round_complex<CHECK> len {len} at {at} cap {cap}");
                        let mut di = vec![0i64; len];
                        let (d, a) = scale_round_i64::<true, true>(&s, &mut di, 0.25);
                        assert!(d.is_nan() && (im || a.is_nan()), "scale_round_i64 len {len} at {at} im {im} cap {cap}: {d} {a}");
                        let (d, _) = scale_round_i64::<true, false>(&s, &mut di, 0.25);
                        assert!(d.is_nan(), "scale_round_i64<CHECK> len {len} at {at} im {im} cap {cap}");
                        if !im {
                            let (_, a) = scale_round_i64::<false, true>(&s, &mut di, 0.25);
                            assert!(a.is_nan(), "scale_round_i64<CHECK_ABS> len {len} at {at} cap {cap}");
                        }
                    }
                }
            }
        }
        cap_lanes(usize::MAX);
    }

    // PERF-M7.3: the `!CHECK_ABS` magic path rounds and measures exactly as `vround` does.
    #[test]
    fn test_scale_round_i64_magic_path_matches_vround() {
        let mut rng = StdRng::seed_from_u64(0x5ca1e);
        for &len in &LENS {
            let src: Vec<Complex> = (0..len)
                .map(|i| {
                    let k = rng.gen_range(-(1i64 << 49)..(1i64 << 49)) as f64;
                    let re = match i % 5 {
                        0 => k + 0.5,
                        1 => -0.3,
                        2 => k - 0.5,
                        3 => k + rng.gen_range(-0.49..0.49),
                        _ => k,
                    };
                    Complex::new(re * 8.0, rng.gen_range(-0.4..0.4))
                })
                .collect();
            let exact: Vec<i64> = src.iter().map(|c| round_ties_even(c.re * 0.125) as i64).collect();
            let mut want = None;
            for cap in CAPS {
                cap_lanes(cap);
                let mut dists = Vec::new();
                for (chk, abs) in [(false, false), (false, true), (true, false), (true, true)] {
                    let mut dst = vec![0i64; len];
                    let (d, _) = match (chk, abs) {
                        (false, false) => scale_round_i64::<false, false>(&src, &mut dst, 0.125),
                        (false, true) => scale_round_i64::<false, true>(&src, &mut dst, 0.125),
                        (true, false) => scale_round_i64::<true, false>(&src, &mut dst, 0.125),
                        (true, true) => scale_round_i64::<true, true>(&src, &mut dst, 0.125),
                    };
                    assert_eq!(dst, exact, "scale_round_i64<{chk}, {abs}> output, len {len}, cap {cap}");
                    if chk {
                        dists.push(d.to_bits());
                    }
                }
                assert_eq!(dists[0], dists[1], "magic vs vround rounding distance, len {len}, cap {cap}");
                if let Some(w) = &want {
                    assert_eq!(w, &dists, "backends differ, len {len}");
                } else {
                    want = Some(dists);
                }
            }
        }
        cap_lanes(usize::MAX);
    }

    // PERF-H3: an operation whose operands' maxima are cached computes the same points and the same
    // bound as one that re-measures them, and every cached maximum is the measure of the points it
    // describes (within the `4u` `meas_inf` allows).
    #[test]
    fn test_cached_max_sq_matches_measured() {
        type Op = fn(&mut Spectrum<'_>, &Spectrum<'_>, &Spectrum<'_>);
        let ops: [(&str, Op); 13] = [
            ("mul_add", |a, x, y| a.mul_add(x, y)),
            ("sqr_add_shifted", |a, x, _| a.sqr_add_shifted(x, 3, 2.0, Sign::Minus)),
            ("mul_add_shifted", |a, x, y| a.mul_add_shifted(x, y, 5, -0.75, Sign::Plus)),
            ("mul_add_shifted post", |a, x, y| a.mul_add_shifted(x, y, 1, 2f64.powi(-600), Sign::Plus)),
            ("add_shifted", |a, x, _| a.add_shifted(x, 1, 3.0, Sign::Plus)),
            ("scale", |a, _, _| a.scale(0.5)),
            ("square", |a, _, _| a.square()),
            ("mul_assign", |a, _, y| a.mul_assign(y)),
            ("shift", |a, _, _| a.shift(2)),
            ("scale_complex", |a, _, _| a.scale_complex(Complex::new(0.5, -1.25))),
            ("neg", |a, _, _| a.neg()),
            ("sqr_sub", |a, x, _| a.sqr_sub(x)),
            ("mul_add acc as x", |a, _, y| {
                let mut tmp_buf = vec![Complex::ZERO; a.plan.spectrum_len()];
                let mut tmp = a.plan.zeroed(&mut tmp_buf);
                tmp.copy_from(a);
                a.mul_add(&tmp, y);
            }),
        ];
        // The measure a tracking kernel takes, as both evaluations (fused or not) would.
        let measure = |s: &Spectrum<'_>| s.points.iter().map(|z| z.norm_sqr()).fold(0.0f64, f64::max);
        let shapes = [
            Shape::Span { len: 8 },
            Shape::Linear { a: 5, b: 6 },
            Shape::Span { len: 45 },
            Shape::Cyclic { n: 12 },
            Shape::Cyclic { n: 45 },
            Shape::Span { len: 700 },
            Shape::Cyclic { n: 4096 },
        ];
        let mut rng = StdRng::seed_from_u64(0xCAC4E);
        let t = Tuning::default();
        for cap in CAPS {
            cap_lanes(cap);
            for shape in shapes {
                let plan = SpectrumPlan::new(shape, &t).unwrap();
                let w = plan.spectrum_len();
                let len = match shape {
                    Shape::Cyclic { n } => n,
                    _ => 3,
                };
                let xs: Vec<i64> = (0..len).map(|_| rng.gen_range(-1000..1000)).collect();
                let ys: Vec<i64> = (0..len).map(|_| rng.gen_range(-1000..1000)).collect();
                let mut bufs: Vec<Vec<Complex>> = (0..6).map(|_| vec![Complex::ZERO; w]).collect();
                let [b0, b1, b2, b3, b4, b5] = &mut bufs[..] else { unreachable!() };
                let (xa, ya, mut acc_a) = (plan.forward_i64(&xs, b0), plan.forward_i64(&ys, b1), plan.zeroed(b2));
                let (mut xb, mut yb, mut acc_b) = (plan.forward_i64(&xs, b3), plan.forward_i64(&ys, b4), plan.zeroed(b5));
                assert!(xa.max_sq.get().is_none() && ya.max_sq.get().is_none(), "forward leaves the maximum unmeasured");
                for round in 0..2 {
                    for (name, op) in ops {
                        let what = format!("{shape:?} cap {cap} round {round} {name}");
                        // `a` uses (and fills) the caches; `b` forgets them all before every operation.
                        op(&mut acc_a, &xa, &ya);
                        for s in [&mut xb, &mut yb, &mut acc_b] {
                            s.max_sq.forget();
                        }
                        op(&mut acc_b, &xb, &yb);
                        assert_eq!(bits(acc_a.points), bits(acc_b.points), "{what}: points");
                        let (ea, eb) = (acc_a.error_bound(), acc_b.error_bound());
                        assert!(ea.is_finite() && close(ea, eb), "{what}: bound {ea:e} cached vs {eb:e} measured");
                        assert!(close(acc_a.norm_bound(), acc_b.norm_bound()), "{what}: norm bound");
                        for (who, s) in [("acc", &acc_a), ("x", &xa), ("y", &ya)] {
                            if let Some(m) = s.max_sq.get() {
                                let want = measure(s);
                                assert!(
                                    (m - want).abs() <= 4.0 * f64::EPSILON * want,
                                    "{what}: cached {who} maximum {m:e} vs measured {want:e}"
                                );
                            }
                        }
                        // Without 64-bit atomics `MaxSq` never caches.
                        #[cfg(target_has_atomic = "64")]
                        assert!(acc_a.max_sq.get().is_some() || name == "neg", "{what}: the output is measured");
                    }
                    // Keep the magnitudes moderate for the next round.
                    acc_a.clear();
                    acc_b.clear();
                    assert!(acc_a.max_sq.get().is_none(), "clear forgets the maximum");
                }
            }
        }
        cap_lanes(usize::MAX);
    }
}
