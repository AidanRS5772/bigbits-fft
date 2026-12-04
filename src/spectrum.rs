//! Reusable complex spectra for batches of products: each operand transformed once, linear
//! combinations of shifted and scaled products accumulated in the spectrum, and inverted once.

use super::convolution::{load_complex_padded, pointwise};
use super::simd::{by_arch, cmul, typed, unit_root, Complex, Flag, Lanes};
use super::size::{
    complex_table_len, find_fft_size, size_parts, FftError, COMPLEX_SPECTRUM_LINE,
    COMPLEX_TABLE_LINE, FFT_ODD_PARTS,
};
use super::transform::{scale_complex_slice, transform, turned_bits, BLOCK_RESIDUES};
use super::twiddles::{with_tables, FftBackward, FftForward, SliceFftTwiddles};
use super::Tuning;

/// Whether a term adds to or subtracts from a spectrum accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

/// Reusable complex spectra for a batch of convolutions sharing operands.
///
/// A plan is made for the coefficients its results span (`min_len`: the transform runs at the least
/// supported size `n >= min_len`). Each spectrum lives in caller-lent [`SpectrumStorage`] of
/// [`spectrum_len`](Self::spectrum_len) `Complex` entries, kept in stages' order (no reordering).
///
/// ```
/// use bigbits_fft::{Complex, Sign, SpectrumPlan, Tuning};
///
/// // (1 + 2z) * (3 + 4z) - 2 * z * (3 + 4z)^2
/// let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
/// let y = [Complex::new(3.0, 0.0), Complex::new(4.0, 0.0)];
/// let plan = SpectrumPlan::new(4, &Tuning::default())?;
/// let mut store = vec![Complex::ZERO; 3 * plan.spectrum_len()];
/// let (xs, rest) = store.split_at_mut(plan.spectrum_len());
/// let (ys, acc) = rest.split_at_mut(plan.spectrum_len());
/// let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
/// let mut sum = plan.zeroed(acc);
/// sum.mul_add(&sx, &sy);
/// sum.mul_add_shifted(&sy, &sy, 1, 2.0, Sign::Minus);
/// let mut out = [Complex::ZERO; 4];
/// plan.invert(sum, &mut out);
/// // x*y = [3, 10, 8, 0]; 2*z*y^2 = [0, 18, 48, 32]; diff = [3, -8, -40, -32]
/// for (got, want) in out.iter().zip([3.0, -8.0, -40.0, -32.0]) {
///     assert!((got.re - want).abs() < 1e-11 && got.im.abs() < 1e-11);
/// }
/// # Ok::<(), bigbits_fft::FftError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SpectrumPlan<'t> {
    size: usize,
    min_len: usize,
    lent: Option<SliceFftTwiddles<'t>>,
    tuning: Tuning,
}

impl SpectrumPlan<'static> {
    /// Plan spectra spanning at least `min_len` coefficients on the process's cached twiddle tables
    /// (`std` feature; without `std`, use [`SpectrumPlan::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(min_len: usize, tuning: &Tuning) -> Result<Self, FftError> {
        Self::made(min_len, tuning)
    }

    fn made(min_len: usize, tuning: &Tuning) -> Result<Self, FftError> {
        let size = find_fft_size(min_len.max(1)).ok_or(FftError::TooLarge { len: min_len })?;
        Ok(SpectrumPlan { size, min_len, lent: None, tuning: *tuning })
    }

    /// The `Complex` entries of twiddle tables [`new_in`](SpectrumPlan::new_in) requires for `min_len`.
    pub fn table_len(min_len: usize) -> Result<usize, FftError> {
        let size = find_fft_size(min_len.max(1)).ok_or(FftError::TooLarge { len: min_len })?;
        Ok(complex_table_len(size))
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on [`table_len`](Self::table_len):
    /// `TABLE_SLOPE * N + TABLE_EXTRA` `Complex` entries hold tables for a plan of `2 N`
    /// coefficients (`TABLE_SLOPE * min_len / 2 + TABLE_EXTRA`). Proved at compile time.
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
    /// Plan spectra with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](SpectrumPlan::table_len) `Complex` entries, which need not be zeroed). Never
    /// touches the process cache and allocates nothing. Panics if `tables` is too short.
    pub fn new_in(min_len: usize, tables: &'t mut [Complex], tuning: &Tuning) -> Result<Self, FftError> {
        let mut plan: SpectrumPlan<'t> = SpectrumPlan::made(min_len, tuning)?;
        plan.lent = Some(SliceFftTwiddles::build(plan.size, tables));
        Ok(plan)
    }

    /// The coefficient span `min_len` this plan was made for.
    pub fn len(&self) -> usize {
        self.min_len
    }

    /// Whether the plan was made for zero coefficients.
    pub fn is_empty(&self) -> bool {
        self.min_len == 0
    }

    /// The `Complex` entries one spectrum occupies in storage (equal to the internal transform size).
    pub fn spectrum_len(&self) -> usize {
        self.size
    }

    /// Transform `x` (at most `self.len().max(1)` elements) into `storage`.
    pub fn forward<'a>(&'a self, x: &[Complex], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        assert!(x.len() <= self.min_len.max(1), "a spectrum plan of {} coefficients was given {} inputs", self.min_len, x.len());
        let words = self.slice_storage(storage.points());
        if !x.is_empty() {
            load_complex_padded(x, words);
            with_tables!(self.lent, self.size, |tw| {
                transform::<FftForward>(words, tw, &self.tuning);
            });
        }
        Spectrum { plan: self, points: words, reach: x.len(), fresh: x.is_empty() }
    }

    /// An empty accumulator spectrum in `storage`: touches no memory until its first term.
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let words = self.slice_storage(storage.points());
        Spectrum { plan: self, points: words, reach: 0, fresh: true }
    }

    /// Invert `s` into `out` (at most [`len`](Self::len) elements, starting from coefficient 0).
    /// Panics if any term wraps onto `[0..out.len())`.
    pub fn invert(&self, s: Spectrum<'_>, out: &mut [Complex]) {
        self.invert_band(s, 0, out);
    }

    /// Invert `s` and read coefficients `[from..from + out.len())`: exact where `from + out.len()
    /// <= self.len()` and no term reaches `self.len()` past `from` (what wraps lands below `from`).
    pub fn invert_band(&self, s: Spectrum<'_>, from: usize, out: &mut [Complex]) {
        let len = out.len();
        assert!(s.plan.size == self.size, "a spectrum inverted by another plan than its own");
        assert!(from + len <= self.min_len, "coefficients {from} to {} are past the plan's {}", from + len, self.min_len);
        assert!(
            s.fresh || from + self.min_len >= s.reach,
            "coefficients from {from} take what wraps from {} on, and a term reaches {}",
            from + self.min_len,
            s.reach
        );
        if s.fresh || len == 0 {
            out.fill(Complex::ZERO);
            return;
        }
        let points = s.points;
        with_tables!(self.lent, self.size, |tw| {
            transform::<FftBackward>(points, tw, &self.tuning);
        });
        scale_complex_slice(points, self.size);
        out.copy_from_slice(&points[from..from + len]);
    }

    fn slice_storage<'a>(&self, storage: &'a mut [Complex]) -> &'a mut [Complex] {
        let need = self.size;
        assert!(storage.len() >= need, "a spectrum takes {need} Complex points and was lent {}", storage.len());
        &mut storage[..need]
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
/// linear combination of products in stages' order.
pub struct Spectrum<'a> {
    plan: &'a SpectrumPlan<'a>,
    points: &'a mut [Complex],
    reach: usize,
    fresh: bool,
}

impl core::fmt::Debug for Spectrum<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Spectrum {{ size: {}, reach: {}, fresh: {} }}", self.plan.size, self.reach, self.fresh)
    }
}

impl Spectrum<'_> {
    /// `self += x * y`.
    pub fn mul_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.mul_add_shifted(x, y, 0, 1.0, Sign::Plus);
    }

    /// `self ±= scale * shift(x * y, shift)`, shifting the product up by `shift` elements
    /// (cyclically mod the plan's transform size) and multiplying by `+scale` or `-scale`.
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.same(x);
        self.same(y);
        if x.fresh || y.fresh || scale == 0.0 {
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = (x.reach + y.reach - 1).saturating_add(shift);
        let fresh = self.fresh;
        if d == 0 {
            typed!(F = fresh => add_plain::<F>(self.points, x.points, y.points, signed_scale));
        } else {
            let run = self.plan.tuning.twist_run;
            typed!(F = fresh => add_shifted::<F>(self.points, x.points, y.points, d, signed_scale, run));
        }
        self.reach = if fresh { reach } else { self.reach.max(reach) };
        self.fresh = false;
    }

    /// `self = self * y` (pointwise product in the spectrum = cyclic convolution).
    pub fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        if self.fresh {
            return;
        }
        if y.fresh {
            self.fresh = true;
            self.reach = 0;
            return;
        }
        pointwise(self.points, Some(y.points));
        self.reach = self.reach + y.reach - 1;
    }

    /// `self = self^2` (pointwise square in the spectrum).
    pub fn square(&mut self) {
        if !self.fresh {
            pointwise(self.points, None);
            self.reach = 2 * self.reach - 1;
        }
    }

    fn same(&self, other: &Spectrum<'_>) {
        assert!(
            self.plan.size == other.plan.size,
            "spectra of different plans combined: {} and {}",
            self.plan.size,
            other.plan.size
        );
    }
}

// -----------------------------------------------------------------------------
// SIMD spectrum accumulation kernels (unshifted and stages'-order shifted)
// -----------------------------------------------------------------------------

#[inline(always)]
unsafe fn add_plain_on<V: Lanes, F: Flag>(acc: &mut [Complex], x: &[Complex], y: &[Complex], scale: f64) {
    let len = acc.len();
    debug_assert!(x.len() == len && y.len() == len);
    let whole = len - len % V::N;
    let (ap, xp, yp) = (acc.as_mut_ptr(), x.as_ptr(), y.as_ptr());
    let s = V::splat(scale);
    let mut i = 0;
    while i < whole {
        let p = cmul(V::load_complex(xp.add(i)), V::load_complex(yp.add(i)));
        let (re, im) = if F::ON {
            (p.0.vmul(s), p.1.vmul(s))
        } else {
            let a = V::load_complex(ap.add(i));
            (p.0.fmadd(s, a.0), p.1.fmadd(s, a.1))
        };
        V::store_complex(ap.add(i), re, im);
        i += V::N;
    }
    while i < len {
        let p = (*xp.add(i) * *yp.add(i)).scale(scale);
        if F::ON {
            *ap.add(i) = p;
        } else {
            *ap.add(i) += p;
        }
        i += 1;
    }
}

by_arch!(fn add_plain<F: Flag>(acc: &mut [Complex], x: &[Complex], y: &[Complex], scale: f64) => add_plain_on);

// One contiguous run of `len` slots: `acc[i] (+)= (x[i] * y[i]) * (t_run[i] * base)`.
#[inline(always)]
unsafe fn add_run_on<V: Lanes, F: Flag>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    t_run: &[Complex],
    base: Complex,
) {
    let len = acc.len();
    debug_assert!(x.len() == len && y.len() == len && t_run.len() == len);
    let whole = len - len % V::N;
    let (ap, xp, yp, tp) = (acc.as_mut_ptr(), x.as_ptr(), y.as_ptr(), t_run.as_ptr());
    let b = (V::splat(base.re), V::splat(base.im));
    let mut i = 0;
    while i < whole {
        let p = cmul(V::load_complex(xp.add(i)), V::load_complex(yp.add(i)));
        let w = cmul(V::load_complex(tp.add(i)), b);
        let t = cmul(p, w);
        let (re, im) = if F::ON {
            t
        } else {
            let a = V::load_complex(ap.add(i));
            (a.0.vadd(t.0), a.1.vadd(t.1))
        };
        V::store_complex(ap.add(i), re, im);
        i += V::N;
    }
    while i < len {
        let t = (*xp.add(i) * *yp.add(i)) * (*tp.add(i) * base);
        if F::ON {
            *ap.add(i) = t;
        } else {
            *ap.add(i) += t;
        }
        i += 1;
    }
}

by_arch!(fn add_run<F: Flag>(acc: &mut [Complex], x: &[Complex], y: &[Complex], t_run: &[Complex], base: Complex) => add_run_on);

// Maximum `Tuning::twist_run`: 1024 entries on the stack (16 KB).
const MAX_TWIST_RUN: usize = 1024;

// Stages'-order shifted accumulation: slot `b * 2^t + (h * run + l)` holds frequency
// `k = odd * rev_t(h * run + l) + r_b = odd * 2^(t - r) * rev_r(l) + (odd * rev_{t-r}(h) + r_b)`.
// Thus `w_n^(d * k) = w_run^(d * rev_r(l)) * w_n^(d * (odd * rev_{t-r}(h) + r_b))`.
fn add_shifted<F: Flag>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    d: usize,
    scale: f64,
    twist_run: usize,
) {
    let n = acc.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let odd = FFT_ODD_PARTS[part];
    let core = 1usize << twos;
    let run = twist_run.min(MAX_TWIST_RUN).min(core);
    let r = run.trailing_zeros();
    let hi_bits = twos as u32 - r;

    let mut t_run = [Complex::ZERO; MAX_TWIST_RUN];
    for (l, slot) in t_run[..run].iter_mut().enumerate() {
        let rev_l = turned_bits(l, r);
        let idx = ((d as u128 * rev_l as u128) % run as u128) as usize;
        *slot = unit_root(idx, run);
    }
    let t_run = &t_run[..run];

    let runs_per_block = core / run;
    for (b, &r_b) in BLOCK_RESIDUES[part][..odd].iter().enumerate() {
        let r_b = r_b as usize;
        let block_off = b * core;
        for h in 0..runs_per_block {
            let k_base = odd * turned_bits(h, hi_bits) + r_b;
            let idx = ((d as u128 * k_base as u128) % n as u128) as usize;
            let base = unit_root(idx, n).scale(scale);
            let at = block_off + h * run;
            add_run::<F>(&mut acc[at..at + run], &x[at..at + run], &y[at..at + run], t_run, base);
        }
    }
}
