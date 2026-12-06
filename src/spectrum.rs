//! Reusable complex spectra for batches of products: each operand transformed once, linear
//! combinations of shifted and scaled products accumulated in the spectrum, and inverted once.

use super::convolution::{load_complex_padded, pointwise_run};
use super::simd::{align_points, by_arch, cmul, unit_root, Complex, Lanes};
use super::size::{
    fft_table_points, find_fft_size, size_parts, spectrum_points, FftError, COMPLEX_SPECTRUM_LINE, COMPLEX_TABLE_LINE,
    FFT_ODD_PARTS,
};
use super::transform::{transform, turned_bits, BLOCK_RESIDUES};
use super::twiddles::{scale_complex_on, with_tables, FftBackward, FftForward, SliceFftTwiddles};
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

// The transform size for spectra of at least `min_len` coefficients.
fn plan_size(min_len: usize) -> Result<usize, FftError> {
    find_fft_size(min_len.max(1)).ok_or(FftError::TooLarge { len: min_len })
}

impl SpectrumPlan<'static> {
    /// Plan spectra spanning at least `min_len` coefficients on the process's cached twiddle tables
    /// (`std` feature; without `std`, use [`SpectrumPlan::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(min_len: usize, tuning: &Tuning) -> Result<Self, FftError> {
        let size = plan_size(min_len)?;
        Ok(SpectrumPlan { size, min_len, lent: None, tuning: *tuning })
    }

    /// The `Complex` entries of twiddle tables [`new_in`](SpectrumPlan::new_in) requires for `min_len`.
    pub fn table_len(min_len: usize) -> Result<usize, FftError> {
        Ok(fft_table_points(plan_size(min_len)?))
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
        let size = plan_size(min_len)?;
        let lent = Some(SliceFftTwiddles::build(size, tables));
        Ok(SpectrumPlan { size, min_len, lent, tuning: *tuning })
    }

    /// The coefficient span `min_len` this plan was made for.
    pub fn len(&self) -> usize {
        self.min_len
    }

    /// Whether the plan was made for zero coefficients.
    pub fn is_empty(&self) -> bool {
        self.min_len == 0
    }

    /// The `Complex` entries one spectrum occupies in storage: the internal transform size, and up
    /// to 3 to start it on a 64-byte boundary wherever the storage starts.
    pub fn spectrum_len(&self) -> usize {
        spectrum_points(self.size)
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
        Spectrum { plan: self, points: words, reach: x.len() }
    }

    /// An empty accumulator spectrum in `storage`: touches no memory until its first term.
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let words = self.slice_storage(storage.points());
        Spectrum { plan: self, points: words, reach: 0 }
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
            from + self.min_len >= s.reach,
            "coefficients from {from} take what wraps from {} on, and a term reaches {}",
            from + self.min_len,
            s.reach
        );
        if s.fresh() || len == 0 {
            out.fill(Complex::ZERO);
            return;
        }
        let points = s.points;
        with_tables!(self.lent, self.size, |tw| {
            transform::<FftBackward>(points, tw, &self.tuning);
        });
        let inv = 1.0 / self.size as f64;
        for (o, p) in out.iter_mut().zip(&points[from..from + len]) {
            *o = p.scale(inv);
        }
    }

    fn slice_storage<'a>(&self, storage: &'a mut [Complex]) -> &'a mut [Complex] {
        let need = self.spectrum_len();
        assert!(storage.len() >= need, "a spectrum takes {need} Complex points and was lent {}", storage.len());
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
/// linear combination of products in stages' order.
pub struct Spectrum<'a> {
    plan: &'a SpectrumPlan<'a>,
    points: &'a mut [Complex],
    // One past the highest coefficient a term can reach; 0 for a zero spectrum, whose points are
    // stale and overwritten by its next accumulation.
    reach: usize,
}

impl core::fmt::Debug for Spectrum<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Spectrum {{ size: {}, reach: {}, fresh: {} }}", self.plan.size, self.reach, self.fresh())
    }
}

impl Spectrum<'_> {
    fn fresh(&self) -> bool {
        self.reach == 0
    }

    /// `self += x * y`.
    pub fn mul_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.mul_add_shifted(x, y, 0, 1.0, Sign::Plus);
    }

    /// `self ±= scale * shift(x * y, shift)`, shifting the product up by `shift` elements
    /// (cyclically mod the plan's transform size) and multiplying by `+scale` or `-scale`.
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: usize, scale: f64, sign: Sign) {
        self.same(x);
        self.same(y);
        if x.fresh() || y.fresh() || scale == 0.0 {
            return;
        }
        let signed_scale = match sign {
            Sign::Plus => scale,
            Sign::Minus => -scale,
        };
        let n = self.plan.size;
        let d = shift % n;
        let reach = (x.reach + y.reach - 1).saturating_add(shift);
        let fresh = self.fresh();
        if d == 0 {
            if fresh {
                add_plain::<true>(self.points, x.points, y.points, signed_scale);
            } else {
                add_plain::<false>(self.points, x.points, y.points, signed_scale);
            }
        } else {
            let run = self.plan.tuning.twist_run;
            if fresh {
                add_shifted::<true>(self.points, x.points, y.points, d, signed_scale, run);
            } else {
                add_shifted::<false>(self.points, x.points, y.points, d, signed_scale, run);
            }
        }
        self.reach = self.reach.max(reach);
    }

    /// `self = self * y` (pointwise product in the spectrum = cyclic convolution).
    pub fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        if self.fresh() {
            return;
        }
        if y.fresh() {
            self.reach = 0;
            return;
        }
        pointwise_run::<false, false>(self.points, y.points, 1.0);
        self.reach = self.reach + y.reach - 1;
    }

    /// `self = self^2` (pointwise square in the spectrum).
    pub fn square(&mut self) {
        if !self.fresh() {
            pointwise_run::<false, true>(self.points, &[], 1.0);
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
unsafe fn add_plain_on<V: Lanes, const FRESH: bool>(acc: &mut [Complex], x: &[Complex], y: &[Complex], scale: f64) {
    let len = acc.len();
    debug_assert!(x.len() == len && y.len() == len);
    let whole = len - len % V::N;
    let (ap, xp, yp) = (acc.as_mut_ptr(), x.as_ptr(), y.as_ptr());
    let s = V::splat(scale);
    let mut i = 0;
    while i < whole {
        let p = cmul(V::load_complex(xp.add(i)), V::load_complex(yp.add(i)));
        let (re, im) = if FRESH {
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
        if FRESH {
            *ap.add(i) = p;
        } else {
            *ap.add(i) += p;
        }
        i += 1;
    }
}

by_arch!(fn add_plain<const FRESH: bool>(acc: &mut [Complex], x: &[Complex], y: &[Complex], scale: f64) => add_plain_on);

const MAX_TWIST_RUN: usize = 1024;

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn add_shifted_with_buf_on<V: Lanes, const FRESH: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    d: usize,
    scale: f64,
    part: usize,
    twos: usize,
    t_run: &mut [Complex],
) {
    let n = acc.len();
    let odd = FFT_ODD_PARTS[part];
    let core = 1usize << twos;
    let run = t_run.len();
    let r = run.trailing_zeros();
    let hi_bits = twos as u32 - r;

    // Fill `t_run[l] = w_run^(d * rev_r(l))` via 16-entry anchored SIMD stepping, then
    // pre-deinterleave the vectorized prefix into `[re[0..V::N], im[0..V::N]]` blocks.
    let r_mask = run - 1;
    let head = run.min(16);
    for (l, slot) in t_run[..head].iter_mut().enumerate() {
        *slot = unit_root(d.wrapping_mul(turned_bits(l, r)) & r_mask, run);
    }
    if run > head {
        debug_assert!(head == 16 && run.is_multiple_of(16));
        let (first, rest) = t_run.split_at_mut(head);
        for (k, block) in rest.chunks_exact_mut(head).enumerate() {
            let anchor = unit_root(d.wrapping_mul(turned_bits(head * (k + 1), r)) & r_mask, run);
            scale_complex_on::<V>(first, block, anchor);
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

    let tp = t_run.as_ptr();
    let tf = tp as *const f64;
    let (ap, xp, yp) = (acc.as_mut_ptr(), x.as_ptr(), y.as_ptr());
    let (pow2, mask) = (n.is_power_of_two(), n - 1);
    let runs_per_block = core / run;
    for (b, &r_b) in BLOCK_RESIDUES[part][..odd].iter().enumerate() {
        let r_b = r_b as usize;
        let block_off = b * core;
        for h in 0..runs_per_block {
            let k_base = odd * turned_bits(h, hi_bits) + r_b;
            let idx = if pow2 {
                d.wrapping_mul(k_base) & mask
            } else if let Some(p) = d.checked_mul(k_base) {
                p % n
            } else {
                ((d as u128 * k_base as u128) % n as u128) as usize
            };
            let base = unit_root(idx, n).scale(scale);
            let bv = (V::splat(base.re), V::splat(base.im));
            let at = block_off + h * run;
            let (ao, xo, yo) = (ap.add(at), xp.add(at), yp.add(at));
            let mut i = 0;
            while i < whole {
                let p = cmul(V::load_complex(xo.add(i)), V::load_complex(yo.add(i)));
                let w = cmul((V::load(tf.add(2 * i)), V::load(tf.add(2 * i + V::N))), bv);
                let (re, im) = if FRESH {
                    cmul(p, w)
                } else {
                    let a = V::load_complex(ao.add(i));
                    (p.1.fnmadd(w.1, p.0.fmadd(w.0, a.0)), p.1.fmadd(w.0, p.0.fmadd(w.1, a.1)))
                };
                V::store_complex(ao.add(i), re, im);
                i += V::N;
            }
            while i < run {
                let t = (*xo.add(i) * *yo.add(i)) * (*tp.add(i) * base);
                if FRESH { *ao.add(i) = t; } else { *ao.add(i) += t; }
                i += 1;
            }
        }
    }
}

by_arch!(
    fn add_shifted_with_buf<const FRESH: bool>(
        acc: &mut [Complex],
        x: &[Complex],
        y: &[Complex],
        d: usize,
        scale: f64,
        part: usize,
        twos: usize,
        t_run: &mut [Complex],
    ) => add_shifted_with_buf_on
);

// Stages'-order shifted accumulation: `w_n^(d*k) = w_run^(d*rev_r(l)) * w_n^(d*(odd*rev_{t-r}(h)+r_b))`.
fn add_shifted<const FRESH: bool>(
    acc: &mut [Complex],
    x: &[Complex],
    y: &[Complex],
    d: usize,
    scale: f64,
    twist_run: usize,
) {
    let n = acc.len();
    let (part, twos) = size_parts(n).expect("valid transform size");
    let core = 1usize << twos;
    let run = twist_run.min(core);
    if run <= 256 {
        let mut buf = [Complex::ZERO; 256];
        add_shifted_with_buf::<FRESH>(acc, x, y, d, scale, part, twos, &mut buf[..run]);
    } else {
        let mut buf = [Complex::ZERO; MAX_TWIST_RUN];
        add_shifted_with_buf::<FRESH>(acc, x, y, d, scale, part, twos, &mut buf[..run]);
    }
}
