//! Spectra over big integers' `u64` limbs, mirroring `bigbits-ntt`'s `SpectrumPlan`: an operand's
//! half-length real-packed transform (`Product`'s, on balanced 16-bit digits) kept between calls,
//! products and sums of products made in the spectrum, and one carried way back that proves its
//! result exact or says it cannot ([`FftError::Unproven`]).
//!
//! ```
//! use bigbits_fft::limb::SpectrumPlan;
//! use bigbits_fft::Tuning;
//!
//! // (3 + 2^64) * 5 = 15 + 5 * 2^64, through a plan of 2 limbs and its carry limb.
//! let plan = SpectrumPlan::new(2, SpectrumPlan::term_weight(2, 1), &Tuning::default())?;
//! let mut store = vec![0u64; 2 * plan.spectrum_len()];
//! let (xs, ys) = store.split_at_mut(plan.spectrum_len());
//! let mut x = plan.forward(&[3, 1], xs);
//! x.mul_assign(&plan.forward(&[5], ys));
//! let mut out = [0u64; 3];
//! assert_eq!(plan.invert_carried(x, 0, &mut out)?, 0);
//! assert_eq!(out, [15, 5, 0]);
//! # Ok::<(), bigbits_fft::FftError>(())
//! ```
//!
//! # Exactness
//!
//! Every spectrum tracks an exact upper bound `S` on its error (`bound.rs`, "Limb spectra"), from
//! its terms' operand norms and the plan's transform. An inversion is exact by it a priori where
//! the plan [`guarantees`](SpectrumPlan::guaranteed) one term, checks its own rounding further out,
//! and is refused, before any transform, past that.

use super::bound::{
    error_k, find_product_plan_for, norm_product, norm_within, CHECKED_NORM_LIMIT, EXACT_NORM_LIMIT, LIMB_CHECKED_S,
    LIMB_EXACT_S, LIMB_K_ACC,
};
use super::product::{decompose_packed, digit_len, forward_packed, recombine, recombine_acc, scale_and_carry, trim, Packed};
use super::simd::{align_slice, as_complex_mut, Complex, ALIGN, ALIGN_WORDS};
use super::size::{
    find_product_digits, product_table_words, size_parts, FftError, FFT_ODD_PARTS, PRODUCT_SCRATCH_LINE,
    PRODUCT_TABLE_LINE,
};
use super::twiddles::{exact_roots, ProductLent};
use super::Tuning;

pub use super::spectrum::Sign;

// A cached plan's tables, fetched once by the spectrum whose forward transform first needs them.
#[cfg(feature = "std")]
type Cached = (super::twiddles::DynFftTwiddles, &'static [Complex]);
#[cfg(not(feature = "std"))]
type Cached = core::convert::Infallible;

// Run `$body` with `$tw` (complex tables) and `$rec` (recombine roots) bound to `$plan`'s lent tables
// or, on a cached plan, to the ones a spectrum holds (`$cached`).
macro_rules! on_tables {
    ($plan:expr, $cached:expr, |$tw:ident, $rec:ident| $body:expr) => {
        match (&$plan.lent, $cached) {
            (Some(lent), _) => {
                let ($tw, $rec) = (&lent.complex, lent.recombine);
                $body
            }
            #[cfg(feature = "std")]
            (None, Some((tw, rec))) => {
                let ($tw, $rec) = (&tw, rec);
                $body
            }
            #[allow(unreachable_patterns)]
            _ => unreachable!("a spectrum of a cached plan holds its tables"),
        }
    };
}

/// Spectra of big integers kept for a batch of products: each operand's limbs transformed once
/// ([`forward`](Self::forward)), products and sums of products made in the spectrum
/// ([`Spectrum::mul_assign`], [`Spectrum::square`], [`Spectrum::mul_add`]), and each result brought
/// back once, carried into limbs ([`invert_carried`](Self::invert_carried)).
///
/// The transforms are [`Product`](crate::Product)'s: balanced 16-bit digits, half-length real
/// packing in stages' order, the same kernels and so the same bits. A plan is made for the limbs
/// its results span and a weight budget, `terms`, that sets how far its transform is guaranteed
/// exact:
///
/// - **Linear** (`new`, [`new_in`](Self::new_in)): results of `len` limbs (and a carry
///   limb), on [`Product`](crate::Product)'s transform for `len + 1` limbs, made longer where a
///   longer one guarantees `terms`.
/// - **Cyclic** (`cyclic`, [`cyclic_in`](Self::cyclic_in)): results modulo
///   `B^m - 1` (`B = 2^64`), on exactly `4 m` digits, for every `m` whose `2 m` points are a
///   transform size ([`cyclic_len`](Self::cyclic_len)).
///
/// `terms` weighs a term `x y` (operands of `a` and `b` limbs) by
/// [`term_weight(a, b)`](Self::term_weight). The plan [`guaranteed`](Self::guaranteed) is exact
/// for every single product of weight at most `terms`, which then always inverts `Ok`; anything
/// heavier, and every sum of products, is checked when it is inverted, from its operands' actual
/// norms. A plan whose `terms` is past what even a check can reach is refused
/// ([`FftError::Imprecise`]).
///
/// Each spectrum lives in `u64` words the caller lends ([`SpectrumStorage`],
/// [`spectrum_len`](Self::spectrum_len) of them).
#[derive(Clone, Copy, Debug)]
pub struct SpectrumPlan<'t> {
    // 16-bit digit count `N = 4 o 2^a`: twice the packed transform's points.
    digits: usize,
    len: usize,
    cyclic: bool,
    terms: u64,
    // `K(N / 2)` in units of `2^-69` (`bound::error_k`).
    k: u64,
    guaranteed: bool,
    lent: Option<ProductLent<'t>>,
    tuning: Tuning,
}

// `terms^2`, exact.
const fn weight_sq(terms: u64) -> u128 {
    terms as u128 * terms as u128
}

fn imprecise(len: usize, terms: u64) -> FftError {
    FftError::Imprecise { len_a: len, len_b: usize::try_from(terms).unwrap_or(usize::MAX) }
}

// `(digits, k)` of a linear plan: the least size `find_product_plan_for` takes for `min_len + 1` limbs
// with `terms^2` guaranteed, else checked. `TooLarge` when no size within the lines holds the limbs.
fn plan_linear(min_len: usize, terms: u64) -> Result<(usize, u64), FftError> {
    let too_large = || FftError::TooLarge { coefficients: min_len };
    let limbs = min_len.checked_add(1).ok_or_else(too_large)?;
    match find_product_plan_for(limbs, weight_sq(terms)) {
        Some((digits, _)) => Ok((digits, error_k(digits / 2))),
        None if find_product_plan_for(limbs, 0).is_some() => Err(imprecise(min_len, terms)),
        None => Err(too_large()),
    }
}

// `(digits, k)` of a cyclic plan: exactly `4 m` digits, refused unless `terms^2` is at least checked.
fn plan_cyclic(m: usize, terms: u64) -> Result<(usize, u64), FftError> {
    if size_parts(m).is_none() {
        return Err(FftError::NotASize { n: m });
    }
    let digits = m
        .checked_mul(4)
        .filter(|&digits| product_table_words(digits).is_some())
        .ok_or(FftError::TooLarge { coefficients: m })?;
    let k = error_k(2 * m);
    if norm_within(weight_sq(terms), k as u128 * k as u128, CHECKED_NORM_LIMIT) {
        Ok((digits, k))
    } else {
        Err(imprecise(m, terms))
    }
}

// `ceil(sqrt(p))`.
const fn ceil_sqrt(p: u128) -> u128 {
    let r = p.isqrt();
    if r * r < p { r + 1 } else { r }
}

impl SpectrumPlan<'static> {
    /// Plan linear spectra whose results span `min_len` limbs, for terms of total weight `terms`,
    /// on the process's cached twiddle tables (`std` feature; without `std`, use
    /// [`SpectrumPlan::new_in`]).
    ///
    /// # Errors
    ///
    /// [`FftError::Imprecise`] (`len_a: min_len, len_b: terms`) when no transform holding
    /// `min_len + 1` limbs can check a term of weight `terms`; [`FftError::TooLarge`]
    /// (`coefficients: min_len`) when no transform holds them at all.
    #[cfg(feature = "std")]
    pub fn new(min_len: usize, terms: u64, tuning: &Tuning) -> Result<Self, FftError> {
        let (digits, k) = plan_linear(min_len, terms)?;
        Ok(Self::made(digits, min_len, false, terms, k, None, tuning))
    }

    /// Plan cyclic spectra modulo `B^m - 1` (`B = 2^64`), for terms of total weight `terms`, on the
    /// process's cached twiddle tables (`std` feature; without `std`, use
    /// [`SpectrumPlan::cyclic_in`]).
    ///
    /// # Errors
    ///
    /// [`FftError::NotASize`] (`n: m`) unless `2 m` points are a transform size
    /// ([`cyclic_len`](Self::cyclic_len) gives the least `m` that is); [`FftError::TooLarge`]
    /// (`coefficients: m`) past the largest transform; [`FftError::Imprecise`]
    /// (`len_a: m, len_b: terms`) when the transform cannot check a term of weight `terms`.
    #[cfg(feature = "std")]
    pub fn cyclic(m: usize, terms: u64, tuning: &Tuning) -> Result<Self, FftError> {
        let (digits, k) = plan_cyclic(m, terms)?;
        Ok(Self::made(digits, m, true, terms, k, None, tuning))
    }

    /// The `u64` words of tables [`new_in`](SpectrumPlan::new_in) requires for these.
    ///
    /// # Errors
    ///
    /// Those of `new`.
    pub fn table_len(min_len: usize, terms: u64) -> Result<usize, FftError> {
        Ok(table_words(plan_linear(min_len, terms)?.0))
    }

    /// The `u64` words of tables [`cyclic_in`](SpectrumPlan::cyclic_in) requires for these.
    ///
    /// # Errors
    ///
    /// Those of `cyclic`.
    pub fn cyclic_table_len(m: usize, terms: u64) -> Result<usize, FftError> {
        Ok(table_words(plan_cyclic(m, terms)?.0))
    }

    /// The least cyclic length `m >= min` (in limbs) whose `2 m` points are a transform size:
    /// `o * 2^k` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`.
    ///
    /// # Errors
    ///
    /// [`FftError::TooLarge`] (`coefficients: min`) past the largest transform.
    pub fn cyclic_len(min: usize) -> Result<usize, FftError> {
        let digits = min.checked_mul(4).and_then(find_product_digits);
        digits.map(|digits| digits / 4).ok_or(FftError::TooLarge { coefficients: min })
    }

    /// The weight of a term `x y` of operands of `len_a` and `len_b` limbs:
    /// `ceil(sqrt((4 len_a + 3)(4 len_b + 3)))`, saturating. A plan's `terms` is the sum of its
    /// terms' weights; a term shifted by `shift` bits weighs `2^(shift % 16)` times as much.
    pub const fn term_weight(len_a: usize, len_b: usize) -> u64 {
        let w = ceil_sqrt(norm_product(len_a, len_b));
        if w > u64::MAX as u128 { u64::MAX } else { w as u64 }
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on
    /// [`table_len`](Self::table_len): at most `TABLE_SLOPE * min_len / 2 + TABLE_EXTRA` words
    /// for every `terms`, and [`cyclic_table_len`](Self::cyclic_table_len) the same with
    /// `min_len = m`. Proved at compile time.
    pub const TABLE_SLOPE: usize = 2 * PRODUCT_TABLE_LINE.0;
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = PRODUCT_TABLE_LINE.1 + PRODUCT_TABLE_LINE.0;
    /// With [`SPECTRUM_EXTRA`](Self::SPECTRUM_EXTRA), the linear upper bound on
    /// [`spectrum_len`](SpectrumPlan::spectrum_len): at most `SPECTRUM_SLOPE * len / 2 +
    /// SPECTRUM_EXTRA` words, `len` the plan's [`len`](SpectrumPlan::len). Proved at compile time.
    pub const SPECTRUM_SLOPE: usize = PRODUCT_SCRATCH_LINE.0;
    /// See [`SPECTRUM_SLOPE`](Self::SPECTRUM_SLOPE).
    pub const SPECTRUM_EXTRA: usize = ALIGN_WORDS + PRODUCT_SCRATCH_LINE.0 / 2;
}

// The table words of a plan's size (which `plan_linear` / `plan_cyclic` checked).
fn table_words(digits: usize) -> usize {
    product_table_words(digits).expect("checked at plan time")
}

// `TABLE_SLOPE * len / 2 + TABLE_EXTRA` and `SPECTRUM_SLOPE * len / 2 + SPECTRUM_EXTRA`, in `u128`.
const fn lines(len: usize) -> (u128, u128) {
    let len = len as u128;
    (
        SpectrumPlan::TABLE_SLOPE as u128 * len / 2 + SpectrumPlan::TABLE_EXTRA as u128,
        SpectrumPlan::SPECTRUM_SLOPE as u128 * len / 2 + SpectrumPlan::SPECTRUM_EXTRA as u128,
    )
}

// The lines, proved. A linear plan of `len` limbs takes a size `find_product_plan_for(len + 1, _)`
// admits, whose tables are within `PRODUCT_TABLE_LINE` of `len + 1` limbs, which is the table line
// exactly, and whose scratch `2 N + ALIGN_WORDS` within `PRODUCT_SCRATCH_LINE`, so its spectrum
// `N + ALIGN_WORDS` within the spectrum line. A cyclic plan of every `m` is under both with `len = m`.
const _: () = {
    let (table, scratch) = (PRODUCT_TABLE_LINE, PRODUCT_SCRATCH_LINE);
    assert!(SpectrumPlan::TABLE_SLOPE.is_multiple_of(2) && SpectrumPlan::SPECTRUM_SLOPE.is_multiple_of(2));
    // `table.0 (len + 1) + table.1` is the table line, and `scratch.1 == ALIGN_WORDS` with an even
    // `scratch.0` turns `2 N + ALIGN_WORDS <= scratch.0 (len + 1) + scratch.1` into
    // `N + ALIGN_WORDS <= scratch.0 / 2 (len + 1) + ALIGN_WORDS`, the spectrum line.
    assert!(SpectrumPlan::TABLE_SLOPE / 2 == table.0 && SpectrumPlan::TABLE_EXTRA == table.0 + table.1);
    assert!(scratch.1 == ALIGN_WORDS && scratch.0.is_multiple_of(2));
    assert!(SpectrumPlan::SPECTRUM_SLOPE / 2 == scratch.0 / 2 && SpectrumPlan::SPECTRUM_EXTRA == scratch.0 / 2 + ALIGN_WORDS);
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let mut twos = 0u32;
        while twos <= odd.leading_zeros() {
            let m = odd << twos;
            if let Some(digits) = m.checked_mul(4) {
                if let Some(words) = product_table_words(digits) {
                    let (table_line, spectrum_line) = lines(m);
                    assert!(words as u128 <= table_line, "a cyclic plan's tables past the line");
                    assert!((digits + ALIGN_WORDS) as u128 <= spectrum_line, "a cyclic spectrum past the line");
                }
            }
            twos += 1;
        }
        part += 1;
    }
};

impl<'t> SpectrumPlan<'t> {
    /// `new` with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](SpectrumPlan::table_len) words, which need not be zeroed). Never touches the
    /// process cache and allocates nothing.
    ///
    /// # Errors
    ///
    /// Those of `new`.
    ///
    /// # Panics
    ///
    /// If the plan is made and `tables` is shorter than its [`table_len`](SpectrumPlan::table_len).
    pub fn new_in(min_len: usize, terms: u64, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, FftError> {
        let (digits, k) = plan_linear(min_len, terms)?;
        Ok(Self::made(digits, min_len, false, terms, k, Some(ProductLent::build(digits, tables)), tuning))
    }

    /// `cyclic` with twiddle tables built in caller-lent `tables` (at least
    /// [`cyclic_table_len`](SpectrumPlan::cyclic_table_len) words). Never touches the process cache
    /// and allocates nothing.
    ///
    /// # Errors
    ///
    /// Those of `cyclic`.
    ///
    /// # Panics
    ///
    /// If the plan is made and `tables` is shorter than its
    /// [`cyclic_table_len`](SpectrumPlan::cyclic_table_len).
    pub fn cyclic_in(m: usize, terms: u64, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, FftError> {
        let (digits, k) = plan_cyclic(m, terms)?;
        Ok(Self::made(digits, m, true, terms, k, Some(ProductLent::build(digits, tables)), tuning))
    }

    fn made(digits: usize, len: usize, cyclic: bool, terms: u64, k: u64, lent: Option<ProductLent<'t>>, tuning: &Tuning) -> Self {
        let guaranteed = norm_within(weight_sq(terms), k as u128 * k as u128, EXACT_NORM_LIMIT);
        SpectrumPlan { digits, len, cyclic, terms, k, guaranteed, lent, tuning: *tuning }
    }

    // A cached plan on a given size, for tests that compare with `Product` at its own transform.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn with_digits(self, digits: usize) -> Self {
        assert!(self.lent.is_none() && size_parts(digits / 2).is_some() && digits >= 4 * (self.len + 1));
        Self::made(digits, self.len, self.cyclic, self.terms, error_k(digits / 2), None, &self.tuning)
    }

    /// The limbs its results span: `min_len` of a linear plan, `m` of a cyclic one.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it was made for no limbs (a linear plan of `min_len == 0`).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether it is cyclic, modulo `B^m - 1`.
    pub fn is_cyclic(&self) -> bool {
        self.cyclic
    }

    /// The weight budget it was made for.
    pub fn terms(&self) -> u64 {
        self.terms
    }

    /// Whether every single product (a [`mul_assign`](Spectrum::mul_assign),
    /// [`square`](Spectrum::square) or one [`mul_add`](Spectrum::mul_add) into a zeroed spectrum)
    /// of operands of `a` and `b` limbs with [`term_weight(a, b)`](Self::term_weight) at most
    /// [`terms`](Self::terms) is exact a priori, so that inverting it always returns `Ok`. Sums of
    /// products are checked when they are inverted.
    pub fn guaranteed(&self) -> bool {
        self.guaranteed
    }

    /// `N`, the 16-bit digits its transforms hold: `4 o 2^k` with `o` among 1, 3, 5, 7, 9, 15, 21,
    /// 25, 27, 45 (each a half-length real transform of `N / 2` points). At least
    /// `4 (len + 1)` on a linear plan, exactly `4 m` on a cyclic one.
    pub fn transform_len(&self) -> usize {
        self.digits
    }

    /// The `u64` words a spectrum's storage takes: `N` and up to 7 to start it on a 64-byte
    /// boundary wherever the storage starts.
    pub fn spectrum_len(&self) -> usize {
        self.digits + ALIGN_WORDS
    }

    /// The spectrum of `x` (at most [`len`](Self::len) limbs, or one when `len` is 0) in `storage`,
    /// at least [`spectrum_len`](Self::spectrum_len) words, which need not be zeroed. Trailing zero
    /// limbs are trimmed; the spectrum of zero is a zeroed one's.
    ///
    /// # Panics
    ///
    /// If `x` or `storage` is too long or too short.
    pub fn forward<'a>(&'a self, x: &[u64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let most = if self.cyclic { self.len } else { self.len.max(1) };
        assert!(x.len() <= most, "a limb spectrum plan of {} limbs was given {} limbs", self.len, x.len());
        let mut s = self.zeroed(storage);
        let x = trim(x);
        if x.is_empty() {
            return s;
        }
        // A plan that guarantees its terms bounds them by their lengths, as `Product` does; one that
        // checks them needs the operands' exact digit norms, summed as they are decomposed.
        let norm = if self.guaranteed { length_norm(x.len()) } else { decompose_packed::<true>(x, s.points, 0) };
        s.cached = self.fetch();
        let points = &mut *s.points;
        on_tables!(self, s.cached, |tw, _rec| {
            forward_packed(&Packed::new(points.len(), tw), x, points, !self.guaranteed, &self.tuning)
        });
        s.deg = 1;
        s.reach = digit_len(x);
        s.limbs = x.len();
        s.norm = norm;
        s
    }

    /// A spectrum of nothing in `storage` (as [`forward`](Self::forward)'s), to accumulate
    /// products into: it touches no memory until its first.
    ///
    /// # Panics
    ///
    /// If `storage` is shorter than [`spectrum_len`](Self::spectrum_len).
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a> {
        let words = storage.words();
        let need = self.spectrum_len();
        assert!(words.len() >= need, "a limb spectrum takes {need} words and was lent {}", words.len());
        let words = align_slice(words);
        debug_assert_eq!(words.as_ptr() as usize % ALIGN, 0, "a limb spectrum not on a 64-byte boundary");
        let points = as_complex_mut(&mut words[..self.digits]);
        Spectrum { plan: self, points, cached: None, deg: 0, reach: 0, limbs: 0, norm: 0, s: 0, pi: 0, prior: false, heavy: (0, 0, 0) }
    }

    /// The limbs of `s` from `from` on, carried: `out` holds the band's value modulo `B^len`
    /// (`len = out.len()`, `B = 2^64`) and the return is the rest, `floor(V / B^len)` (in
    /// magnitude below `2^35`), where `V` sums the coefficients of `s`'s 16-bit digits `4 from` to
    /// `4 (from + len) - 1` at their places from `B^from`. Digits below `4 from` are left out,
    /// carries out of them included. On a linear plan `V` is exactly the band of the product (or
    /// sum of products) `s` stands for; on a cyclic plan it is the band of its residue's digits, so
    /// with `from = 0` and `len = m` the result is congruent to it modulo `B^m - 1` (fold the
    /// returned carry in).
    ///
    /// # Errors
    ///
    /// [`FftError::Unproven`], with the operand lengths of `s`'s heaviest term, when its error
    /// bound cannot prove the band exact: before any transform from the bound alone (`out`
    /// untouched), or after them from the measured rounding (`out` unspecified). Never for a
    /// single product the plan [`guaranteed`](Self::guaranteed).
    ///
    /// # Panics
    ///
    /// If `s` is another plan's, or an operand's bare forward transform (multiply it first); if
    /// `from + out.len()` is past [`len`](Self::len) `+ 1` (past `len` on a cyclic plan); or, on a
    /// linear plan, if a term of `s` reaches past digit `4 (from + len + 1)`, where what wraps
    /// would land in the band.
    pub fn invert_carried(&self, s: Spectrum<'_>, from: usize, out: &mut [u64]) -> Result<i64, FftError> {
        let len = out.len();
        assert!(s.plan.same(self), "a limb spectrum inverted by another plan than its own");
        let end = from.saturating_add(len);
        if self.cyclic {
            assert!(end <= self.len, "limbs {from} to {end} are past the cyclic plan's {}", self.len);
        } else {
            assert!(end <= self.len + 1, "limbs {from} to {end} are past the plan's {} and its carry limb", self.len);
            let clean = from.saturating_add(self.len + 1).saturating_mul(4);
            assert!(s.deg == 0 || s.reach <= clean, "limbs from {from} take what wraps from digit {clean} on, and a term reaches digit {}", s.reach);
        }
        assert!(s.deg != 1, "a bare forward transform is not inverted: multiply it first (`mul_assign`, `square` or `mul_add`)");
        if s.deg == 0 || len == 0 {
            out.fill(0);
            return Ok(0);
        }
        let unproven = FftError::Unproven { len_a: s.heavy.0, len_b: s.heavy.1 };
        let (check, bound) = match s.class() {
            Class::Exact => (false, 0.0),
            Class::Checked(bound) => (true, bound),
            Class::Refused => return Err(unproven),
        };
        let m = self.digits / 2;
        let points = s.points;
        on_tables!(self, s.cached, |tw, _rec| Packed::new(m, tw).backward(points, &self.tuning));
        let band = &points[2 * from..];
        let mut dist = 0.0;
        if !check {
            Ok(scale_and_carry::<false>(band, 4 * m, out, &mut dist))
        } else {
            let carry = scale_and_carry::<true>(band, 4 * m, out, &mut dist);
            if bound + dist < 1.0 { Ok(carry) } else { Err(unproven) }
        }
    }

    // Plans whose spectra combine: the same transform, cyclic or not, and length.
    fn same(&self, other: &SpectrumPlan<'_>) -> bool {
        (self.digits, self.cyclic, self.len) == (other.digits, other.cyclic, other.len)
    }

    fn fetch(&self) -> Option<Cached> {
        match self.lent {
            Some(_) => None,
            #[cfg(feature = "std")]
            None => Some(super::twiddles::dyn_product_tables(self.digits / 2)),
            #[cfg(not(feature = "std"))]
            None => unreachable!("a plan without lent tables in a build without `std`"),
        }
    }
}

// `2^30 (4 limbs + 3)`: the most `||x||_2^2` balanced digits of `limbs` limbs reach (`bound.rs`).
fn length_norm(limbs: usize) -> u128 {
    (limbs as u128 * 4 + 3) << 30
}

/// Storage a limb spectrum lives in: `&mut [u64]`, `&mut [u64; N]` or (`std` feature)
/// `&mut Vec<u64>` of at least [`SpectrumPlan::spectrum_len`] words. Sealed.
pub trait SpectrumStorage<'a>: sealed::Words<'a> {}

mod sealed {
    pub trait Words<'a> {
        fn words(self) -> &'a mut [u64];
    }
}

impl<'a> sealed::Words<'a> for &'a mut [u64] {
    fn words(self) -> &'a mut [u64] {
        self
    }
}

impl<'a, const N: usize> sealed::Words<'a> for &'a mut [u64; N] {
    fn words(self) -> &'a mut [u64] {
        self
    }
}

#[cfg(feature = "std")]
impl<'a> sealed::Words<'a> for &'a mut std::vec::Vec<u64> {
    fn words(self) -> &'a mut [u64] {
        self
    }
}

impl<'a, T: sealed::Words<'a>> SpectrumStorage<'a> for T {}

/// One spectrum of a limb [`SpectrumPlan`]: an operand's forward transform, a product of two, or a
/// sum of products, in the caller's storage. It borrows its plan and its storage.
///
/// Its degree is at most 2: an operand's forward transform multiplies once (into itself, or added
/// into an accumulator), and a product is not multiplied again. A bare forward transform is not
/// inverted.
///
/// # Panics
///
/// Spectra combine only when their plans are interchangeable: the same transform, both cyclic or
/// neither, and the same [`len`](SpectrumPlan::len). Plans made alike always are.
pub struct Spectrum<'a> {
    plan: &'a SpectrumPlan<'a>,
    points: &'a mut [Complex],
    cached: Option<Cached>,
    // 0: zero (its points unread); 1: an operand's forward transform; 2: a product or a sum of them.
    deg: u8,
    // One past the highest 16-bit digit a term reaches, as if nothing wrapped (saturating).
    reach: usize,
    // Degree 1: the operand's trimmed limbs and a bound on its digits' `||x||_2^2`.
    limbs: usize,
    norm: u128,
    // Degree 2: `S` and `Pi` (`bound.rs`, "Limb spectra"), and whether it is one term exact a priori.
    s: u128,
    pi: u128,
    prior: bool,
    // The operand lengths and weight of its heaviest term, for `FftError::Unproven`.
    heavy: (usize, usize, u128),
}

impl core::fmt::Debug for Spectrum<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Spectrum {{ transform_len: {}, deg: {}, reach: {}, error_bound: {:e} }}",
            self.plan.digits,
            self.deg,
            self.reach,
            self.error_bound()
        )
    }
}

// What inverting a degree-2 spectrum proves: exact, exact if its measured rounding allows (`B`), or
// nothing.
enum Class {
    Exact,
    Checked(f64),
    Refused,
}

// One term `x y` of degree-1 spectra: its weight `w`, whether its lengths are exact a priori, and
// its digit reach.
struct Term {
    w: u128,
    prior: bool,
    reach: usize,
    lens: (usize, usize),
}

impl Spectrum<'_> {
    fn same(&self, other: &Spectrum<'_>) {
        let (a, b) = (self.plan, other.plan);
        assert!(
            a.same(b),
            "limb spectra of different plans combined: {} and {} digits, {} and {} limbs, cyclic {} and {}",
            a.digits, b.digits, a.len, b.len, a.cyclic, b.cyclic
        );
    }

    fn term(&self, x: &Spectrum<'_>, y: &Spectrum<'_>) -> Term {
        let k = self.plan.k as u128;
        Term {
            w: ceil_sqrt(x.norm.saturating_mul(y.norm)),
            prior: norm_within(norm_product(x.limbs, y.limbs), k * k, EXACT_NORM_LIMIT),
            reach: x.reach.saturating_add(y.reach) - 1,
            lens: (x.limbs, y.limbs),
        }
    }

    // Count `term` in: the first of a zero spectrum (`fresh`), or one more added to it.
    fn account(&mut self, term: Term, fresh: bool) {
        let k = self.plan.k as u128;
        if fresh {
            (self.s, self.pi, self.prior, self.reach) = (k.saturating_mul(term.w), term.w, term.prior, term.reach);
            self.heavy = (term.lens.0, term.lens.1, term.w);
        } else {
            self.pi = self.pi.saturating_add(term.w);
            let added = k.saturating_mul(term.w).saturating_add((LIMB_K_ACC as u128).saturating_mul(self.pi));
            (self.s, self.prior, self.reach) = (self.s.saturating_add(added), false, self.reach.max(term.reach));
            if term.w > self.heavy.2 {
                self.heavy = (term.lens.0, term.lens.1, term.w);
            }
        }
        self.deg = 2;
    }

    fn class(&self) -> Class {
        if self.prior || self.s < LIMB_EXACT_S {
            Class::Exact
        } else if self.s < LIMB_CHECKED_S {
            Class::Checked(self.bound())
        } else {
            Class::Refused
        }
    }

    // `B = S 2^-69`, rounded up.
    fn bound(&self) -> f64 {
        let s = self.s as f64;
        let s = if (s as u128) < self.s { f64::from_bits(s.to_bits() + 1) } else { s };
        s * f64::from_bits((1023 - 69) << 52)
    }

    // A degree-2 spectrum's kernels are skipped once its inversion is refused.
    fn refused(&self) -> bool {
        matches!(self.class(), Class::Refused)
    }

    /// `self += x y`: the product of two operands' forward transforms, stored into a zeroed
    /// spectrum or added to a sum of products. `x` and `y` may be the same spectrum (a square);
    /// a zero operand adds nothing.
    ///
    /// # Panics
    ///
    /// If `x` or `y` is a product (degree 2), or `self` an operand's forward transform; or if the
    /// plans differ.
    pub fn mul_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>) {
        self.same(x);
        self.same(y);
        assert!(x.deg < 2 && y.deg < 2, "a product of limb spectra is not multiplied again");
        assert!(self.deg != 1, "products are summed into a zeroed spectrum, not an operand's forward transform");
        if x.deg == 0 || y.deg == 0 {
            return;
        }
        let sqr = core::ptr::eq(x.points.as_ptr(), y.points.as_ptr());
        let fresh = self.deg == 0;
        let term = self.term(x, y);
        self.account(term, fresh);
        if self.refused() {
            return;
        }
        self.cached = self.cached.or(x.cached);
        let (plan, acc) = (self.plan, &mut *self.points);
        on_tables!(plan, self.cached, |tw, rec| {
            let roots = exact_roots(tw, acc.len());
            match (sqr, fresh) {
                (true, true) => recombine_acc::<true, true>(acc, x.points, &[], rec, &roots),
                (true, false) => recombine_acc::<true, false>(acc, x.points, &[], rec, &roots),
                (false, true) => recombine_acc::<false, true>(acc, x.points, y.points, rec, &roots),
                (false, false) => recombine_acc::<false, false>(acc, x.points, y.points, rec, &roots),
            }
        });
    }

    /// `self = self y`: the product of two operands' forward transforms, in place (a zero factor
    /// makes it zero).
    ///
    /// # Panics
    ///
    /// If `self` or `y` is a product (degree 2), or if the plans differ.
    pub fn mul_assign(&mut self, y: &Spectrum<'_>) {
        self.same(y);
        assert!(self.deg < 2 && y.deg < 2, "a product of limb spectra is not multiplied again");
        if self.deg == 0 {
            return;
        }
        if y.deg == 0 {
            (self.deg, self.reach) = (0, 0);
            return;
        }
        let term = self.term(self, y);
        self.account(term, true);
        if self.refused() {
            return;
        }
        let (plan, points) = (self.plan, &mut *self.points);
        on_tables!(plan, self.cached, |tw, rec| {
            recombine::<false>(points, y.points, rec, &exact_roots(tw, points.len()))
        });
    }

    /// `self = self^2`, in place.
    ///
    /// # Panics
    ///
    /// If `self` is a product (degree 2).
    pub fn square(&mut self) {
        assert!(self.deg < 2, "a product of limb spectra is not multiplied again");
        if self.deg == 0 {
            return;
        }
        let term = self.term(self, self);
        self.account(term, true);
        if self.refused() {
            return;
        }
        let (plan, points) = (self.plan, &mut *self.points);
        on_tables!(plan, self.cached, |tw, rec| {
            recombine::<true>(points, &[], rec, &exact_roots(tw, points.len()))
        });
    }

    /// A rigorous upper bound `B` on the error of any coefficient this spectrum would invert to
    /// (an inversion is exact once `B` plus its measured rounding is below 1): 0 for a zero
    /// spectrum, `+Inf` for a bare forward transform and once the bound refuses its inversion.
    pub fn error_bound(&self) -> f64 {
        match self.deg {
            0 => 0.0,
            1 => f64::INFINITY,
            _ if self.refused() => f64::INFINITY,
            _ => self.bound(),
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::tests::schoolbook;
    use crate::twiddles::CACHE_FETCHES;
    use crate::Product;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    const RELEASE: bool = !cfg!(debug_assertions);
    // Limbs whose balanced digits are all `-2^15` or all `2^15 - 1`: the largest digit norms.
    const LOW: u64 = 0x8000_8000_8000_8000;
    const HIGH: u64 = 0x7FFF_7FFF_7FFF_7FFF;

    fn random_limbs(rng: &mut StdRng, n: usize) -> Vec<u64> {
        let mut x: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        if let Some(top) = x.last_mut() {
            *top |= 1;
        }
        x
    }

    // Operands of `n` limbs: random (0), or every digit `-2^15` (1) or `2^15 - 1` (2).
    fn operand(rng: &mut StdRng, n: usize, kind: usize) -> Vec<u64> {
        match kind {
            0 => random_limbs(rng, n),
            1 => vec![LOW; n],
            _ => vec![HIGH; n],
        }
    }

    // `a b` (`b == None`: `a^2`) on `plan` into `la + lb` limbs and the carry: mul_assign / square
    // (`acc == false`) or a `mul_add` into a zeroed spectrum (`acc`).
    fn limb_product(plan: &SpectrumPlan<'_>, a: &[u64], b: Option<&[u64]>, acc: bool) -> Result<(Vec<u64>, i64), FftError> {
        let lb = b.map_or(a.len(), <[u64]>::len);
        let mut store = vec![0u64; 3 * plan.spectrum_len()];
        let (xs, rest) = store.split_at_mut(plan.spectrum_len());
        let (ys, zs) = rest.split_at_mut(plan.spectrum_len());
        let mut x = plan.forward(a, xs);
        let y = b.map(|b| plan.forward(b, ys));
        let mut out = vec![u64::MAX; a.len() + lb];
        let carry = if acc {
            let mut sum = plan.zeroed(zs);
            sum.mul_add(&x, y.as_ref().unwrap_or(&x));
            plan.invert_carried(sum, 0, &mut out)?
        } else {
            match &y {
                Some(y) => x.mul_assign(y),
                None => x.square(),
            }
            plan.invert_carried(x, 0, &mut out)?
        };
        Ok((out, carry))
    }

    // Stage 1's identity: `forward`, `forward`, `mul_assign` (or `square`, or one `mul_add`), then
    // `invert_carried`, is `Product::mul` (`sqr`) at the same transform, bit for bit, `Ok` for `Ok`:
    // every odd part, random digits and the largest ones, through the guaranteed and checked ranges.
    #[test]
    fn test_limb_products_match_product_bit_for_bit() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(41);
        let (all, far, step) = if RELEASE { (2048, 15_809, 211) } else { (40, 2048, 89) };
        let mut lens: Vec<usize> = (1..=all).chain((all + 1..=far).step_by(step)).collect();
        lens.extend([1023, 2047, 4095, 4096, 4097, 8192, 15_809].iter().filter(|&&n| n <= far));
        let mut parts = [false; FFT_ODD_PARTS.len()];
        let mut lent_tables = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let mut shapes = vec![(n, n)];
            if n > 1 {
                shapes.push((n, 1 + n / 5));
            }
            for (la, lb) in shapes {
                let prod = Product::new(la, lb, &t).unwrap();
                let digits = prod.digits();
                parts[size_parts(digits / 2).unwrap().0] = true;
                let weight = SpectrumPlan::term_weight(la, lb);
                let plan = SpectrumPlan::new(la + lb - 1, weight, &t).unwrap().with_digits(digits);
                let mut scratch = vec![0u64; prod.scratch_len()];
                for kind in 0..3 {
                    let (a, b) = (operand(&mut rng, la, kind), operand(&mut rng, lb, kind));
                    let mut want = vec![0u64; la + lb];
                    let product = prod.mul(&a, &b, &mut want, &mut scratch).map(|_| (want.clone(), 0));
                    let what = format!("{la} x {lb} (kind {kind}, {digits} digits)");
                    assert!(kind > 0 || product.is_ok(), "{what}: a random product is unproven");
                    assert_eq!(limb_product(&plan, &a, Some(&b), false), product, "{what}: mul_assign");
                    assert_eq!(limb_product(&plan, &a, Some(&b), true), product, "{what}: mul_add");
                    if la == lb {
                        let square = prod.sqr(&a, &mut want, &mut scratch).map(|_| (want.clone(), 0));
                        assert_eq!(limb_product(&plan, &a, None, false), square, "{what}: square");
                        assert_eq!(limb_product(&plan, &a, None, true), square, "{what}: mul_add(x, x)");
                    }
                    // A lent plan of its own size is bit-identical to the cached one.
                    if kind == 0 && i % 13 == 0 {
                        let cached = SpectrumPlan::new(la + lb - 1, weight, &t).unwrap();
                        lent_tables.resize(SpectrumPlan::table_len(la + lb - 1, weight).unwrap(), 0);
                        let lent = SpectrumPlan::new_in(la + lb - 1, weight, &mut lent_tables, &t).unwrap();
                        assert_eq!(
                            limb_product(&lent, &a, Some(&b), false),
                            limb_product(&cached, &a, Some(&b), false),
                            "{what}: lent"
                        );
                    }
                }
            }
        }
        assert!(parts.iter().all(|&p| p), "odd parts never planned: {parts:?}");
    }

    // The balanced digits `decompose_packed` makes, independently: `d_i` in `[-2^15, 2^15)` with the
    // carries, except the top nonzero digit, kept unsigned.
    fn balanced_digits(x: &[u64]) -> Vec<i64> {
        let mut u: Vec<i64> = x.iter().flat_map(|&l| (0..4).map(move |k| ((l >> (16 * k)) & 0xFFFF) as i64)).collect();
        while u.last() == Some(&0) {
            u.pop();
        }
        let mut carry = 0;
        let top = u.len().saturating_sub(1);
        for (i, d) in u.iter_mut().enumerate() {
            let v = *d + carry;
            (*d, carry) = if i < top && v >= 1 << 15 { (v - (1 << 16), 1) } else { (v, 0) };
        }
        u
    }

    // The digit coefficients `c_D` of `sum_j x_j y_j`, linear, or cyclic modulo `n` digits.
    fn digit_coefficients(terms: &[(&[u64], &[u64])], n: usize, cyclic: bool) -> Vec<i128> {
        let mut c = vec![0i128; n];
        for (x, y) in terms {
            let (dx, dy) = (balanced_digits(x), balanced_digits(y));
            for (i, &a) in dx.iter().enumerate() {
                for (j, &b) in dy.iter().enumerate() {
                    let at = if cyclic { (i + j) % n } else { i + j };
                    c[at] += a as i128 * b as i128;
                }
            }
        }
        c
    }

    // The carried band of digits `4 from .. 4 (from + len)` of `c`: its limbs mod `B^len` and carry.
    fn carried_band(c: &[i128], from: usize, len: usize) -> (Vec<u64>, i64) {
        let mut carry = 0i128;
        let out = (from..from + len)
            .map(|l| {
                let v = (0..4).fold(carry, |v, k| v + (c.get(4 * l + k).copied().unwrap_or(0) << (16 * k)));
                carry = v >> 64;
                v as u64
            })
            .collect();
        (out, i64::try_from(carry).unwrap())
    }

    // `want += x`, both little-endian limbs.
    fn add_into(want: &mut [u64], x: &[u64]) {
        let mut carry = 0u128;
        for (w, &l) in want.iter_mut().zip(x.iter().chain(core::iter::repeat(&0))) {
            let s = *w as u128 + l as u128 + carry;
            (*w, carry) = (s as u64, s >> 64);
        }
    }

    // Sums of products (squares among them) on linear and cyclic plans, bands at every start,
    // against an exact digit-convolution oracle; full linear bands against the schoolbook sum too.
    #[test]
    fn test_sums_and_bands_match_an_exact_oracle() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(43);
        for trial in 0..if RELEASE { 120 } else { 24 } {
            let cyclic = trial % 3 == 2;
            let len = if cyclic { SpectrumPlan::cyclic_len(rng.gen_range(1..90)).unwrap() } else { rng.gen_range(1..90) };
            let count = rng.gen_range(1..6);
            let kind = if trial % 5 == 4 { 2 } else { 0 };
            // Every third term is a square of its first operand, so short enough to square.
            let ops: Vec<(Vec<u64>, Vec<u64>)> = (0..count)
                .map(|j| {
                    let la = if j % 3 == 1 && !cyclic { rng.gen_range(1..=len.div_ceil(2)) } else { rng.gen_range(1..=len) };
                    let lb = if cyclic { rng.gen_range(1..=len) } else { rng.gen_range(1..=len + 1 - la) };
                    (operand(&mut rng, la, kind), operand(&mut rng, lb, kind))
                })
                .collect();
            let terms: Vec<(&[u64], &[u64])> =
                ops.iter().enumerate().map(|(j, (x, y))| if j % 3 == 1 { (&x[..], &x[..]) } else { (&x[..], &y[..]) }).collect();
            let weight: u64 = terms.iter().map(|(x, y)| SpectrumPlan::term_weight(x.len(), y.len())).sum();
            let plan = if cyclic { SpectrumPlan::cyclic(len, weight, &t) } else { SpectrumPlan::new(len, weight, &t) }.unwrap();
            let n = plan.transform_len();
            let c = digit_coefficients(&terms, if cyclic { n } else { 2 * n }, cyclic);
            if !cyclic {
                assert!(c[4 * (len + 1)..].iter().all(|&v| v == 0), "a linear sum past its band");
                let mut want = vec![0u64; len + 2];
                for (x, y) in &terms {
                    add_into(&mut want, &schoolbook(x, y));
                }
                let (band, top) = carried_band(&c, 0, len + 1);
                let mut whole = band.clone();
                whole.push(top as u64);
                assert_eq!(whole, want, "trial {trial}: the oracle is not the schoolbook sum");
            }
            let most_end = if cyclic { len } else { len + 1 };
            for from in 0..most_end {
                for l in [most_end - from, 1, (most_end - from) / 2] {
                    if !RELEASE && from % 4 != 0 && l != 1 {
                        continue;
                    }
                    let mut store = vec![0u64; (2 * count + 1) * plan.spectrum_len()];
                    let mut parts = store.chunks_exact_mut(plan.spectrum_len());
                    let mut acc = plan.zeroed(parts.next().unwrap());
                    let spectra: Vec<(Spectrum<'_>, Spectrum<'_>)> =
                        ops.iter().map(|(x, y)| (plan.forward(x, parts.next().unwrap()), plan.forward(y, parts.next().unwrap()))).collect();
                    for (j, (x, y)) in spectra.iter().enumerate() {
                        if j % 3 == 1 {
                            acc.mul_add(x, x);
                        } else {
                            acc.mul_add(x, y);
                        }
                    }
                    let mut out = vec![0u64; l];
                    let got = plan.invert_carried(acc, from, &mut out).map(|carry| (out, carry));
                    assert_eq!(got, Ok(carried_band(&c, from, l)), "trial {trial} ({len} limbs, cyclic {cyclic}): band {from} + {l}");
                }
            }
        }
    }

    // `v mod (B^m - 1)`, reduced to `[0, B^m - 1)`: chunks of `m` limbs summed, carries end-around.
    fn residue(v: &[u64], m: usize) -> Vec<u64> {
        let mut r = vec![0u64; m];
        let mut over = 0u128;
        let add = |r: &mut [u64], chunk: &[u64]| {
            let mut carry = 0u128;
            for (w, &l) in r.iter_mut().zip(chunk.iter().chain(core::iter::repeat(&0))) {
                let s = *w as u128 + l as u128 + carry;
                (*w, carry) = (s as u64, s >> 64);
            }
            carry
        };
        for chunk in v.chunks(m) {
            over += add(&mut r, chunk);
        }
        while over > 0 {
            over = add(&mut r, &[over as u64]);
        }
        if r.iter().all(|&w| w == u64::MAX) { vec![0; m] } else { r }
    }

    // A cyclic square, its signed carry folded end-around, is the square modulo `B^m - 1`.
    #[test]
    fn test_cyclic_squares_fold_to_the_residue() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(47);
        for m in [1, 2, 3, 5, 7, 9, 12, 15, 21, 25, 27, 45, 64, 90, 96, 1 << 10] {
            let plan = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t).unwrap();
            assert_eq!((plan.transform_len(), plan.len(), plan.is_cyclic()), (4 * m, m, true));
            for kind in 0..3 {
                let a = operand(&mut rng, m, kind);
                let mut store = vec![0u64; plan.spectrum_len()];
                let mut x = plan.forward(&a, &mut store);
                x.square();
                let mut out = vec![0u64; m];
                let carry = plan.invert_carried(x, 0, &mut out).unwrap();
                // `out + carry B^m = out + carry` modulo `B^m - 1`; a negative carry adds `B^m - 1 + carry`.
                let mut folded = out;
                folded.push(0);
                if carry >= 0 {
                    add_into(&mut folded, &[carry as u64]);
                } else {
                    let mut fix = vec![u64::MAX; m];
                    let (low, borrow) = fix[0].overflowing_sub(carry.unsigned_abs());
                    fix[0] = low;
                    assert!(!borrow);
                    add_into(&mut folded, &fix);
                }
                assert_eq!(residue(&folded, m), residue(&schoolbook(&a, &a), m), "m {m} kind {kind}");
            }
        }
    }

    #[test]
    fn test_plans_and_their_lines() {
        let t = Tuning::default();
        assert_eq!(SpectrumPlan::term_weight(0, 0), 3);
        assert_eq!(SpectrumPlan::term_weight(1, 1), 7);
        assert_eq!(SpectrumPlan::term_weight(4096, 4096), 16_387);
        assert_eq!(SpectrumPlan::term_weight(usize::MAX, usize::MAX), if usize::BITS == 64 { u64::MAX } else { (1 << 34) - 1 });
        assert_eq!((SpectrumPlan::TABLE_SLOPE, SpectrumPlan::SPECTRUM_SLOPE), (14, 10));
        for len in (0..300usize).chain([1000, 4095, 4096, 10_000, 1 << 16, 3 << 17, 1 << 22]) {
            for terms in [0, 7, SpectrumPlan::term_weight(len.div_ceil(2), len / 2 + 1), 1 << 30] {
                let plan = match SpectrumPlan::new(len, terms, &t) {
                    Ok(plan) => plan,
                    Err(e) => {
                        assert_eq!(e, imprecise(len, terms), "{len} {terms}");
                        continue;
                    }
                };
                let (table_line, spectrum_line) = lines(len);
                let tables = SpectrumPlan::table_len(len, terms).unwrap();
                assert!(tables as u128 <= table_line && plan.spectrum_len() as u128 <= spectrum_line, "{len} {terms}");
                assert!(plan.transform_len() >= 4 * (len + 1) && size_parts(plan.transform_len() / 4).is_some());
                assert_eq!((plan.len(), plan.is_empty(), plan.is_cyclic(), plan.terms()), (len, len == 0, false, terms));
            }
        }
        // Squares: the plan for `2n - 1` limbs and one square's weight is `Product`'s for the
        // square, and guaranteed exactly when it is (a square's weight is exact).
        for n in [1, 100, 4095, 4096, 4097, 8000, 15_809] {
            let plan = SpectrumPlan::new(2 * n - 1, SpectrumPlan::term_weight(n, n), &t).unwrap();
            assert_eq!(plan.guaranteed(), Product::is_guaranteed(n, n), "{n}");
            assert_eq!(plan.transform_len(), Product::new(n, n, &t).unwrap().digits(), "{n}");
        }
        let past = SpectrumPlan::term_weight(15_810, 15_810);
        assert_eq!(SpectrumPlan::new(2 * 15_810 - 1, past, &t).unwrap_err(), imprecise(2 * 15_810 - 1, past));
        assert_eq!(SpectrumPlan::new(usize::MAX, 7, &t).unwrap_err(), FftError::TooLarge { coefficients: usize::MAX });
        assert!(matches!(SpectrumPlan::new(usize::MAX / 2, 7, &t), Err(FftError::TooLarge { .. })));
        // Cyclic sizes.
        assert_eq!(SpectrumPlan::cyclic_len(0), Ok(1));
        assert_eq!(SpectrumPlan::cyclic_len(11), Ok(12));
        assert_eq!(SpectrumPlan::cyclic_len(46), Ok(48));
        assert!(SpectrumPlan::cyclic_len(usize::MAX).is_err());
        assert_eq!(SpectrumPlan::cyclic(11, 7, &t).unwrap_err(), FftError::NotASize { n: 11 });
        assert_eq!(SpectrumPlan::cyclic(0, 7, &t).unwrap_err(), FftError::NotASize { n: 0 });
        assert!(matches!(SpectrumPlan::cyclic(1 << (usize::BITS - 1), 7, &t), Err(FftError::TooLarge { .. })));
        for m in [1, 3, 12, 45, 1 << 12, 14_336, 1 << 20] {
            let w = SpectrumPlan::term_weight(m, m);
            match SpectrumPlan::cyclic(m, w, &t) {
                Ok(plan) => {
                    let (table_line, spectrum_line) = lines(m);
                    assert!(SpectrumPlan::cyclic_table_len(m, w).unwrap() as u128 <= table_line);
                    assert!(plan.spectrum_len() as u128 <= spectrum_line);
                    assert_eq!(plan.guaranteed(), m <= 4096, "{m}");
                }
                Err(e) => assert!(m > 14_336 && e == imprecise(m, w), "{m}: {e:?}"),
            }
        }
    }

    // Storage of any offset is used from its first 64-byte boundary; a lent plan never touches the
    // cache, and a cached one's spectrum fetches its tables once, in `forward`.
    #[test]
    fn test_storage_alignment_and_table_fetches() {
        let t = Tuning::default();
        let fetches = |f: &mut dyn FnMut()| {
            CACHE_FETCHES.with(|c| c.set(0));
            f();
            CACHE_FETCHES.with(|c| c.get())
        };
        let (a, b) = ([5u64, 7, 1 << 63], [u64::MAX, 3]);
        let want = schoolbook(&a, &b);
        let mut tables = vec![0u64; SpectrumPlan::table_len(5, 30).unwrap()];
        let lent = SpectrumPlan::new_in(5, 30, &mut tables, &t).unwrap();
        let cached = SpectrumPlan::new(5, 30, &t).unwrap();
        for (plan, per_forward) in [(&lent, 0), (&cached, 1)] {
            for off in 0..8 {
                let mut words = vec![0u64; 2 * plan.spectrum_len() + 16];
                let at = crate::tests::boundary(&words) + off;
                let (xs, ys) = words[at..].split_at_mut(plan.spectrum_len());
                let got = fetches(&mut || {
                    let mut x = plan.forward(&a, &mut *xs);
                    assert_eq!(x.points.as_ptr() as usize % ALIGN, 0, "offset {off}");
                    let y = plan.forward(&b, &mut ys[..plan.spectrum_len()]);
                    x.mul_assign(&y);
                    let mut out = [0u64; 5];
                    assert_eq!(plan.invert_carried(x, 0, &mut out), Ok(0));
                    assert_eq!(out[..], want[..]);
                });
                assert_eq!(got, 2 * per_forward, "offset {off}: table fetches");
            }
        }
        // A zeroed spectrum and zero operands fetch nothing.
        let mut words = vec![0u64; 2 * cached.spectrum_len()];
        let (xs, ys) = words.split_at_mut(cached.spectrum_len());
        let mut more = vec![0u64; cached.spectrum_len()];
        let got = fetches(&mut || {
            let mut acc = cached.zeroed(&mut *xs);
            acc.mul_add(&cached.forward(&[0, 0], &mut *ys), &cached.forward(&[], &mut more));
            assert_eq!(acc.error_bound(), 0.0);
            let mut out = [9u64; 4];
            assert_eq!(cached.invert_carried(acc, 1, &mut out), Ok(0));
            assert_eq!(out, [0; 4]);
        });
        assert_eq!(got, 0);
    }

    // Past the guarantee, the largest digits are refused before any transform runs, from their
    // norms; and each add into a sum counts `LIMB_K_ACC`.
    #[test]
    fn test_checked_spectra_refuse_the_largest_digits() {
        let t = Tuning::default();
        let n = 10_000;
        let plan = SpectrumPlan::new(2 * n - 1, SpectrumPlan::term_weight(n, n), &t).unwrap();
        assert!(!plan.guaranteed());
        let mut store = vec![0u64; plan.spectrum_len()];
        let worst = vec![HIGH; n];
        let mut x = plan.forward(&worst, &mut store);
        x.square();
        assert_eq!(x.error_bound(), f64::INFINITY);
        let mut out = vec![u64::MAX; 2 * n];
        assert_eq!(plan.invert_carried(x, 0, &mut out), Err(FftError::Unproven { len_a: n, len_b: n }));
        assert!(out.iter().all(|&w| w == u64::MAX), "an early refusal wrote the band");

        let small = SpectrumPlan::new(64, SpectrumPlan::term_weight(32, 32), &t).unwrap();
        assert!(small.guaranteed());
        let mut store = vec![0u64; 3 * small.spectrum_len()];
        let (xs, rest) = store.split_at_mut(small.spectrum_len());
        let (ys, accs) = rest.split_at_mut(small.spectrum_len());
        let (x, y) = (small.forward(&[HIGH; 32], xs), small.forward(&[LOW; 32], ys));
        let mut acc = small.zeroed(accs);
        acc.mul_add(&x, &y);
        let one = acc.error_bound();
        assert!(acc.prior && one > 0.0 && one < 0.5);
        acc.mul_add(&x, &y);
        assert!(!acc.prior && acc.error_bound() > 2.0 * one);
        let w = length_norm(32);
        assert_eq!(acc.s, 2 * small.k as u128 * w + LIMB_K_ACC as u128 * 2 * w);
    }

    #[test]
    #[should_panic(expected = "a bare forward transform is not inverted")]
    fn test_a_bare_forward_is_not_inverted() {
        let plan = SpectrumPlan::new(4, 30, &Tuning::default()).unwrap();
        let mut store = vec![0u64; plan.spectrum_len()];
        let x = plan.forward(&[1, 2], &mut store);
        let _ = plan.invert_carried(x, 0, &mut [0u64; 2]);
    }

    #[test]
    #[should_panic(expected = "is not multiplied again")]
    fn test_products_are_not_multiplied_again() {
        let plan = SpectrumPlan::new(4, 30, &Tuning::default()).unwrap();
        let mut store = vec![0u64; plan.spectrum_len()];
        let mut x = plan.forward(&[1, 2], &mut store);
        x.square();
        x.square();
    }

    #[test]
    #[should_panic(expected = "past the plan's 4 and its carry limb")]
    fn test_a_band_past_the_carry_limb_panics() {
        let plan = SpectrumPlan::new(4, 30, &Tuning::default()).unwrap();
        let mut store = vec![0u64; plan.spectrum_len()];
        let mut x = plan.forward(&[1, 2], &mut store);
        x.square();
        let _ = plan.invert_carried(x, 1, &mut [0u64; 5]);
    }

    #[test]
    #[should_panic(expected = "a term reaches digit")]
    fn test_a_band_that_takes_wrapped_digits_panics() {
        let plan = SpectrumPlan::new(3, 30, &Tuning::default()).unwrap();
        let mut store = vec![0u64; plan.spectrum_len()];
        let mut x = plan.forward(&[1, 2, 3], &mut store);
        x.square();
        // `[1, 2, 3]` has 9 digits, so its square reaches digit 17, past `4 (0 + 3 + 1) = 16`.
        let _ = plan.invert_carried(x, 0, &mut [0u64; 4]);
    }

    #[test]
    #[should_panic(expected = "limb spectra of different plans combined")]
    fn test_spectra_of_different_plans_panic() {
        let t = Tuning::default();
        let (p, q) = (SpectrumPlan::new(4, 30, &t).unwrap(), SpectrumPlan::new(40, 30, &t).unwrap());
        let (mut s1, mut s2) = (vec![0u64; p.spectrum_len()], vec![0u64; q.spectrum_len()]);
        let mut x = p.forward(&[1], &mut s1);
        x.mul_assign(&q.forward(&[1], &mut s2));
    }

    #[test]
    #[should_panic(expected = "a limb spectrum takes")]
    fn test_short_storage_panics() {
        let plan = SpectrumPlan::new(4, 30, &Tuning::default()).unwrap();
        let mut store = vec![0u64; plan.spectrum_len() - 1];
        let _ = plan.zeroed(&mut store);
    }

    #[test]
    fn test_plans_and_spectra_are_send_and_sync() {
        fn both<T: Send + Sync>() {}
        both::<SpectrumPlan<'static>>();
        both::<Spectrum<'static>>();
    }
}
