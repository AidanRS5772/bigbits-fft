//! Spectra over big integers' `u64` limbs, mirroring `bigbits-ntt`'s `SpectrumPlan`: an operand's
//! half-length real-packed transform (`Product`'s, on balanced 16-bit digits) kept between calls,
//! products and sums of products made in the spectrum, and one way back that proves its result
//! exact or says it cannot ([`FftError::Unproven`]): carried into limbs, or laid out as
//! `bigbits-ntt`'s `(lo, mid, hi)` columns.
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

use core::mem::MaybeUninit;

use super::bound::{
    error_k, error_k_mu, find_product_plan_for, norm_product, norm_within, CHECKED_NORM_LIMIT, EXACT_NORM_LIMIT,
    LIMB_CHECKED_S, LIMB_EXACT_S, LIMB_K_ACC, LIMB_MU_EVEN, LIMB_MU_ODD,
};
use super::par;
use super::product::{
    decompose_packed_par, digit_len, forward_packed_par, recombine_acc_par, recombine_par, recombine_shift_par,
    scale_and_carry_par, scaled_value, trim, Packed,
};
use super::simd::{align_slice, as_complex_mut, Complex, ALIGN, ALIGN_WORDS};
use super::spectrum::RunTwists;
use super::size::{
    find_product_digits, product_table_words, size_parts, FftError, FFT_ODD_PARTS, PRODUCT_DIGIT_LINE,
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

// The tables a cached `plan` runs on: those its spectra hold, else (when they were all made by a lent
// plan, which `same` accepts alongside) fetched now. `None` on a lent plan, which runs on its own.
fn plan_tables(plan: &SpectrumPlan<'_>, held: Option<Cached>) -> Option<Cached> {
    held.or_else(|| plan.fetch())
}

// Run `$body` with `$tw` (complex tables) and `$rec` (recombine roots) bound to `$plan`'s lent tables
// or, on a cached plan, to the ones a spectrum holds (`$cached`, from `plan_tables`).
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
            _ => unreachable!("a cached plan runs on the tables `plan_tables` holds"),
        }
    };
}

/// Spectra of big integers kept for a batch of products: each operand's limbs transformed once
/// ([`forward`](Self::forward)), products and sums of products, shifted and signed, made in the
/// spectrum ([`Spectrum::mul_assign`], [`Spectrum::square`], [`Spectrum::mul_add`],
/// [`Spectrum::mul_add_shifted`], [`Spectrum::mul_add_terms`]), and each result brought
/// back once: carried into limbs ([`invert_carried`](Self::invert_carried)), or as `bigbits-ntt`'s
/// columns, limbs under a signed 192-bit top entry ([`invert`](Self::invert),
/// [`invert_band`](Self::invert_band)).
///
/// The transforms are [`Product`](crate::Product)'s: balanced 16-bit digits, half-length real
/// packing in stages' order, the same kernels and so the same bits. A plan is made for the limbs
/// its results span and a weight budget, `terms`, that sets how far its transform is guaranteed
/// exact:
///
/// - **Linear** (`new`, [`new_in`](Self::new_in)): results of `len` limbs (and a carry
///   limb), on the least transform [`Product`](crate::Product)'s search considers for `len + 1`
///   limbs, made longer where a longer one guarantees `terms`. (`Product` itself may take a
///   larger transform of the same tier where one is faster on the target; a limb plan does not.)
/// - **Cyclic** (`cyclic`, [`cyclic_in`](Self::cyclic_in)): results modulo
///   `B^m - 1` (`B = 2^64`), on exactly `4 m` digits, for every `m` whose `2 m` points are a
///   transform size ([`cyclic_len`](Self::cyclic_len)).
///
/// `terms` weighs a term `x y` (operands of `a` and `b` limbs) by
/// [`term_weight(a, b)`](Self::term_weight), and one shifted by `shift` bits `2^(shift % 16)` times
/// that. The plan [`guaranteed`](Self::guaranteed) is exact for every single unshifted product of
/// weight at most `terms`, which then always inverts `Ok`; anything heavier, every shifted term and
/// every sum of products is checked when it is inverted, from its operands' norms (bounded by their
/// lengths on a guaranteed plan, exact on any other). A plan whose `terms` is past what even a check can reach is refused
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
    // `K(N / 2)` in units of `2^-69` (`bound::error_k`), and with the recombination constants of
    // twisted and odd-digit shifted terms (`bound::LIMB_MU_EVEN`, `LIMB_MU_ODD`).
    k: u64,
    k_even: u64,
    k_odd: u64,
    guaranteed: bool,
    lent: Option<ProductLent<'t>>,
    tuning: Tuning,
}

// `terms^2`, exact.
const fn weight_sq(terms: u64) -> u128 {
    terms as u128 * terms as u128
}

const fn imprecise(len: usize, terms: u64) -> FftError {
    let terms = if terms as u128 > usize::MAX as u128 { usize::MAX } else { terms as usize };
    FftError::Imprecise { len_a: len, len_b: terms }
}

// The digits of a linear plan: the least size `find_product_plan_for` takes for `min_len + 1` limbs
// with `terms^2` guaranteed, else checked. `TooLarge` when no size within the lines holds the limbs
// (only far out: first at `15 * 2^30` limbs on 64-bit targets): the lines refuse it, not precision,
// since the transforms past them still guarantee a light budget
// (`test_linear_plans_past_their_lines_are_too_large`).
const fn linear_digits(min_len: usize, terms: u64) -> Result<usize, FftError> {
    let too_large = FftError::TooLarge { coefficients: min_len };
    let Some(limbs) = min_len.checked_add(1) else { return Err(too_large) };
    match find_product_plan_for(limbs, weight_sq(terms)) {
        Some((digits, _)) => Ok(digits),
        None if find_product_plan_for(limbs, 0).is_some() => Err(imprecise(min_len, terms)),
        None => Err(too_large),
    }
}

// The digits of a cyclic plan: exactly `4 m`, refused unless `terms^2` is at least checked.
const fn cyclic_digits(m: usize, terms: u64) -> Result<usize, FftError> {
    if size_parts(m).is_none() {
        return Err(FftError::NotASize { n: m });
    }
    let digits = match m.checked_mul(4) {
        Some(digits) if product_table_words(digits).is_some() => digits,
        _ => return Err(FftError::TooLarge { coefficients: m }),
    };
    let k = error_k(2 * m) as u128;
    if norm_within(weight_sq(terms), k * k, CHECKED_NORM_LIMIT) { Ok(digits) } else { Err(imprecise(m, terms)) }
}

// `(digits, k)` of a plan, `k = K(N / 2)` in units of `2^-69`.
fn with_k(digits: Result<usize, FftError>) -> Result<(usize, u64), FftError> {
    digits.map(|digits| (digits, error_k(digits / 2)))
}

fn plan_linear(min_len: usize, terms: u64) -> Result<(usize, u64), FftError> {
    with_k(linear_digits(min_len, terms))
}

fn plan_cyclic(m: usize, terms: u64) -> Result<(usize, u64), FftError> {
    with_k(cyclic_digits(m, terms))
}

// Whether a transform of `digits` guarantees a term of weight `terms`: `K^2 terms^2 < 2^76`.
const fn guarantees(digits: usize, terms: u64) -> bool {
    let k = error_k(digits / 2) as u128;
    norm_within(weight_sq(terms), k * k, EXACT_NORM_LIMIT)
}

// A plan's tier: `Some(true)` guaranteed, `Some(false)` checked per call, `None` refused.
const fn tier(digits: Result<usize, FftError>, terms: u64) -> Option<bool> {
    match digits {
        Ok(digits) => Some(guarantees(digits, terms)),
        Err(_) => None,
    }
}

// The tier of a middle product `long[2 s - 1] x short[s]`'s plan, `new(2 s, term_weight(2 s - 1, s))`.
const fn middle_tier(s: usize) -> Option<bool> {
    let terms = SpectrumPlan::term_weight(2 * s - 1, s);
    tier(linear_digits(2 * s, terms), terms)
}

// The tier of a square modulo `B^m - 1`'s plan, `cyclic(m, term_weight(m, m))`.
const fn cyclic_square_tier(m: usize) -> Option<bool> {
    let terms = SpectrumPlan::term_weight(m, m);
    tier(cyclic_digits(m, terms), terms)
}

// The heaviest `terms` a transform of `digits` guarantees (`EXACT_NORM_LIMIT`) or checks
// (`CHECKED_NORM_LIMIT`): the largest `w` with `K^2 w^2 < limit`.
const fn weight_reach(digits: usize, limit: u128) -> u64 {
    let k = error_k(digits / 2) as u128;
    ((limit - 1) / (k * k)).isqrt() as u64
}

// The reach `docs/limb-spectrum-design.md` (section 4) states, pinned on the planning itself:
// - middle products `long[2 s - 1] x short[s]`: guaranteed to `s = 2,990`, checked to 10,642;
// - squares modulo `B^m - 1`: guaranteed to `m = 4,096`, checked to 14,336 (the next cyclic sizes,
//   4,608 and 15,360, are not);
// - batch weight budgets on transforms of 1k, 4k, 16k and 64k limbs.
// `test_reach_is_monotone_up_to_its_pins` checks every `s` and `m` below them.
const _: () = {
    assert!(matches!(middle_tier(2990), Some(true)) && matches!(middle_tier(2991), Some(false)));
    assert!(matches!(middle_tier(10_642), Some(false)) && middle_tier(10_643).is_none());
    assert!(matches!(cyclic_square_tier(4096), Some(true)) && matches!(cyclic_square_tier(4608), Some(false)));
    assert!(matches!(cyclic_square_tier(14_336), Some(false)) && cyclic_square_tier(15_360).is_none());
    let budgets = [(1 << 10, 21_200, 84_803), (1 << 12, 18_350, 73_402), (1 << 14, 16_175, 64_703), (1 << 16, 14_462, 57_848)];
    let mut i = 0;
    while i < budgets.len() {
        let (limbs, guaranteed, checked) = budgets[i];
        assert!(weight_reach(4 * limbs, EXACT_NORM_LIMIT) == guaranteed);
        assert!(weight_reach(4 * limbs, CHECKED_NORM_LIMIT) == checked);
        // A cyclic plan of those limbs takes exactly those budgets.
        assert!(guarantees(4 * limbs, guaranteed) && !guarantees(4 * limbs, guaranteed + 1));
        assert!(cyclic_digits(limbs, checked).is_ok() && cyclic_digits(limbs, checked + 1).is_err());
        i += 1;
    }
};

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
    /// [`FftError::TooLarge`] (`coefficients: min_len`) when no transform holding `min_len + 1`
    /// limbs keeps its tables and spectrum within the plan's lines
    /// ([`TABLE_SLOPE`](Self::TABLE_SLOPE), [`SPECTRUM_SLOPE`](Self::SPECTRUM_SLOPE)), whatever
    /// `terms` (only far out: the first such length is `15 * 2^30` limbs, on 64-bit targets, where
    /// transforms holding them still exist but are too coarse); otherwise
    /// [`FftError::Imprecise`] (`len_a: min_len, len_b: terms`) when none of those transforms can
    /// check a term of weight `terms`.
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
    pub const SPECTRUM_SLOPE: usize = PRODUCT_DIGIT_LINE.0;
    /// See [`SPECTRUM_SLOPE`](Self::SPECTRUM_SLOPE).
    pub const SPECTRUM_EXTRA: usize = ALIGN_WORDS + PRODUCT_DIGIT_LINE.0 / 2;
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

// The lines, proved here (not in `size.rs`'s block, as the design had it), beside the plans they
// bound, from the product lines `size.rs` proves. A linear plan of `len` limbs takes a size
// `find_product_plan_for(len + 1, _)` admits, whose tables are within `PRODUCT_TABLE_LINE` of
// `len + 1` limbs, which is the table line exactly, and whose digit words `2 N + ALIGN_WORDS` within
// `PRODUCT_DIGIT_LINE`, so its spectrum `N + ALIGN_WORDS` within the spectrum line. A cyclic plan
// of every `m` is under both with `len = m`.
const _: () = {
    let (table, scratch) = (PRODUCT_TABLE_LINE, PRODUCT_DIGIT_LINE);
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
        let guaranteed = guarantees(digits, terms);
        let (k_even, k_odd) = (error_k_mu(digits / 2, LIMB_MU_EVEN), error_k_mu(digits / 2, LIMB_MU_ODD));
        SpectrumPlan { digits, len, cyclic, terms, k, k_even, k_odd, guaranteed, lent, tuning: *tuning }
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
    /// [`terms`](Self::terms) is exact a priori, so that inverting it always returns `Ok` (a
    /// negated one too). Sums of products and shifted terms are checked when they are inverted.
    pub fn guaranteed(&self) -> bool {
        self.guaranteed
    }

    /// The length, in complex points, of its transforms, as
    /// [`Product::transform_len`](crate::Product::transform_len) counts them: a limb is four
    /// balanced 16-bit digits, and each point packs two of them into a half-length real FFT, so
    /// the transform holds `2 * transform_len()` digits. It is `o * 2^k` with `o` among 1, 3, 5, 7,
    /// 9, 15, 21, 25, 27, 45 and `k >= 1`: at least `2 (len + 1)` on a linear plan, exactly `2 m`
    /// on a cyclic one.
    pub fn transform_len(&self) -> usize {
        self.digits / 2
    }

    /// The `u64` words a spectrum's storage takes: `2 *` [`transform_len`](Self::transform_len)
    /// (two per complex point) and up to 7 to start it on a 64-byte boundary wherever the storage
    /// starts.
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
        let budget = par::effective_threads(&self.tuning);
        let m = s.points.len();
        s.cached = self.fetch();
        let want_enter = budget >= 2
            && (par::fft_workers(m, budget, &self.tuning) >= 2
                || par::linear_workers(2 * x.len(), budget, &self.tuning) >= 2);
        let points = &mut *s.points;
        let cached = s.cached;
        let norm = par::enter(want_enter, || {
            // A plan that guarantees its terms bounds them by their lengths, as `Product` does; one
            // that checks them needs the operands' exact digit norms, summed as they are decomposed.
            let norm = if self.guaranteed {
                length_norm(x.len())
            } else {
                decompose_packed_par::<true>(x, points, 0, &self.tuning, budget)
            };
            on_tables!(self, cached, |tw, _rec| {
                forward_packed_par(&Packed::new(points.len(), tw), x, points, !self.guaranteed, &self.tuning, budget)
            });
            norm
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

    /// The limbs `s` stands for, from the first, as many as `lo` holds (at most
    /// [`len`](Self::len)): [`invert_band`](Self::invert_band) from 0. With all `len` of a linear
    /// plan, `sum_j (lo[j] + mid[j] B + hi[j] B^2) B^j` is exactly the product (or sum of products),
    /// its top entry holding all of it from limb `len - 1` on.
    ///
    /// ```
    /// use bigbits_fft::limb::SpectrumPlan;
    /// use bigbits_fft::Tuning;
    ///
    /// // x y for x = 3 + 2^64 and y = 5: limbs 15 and 5.
    /// let plan = SpectrumPlan::new(2, SpectrumPlan::term_weight(2, 1), &Tuning::default())?;
    /// let mut store = vec![0u64; 3 * plan.spectrum_len()];
    /// let (xs, rest) = store.split_at_mut(plan.spectrum_len());
    /// let (ys, acc) = rest.split_at_mut(plan.spectrum_len());
    /// let (sx, sy) = (plan.forward(&[3, 1], xs), plan.forward(&[5], ys));
    /// let mut sum = plan.zeroed(acc);
    /// sum.mul_add(&sx, &sy);
    /// let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    /// plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
    /// assert_eq!((lo, mid, hi), ([15, 5], [0; 2], [0; 2]));
    /// # Ok::<(), bigbits_fft::FftError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`invert_band`](Self::invert_band).
    ///
    /// # Panics
    ///
    /// As [`invert_band`](Self::invert_band)'s.
    pub fn invert(&self, s: Spectrum<'_>, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) -> Result<(), FftError> {
        self.invert_band(s, 0, lo, mid, hi)
    }

    /// The limbs of `s` from `from` on, as many as `lo` holds (`mid` and `hi` as long), laid out as
    /// `bigbits-ntt`'s columns: with `V` the value of `s`'s 16-bit digits `4 from` to
    /// `4 (from + len + 1) - 1` at their places from `B^from` (`B = 2^64`, `len = lo.len()`; on a
    /// cyclic plan up to its last digit), `lo[j]` is limb `j` of `V` and `mid[j] = hi[j] = 0` below
    /// the top entry, and the top entry `(lo, mid, hi)[len - 1]` is `floor(V / B^(len - 1))` in
    /// 192-bit two's complement, so that `sum_j (lo[j] + mid[j] B + hi[j] B^2) B^j = V` exactly.
    ///
    /// On a linear plan `V` is that window of the product (or sum of products) `s` stands for, less
    /// what spills out of the digits below `4 from` (under `2^34` units of `B^from`).
    /// [`invert`](Self::invert) of [`len`](Self::len) limbs gives the whole value. With `from > 0`
    /// a band to the plan's top (`from + len = len()`) holds all of it from `from` on only when no
    /// term of `s` reaches past digit `4 (len() + 1)`: the band rule lets one reach to
    /// `4 (from + len() + 1)`, and its digits past the window are not in `V` (what wraps lands
    /// below `4 from`). On a cyclic plan the window is of its residue's digits modulo `B^m - 1`.
    ///
    /// # Errors
    ///
    /// [`FftError::Unproven`], with the operand lengths of `s`'s heaviest term, when its error bound
    /// cannot prove the band exact: before any transform from the bound alone (the limbs
    /// untouched), or after them from the measured rounding (the limbs unspecified). Never for a
    /// single product the plan [`guaranteed`](Self::guaranteed).
    ///
    /// # Panics
    ///
    /// If `lo`, `mid` and `hi` differ in length; if `s` is another plan's, or an operand's bare
    /// forward transform (multiply it first); if `from + lo.len()` is past [`len`](Self::len); or,
    /// on a linear plan, if a term of `s` reaches past digit `4 (from + len() + 1)` (the plan's
    /// [`len`](Self::len)), where what wraps would land in the band.
    pub fn invert_band(&self, s: Spectrum<'_>, from: usize, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) -> Result<(), FftError> {
        let len = lo.len();
        assert!(mid.len() == len && hi.len() == len, "a band's limbs differ in length: {}, {}, {}", len, mid.len(), hi.len());
        let end = from.saturating_add(len);
        assert!(s.plan.same(self), "a limb spectrum inverted by another plan than its own");
        assert!(end <= self.len, "coefficients {from} to {end} are past the plan's {}", self.len);
        self.check_band(&s, from);
        let budget = par::effective_threads(&self.tuning);
        par::enter(self.want_enter_invert(len, budget), || {
            let Some((points, check, bound, unproven)) = self.backward(s, len, budget)? else {
                for limbs in [lo, mid, hi] {
                    limbs.fill(0);
                }
                return Ok(());
            };
            let scale = 4 * points.len();
            let band = &points[2 * from..];
            let below = len - 1;
            let mut dist = 0.0;
            // The band's limbs below its top, carried, then the top entry from the carry and the band's
            // last limb and the one past it (where the transform has it), exactly in `i128`.
            let carry = if check {
                scale_and_carry_par::<true>(band, scale, &mut lo[..below], &mut dist, &self.tuning, budget)
            } else {
                scale_and_carry_par::<false>(band, scale, &mut lo[..below], &mut dist, &self.tuning, budget)
            };
            let limbs = band.len() / 2;
            let value = |idx: usize, dist: &mut f64| match (idx < limbs, check) {
                (false, _) => 0,
                (true, true) => scaled_value::<true>(band, idx, scale, dist),
                (true, false) => scaled_value::<false>(band, idx, scale, dist),
            };
            let low = carry as i128 + value(below, &mut dist);
            let rest = (low >> 64) + value(below + 1, &mut dist);
            if check && bound + dist >= 1.0 {
                return Err(unproven);
            }
            mid[..below].fill(0);
            hi[..below].fill(0);
            (lo[below], mid[below], hi[below]) = (low as u64, rest as u64, (rest >> 64) as u64);
            Ok(())
        })
    }

    /// The limbs of `s` from `from` on, carried: `out` holds the band's value modulo `B^len`
    /// (`len = out.len()`, `B = 2^64`) and the return is the rest, `floor(V / B^len)` (in
    /// magnitude below `2^34`), where `V` sums the coefficients of `s`'s 16-bit digits `4 from` to
    /// `4 (from + len) - 1` at their places from `B^from`. Digits below `4 from`, and the carries
    /// out of them, are left out. On a linear plan `V` is exactly the band of the product (or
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
    /// linear plan, if a term of `s` reaches past digit `4 (from + len() + 1)` (the plan's
    /// [`len`](Self::len)), where what wraps would land in the band.
    pub fn invert_carried(&self, s: Spectrum<'_>, from: usize, out: &mut [u64]) -> Result<i64, FftError> {
        let len = out.len();
        let end = from.saturating_add(len);
        assert!(s.plan.same(self), "a limb spectrum inverted by another plan than its own");
        if self.cyclic {
            assert!(end <= self.len, "limbs {from} to {end} are past the cyclic plan's {}", self.len);
        } else {
            assert!(end <= self.len + 1, "limbs {from} to {end} are past the plan's {} and its carry limb", self.len);
        }
        self.check_band(&s, from);
        let budget = par::effective_threads(&self.tuning);
        par::enter(self.want_enter_invert(len, budget), || {
            let Some((points, check, bound, unproven)) = self.backward(s, len, budget)? else {
                out.fill(0);
                return Ok(0);
            };
            let scale = 4 * points.len();
            let band = &points[2 * from..];
            let mut dist = 0.0;
            if !check {
                Ok(scale_and_carry_par::<false>(band, scale, out, &mut dist, &self.tuning, budget))
            } else {
                let carry = scale_and_carry_par::<true>(band, scale, out, &mut dist, &self.tuning, budget);
                if bound + dist < 1.0 { Ok(carry) } else { Err(unproven) }
            }
        })
    }

    // The asserts every inversion makes after its plan and range checks (`bigbits-ntt`'s): on a
    // linear plan no term of `s` reaches past digit `4 (from + len() + 1)`, so what wraps lands
    // below the band; and `s` is not a bare forward.
    fn check_band(&self, s: &Spectrum<'_>, from: usize) {
        if !self.cyclic {
            let clean = from.saturating_add(self.len + 1).saturating_mul(4);
            assert!(
                s.deg == 0 || s.reach <= clean,
                "coefficients from {from} take what wraps from digit {clean} on, and a term reaches digit {}",
                s.reach
            );
        }
        assert!(s.deg != 1, "a bare forward transform is not inverted: multiply it first (`mul_assign`, `square` or `mul_add`)");
    }

    #[inline(always)]
    fn want_enter_invert(&self, len: usize, budget: usize) -> bool {
        budget >= 2
            && (par::fft_workers(self.digits / 2, budget, &self.tuning) >= 2
                || par::linear_workers(3 * len, budget, &self.tuning) >= 2)
    }

    // `s` brought back for a band of `len` limbs: `None` for nothing to invert (zero, or no limbs);
    // else its points after the backward transform, whether their rounding must be checked against
    // the bound `B`, and the error to return if it fails. A spectrum its bound refuses is
    // `Unproven` before any transform.
    #[allow(clippy::type_complexity)]
    fn backward<'s>(&self, s: Spectrum<'s>, len: usize, budget: usize) -> Result<Option<(&'s mut [Complex], bool, f64, FftError)>, FftError> {
        if s.deg == 0 || len == 0 {
            return Ok(None);
        }
        let unproven = FftError::Unproven { len_a: s.heavy.0, len_b: s.heavy.1 };
        let (check, bound) = match s.class() {
            Class::Exact => (false, 0.0),
            Class::Checked(bound) => (true, bound),
            Class::Refused => return Err(unproven),
        };
        let m = self.digits / 2;
        let Spectrum { points, cached, .. } = s;
        #[cfg(all(test, feature = "std"))]
        {
            BACKWARDS.with(|c| c.set(c.get() + 1));
            if let Some((at, delta)) = PERTURB.with(|p| p.take()) {
                points[at] = Complex::new(points[at].re + delta.re, points[at].im + delta.im);
            }
        }
        on_tables!(self, plan_tables(self, cached), |tw, _rec| {
            Packed::new(m, tw).backward_par(points, &self.tuning, budget)
        });
        Ok(Some((points, check, bound, unproven)))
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

// Test hooks: the backward transforms inversions have run on this thread, and a perturbation the
// next one adds to a point of its spectrum first (`test_perturbations_past_the_bound_are_never_ok`).
#[cfg(all(test, feature = "std"))]
thread_local! {
    pub(crate) static BACKWARDS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    pub(crate) static PERTURB: core::cell::Cell<Option<(usize, Complex)>> = const { core::cell::Cell::new(None) };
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
            self.plan.transform_len(),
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

    // Count `term` in, its error `k` per unit of weight: the first of a zero spectrum (`fresh`), or one
    // more added to it.
    fn account(&mut self, term: Term, fresh: bool, k: u64) {
        let k = k as u128;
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
        self.account(term, fresh, self.plan.k);
        if self.refused() {
            return;
        }
        self.cached = plan_tables(self.plan, self.cached.or(x.cached).or(y.cached));
        let (plan, acc) = (self.plan, &mut *self.points);
        let budget = par::effective_threads(&plan.tuning);
        on_tables!(plan, self.cached, |tw, rec| {
            let roots = exact_roots(tw, acc.len());
            match (sqr, fresh) {
                (true, true) => recombine_acc_par::<true, true>(acc, x.points, &[], rec, &roots, &plan.tuning, budget),
                (true, false) => recombine_acc_par::<true, false>(acc, x.points, &[], rec, &roots, &plan.tuning, budget),
                (false, true) => recombine_acc_par::<false, true>(acc, x.points, y.points, rec, &roots, &plan.tuning, budget),
                (false, false) => recombine_acc_par::<false, false>(acc, x.points, y.points, rec, &roots, &plan.tuning, budget),
            }
        });
    }

    /// `self += sign 2^shift x y`: [`mul_add`](Self::mul_add) of a term shifted by `shift` bits and
    /// signed. The shift moves the term by `floor(shift / 16)` 16-bit digits (on a cyclic plan
    /// modulo its `4 m`, so the shift is modulo `64 m` bits, as `B^m = 1` there) and scales it by
    /// `2^(shift % 16)`, exactly; that scale weighs on the term's error bound as on its values.
    ///
    /// A shifted term is checked when it is inverted (a sign alone is not a shift): on a plan that
    /// [`guaranteed`](SpectrumPlan::guaranteed) its terms, which bounds operands by their lengths,
    /// it is proven when `2^(shift % 16)` times its weight, with its share of the twist's rounding,
    /// is within the budget; on any other plan, from its operands' digit norms. On a linear plan a
    /// term reaches `floor(shift / 16)` digits further, which inversion checks
    /// ([`invert_band`](SpectrumPlan::invert_band)).
    ///
    /// A shift of two or more digits (modulo the transform's) twists the term with roots built on
    /// the stack, some 38 KiB of it for the call; a shift by fewer, or a scale alone, needs none.
    ///
    /// ```
    /// use bigbits_fft::limb::{Sign, SpectrumPlan};
    /// use bigbits_fft::Tuning;
    ///
    /// // 2^64 x y - x y = (2^64 - 1) 3 5 = 15 2^64 - 15, for x = 3 and y = 5.
    /// let plan = SpectrumPlan::new(2, 2 * SpectrumPlan::term_weight(1, 1), &Tuning::default())?;
    /// let mut store = vec![0u64; 3 * plan.spectrum_len()];
    /// let mut parts = store.chunks_exact_mut(plan.spectrum_len());
    /// let (x, y) = (plan.forward(&[3], parts.next().unwrap()), plan.forward(&[5], parts.next().unwrap()));
    /// let mut sum = plan.zeroed(parts.next().unwrap());
    /// sum.mul_add_shifted(&x, &y, 64, Sign::Plus);
    /// sum.mul_add_shifted(&x, &y, 0, Sign::Minus);
    /// let mut out = [0u64; 2];
    /// assert_eq!(plan.invert_carried(sum, 0, &mut out)?, 0);
    /// assert_eq!(out, [15u64.wrapping_neg(), 14]);
    /// # Ok::<(), bigbits_fft::FftError>(())
    /// ```
    ///
    /// # Panics
    ///
    /// As [`mul_add`](Self::mul_add)'s.
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: u64, sign: Sign) {
        if shift == 0 && sign == Sign::Plus {
            return self.mul_add(x, y);
        }
        self.same(x);
        self.same(y);
        assert!(x.deg < 2 && y.deg < 2, "a product of limb spectra is not multiplied again");
        assert!(self.deg != 1, "products are summed into a zeroed spectrum, not an operand's forward transform");
        if x.deg == 0 || y.deg == 0 {
            return;
        }
        let plan = self.plan;
        let (digits, rho) = (shift / 16, (shift % 16) as u32);
        // The twist wraps at the transform's `N` digits: `d = 2 e + odd` of them, `e` points.
        let d = (digits % plan.digits as u64) as usize;
        let (e, odd) = (d / 2, d % 2 == 1);
        let s = f64::from(1u32 << rho) * if sign == Sign::Plus { 1.0 } else { -1.0 };
        let s1 = if e % 2 == 1 { -s } else { s };
        let sqr = core::ptr::eq(x.points.as_ptr(), y.points.as_ptr());
        let fresh = self.deg == 0;
        let mut term = self.term(x, y);
        term.w = term.w.saturating_mul(1 << rho);
        term.prior &= shift == 0;
        term.reach = term.reach.saturating_add(usize::try_from(digits).unwrap_or(usize::MAX));
        let k = if odd { plan.k_odd } else if e != 0 { plan.k_even } else { plan.k };
        self.account(term, fresh, k);
        if self.refused() {
            return;
        }
        self.cached = plan_tables(self.plan, self.cached.or(x.cached).or(y.cached));
        if e != 0 {
            self.shift_twisted(x, y, (sqr, fresh, odd), e, (s, s1));
        } else {
            self.recombine_shifted(x, y, (sqr, fresh, odd), if s != 1.0 { 1 } else { 0 }, None, (s, s1));
        }
    }

    // A shift of `e != 0` points: its twists (`RunTwists`, two runs of up to 1,024 points and their
    // bases, some 38 KiB) live on this frame alone, so a shift by a digit or a scale never reserves
    // them.
    #[inline(never)]
    fn shift_twisted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, flags: (bool, bool, bool), e: usize, scales: (f64, f64)) {
        let plan = self.plan;
        let mut slot = MaybeUninit::uninit();
        let twists = RunTwists::init(&mut slot, plan.digits / 2, e, scales.0, plan.tuning.twist_run);
        self.recombine_shifted(x, y, flags, 2, Some(twists), scales);
    }

    // `mul_add_shifted`'s recombination by `mode`, 0: one digit alone; 1: scaled by `s`, exactly; 2:
    // twisted (`twists`), `s` folded into the twists.
    fn recombine_shifted(
        &mut self,
        x: &Spectrum<'_>,
        y: &Spectrum<'_>,
        (sqr, fresh, odd): (bool, bool, bool),
        mode: u8,
        twists: Option<&mut RunTwists>,
        (s, s1): (f64, f64),
    ) {
        let plan = self.plan;
        let budget = par::effective_threads(&plan.tuning);
        let (acc, zb) = (&mut *self.points, if sqr { &[][..] } else { &*y.points });
        on_tables!(plan, self.cached, |tw, rec| {
            let roots = exact_roots(tw, acc.len());
            macro_rules! by_mode {
                ($sqr:literal, $fresh:literal, $odd:literal) => {
                    match mode {
                        0 => recombine_shift_par::<$sqr, $fresh, $odd, false, false>(
                            acc, x.points, zb, rec, &roots, twists, (s, s1), &plan.tuning, budget,
                        ),
                        1 => recombine_shift_par::<$sqr, $fresh, $odd, true, false>(
                            acc, x.points, zb, rec, &roots, twists, (s, s1), &plan.tuning, budget,
                        ),
                        _ => recombine_shift_par::<$sqr, $fresh, $odd, false, true>(
                            acc, x.points, zb, rec, &roots, twists, (s, s1), &plan.tuning, budget,
                        ),
                    }
                };
            }
            match (sqr, fresh, odd) {
                (true, true, true) => by_mode!(true, true, true),
                (true, true, false) => by_mode!(true, true, false),
                (true, false, true) => by_mode!(true, false, true),
                (true, false, false) => by_mode!(true, false, false),
                (false, true, true) => by_mode!(false, true, true),
                (false, true, false) => by_mode!(false, true, false),
                (false, false, true) => by_mode!(false, false, true),
                (false, false, false) => by_mode!(false, false, false),
            }
        });
    }

    /// `self += sum_j sign_j 2^shift_j x_j y_j` over `terms` of `(x_j, y_j, shift_j, sign_j)`: each
    /// a [`mul_add_shifted`](Self::mul_add_shifted), in order, with the same result and bound.
    ///
    /// # Panics
    ///
    /// As [`mul_add`](Self::mul_add)'s, for any term.
    pub fn mul_add_terms(&mut self, terms: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)]) {
        for &(x, y, shift, sign) in terms {
            self.mul_add_shifted(x, y, shift, sign);
        }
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
        self.account(term, true, self.plan.k);
        if self.refused() {
            return;
        }
        let (plan, points) = (self.plan, &mut *self.points);
        let budget = par::effective_threads(&plan.tuning);
        on_tables!(plan, self.cached, |tw, rec| {
            recombine_par::<false>(points, y.points, rec, &exact_roots(tw, points.len()), &plan.tuning, budget)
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
        self.account(term, true, self.plan.k);
        if self.refused() {
            return;
        }
        let (plan, points) = (self.plan, &mut *self.points);
        let budget = par::effective_threads(&plan.tuning);
        on_tables!(plan, self.cached, |tw, rec| {
            recombine_par::<true>(points, &[], rec, &exact_roots(tw, points.len()), &plan.tuning, budget)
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
    use crate::bound::{force_product_costs, NO_COSTS};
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

    // Operands of `n` limbs: random (0), every digit `-2^15` (1) or `2^15 - 1` (2), or random digits
    // under `2^7` (3).
    fn operand(rng: &mut StdRng, n: usize, kind: usize) -> Vec<u64> {
        match kind {
            0 => random_limbs(rng, n),
            1 => vec![LOW; n],
            2 => vec![HIGH; n],
            _ => {
                let mut x: Vec<u64> = (0..n).map(|_| rng.gen::<u64>() & 0x007F_007F_007F_007F).collect();
                x[n - 1] |= 1;
                x
            }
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
        // On the backend's cost table first. A table may move every size of an odd part out of these
        // lengths (x86-64's moves all of 27's in debug), so the least sizes (`NO_COSTS`, the plans
        // without a table) then cover the parts left.
        for forced in [None, Some(&NO_COSTS)] {
            if forced.is_some() && parts.iter().all(|&p| p) {
                break;
            }
            force_product_costs(forced);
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
        }
        force_product_costs(None);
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
            let n = 2 * plan.transform_len();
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

    // `out + carry B^m` modulo `B^m - 1` (`m = out.len()`), reduced: `out + carry`, a negative carry
    // adding `B^m - 1 + carry`.
    fn fold_carried(out: Vec<u64>, carry: i64) -> Vec<u64> {
        let m = out.len();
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
        residue(&folded, m)
    }

    // A cyclic square, its signed carry folded end-around, is the square modulo `B^m - 1`.
    #[test]
    fn test_cyclic_squares_fold_to_the_residue() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(47);
        for m in [1, 2, 3, 5, 7, 9, 12, 15, 21, 25, 27, 45, 64, 90, 96, 1 << 10] {
            let plan = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t).unwrap();
            assert_eq!((plan.transform_len(), plan.len(), plan.is_cyclic()), (2 * m, m, true));
            for kind in 0..3 {
                let a = operand(&mut rng, m, kind);
                let mut store = vec![0u64; plan.spectrum_len()];
                let mut x = plan.forward(&a, &mut store);
                x.square();
                let mut out = vec![0u64; m];
                let carry = plan.invert_carried(x, 0, &mut out).unwrap();
                assert_eq!(fold_carried(out, carry), residue(&schoolbook(&a, &a), m), "m {m} kind {kind}");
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
        // The README's buffer table: `7 len + 56` and `5 len + 12` words.
        assert_eq!((SpectrumPlan::TABLE_EXTRA, SpectrumPlan::SPECTRUM_EXTRA), (56, 12));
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
                assert!(plan.transform_len() >= 2 * (len + 1) && size_parts(plan.transform_len() / 2).is_some());
                assert_eq!((plan.len(), plan.is_empty(), plan.is_cyclic(), plan.terms()), (len, len == 0, false, terms));
            }
        }
        // Squares: the plan for `2n - 1` limbs and one square's weight is on the least size
        // `Product`'s search finds for the square (a square's weight is exact), and guaranteed
        // exactly when the square is. `Product`'s own plan is that size, or a faster one of the same
        // tier (`bound.rs`, "Product plan cost"; on the M1 `n = 15` and `30` move, the others here
        // do not); never a smaller one.
        for n in [1, 15, 30, 100, 4095, 4096, 4097, 8000, 15_809] {
            let plan = SpectrumPlan::new(2 * n - 1, SpectrumPlan::term_weight(n, n), &t).unwrap();
            assert_eq!(plan.guaranteed(), Product::is_guaranteed(n, n), "{n}");
            assert_eq!(2 * plan.transform_len(), find_product_plan_for(2 * n, norm_product(n, n)).unwrap().0, "{n}");
            let product = Product::new(n, n, &t).unwrap();
            assert!(plan.transform_len() <= product.transform_len(), "{n}");
            assert_eq!(product.guarantees(n, n), plan.guaranteed(), "{n}");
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

    // `transform_len` counts complex points, as `Product::transform_len` does. A linear plan for
    // `len_a + len_b - 1` limbs and one product's weight is the least size `find_product_plan_for`
    // takes for that weight, so a square's plan (whose weight is exact) is on the least size
    // `Product`'s search finds for it, of the same tier. Wherever `Product` itself keeps that least
    // size (its cost table may take a faster one, `bound.rs` "Product plan cost") the two plans
    // agree. A cyclic plan is exactly `2 m` points.
    #[test]
    fn test_transform_len_counts_points_as_product_does() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(113);
        let mut pairs: Vec<(usize, usize)> = (1..=64).flat_map(|a| (1..=a).map(move |b| (a, b))).collect();
        pairs.extend([(100, 100), (1000, 7), (4095, 4095), (4096, 4096), (4097, 4097), (8000, 8000), (15_809, 15_809)]);
        pairs.extend((0..60).map(|_| (rng.gen_range(1..20_000), rng.gen_range(1..2_000))));
        for (la, lb) in pairs {
            let product = Product::new(la, lb, &t).unwrap();
            let terms = SpectrumPlan::term_weight(la, lb);
            let plan = SpectrumPlan::new(la + lb - 1, terms, &t).unwrap_or_else(|e| panic!("{la} x {lb}: {e:?}"));
            assert!(plan.transform_len() >= 2 * (la + lb) && 2 * plan.transform_len() == plan.digits, "{la} x {lb}");
            let own = find_product_plan_for(la + lb, weight_sq(terms)).unwrap().0;
            assert_eq!(2 * plan.transform_len(), own, "{la} x {lb}");
            let (least, _) = find_product_plan_for(la + lb, norm_product(la, lb)).unwrap();
            if la == lb {
                assert_eq!(2 * plan.transform_len(), least, "{la}");
                assert_eq!(plan.guaranteed(), Product::is_guaranteed(la, lb), "{la}");
                assert!(plan.transform_len() <= product.transform_len(), "{la}");
            }
            if product.transform_len() == least / 2 {
                assert_eq!(plan.transform_len(), product.transform_len(), "{la} x {lb}");
                assert_eq!(plan.guaranteed(), product.guarantees(la, lb), "{la} x {lb}");
            }
        }
        for m in [1, 2, 3, 5, 7, 9, 12, 15, 21, 25, 27, 45, 64, 90, 96, 1 << 10, 4096, 14_336] {
            let plan = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t).unwrap();
            assert_eq!(plan.transform_len(), 2 * m, "{m}");
            assert_eq!(2 * plan.transform_len() + ALIGN_WORDS, plan.spectrum_len(), "{m}");
        }
    }

    // Where a linear plan first stops: at `15 * 2^30` limbs every transform that holds `min_len + 1`
    // limbs (one does, within the size ceilings) needs a spectrum past the plan's public line
    // (`SPECTRUM_SLOPE`), and that, not precision, is why it is refused: the transform guarantees a
    // light budget there. So it is `TooLarge`, whatever `terms`, and one limb less plans (`Ok` light,
    // `Imprecise` heavy). `Product` aligns here too: `1 x edge` fits the `2^50` candidate ceiling
    // (`min = 1 <= 262,143`) and stops for the same linear buffer line (`TooLarge`), while
    // `1 x (edge - 1)` plans as `is_verifiable`.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_linear_plans_past_their_lines_are_too_large() {
        let t = Tuning::default();
        let edge = 15usize << 30;
        let too_large = FftError::TooLarge { coefficients: edge };
        // The transform exists and would guarantee a term of weight 7; only its buffers break the lines.
        let digits = find_product_digits(4 * (edge + 1)).expect("a transform holds the limbs");
        let k = error_k(digits / 2) as u128;
        assert!(norm_within(weight_sq(7), k * k, EXACT_NORM_LIMIT));
        assert!((digits + ALIGN_WORDS) as u128 > lines(edge).1);
        for terms in [1, 7, SpectrumPlan::term_weight(1, edge), u64::MAX] {
            assert_eq!(SpectrumPlan::table_len(edge, terms).err(), Some(too_large.clone()), "{terms}");
            assert_eq!(SpectrumPlan::new(edge, terms, &t).err(), Some(too_large.clone()), "{terms}");
            assert_eq!(SpectrumPlan::new_in(edge, terms, &mut [], &t).err(), Some(too_large.clone()), "{terms}");
        }
        let (tables, line) = (SpectrumPlan::table_len(edge - 1, 7).unwrap(), lines(edge - 1).0);
        assert!(tables as u128 <= line);
        assert_eq!(SpectrumPlan::table_len(edge - 1, u64::MAX), Err(imprecise(edge - 1, u64::MAX)));
        assert_eq!(Product::table_len(1, edge, &t), Err(too_large));
        assert!(Product::is_verifiable(1, edge - 1));
        assert!(!Product::is_checked(1, edge) && !Product::is_guaranteed(1, edge) && !Product::is_verifiable(1, edge));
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

    // Plans made alike combine whether their tables are lent or cached: a cached plan's accumulator or
    // inversion over spectra a lent plan made fetches the tables none of them holds (once, then kept),
    // and a lent plan never fetches. Every mix gives the same limbs.
    #[test]
    fn test_lent_and_cached_plans_mix() {
        let t = Tuning::default();
        let fetches = |f: &mut dyn FnMut()| {
            CACHE_FETCHES.with(|c| c.set(0));
            f();
            CACHE_FETCHES.with(|c| c.get())
        };
        let (a, b) = ([5u64, 7, 1 << 63], [u64::MAX, 3]);
        let mut want = schoolbook(&a, &b);
        want.resize(6, 0);
        for cyclic in [false, true] {
            let (len, w) = (6, 30);
            let mut tables = vec![0u64; if cyclic { SpectrumPlan::cyclic_table_len(len, w) } else { SpectrumPlan::table_len(len, w) }.unwrap()];
            let lent = if cyclic { SpectrumPlan::cyclic_in(len, w, &mut tables, &t) } else { SpectrumPlan::new_in(len, w, &mut tables, &t) }.unwrap();
            let cached = if cyclic { SpectrumPlan::cyclic(len, w, &t) } else { SpectrumPlan::new(len, w, &t) }.unwrap();
            let kinds = [&lent, &cached];
            for (i, j, k) in (0..8).map(|n| (n & 1, (n >> 1) & 1, (n >> 2) & 1)) {
                let (ops, acc, inv) = (kinds[i], kinds[j], kinds[k]);
                let mut words = vec![0u64; 3 * cached.spectrum_len()];
                let mut parts = words.chunks_exact_mut(cached.spectrum_len());
                let (xs, ys, zs) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
                let mut out = [0u64; 6];
                let mut prod = [0u64; 6];
                let got = fetches(&mut || {
                    let (x, y) = (ops.forward(&a, &mut *xs), ops.forward(&b, &mut *ys));
                    let mut sum = acc.zeroed(&mut *zs);
                    sum.mul_add(&x, &y);
                    sum.mul_add_shifted(&x, &y, 64, Sign::Plus);
                    sum.mul_add_shifted(&x, &y, 64, Sign::Minus);
                    assert_eq!(inv.invert_carried(sum, 0, &mut out), Ok(0), "{cyclic} {i}{j}{k}");
                });
                assert_eq!(out, want[..], "cyclic {cyclic}: operands {i}, accumulator {j}, inversion {k}");
                // Forwards on a cached plan fetch theirs; an accumulator on one fetches only when its
                // operands hold none, and keeps them for the inversion; a lent plan fetches nothing.
                let expect = if i == 1 { 2 } else { j + usize::from(j == 0 && k == 1) };
                assert_eq!(got, expect, "cyclic {cyclic}: operands {i}, accumulator {j}, inversion {k}");
                // A product of a lent plan's operands, in place, inverted by a cached plan.
                let (mut x, y) = (ops.forward(&a, &mut *xs), ops.forward(&b, &mut *ys));
                x.mul_assign(&y);
                assert_eq!(inv.invert_carried(x, 0, &mut prod), Ok(0));
                assert_eq!(prod, want[..]);
            }
        }
    }

    // Lent tables and storage at every word offset 0..7 from a 64-byte boundary, linear and cyclic:
    // every spectrum (operands and accumulators) starts on a boundary, and the results are the cached
    // plan's.
    #[test]
    fn test_lent_tables_and_storage_at_every_offset() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(109);
        for (len, cyclic) in [(37, false), (24, true)] {
            let w = 3 * SpectrumPlan::term_weight(len, len);
            let (a, b) = (random_limbs(&mut rng, len / 2), random_limbs(&mut rng, len / 2));
            let run = |plan: &SpectrumPlan<'_>, store: &mut [u64]| {
                let words = plan.spectrum_len();
                let (xs, rest) = store.split_at_mut(words);
                let (ys, accs) = rest.split_at_mut(words);
                let (x, y) = (plan.forward(&a, xs), plan.forward(&b, ys));
                let mut acc = plan.zeroed(&mut accs[..words]);
                acc.mul_add(&x, &y);
                acc.mul_add_shifted(&x, &x, 16 * 5 + 3, Sign::Minus);
                for s in [&x, &y, &acc] {
                    assert_eq!(s.points.as_ptr() as usize % ALIGN, 0, "a spectrum off a 64-byte boundary");
                }
                let mut out = vec![0u64; len];
                plan.invert_carried(acc, 0, &mut out).map(|carry| (out, carry))
            };
            let cached = if cyclic { SpectrumPlan::cyclic(len, w, &t) } else { SpectrumPlan::new(len, w, &t) }.unwrap();
            let want = run(&cached, &mut vec![0u64; 3 * cached.spectrum_len()]);
            assert!(want.is_ok());
            let need = if cyclic { SpectrumPlan::cyclic_table_len(len, w) } else { SpectrumPlan::table_len(len, w) }.unwrap();
            let mut tables = vec![0u64; need + 16];
            let ta = crate::tests::boundary(&tables);
            for t_off in 0..8 {
                let lent = &mut tables[ta + t_off..ta + t_off + need];
                let plan = if cyclic { SpectrumPlan::cyclic_in(len, w, lent, &t) } else { SpectrumPlan::new_in(len, w, lent, &t) }.unwrap();
                let words = 3 * plan.spectrum_len();
                let mut store = vec![u64::MAX; words + 16];
                let sa = crate::tests::boundary(&store);
                for s_off in 0..8 {
                    assert_eq!(run(&plan, &mut store[sa + s_off..sa + s_off + words]), want, "cyclic {cyclic}: tables at +{t_off}, storage at +{s_off}");
                }
            }
        }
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
        let mut x = plan.forward(&worst, &mut store);
        x.square();
        let (mut lo, mut mid, mut hi) = (vec![7u64; 2 * n - 1], vec![7u64; 2 * n - 1], vec![7u64; 2 * n - 1]);
        assert_eq!(plan.invert(x, &mut lo, &mut mid, &mut hi), Err(FftError::Unproven { len_a: n, len_b: n }));
        assert!(lo.iter().chain(&mid).chain(&hi).all(|&w| w == 7), "an early refusal wrote the columns");
        // Random digits of 14,000 limbs pass the per-call check (`B` past 1/2), as `Product`'s square.
        let n = 14_000;
        let plan = SpectrumPlan::new(2 * n - 1, SpectrumPlan::term_weight(n, n), &t).unwrap();
        let mut store = vec![0u64; plan.spectrum_len()];
        let mut rng = StdRng::seed_from_u64(73);
        let a = random_limbs(&mut rng, n);
        let prod = Product::new(n, n, &t).unwrap();
        let mut want = vec![0u64; 2 * n];
        prod.sqr(&a, &mut want, &mut vec![0u64; prod.scratch_len()]).unwrap();
        let mut x = plan.forward(&a, &mut store);
        x.square();
        assert!(x.error_bound() > 0.5 && x.error_bound() < 1.0, "{}", x.error_bound());
        let (mut lo, mut mid, mut hi) = (vec![7u64; 2 * n - 1], vec![7u64; 2 * n - 1], vec![7u64; 2 * n - 1]);
        plan.invert(x, &mut lo, &mut mid, &mut hi).unwrap();
        assert!(lo[..2 * n - 2] == want[..2 * n - 2] && mid[..2 * n - 2].iter().chain(&hi[..2 * n - 2]).all(|&w| w == 0));
        assert_eq!((lo[2 * n - 2], mid[2 * n - 2], hi[2 * n - 2]), (want[2 * n - 2], want[2 * n - 1], 0));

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

    // The digit coefficients of `sum_j sign_j 2^shift_j x_j y_j`: linear (as long as `c`), or cyclic
    // modulo `n` digits.
    fn shifted_coefficients(terms: &[(&[u64], &[u64], u64, Sign)], c: &mut [i128], cyclic: bool) {
        let n = c.len();
        for &(x, y, shift, sign) in terms {
            let (dx, dy) = (balanced_digits(x), balanced_digits(y));
            let (d, rho) = (usize::try_from(shift / 16).unwrap(), shift % 16);
            let k = if sign == Sign::Plus { 1i128 << rho } else { -(1i128 << rho) };
            for (i, &a) in dx.iter().enumerate() {
                for (j, &b) in dy.iter().enumerate() {
                    let at = if cyclic { (i + j + d) % n } else { i + j + d };
                    c[at] += k * a as i128 * b as i128;
                }
            }
        }
    }

    // `invert_band`'s layout of the digits of `c` from `4 from`, `len` limbs: limbs below the top
    // carried, then the top entry from the band's last limb and the one past it, in 192 bits.
    fn band_columns(c: &[i128], from: usize, len: usize) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let (mut lo, carry) = carried_band(c, from, len - 1);
        let limb = |l: usize| (0..4).fold(0i128, |v, k| v + (c.get(4 * l + k).copied().unwrap_or(0) << (16 * k)));
        let low = carry as i128 + limb(from + len - 1);
        let rest = (low >> 64) + limb(from + len);
        let (mut mid, mut hi) = (vec![0u64; len - 1], vec![0u64; len - 1]);
        lo.push(low as u64);
        mid.push(rest as u64);
        hi.push((rest >> 64) as u64);
        (lo, mid, hi)
    }

    // A plan of `len` limbs (cyclic: `m`) that checks every term from its operands' digit norms: the
    // largest power-of-two budget it plans, which is past the guarantee (a quarter of the most).
    fn checked_plan(len: usize, cyclic: bool, t: &Tuning) -> SpectrumPlan<'static> {
        let make = |w: u64| if cyclic { SpectrumPlan::cyclic(len, w, t) } else { SpectrumPlan::new(len, w, t) };
        let mut w = 1u64;
        while make(2 * w).is_ok() {
            w *= 2;
        }
        let plan = make(w).unwrap();
        assert!(!plan.guaranteed(), "{len} limbs (cyclic {cyclic}): a budget of {w} guaranteed");
        plan
    }

    // Under every backend: shifted, scaled and signed sums of products (squares among them) on
    // linear plans, against the exact digit oracle, through `invert_band` and `invert_carried` at
    // every band start; and on small cyclic plans every digit shift `d < 4 m` (both parities, so
    // both endpoint fix-ups and every twist) with every `rho` and both signs. The plans check their
    // terms from the operands' digit norms, so small digits leave room for every `2^rho`.
    #[test]
    fn test_shifted_terms_match_an_exact_oracle() {
        use crate::simd::{backends, cap_lanes};
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(59);
        for (cap, name) in backends() {
            cap_lanes(cap);
            // Linear plans: shifts that keep every term within the plan's `len + 1` limbs.
            for trial in 0..if RELEASE { 60 } else { 16 } {
                let len: usize = rng.gen_range(2..70);
                let count = rng.gen_range(1..5);
                let ops: Vec<(Vec<u64>, Vec<u64>, u64, Sign)> = (0..count)
                    .map(|j| {
                        let la = rng.gen_range(1..=len.div_ceil(2));
                        let lb = if j % 3 == 1 { la } else { rng.gen_range(1..=len + 1 - la) };
                        let room = 64 * (len + 1 - la - lb) as u64;
                        let shift = if j == 0 && trial % 2 == 0 { 0 } else { rng.gen_range(0..=room) };
                        let sign = if rng.gen() { Sign::Plus } else { Sign::Minus };
                        // Full digits (random, or the largest) where `2^rho` leaves room to prove them.
                        let kind = if shift % 16 > 2 { 3 } else if trial % 4 == 3 { 2 } else { 0 };
                        (operand(&mut rng, la, kind), operand(&mut rng, lb, kind), shift, sign)
                    })
                    .collect();
                let terms: Vec<(&[u64], &[u64], u64, Sign)> = ops
                    .iter()
                    .enumerate()
                    .map(|(j, (x, y, sh, sg))| if j % 3 == 1 { (&x[..], &x[..], *sh, *sg) } else { (&x[..], &y[..], *sh, *sg) })
                    .collect();
                // Twist runs of 16 points too, so blocks of several runs.
                let plan = checked_plan(len, false, &if trial % 2 == 0 { t } else { t.with_twist_run(16) });
                let mut c = vec![0i128; 4 * (len + 2)];
                shifted_coefficients(&terms, &mut c, false);
                for from in (0..len).step_by(if RELEASE { 1 } else { 3 }) {
                    for l in [len - from, 1, (len - from).div_ceil(2), len + 1 - from] {
                        let mut store = vec![0u64; (2 * count + 1) * plan.spectrum_len()];
                        let mut parts = store.chunks_exact_mut(plan.spectrum_len());
                        let mut acc = plan.zeroed(parts.next().unwrap());
                        let spectra: Vec<(Spectrum<'_>, Spectrum<'_>)> = ops
                            .iter()
                            .map(|(x, y, _, _)| (plan.forward(x, parts.next().unwrap()), plan.forward(y, parts.next().unwrap())))
                            .collect();
                        for (j, ((x, y), &(_, _, shift, sign))) in spectra.iter().zip(&terms).enumerate() {
                            acc.mul_add_shifted(x, if j % 3 == 1 { x } else { y }, shift, sign);
                        }
                        let what = format!("{name}: trial {trial} ({len} limbs), band {from} + {l}");
                        if l + from <= len {
                            let (mut lo, mut mid, mut hi) = (vec![1; l], vec![2; l], vec![3; l]);
                            plan.invert_band(acc, from, &mut lo, &mut mid, &mut hi).unwrap();
                            assert_eq!((lo, mid, hi), band_columns(&c, from, l), "{what}: invert_band");
                        } else {
                            let mut out = vec![0u64; l];
                            let carry = plan.invert_carried(acc, from, &mut out).unwrap();
                            assert_eq!((out, carry), carried_band(&c, from, l), "{what}: invert_carried");
                        }
                    }
                }
            }
            // Cyclic plans: every digit shift, every `rho` and both signs, on one square and one product;
            // past 12 limbs, on twist runs of 16 points (blocks of 2 and 3 runs), every `rho` at 16
            // digits apart and three at the others. Debug builds take three `rho` and one sign each.
            let rhos = |rho: &u64, sign: Sign| RELEASE || ([0, 1, 15].contains(rho) && (sign == Sign::Plus) == rho.is_multiple_of(2));
            for m in if RELEASE { &[1, 2, 3, 5, 6, 9, 12, 32, 96][..] } else { &[1, 2, 3, 5, 6, 9, 12, 32][..] } {
                let m = *m;
                let plan = checked_plan(m, true, &if m < 32 { t } else { t.with_twist_run(16) });
                let n = 2 * plan.transform_len();
                let (a, b) = (operand(&mut rng, m, 3), operand(&mut rng, m, 3));
                for (d, rho, sign) in (0..n as u64).flat_map(|d| (0..16).flat_map(move |rho| [(d, rho, Sign::Plus), (d, rho, Sign::Minus)])) {
                    if !rhos(&rho, sign) || m >= 32 && d % 16 != 0 && ![0, 9, 15].contains(&rho) {
                        continue;
                    }
                    let (sh1, sh2) = (16 * d + rho, 16 * (n as u64 - d) + 3 * d + rng.gen_range(0..16));
                    let terms = [(&a[..], &a[..], sh1, sign), (&a[..], &b[..], sh2, Sign::Plus)];
                    let mut c = vec![0i128; n];
                    shifted_coefficients(&terms, &mut c, true);
                    let mut store = vec![0u64; 3 * plan.spectrum_len()];
                    let mut parts = store.chunks_exact_mut(plan.spectrum_len());
                    let mut acc = plan.zeroed(parts.next().unwrap());
                    let (x, y) = (plan.forward(&a, parts.next().unwrap()), plan.forward(&b, parts.next().unwrap()));
                    acc.mul_add_shifted(&x, &x, sh1, sign);
                    acc.mul_add_shifted(&x, &y, sh2, Sign::Plus);
                    let (mut lo, mut mid, mut hi) = (vec![0; m], vec![0; m], vec![0; m]);
                    plan.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
                    assert_eq!((lo, mid, hi), band_columns(&c, 0, m), "{name}: m {m}, d {d}, rho {rho}, {sign:?}");
                }
            }
        }
        cap_lanes(usize::MAX);
    }

    // Every legal band of small plans, linear and cyclic, through both inversions: a sum of a
    // product, a shifted square and a shifted, negated product against the exact digit oracle.
    #[test]
    fn test_every_band_at_small_sizes() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(67);
        let sizes = (1..=12usize).map(|len| (len, false)).chain([1, 2, 3, 5, 6, 9, 12].map(|m| (m, true)));
        for (len, cyclic) in sizes {
            let kind = if len % 2 == 0 { 0 } else { 3 };
            let la = if cyclic { len } else { len.div_ceil(2) };
            let (a, b) = (operand(&mut rng, la, kind), operand(&mut rng, len + 1 - la.min(len), kind));
            let b = if cyclic { operand(&mut rng, len, kind) } else { b };
            let sq = if cyclic { 64 * len as u64 + 16 * rng.gen_range(0..len as u64) + 1 } else { 64 * (len + 1 - 2 * la) as u64 };
            let ab = if cyclic { rng.gen_range(0..128 * len as u64) & !12 } else { 0 };
            let terms = [(&a[..], &b[..], 0, Sign::Plus), (&a[..], &a[..], sq & !14, Sign::Plus), (&b[..], &a[..], ab, Sign::Minus)];
            let weight = 3 * SpectrumPlan::term_weight(len, len);
            let plan = if cyclic { SpectrumPlan::cyclic(len, weight, &t) } else { SpectrumPlan::new(len, weight, &t) }.unwrap();
            let mut c = vec![0i128; if cyclic { 2 * plan.transform_len() } else { 4 * (len + 2) }];
            shifted_coefficients(&terms, &mut c, cyclic);
            fn sum<'a>(plan: &'a SpectrumPlan<'a>, store: &'a mut [u64], a: &[u64], b: &[u64], terms: &[(&[u64], &[u64], u64, Sign)]) -> Spectrum<'a> {
                let mut parts = store.chunks_exact_mut(plan.spectrum_len());
                let mut acc = plan.zeroed(parts.next().unwrap());
                let (x, y) = (plan.forward(a, parts.next().unwrap()), plan.forward(b, parts.next().unwrap()));
                for (j, &(_, _, shift, sign)) in terms.iter().enumerate() {
                    let (p, q) = [(&x, &y), (&x, &x), (&y, &x)][j];
                    acc.mul_add_shifted(p, q, shift, sign);
                }
                acc
            }
            let mut store = vec![0u64; 3 * plan.spectrum_len()];
            let most = if cyclic { len } else { len + 1 };
            for from in 0..most {
                for l in 1..=most - from {
                    let what = format!("{len} limbs (cyclic {cyclic}), band {from} + {l}");
                    let mut out = vec![0u64; l];
                    let carry = plan.invert_carried(sum(&plan, &mut store, &a, &b, &terms), from, &mut out).unwrap();
                    assert_eq!((out, carry), carried_band(&c, from, l), "{what}: invert_carried");
                    if from + l <= len {
                        let (mut lo, mut mid, mut hi) = (vec![1; l], vec![2; l], vec![3; l]);
                        plan.invert_band(sum(&plan, &mut store, &a, &b, &terms), from, &mut lo, &mut mid, &mut hi).unwrap();
                        assert_eq!((lo, mid, hi), band_columns(&c, from, l), "{what}: invert_band");
                    }
                }
            }
        }
    }

    // `bigbits-ntt`'s doctests, ported: the same `(lo, mid, hi)`.
    #[test]
    fn test_ntt_doctests_give_the_same_columns() {
        let t = Tuning::default();
        // x y - 2^64 y^2, for x = 3 + 2^64 and y = 5: coefficients 15 and 5 - 25 = -20.
        let (x, y) = ([3u64, 1], [5u64]);
        let weight = SpectrumPlan::term_weight(2, 1) + SpectrumPlan::term_weight(1, 1);
        let plan = SpectrumPlan::new(3, weight, &t).unwrap();
        let mut store = vec![0u64; 3 * plan.spectrum_len()];
        let (xs, rest) = store.split_at_mut(plan.spectrum_len());
        let (ys, accs) = rest.split_at_mut(plan.spectrum_len());
        let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
        let mut sum = plan.zeroed(&mut *accs);
        sum.mul_add(&sx, &sy);
        sum.mul_add_shifted(&sy, &sy, 64, Sign::Minus);
        let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
        plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
        assert_eq!((lo, mid, hi), ([15, (-20i64) as u64], [0, u64::MAX], [0, u64::MAX]));
        // `mul_add_terms`'s, the same sum: `(lo, mid, hi)[0] = (15, 0, 0)`, `[1] = (-20, MAX, MAX)`.
        let mut sum = plan.zeroed(&mut *accs);
        sum.mul_add_terms(&[(&sx, &sy, 0, Sign::Plus), (&sy, &sy, 64, Sign::Minus)]);
        let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
        plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
        assert_eq!((lo[0], mid[0], hi[0]), (15, 0, 0));
        assert_eq!((lo[1], mid[1], hi[1]), (20u64.wrapping_neg(), u64::MAX, u64::MAX));
        // The device doctest's `x y`: limbs 15 and 5.
        let mut sum = plan.zeroed(&mut *accs);
        sum.mul_add(&sx, &sy);
        let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
        plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
        assert_eq!((lo, mid, hi), ([15, 5], [0; 2], [0; 2]));
        // The top entry holds the rest of the window, past 64 bits and signed: `(2^128 - 1)^2 =
        // 1 - 2^129 + 2^256`, whose balanced digits are `1`, `-2 B^2` and `B^3`.
        let big = [u64::MAX; 2];
        let mut store = vec![0u64; 3 * plan.spectrum_len()];
        let mut parts = store.chunks_exact_mut(plan.spectrum_len());
        let sb = plan.forward(&big, parts.next().unwrap());
        for (len, want) in [(3, ([1, 0, u64::MAX - 1], [0, 0, u64::MAX], [0, 0, 0])), (2, ([1, 0, 0], [0, u64::MAX - 1, 0], [0, u64::MAX, 0]))] {
            let mut sum = plan.zeroed(parts.next().unwrap());
            sum.mul_add(&sb, &sb);
            let (mut lo, mut mid, mut hi) = ([9u64; 3], [9u64; 3], [9u64; 3]);
            plan.invert(sum, &mut lo[..len], &mut mid[..len], &mut hi[..len]).unwrap();
            let (wlo, wmid, whi) = want;
            assert_eq!((&lo[..len], &mid[..len], &hi[..len]), (&wlo[..len], &wmid[..len], &whi[..len]), "{len} limbs");
        }
    }

    // A cyclic square shifted by any number of bits is `a^2 2^shift` modulo `B^m - 1`.
    #[test]
    fn test_shifted_cyclic_squares_fold_to_the_residue() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(61);
        for m in [1, 3, 5, 12, 27, 45, 96] {
            let guaranteed = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t).unwrap();
            let checked = checked_plan(m, true, &t);
            for i in 0..6 {
                let a = operand(&mut rng, m, if i % 2 == 0 { 3 } else { 0 });
                // Full digits on the guaranteed plan, which bounds them by their length, without a
                // `2^rho`; small digits, with any, where their norms leave room for it.
                let shift = rng.gen_range(0..2 * 64 * m as u64) & if i % 2 == 0 { !0 } else { !15 };
                let plan = if i % 2 == 0 { &checked } else { &guaranteed };
                let mut store = vec![0u64; 2 * plan.spectrum_len()];
                let (xs, accs) = store.split_at_mut(plan.spectrum_len());
                let x = plan.forward(&a, xs);
                let mut acc = plan.zeroed(accs);
                acc.mul_add_shifted(&x, &x, shift, Sign::Plus);
                let (mut lo, mut mid, mut hi) = (vec![0; m], vec![0; m], vec![0; m]);
                plan.invert(acc, &mut lo, &mut mid, &mut hi).unwrap();
                // `sum_j (lo + mid B + hi B^2) B^j`, the top entry signed: fold it modulo `B^m - 1`.
                let mut v = lo.clone();
                v.extend([0, 0, 0]);
                let negative = (hi[m - 1] as i64) < 0;
                let top = [0u64, mid[m - 1], hi[m - 1]];
                let mut with_top = v.clone();
                add_into(&mut with_top[m - 1..], &top);
                let folded = if negative {
                    // Two's complement past limb `m + 1`: add `B^(m + 2) - B^(m + 2) mod (B^m - 1)`,
                    // that is, drop the sign and subtract `B^2` (`B^(m + 2) = B^2` modulo `B^m - 1`).
                    let mut r = residue(&with_top[..m + 2], m);
                    let b2 = residue(&[0, 0, 1], m);
                    sub_mod(&mut r, &b2);
                    r
                } else {
                    residue(&with_top, m)
                };
                let mut want = residue(&schoolbook(&a, &a), m);
                for _ in 0..shift {
                    want = residue(&shl1(&want), m);
                }
                assert_eq!(folded, want, "m {m}, shift {shift}");
            }
        }
    }

    // `v << 1`, one limb longer.
    fn shl1(v: &[u64]) -> Vec<u64> {
        let mut out: Vec<u64> = v.iter().enumerate().map(|(i, &l)| (l << 1) | if i > 0 { v[i - 1] >> 63 } else { 0 }).collect();
        out.push(v[v.len() - 1] >> 63);
        out
    }

    // `r -= x` modulo `B^m - 1`, both reduced.
    fn sub_mod(r: &mut [u64], x: &[u64]) {
        let m = r.len();
        let mut neg: Vec<u64> = x.iter().map(|&l| !l).collect();
        neg.resize(m, u64::MAX);
        let mut sum = r.to_vec();
        sum.push(0);
        add_into(&mut sum, &neg);
        r.copy_from_slice(&residue(&sum, m));
    }

    // Each assert `invert_band` and `invert_carried` copy from `bigbits-ntt`, at its limit (which
    // passes) and one past it (which panics).
    fn panics(f: impl FnOnce() + std::panic::UnwindSafe) -> Option<String> {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let got = std::panic::catch_unwind(f);
        std::panic::set_hook(hook);
        got.err().map(|e| e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())
    }

    #[test]
    #[cfg_attr(not(panic = "unwind"), ignore = "it catches panics, which abort here")]
    fn test_band_asserts_at_the_limit_and_one_past() {
        let t = Tuning::default();
        // The square of `[1, 2, 3]` (9 digits), which reaches digit 17.
        let run = |len: usize, cyclic: bool, f: &dyn Fn(&SpectrumPlan<'_>, Spectrum<'_>)| {
            let plan = if cyclic { SpectrumPlan::cyclic(len, 1000, &t) } else { SpectrumPlan::new(len, 1000, &t) }.unwrap();
            let mut store = vec![0u64; plan.spectrum_len()];
            let mut x = plan.forward(&[1, 2, 3], &mut store);
            x.square();
            f(&plan, x);
        };
        let band = |len: usize, cyclic: bool, from: usize, l: [usize; 3]| {
            panics(move || {
                run(len, cyclic, &|plan, x| {
                    let (mut lo, mut mid, mut hi) = (vec![0; l[0]], vec![0; l[1]], vec![0; l[2]]);
                    let _ = plan.invert_band(x, from, &mut lo, &mut mid, &mut hi);
                })
            })
        };
        let carried = |len: usize, cyclic: bool, from: usize, l: usize| {
            panics(move || {
                run(len, cyclic, &|plan, x| {
                    let _ = plan.invert_carried(x, from, &mut vec![0; l]);
                })
            })
        };
        let says = |got: Option<String>, what: &str| assert!(got.as_deref().is_some_and(|m| m.contains(what)), "{got:?} for {what:?}");
        // Equal lengths.
        assert_eq!(band(5, false, 0, [2, 2, 2]), None);
        says(band(5, false, 0, [2, 3, 2]), "a band's limbs differ in length: 2, 3, 2");
        says(band(5, false, 0, [2, 2, 1]), "a band's limbs differ in length: 2, 2, 1");
        // `from + len <= len()` (`invert_band`), `<= len() + 1` (`invert_carried`), `<= m` (cyclic).
        assert_eq!(band(5, false, 1, [4; 3]), None);
        says(band(5, false, 1, [5; 3]), "coefficients 1 to 6 are past the plan's 5");
        assert_eq!(carried(5, false, 1, 5), None);
        says(carried(5, false, 1, 6), "limbs 1 to 7 are past the plan's 5 and its carry limb");
        assert_eq!(band(3, true, 1, [2; 3]), None);
        says(band(3, true, 1, [3; 3]), "coefficients 1 to 4 are past the plan's 3");
        assert_eq!(carried(3, true, 0, 3), None);
        says(carried(3, true, 1, 3), "limbs 1 to 4 are past the cyclic plan's 3");
        // The reach: `R <= 4 (from + len() + 1)`. The square reaches digit 17: `len() = 4` (20) holds
        // it, `len() = 3` (16) does not, from 0; from 1 it does (20).
        assert_eq!(band(4, false, 0, [1; 3]), None);
        says(band(3, false, 0, [1; 3]), "coefficients from 0 take what wraps from digit 16 on, and a term reaches digit 17");
        assert_eq!(band(3, false, 1, [1; 3]), None);
        assert_eq!(carried(4, false, 0, 5), None);
        says(carried(3, false, 0, 4), "a term reaches digit 17");
        // Cyclic plans wrap by design: no reach to check.
        assert_eq!(band(3, true, 0, [3; 3]), None);
    }

    // `RunTwists`, read by position in order and out of it (each run refilled or kept), has
    // `twist_factors_for_test`'s bits at every point: every backend, odd part and run length, shifts
    // of none, one point, the last and others, scales of both signs.
    #[test]
    fn test_run_twists_match_the_twist_table() {
        use crate::simd::{backends, cap_lanes};
        use crate::spectrum::{run_twist_test, twist_factors_for_test, RunTwists};
        use rand::seq::SliceRandom;
        let mut rng = StdRng::seed_from_u64(79);
        let bits = |c: Complex| (c.re.to_bits(), c.im.to_bits());
        for (cap, name) in backends() {
            cap_lanes(cap);
            for &odd in &FFT_ODD_PARTS {
                for twos in if RELEASE { &[1, 2, 3, 5, 7, 11][..] } else { &[1, 2, 5, 6][..] } {
                    let m = odd << twos;
                    for run in [16, 64, 256, 1024] {
                        for (d, s) in [(0, 1.0), (1, -1.0), (m - 1, 8.0), (m / 2, 2.0), (rng.gen_range(0..m), -32_768.0)] {
                            let want = twist_factors_for_test(m, d, s, run);
                            let mut slot = MaybeUninit::uninit();
                            let twists = RunTwists::init(&mut slot, m, d, s, run);
                            let mut order: Vec<usize> = (0..m).collect();
                            for pass in 0..2 {
                                for &p in &order {
                                    let got = run_twist_test(twists, p);
                                    assert_eq!(bits(got), bits(want[p]), "{name}: m {m}, run {run}, d {d}, s {s}, at {p} (pass {pass})");
                                }
                                order.shuffle(&mut rng);
                            }
                        }
                    }
                }
            }
        }
        cap_lanes(usize::MAX);
    }

    // `RunTwists::at` and `product::recombine_runs` keep a piece inside one run, so inside the twists'
    // buffer, only for a power-of-two run: any other is refused where the twists are built.
    #[test]
    #[should_panic(expected = "a twist run of 24 points")]
    fn test_run_twists_refuse_a_run_not_a_power_of_two() {
        use crate::spectrum::RunTwists;
        let mut slot = MaybeUninit::uninit();
        RunTwists::init(&mut slot, 64, 1, 1.0, 24);
    }

    // A shift that twists nothing (one digit, or a scale alone) does not reserve the twists' 38 KiB
    // of stack: it runs on a thread of 16 KiB. Release builds only, whose frames are the ones that
    // matter (an unoptimized build needs far more stack elsewhere); WebAssembly has no threads.
    #[test]
    #[cfg(all(not(debug_assertions), not(target_family = "wasm")))]
    fn test_untwisted_shifts_run_on_a_small_stack() {
        let plan = SpectrumPlan::new(8, 4 * SpectrumPlan::term_weight(2, 2), &Tuning::default()).unwrap();
        let mut store = vec![0u64; 3 * plan.spectrum_len()];
        let mut parts = store.chunks_exact_mut(plan.spectrum_len());
        let (x, y) = (plan.forward(&[3, 1], parts.next().unwrap()), plan.forward(&[5, 9], parts.next().unwrap()));
        let mut sum = plan.zeroed(parts.next().unwrap());
        std::thread::scope(|scope| {
            let small = std::thread::Builder::new().stack_size(16 << 10);
            let worker = small.spawn_scoped(scope, || {
                sum.mul_add_shifted(&x, &y, 16, Sign::Minus);
                sum.mul_add_shifted(&x, &y, 0, Sign::Minus);
            });
            worker.expect("a thread").join().expect("an untwisted shift on a small stack");
        });
        // -(2^16 + 1) x y, x y = 15 + 32 B + 9 B^2: the negation of 983,055 + 2,097,184 B + 589,833 B^2.
        let mut out = [0u64; 4];
        assert_eq!(plan.invert_carried(sum, 0, &mut out), Ok(-1));
        assert_eq!(out, [983_055u64.wrapping_neg(), !2_097_184, !589_833, u64::MAX]);
    }

    // What a spectrum's terms have made of it, its bound included (its points unless refused).
    #[allow(clippy::type_complexity)]
    fn state(s: &Spectrum<'_>) -> (Option<Vec<(u64, u64)>>, u8, usize, u128, u128, bool, (usize, usize, u128)) {
        let points = (s.deg == 2 && !s.refused()).then(|| s.points.iter().map(|c| (c.re.to_bits(), c.im.to_bits())).collect());
        (points, s.deg, s.reach, s.s, s.pi, s.prior, s.heavy)
    }

    // `mul_add_terms` is the `mul_add_shifted`s in turn, bit for bit and bound for bound, for 1 to 32
    // terms (squares, every shift and sign among them), on linear and cyclic plans, guaranteed (full
    // digits, small `rho`) or checked (small digits, every `rho`); its sum is the exact oracle's.
    #[test]
    fn test_mul_add_terms_is_sequential() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(83);
        for count in 1..=32usize {
            let (cyclic, checked) = (count % 3 == 0, count % 2 == 0);
            let len = if cyclic { SpectrumPlan::cyclic_len(rng.gen_range(1..40)).unwrap() } else { rng.gen_range(2..40) };
            let plan = if checked {
                checked_plan(len, cyclic, &t.with_twist_run(16))
            } else {
                let w = 8 * count as u64 * SpectrumPlan::term_weight(len, len);
                if cyclic { SpectrumPlan::cyclic(len, w, &t) } else { SpectrumPlan::new(len, w, &t) }.unwrap()
            };
            let ops: Vec<(Vec<u64>, Vec<u64>, u64, Sign)> = (0..count)
                .map(|j| {
                    let (la, lb) = if cyclic {
                        (rng.gen_range(1..=len), rng.gen_range(1..=len))
                    } else {
                        let la = rng.gen_range(1..=len.div_ceil(2));
                        (la, if j % 4 == 1 { la } else { rng.gen_range(1..=len + 1 - la) })
                    };
                    let room = if cyclic { 128 * len as u64 } else { 64 * (len + 1 - la - lb.max(if j % 4 == 1 { la } else { 0 })) as u64 };
                    let shift = rng.gen_range(0..=room) & if checked { !0 } else { !12 };
                    let sign = if rng.gen() { Sign::Plus } else { Sign::Minus };
                    let kind = if checked { 3 } else { j % 3 };
                    (operand(&mut rng, la, kind), operand(&mut rng, lb, kind), shift, sign)
                })
                .collect();
            let mut store = vec![0u64; (2 * count + 2) * plan.spectrum_len()];
            let mut parts = store.chunks_exact_mut(plan.spectrum_len());
            let (mut one, mut all) = (plan.zeroed(parts.next().unwrap()), plan.zeroed(parts.next().unwrap()));
            let spectra: Vec<(Spectrum<'_>, Spectrum<'_>)> =
                ops.iter().map(|(x, y, _, _)| (plan.forward(x, parts.next().unwrap()), plan.forward(y, parts.next().unwrap()))).collect();
            let terms: Vec<(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)> = spectra
                .iter()
                .zip(&ops)
                .enumerate()
                .map(|(j, ((x, y), &(_, _, shift, sign)))| (x, if j % 4 == 1 { x } else { y }, shift, sign))
                .collect();
            for &(x, y, shift, sign) in &terms {
                one.mul_add_shifted(x, y, shift, sign);
            }
            all.mul_add_terms(&terms);
            let what = format!("{count} terms on {len} limbs (cyclic {cyclic}, checked {checked})");
            assert!(state(&one) == state(&all), "{what}: mul_add_terms differs from its terms in turn");
            assert_eq!(one.error_bound().to_bits(), all.error_bound().to_bits());
            let digits: Vec<(&[u64], &[u64], u64, Sign)> = ops
                .iter()
                .enumerate()
                .map(|(j, (x, y, sh, sg))| (&x[..], if j % 4 == 1 { &x[..] } else { &y[..] }, *sh, *sg))
                .collect();
            let mut c = vec![0i128; if cyclic { 2 * plan.transform_len() } else { 4 * (len + 2) }];
            shifted_coefficients(&digits, &mut c, cyclic);
            let l = if cyclic { len } else { len + 1 };
            let (mut a, mut b) = (vec![0u64; l], vec![0u64; l]);
            let (got_one, got_all) = (plan.invert_carried(one, 0, &mut a), plan.invert_carried(all, 0, &mut b));
            assert_eq!(got_one.clone().map(|carry| (a.clone(), carry)), got_all.map(|carry| (b, carry)), "{what}");
            if let Ok(carry) = got_one {
                assert_eq!((a, carry), carried_band(&c, 0, l), "{what}: the oracle");
            } else {
                assert!(!checked, "{what}: a checked plan's small digits unproven");
            }
        }
    }

    // `v 2^bits` modulo `B^m - 1` (`m = v.len()`, `v` reduced): a rotation of its bits.
    fn rotl(v: &[u64], bits: u64) -> Vec<u64> {
        let m = v.len();
        let (q, r) = ((bits / 64) as usize % m, (bits % 64) as u32);
        let mut out = vec![0u64; m];
        for (i, &l) in v.iter().enumerate() {
            out[(i + q) % m] |= l << r;
            if r != 0 {
                out[(i + q + 1) % m] |= l >> (64 - r);
            }
        }
        out
    }

    // On a guaranteed plan, which bounds operands by their lengths, a shifted term's `2^rho` weighs
    // on its bound: full digits shifted by whole digits are exact, by `rho = 15` refused before any
    // transform. At the guarantee's edge (`m = 4096`) and in the checked range (`m = 14,336`), squares
    // shifted by whole digits, twisted or odd, have bounds `K` of their kernels' constants larger than
    // the unshifted one's, and every one proven is the residue's.
    #[test]
    fn test_shifted_terms_on_guaranteed_plans() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(89);
        let m = 12;
        let plan = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t).unwrap();
        assert!(plan.guaranteed());
        let a = vec![HIGH; m];
        let square = residue(&schoolbook(&a, &a), m);
        let mut store = vec![0u64; 2 * plan.spectrum_len()];
        for (shift, ok) in [(16 * 5, true), (16 * 5 + 1, true), (16 * 5 + 15, false)] {
            let (xs, accs) = store.split_at_mut(plan.spectrum_len());
            let x = plan.forward(&a, xs);
            let mut acc = plan.zeroed(accs);
            acc.mul_add_shifted(&x, &x, shift, Sign::Plus);
            assert_eq!(acc.error_bound().is_finite(), ok, "shift {shift}");
            let mut out = vec![u64::MAX; m];
            match plan.invert_carried(acc, 0, &mut out) {
                Ok(carry) => assert!(ok && fold_carried(out, carry) == rotl(&square, shift), "shift {shift}"),
                Err(e) => {
                    assert!(!ok && e == FftError::Unproven { len_a: m, len_b: m }, "shift {shift}: {e:?}");
                    assert!(out.iter().all(|&w| w == u64::MAX), "an early refusal wrote the band");
                }
            }
        }
        for m in if RELEASE { &[4096, 14_336][..] } else { &[4096][..] } {
            let m = *m;
            let plan = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t).unwrap();
            assert_eq!(plan.guaranteed(), m == 4096);
            let a = random_limbs(&mut rng, m);
            let square = residue(&schoolbook(&a, &a), m);
            let mut store = vec![0u64; 2 * plan.spectrum_len()];
            let mut plain = 0.0;
            let mut proven = 0;
            for (digits, k) in [(0u64, plan.k), (14, plan.k_even), (1, plan.k_odd), (4 * m as u64 - 1, plan.k_odd), (2 * m as u64 + 6, plan.k_even)] {
                let (xs, accs) = store.split_at_mut(plan.spectrum_len());
                let x = plan.forward(&a, xs);
                let mut acc = plan.zeroed(accs);
                acc.mul_add_shifted(&x, &x, 16 * digits, Sign::Plus);
                let bound = acc.error_bound();
                if digits == 0 {
                    plain = bound;
                } else {
                    let want = plain * k as f64 / plan.k as f64;
                    assert!(bound > plain && (bound - want).abs() < 1e-9 * want, "m {m}, {digits} digits: {bound} for {want}");
                }
                assert!(bound < 1.0, "m {m}, {digits} digits: {bound}");
                let mut out = vec![0u64; m];
                match plan.invert_carried(acc, 0, &mut out) {
                    Ok(carry) => {
                        assert_eq!(fold_carried(out, carry), rotl(&square, 16 * digits), "m {m}, {digits} digits");
                        proven += 1;
                    }
                    Err(e) => assert!(bound >= 0.5 && e == FftError::Unproven { len_a: m, len_b: m }, "m {m}, {digits} digits: {e:?}"),
                }
            }
            assert!(proven >= 1, "m {m}: nothing proven");
        }
    }

    // The digit coefficients `c_D` of `sum_j sign_j 2^shift_j x_j y_j` for `D` in `lo..hi` (linear), at
    // their places (zero below `lo`): a windowed convolution, each inner sum exact in `i64`.
    fn window_coefficients(terms: &[(&[u64], &[u64], u64, Sign)], lo: usize, hi: usize) -> Vec<i128> {
        let mut c = vec![0i128; hi];
        for &(x, y, shift, sign) in terms {
            let (dx, dy) = (balanced_digits(x), balanced_digits(y));
            let (d, rho) = (usize::try_from(shift / 16).unwrap(), shift % 16);
            let k = if sign == Sign::Plus { 1i128 << rho } else { -(1i128 << rho) };
            for (at, slot) in c.iter_mut().enumerate().skip(lo) {
                let Some(at) = at.checked_sub(d) else { continue };
                let first = at.saturating_sub(dy.len() - 1);
                let sum: i64 = dx.iter().enumerate().take(at + 1).skip(first).map(|(i, &a)| a * dy[at - i]).sum();
                *slot += k * sum as i128;
            }
        }
        c
    }

    // The reach the plans pin at compile time (`middle_tier`, `cyclic_square_tier`) is the reach of
    // every length below it, and the plans made say so: middle products guaranteed for every `s` to
    // 2,990 and checked to 10,642, squares modulo `B^m - 1` guaranteed to 4,096 and checked to 14,336.
    #[test]
    fn test_reach_is_monotone_up_to_its_pins() {
        let t = Tuning::default();
        let step = if RELEASE { 1 } else { 37 };
        let mut lens: Vec<usize> = (1..=10_643).step_by(step).collect();
        lens.extend([2989, 2990, 2991, 2992, 10_641, 10_642, 10_643]);
        for s in lens {
            let want = match s {
                ..=2990 => Some(true),
                2991..=10_642 => Some(false),
                _ => None,
            };
            assert_eq!(middle_tier(s), want, "middle product s = {s}");
            let terms = SpectrumPlan::term_weight(2 * s - 1, s);
            let plan = SpectrumPlan::new(2 * s, terms, &t);
            assert_eq!(plan.as_ref().ok().map(SpectrumPlan::guaranteed), want, "middle product s = {s}: the plan");
            if let Ok(plan) = plan {
                // `fft_mid_size(s)`: Product's size for `3 s` limbs or a guaranteed one within the lines.
                assert!(plan.transform_len() >= 2 * (2 * s + 1), "s = {s}");
            }
        }
        let mut m = 1;
        while m <= 20_000 {
            let want = match m {
                ..=4096 => Some(true),
                4097..=14_336 => Some(false),
                _ => None,
            };
            assert_eq!(cyclic_square_tier(m), want, "cyclic square m = {m}");
            let plan = SpectrumPlan::cyclic(m, SpectrumPlan::term_weight(m, m), &t);
            assert_eq!(plan.ok().map(|p| p.guaranteed()), want, "cyclic square m = {m}: the plan");
            m = SpectrumPlan::cyclic_len(m + 1).unwrap();
        }
    }

    // Middle products `long[2 s - 1] x short[s]` (`invert_carried` from `s - 1`, `s + 2` limbs) at the
    // frontiers: the largest digits at the guarantee's edge `s = 2,990` are `Ok` and exact; at the
    // checked edge `s = 10,642` they are refused before any backward transform (the counter does not
    // move, `out` is untouched), while random digits there are `Ok` and exact.
    #[test]
    fn test_middle_products_at_the_frontiers() {
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(101);
        let frontiers: &[(usize, bool)] = if RELEASE { &[(2990, true), (10_642, false)] } else { &[(2990, true)] };
        for &(s, guaranteed) in frontiers {
            let plan = SpectrumPlan::new(2 * s, SpectrumPlan::term_weight(2 * s - 1, s), &t).unwrap();
            assert_eq!(plan.guaranteed(), guaranteed, "s = {s}");
            let mut store = vec![0u64; 2 * plan.spectrum_len()];
            let kinds: &[(usize, usize)] = if guaranteed { &[(1, 1), (2, 1), (0, 0)] } else { &[(1, 1), (2, 2), (0, 0)] };
            for &(kl, ks) in kinds {
                let (long, short) = (operand(&mut rng, 2 * s - 1, kl), operand(&mut rng, s, ks));
                let (xs, ys) = store.split_at_mut(plan.spectrum_len());
                let mut x = plan.forward(&long, xs);
                x.mul_assign(&plan.forward(&short, ys));
                let worst = kl > 0;
                let mut out = vec![u64::MAX; s + 2];
                let before = BACKWARDS.with(|c| c.get());
                let got = plan.invert_carried(x, s - 1, &mut out);
                let ran = BACKWARDS.with(|c| c.get()) - before;
                let what = format!("s = {s}, kinds ({kl}, {ks})");
                if !guaranteed && worst {
                    assert_eq!(got, Err(FftError::Unproven { len_a: 2 * s - 1, len_b: s }), "{what}");
                    assert_eq!(ran, 0, "{what}: refused after a backward transform");
                    assert!(out.iter().all(|&w| w == u64::MAX), "{what}: an early refusal wrote the band");
                    continue;
                }
                assert_eq!(ran, 1, "{what}");
                let c = window_coefficients(&[(&long, &short, 0, Sign::Plus)], 4 * (s - 1), 4 * (2 * s + 1));
                assert_eq!(got.map(|carry| (out, carry)), Ok(carried_band(&c, s - 1, s + 2)), "{what}");
            }
        }
    }

    // What a spectrum would invert to, before rounding: its digit coefficients after the backward
    // transform and the `1 / 4m` scale (`invert`'s own, without rounding them), from digit `lo` to `hi`.
    fn raw_digits(plan: &SpectrumPlan<'_>, s: Spectrum<'_>, lo: usize, hi: usize) -> Vec<f64> {
        let (points, ..) = plan.backward(s, 1, par::effective_threads(&plan.tuning)).unwrap().unwrap();
        let scale = 4.0 * points.len() as f64;
        (lo..hi).map(|d| if d % 2 == 0 { points[d / 2].re } else { points[d / 2].im } / scale).collect()
    }

    // Every `error_bound()` covers the error the inversion would round away: sums of shifted, signed
    // terms and squares, linear and cyclic, the largest digits and random ones, guaranteed and checked
    // plans, every backend, against the exact digit coefficients.
    #[test]
    fn test_error_bound_covers_the_observed_error() {
        use crate::simd::{backends, cap_lanes};
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(103);
        let mut worst = 0.0f64;
        let sizes: &[usize] = if RELEASE { &[3, 40, 250, 1000, 2048] } else { &[3, 40, 250] };
        for (cap, name) in backends() {
            cap_lanes(cap);
            for &len in sizes {
                for (case, cyclic) in [(0, false), (1, false), (2, true), (3, true)] {
                    let len = if cyclic { SpectrumPlan::cyclic_len(len).unwrap() } else { len };
                    let kind = [0, 2, 1, 0][case];
                    let half = len.div_ceil(2);
                    let (a, b) = (operand(&mut rng, half, kind), operand(&mut rng, if cyclic { len } else { len + 1 - half }, kind));
                    let shift = if cyclic { 16 * rng.gen_range(0..4 * len as u64) } else { 16 * rng.gen_range(0..=4 * (len + 1 - 2 * half) as u64) };
                    let terms = [(&a[..], &b[..], 0, Sign::Plus), (&a[..], &a[..], shift, Sign::Minus), (&b[..], &a[..], 1, Sign::Plus)];
                    let plan = if case % 2 == 0 {
                        let w = 4 * SpectrumPlan::term_weight(len, len);
                        if cyclic { SpectrumPlan::cyclic(len, w, &t) } else { SpectrumPlan::new(len, w, &t) }.unwrap()
                    } else {
                        checked_plan(len, cyclic, &t)
                    };
                    let n = 2 * plan.transform_len();
                    let mut c = if cyclic { vec![0i128; n] } else { window_coefficients(&terms, 0, n) };
                    if cyclic {
                        shifted_coefficients(&terms, &mut c, true);
                    }
                    let mut store = vec![0u64; 3 * plan.spectrum_len()];
                    let mut parts = store.chunks_exact_mut(plan.spectrum_len());
                    let mut acc = plan.zeroed(parts.next().unwrap());
                    let (x, y) = (plan.forward(&a, parts.next().unwrap()), plan.forward(&b, parts.next().unwrap()));
                    acc.mul_add_shifted(&x, &y, 0, Sign::Plus);
                    acc.mul_add_shifted(&x, &x, shift, Sign::Minus);
                    acc.mul_add_shifted(&y, &x, 1, Sign::Plus);
                    let bound = acc.error_bound();
                    if !bound.is_finite() {
                        continue;
                    }
                    let raw = raw_digits(&plan, acc, 0, n);
                    let err = raw.iter().zip(&c).map(|(&r, &e)| (r - e as f64).abs()).fold(0.0, f64::max);
                    let what = format!("{name}: {len} limbs (case {case}, cyclic {cyclic}, shift {shift})");
                    assert!(err <= bound, "{what}: error {err:e} past the bound {bound:e}");
                    if bound > 0.0 {
                        worst = worst.max(err / bound);
                    }
                }
            }
        }
        cap_lanes(usize::MAX);
        assert!(worst > 0.0);
        println!("limb spectra: observed error at most {worst:.4} of error_bound()");
    }

    // A spectrum the bound checks (`B` in `[1/2, 1)`: here `a^2 + a^2`, `a` of 8192 random limbs)
    // perturbed at one point by more than `B`, in units of its coefficients, is never `Ok`: the
    // perturbation, of a frequency prime to the transform's, sweeps the coefficients through every
    // phase, so the measured rounding distance reaches past `1 - B`. A perturbation far below what
    // the check measures stays `Ok` and exact.
    #[test]
    fn test_perturbations_past_the_bound_are_never_ok() {
        use crate::transform::frequency;
        let t = Tuning::default();
        let mut rng = StdRng::seed_from_u64(107);
        let n = 8192;
        let plan = SpectrumPlan::new(2 * n - 1, SpectrumPlan::term_weight(n, n), &t).unwrap();
        let m = plan.transform_len();
        let a = random_limbs(&mut rng, n);
        let prod = Product::new(n, n, &t).unwrap();
        let mut square = vec![0u64; 2 * n];
        prod.sqr(&a, &mut square, &mut vec![0u64; prod.scratch_len()]).unwrap();
        let want = shl1(&square);
        let mut store = vec![0u64; 2 * plan.spectrum_len()];
        let (xs, accs) = store.split_at_mut(plan.spectrum_len());
        let x = plan.forward(&a, xs);
        let primes: Vec<usize> = (0..m).filter(|&p| gcd(frequency(m, p), m) == 1).collect();
        let (mut refused, mut kept) = (0, 0);
        for trial in 0..if RELEASE { 24 } else { 4 } {
            let mut acc = plan.zeroed(&mut *accs);
            acc.mul_add(&x, &x);
            acc.mul_add(&x, &x);
            let bound = acc.error_bound();
            assert!(matches!(acc.class(), Class::Checked(_)) && (0.5..1.0).contains(&bound), "{bound}");
            let p = primes[rng.gen_range(0..primes.len())];
            let small = trial % 4 == 3;
            let amp = if small { 1e-9 } else { bound * (1.0 + 1e-3) + rng.gen_range(0.0..8.0) * f64::from(trial % 2) };
            let phase: f64 = rng.gen_range(0.0..core::f64::consts::TAU);
            let delta = Complex::new(phase.cos(), phase.sin()) * (amp * 4.0 * m as f64);
            PERTURB.with(|h| h.set(Some((p, delta))));
            let mut out = vec![0u64; 2 * n];
            let got = plan.invert_carried(acc, 0, &mut out);
            if small {
                assert_eq!(got.map(|carry| (out, carry)), Ok((want[..2 * n].to_vec(), want[2 * n] as i64)), "trial {trial}: a negligible perturbation");
                kept += 1;
            } else {
                assert_eq!(got, Err(FftError::Unproven { len_a: n, len_b: n }), "trial {trial}: {amp} at {p} (B = {bound})");
                refused += 1;
            }
        }
        assert!(refused > 0 && kept > 0);
    }

    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }

    #[test]
    fn test_plans_and_spectra_are_send_and_sync() {
        fn both<T: Send + Sync>() {}
        both::<SpectrumPlan<'static>>();
        both::<Spectrum<'static>>();
    }
}
