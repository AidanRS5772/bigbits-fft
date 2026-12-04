//! Transform sizes (`o * 2^k` for `o` in `{1, 3, 5, 7, 9}`), `FftError`, and compile-time proved
//! linear bounds for every caller-lent buffer.

/// Supported odd parts of transform lengths: a complex transform length is one of these times a
/// power of two (radix-2 core with radix-3 up to twice, radix-5, or radix-7 outer stage).
pub const FFT_ODD_PARTS: [usize; 5] = [1, 3, 5, 7, 9];

/// Why a plan cannot be made. Every other mistake (a buffer of the wrong length, operands a plan
/// does not take, spectra of different plans) is the caller's and panics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FftError {
    /// A transform of `len` points exceeds what `usize` can address.
    TooLarge { len: usize },
    /// A cyclic convolution of `n` points: not a supported transform size (`o * 2^k` with `o` in
    /// `{1, 3, 5, 7, 9}`; [`Convolution::cyclic_len`](crate::Convolution::cyclic_len) gives the
    /// least that is).
    NotASize { n: usize },
}

impl core::fmt::Display for FftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FftError::TooLarge { len } => write!(f, "a transform of {len} points exceeds what `usize` can address"),
            FftError::NotASize { n } => write!(
                f,
                "{n} points is not a supported transform size (`o * 2^k` with `o` in {{1, 3, 5, 7, 9}}; `Convolution::cyclic_len` gives the least that is)"
            ),
        }
    }
}

impl core::error::Error for FftError {}

// A valid transform size's `(odd_part_index, twos)`, or `None`.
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

// Least `k` with `odd << k >= n` (at least 0; returns 0 for `n <= odd`).
const fn least_twos(n: usize, odd: usize) -> u32 {
    let need = n.div_ceil(odd);
    if need <= 1 {
        return 0;
    }
    usize::BITS - (need - 1).leading_zeros()
}

/// The least supported complex transform size `o * 2^k >= min` with `o` in `{1, 3, 5, 7, 9}` (1
/// when `min == 0`). `None` only on `usize` overflow.
pub const fn find_fft_size(min: usize) -> Option<usize> {
    let target = if min == 0 { 1 } else { min };
    let mut best: Option<usize> = None;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let twos = least_twos(target, odd);
        let size = match 1usize.checked_shl(twos) {
            Some(two) => odd.checked_mul(two),
            None => None,
        };
        best = match (best, size) {
            (Some(held), Some(s)) if s < held => Some(s),
            (None, s) => s,
            _ => best,
        };
        part += 1;
    }
    best
}

/// The least 16-bit digit transform size `4 * o * 2^a >= min_digits` (so its half-length packed
/// complex transform `m = N / 2 = 2 * o * 2^a` is always even). `None` only on `usize` overflow.
pub const fn find_product_digits(min_digits: usize) -> Option<usize> {
    let min_m = min_digits.div_ceil(4);
    let Some(base) = find_fft_size(if min_m == 0 { 1 } else { min_m }) else {
        return None;
    };
    base.checked_mul(4)
}

// Number of `Complex` entries in a complex transform's lent twiddle table: telescopes to `n - 1`.
pub(crate) const fn complex_table_len(n: usize) -> usize {
    n.saturating_sub(1)
}

// Number of `Complex` entries in the bit-reversed recombine root table for a `Product` whose
// packed complex transform has length `m = 2 * o * 2^a` (even).
pub(crate) const fn recombine_tw_len(m: usize) -> usize {
    let core = 1usize << m.trailing_zeros();
    if m == core {
        // Pure power of two: only the first half of each dyadic sub-block `[2^j, 2^j + 2^(j-1))`.
        core / 2
    } else {
        // Mixed radix `o * core`: whole core of bit-reversed roots.
        core
    }
}

// `u64` words of lent twiddle tables for a `Product` with digit count `digits = 2 * m`.
pub(crate) const fn product_table_words(digits: usize) -> Option<usize> {
    let m = digits / 2;
    let complex_entries = match complex_table_len(m).checked_add(recombine_tw_len(m)) {
        Some(n) => n,
        None => return None,
    };
    complex_entries.checked_mul(2)
}

// `u64` words of scratch for a `Product` with digit count `digits = 2 * m` (two buffers of `m`
// `Complex` values = `4 * m` `u64` words).
pub(crate) const fn product_scratch_words(digits: usize) -> Option<usize> {
    digits.checked_mul(2)
}

// Check cyclic transform length `n`.
pub(crate) fn check_cyclic(n: usize) -> Result<usize, FftError> {
    if size_parts(n).is_some() {
        Ok(n)
    } else {
        Err(FftError::NotASize { n })
    }
}

pub(crate) fn least_cyclic(min: usize) -> Result<usize, FftError> {
    find_fft_size(min).ok_or(FftError::TooLarge { len: min })
}

// -----------------------------------------------------------------------------
// Compile-time proved linear buffer bounds
//
// Each line is `(slope_in_L, extra)` where `L = a + b` (or `n` for cyclic, `min_len` for spectra).
// The public slopes are `2 * slope_in_L` (even), counting elements/words per limb/element of each
// of two `N`-length operands: `SLOPE * N + EXTRA` holds every plan up to `N` by `N`.
// -----------------------------------------------------------------------------

pub(crate) const COMPLEX_TABLE_LINE: (usize, usize) = (2, 0);
pub(crate) const COMPLEX_SCRATCH_LINE: (usize, usize) = (3, 0);
pub(crate) const COMPLEX_SPECTRUM_LINE: (usize, usize) = (2, 1);

pub(crate) const PRODUCT_TABLE_LINE: (usize, usize) = (7, 0);
pub(crate) const PRODUCT_SCRATCH_LINE: (usize, usize) = (10, 0);

// Verify all five linear bounds at L = 0, 1, 2 and at every size transition `size + 1` across the
// full `usize` range when the crate is compiled.
const fn check_complex_at(l: usize) -> bool {
    let Some(n) = find_fft_size(l) else {
        return true;
    };
    let n = n as u128;
    let l128 = l as u128;
    let tbl = (n - 1) <= COMPLEX_TABLE_LINE.0 as u128 * l128 + COMPLEX_TABLE_LINE.1 as u128;
    let spec = n <= COMPLEX_SPECTRUM_LINE.0 as u128 * l128 + COMPLEX_SPECTRUM_LINE.1 as u128;
    // Convolution scratch is 0 when L == 0; otherwise 2 * n (linear uses n = find_fft_size(L - 1) <= find_fft_size(L)).
    let scr = l == 0 || 2 * n <= COMPLEX_SCRATCH_LINE.0 as u128 * l128 + COMPLEX_SCRATCH_LINE.1 as u128;
    tbl && spec && scr
}

const fn check_product_at(l: usize) -> bool {
    if l < 2 {
        return true;
    }
    let Some(min_digits) = l.checked_mul(4) else {
        return true;
    };
    let Some(digits) = find_product_digits(min_digits) else {
        return true;
    };
    let Some(tw) = product_table_words(digits) else {
        return true;
    };
    let Some(sw) = product_scratch_words(digits) else {
        return true;
    };
    let l128 = l as u128;
    (tw as u128) <= PRODUCT_TABLE_LINE.0 as u128 * l128 + PRODUCT_TABLE_LINE.1 as u128
        && (sw as u128) <= PRODUCT_SCRATCH_LINE.0 as u128 * l128 + PRODUCT_SCRATCH_LINE.1 as u128
}

const _: () = {
    assert!(check_complex_at(0) && check_complex_at(1) && check_complex_at(2));
    assert!(check_product_at(0) && check_product_at(1) && check_product_at(2));
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let mut twos = 0u32;
        while twos < usize::BITS {
            if let Some(two) = 1usize.checked_shl(twos) {
                if let Some(size) = odd.checked_mul(two) {
                    assert!(check_complex_at(size), "complex bound broken at size");
                    if size < usize::MAX {
                        assert!(check_complex_at(size + 1), "complex bound broken past size");
                    }
                    // Product limb transitions occur at `size` (where `4 * size = 4 * odd * 2^twos`)
                    // and `size + 1`.
                    assert!(check_product_at(size), "product bound broken at size");
                    if size < usize::MAX {
                        assert!(check_product_at(size + 1), "product bound broken past size");
                    }
                }
            }
            twos += 1;
        }
        part += 1;
    }
};
