//! Transform sizes (`o * 2^k` for `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`), `FftError`, and compile-time proved
//! linear bounds for every caller-lent buffer.

/// Supported odd parts of transform lengths: a complex transform length is one of these times a
/// power of two (radix-2 core under up to three outer radix-3, radix-5 and radix-7 stages).
pub const FFT_ODD_PARTS: [usize; 10] = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45];

/// Why a plan cannot be made. Every other mistake (a buffer of the wrong length, operands a plan
/// does not take, spectra of different plans) is the caller's and panics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FftError {
    /// A transform of `len` points exceeds what `usize` can address.
    TooLarge { len: usize },
    /// A cyclic convolution of `n` points: not a supported transform size (`o * 2^k` with `o` in
    /// `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`; [`Convolution::cyclic_len`](crate::Convolution::cyclic_len) gives the
    /// least that is).
    NotASize { n: usize },
}

impl core::fmt::Display for FftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            FftError::TooLarge { len } => write!(f, "a transform of {len} points exceeds what `usize` can address"),
            FftError::NotASize { n } => write!(
                f,
                "{n} points is not a supported transform size (`o * 2^k` with `o` in {{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}}; `Convolution::cyclic_len` gives the least that is)"
            ),
        }
    }
}

impl core::error::Error for FftError {}

// Valid transform size's `(odd_part_index, twos)`, or `None`.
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

/// The least supported complex transform size `o * 2^k >= min` with `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}` (1
/// when `min == 0`). `None` only on `usize` overflow.
pub const fn find_fft_size(min: usize) -> Option<usize> {
    let target = if min == 0 { 1 } else { min };
    let mut best: Option<usize> = None;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let need = target.div_ceil(odd);
        let twos = if need <= 1 { 0 } else { usize::BITS - (need - 1).leading_zeros() };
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
    let Some(base) = find_fft_size(min_digits.div_ceil(4)) else {
        return None;
    };
    base.checked_mul(4)
}

// Recombine root count for packed complex length `m = 2 * o * 2^a`: `core / 2` if pow2, else `core`.
pub(crate) const fn recombine_tw_len(m: usize) -> usize {
    let core = 1usize << m.trailing_zeros();
    if m == core { core / 2 } else { core }
}

// `u64` words of lent twiddle tables for `Product` (`digits = 2 * m`).
pub(crate) const fn product_table_words(digits: usize) -> Option<usize> {
    let m = digits / 2;
    let Some(entries) = m.saturating_sub(1).checked_add(recombine_tw_len(m)) else {
        return None;
    };
    entries.checked_mul(2)
}

// Compile-time proved linear buffer bounds `(slope_in_L, extra)`.
pub(crate) const COMPLEX_TABLE_LINE: (usize, usize) = (2, 0);
pub(crate) const COMPLEX_SCRATCH_LINE: (usize, usize) = (3, 0);
pub(crate) const COMPLEX_SPECTRUM_LINE: (usize, usize) = (2, 1);

pub(crate) const PRODUCT_TABLE_LINE: (usize, usize) = (7, 0);
pub(crate) const PRODUCT_SCRATCH_LINE: (usize, usize) = (10, 0);

const fn check_bounds_at(l: usize) -> bool {
    let l128 = l as u128;
    if let Some(n) = find_fft_size(l) {
        let n = n as u128;
        let ok = (n - 1) <= COMPLEX_TABLE_LINE.0 as u128 * l128 + COMPLEX_TABLE_LINE.1 as u128
            && n <= COMPLEX_SPECTRUM_LINE.0 as u128 * l128 + COMPLEX_SPECTRUM_LINE.1 as u128
            && (l == 0 || 2 * n <= COMPLEX_SCRATCH_LINE.0 as u128 * l128 + COMPLEX_SCRATCH_LINE.1 as u128);
        if !ok {
            return false;
        }
    }
    if l >= 2 {
        if let Some(min_digits) = l.checked_mul(4) {
            if let Some(digits) = find_product_digits(min_digits) {
                if let (Some(tw), Some(sw)) = (product_table_words(digits), digits.checked_mul(2)) {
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
    assert!(check_bounds_at(0) && check_bounds_at(1) && check_bounds_at(2));
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let odd = FFT_ODD_PARTS[part];
        let mut twos = 0u32;
        while twos < usize::BITS {
            if let Some(two) = 1usize.checked_shl(twos) {
                if let Some(size) = odd.checked_mul(two) {
                    assert!(check_bounds_at(size), "bound broken at size");
                    if size < usize::MAX {
                        assert!(check_bounds_at(size + 1), "bound broken past size");
                    }
                }
            }
            twos += 1;
        }
        part += 1;
    }
};
