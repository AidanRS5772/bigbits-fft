//! Every plan refuses a size past what the crate can build with `FftError::TooLarge` (in the
//! request's own coefficients) instead of planning it and panicking later: transforms stop at
//! `2^36` points (the root oracle), at a power-of-two part below `2^32` (the table cache), and where
//! any buffer the plan asks for would pass `isize::MAX` bytes. Nothing here builds a large plan:
//! refusals come before any table is built, and the largest valid sizes are only measured.
//!
//! The 32-bit section runs under `wasm32-wasip1` (`cargo test --target wasm32-wasip1 --test
//! size_limits`); `src/tests.rs` repeats it so the gate's `--lib` WebAssembly step runs it too.

use bigbits_fft::dev::{find_fft_size, find_product_digits};
use bigbits_fft::{Convolution, FftError, Product, Shape, SpectrumPlan, Tuning};

fn refused<T>(got: Result<T, FftError>, coefficients: usize, what: &str) {
    match got {
        Ok(_) => panic!("{what}: planned, expected TooLarge {{ coefficients: {coefficients} }}"),
        Err(e) => assert_eq!(e, FftError::TooLarge { coefficients }, "{what}"),
    }
}

// Every complex entry point refuses `shape`, reporting `coefficients`.
fn shape_refused(shape: Shape, coefficients: usize) {
    let t = Tuning::default();
    #[cfg(feature = "std")]
    {
        refused(Convolution::new(shape, &t), coefficients, &format!("Convolution::new({shape:?})"));
        refused(SpectrumPlan::new(shape, &t), coefficients, &format!("SpectrumPlan::new({shape:?})"));
    }
    refused(Convolution::new_in(shape, &mut [], &t), coefficients, &format!("Convolution::new_in({shape:?})"));
    refused(SpectrumPlan::new_in(shape, &mut [], &t), coefficients, &format!("SpectrumPlan::new_in({shape:?})"));
    refused(Convolution::table_len(shape), coefficients, &format!("Convolution::table_len({shape:?})"));
    refused(SpectrumPlan::table_len(shape), coefficients, &format!("SpectrumPlan::table_len({shape:?})"));
}

fn cyclic_len_refused(min: usize) {
    refused(Convolution::cyclic_len(min), min, &format!("Convolution::cyclic_len({min})"));
    refused(SpectrumPlan::cyclic_len(min), min, &format!("SpectrumPlan::cyclic_len({min})"));
    assert_eq!(find_fft_size(min), None, "find_fft_size({min})");
}

// Every `Product` entry point refuses `len_a` by `len_b` limbs, reporting the product's limbs.
fn product_refused(len_a: usize, len_b: usize) {
    let t = Tuning::default();
    let coefficients = (len_a - 1).saturating_add(len_b);
    #[cfg(feature = "std")]
    refused(Product::new(len_a, len_b, &t), coefficients, &format!("Product::new({len_a}, {len_b})"));
    refused(Product::new_in(len_a, len_b, &mut [], &t), coefficients, &format!("Product::new_in({len_a}, {len_b})"));
    refused(Product::table_len(len_a, len_b, &t), coefficients, &format!("Product::table_len({len_a}, {len_b})"));
}

// Both plans' tables for `shape` are measured (not built).
fn shape_measured(shape: Shape) {
    assert!(Convolution::table_len(shape).is_ok(), "Convolution::table_len({shape:?})");
    assert!(SpectrumPlan::table_len(shape).is_ok(), "SpectrumPlan::table_len({shape:?})");
}

#[test]
fn linear_overflow_is_too_large() {
    shape_refused(Shape::Linear { a: usize::MAX, b: usize::MAX }, usize::MAX);
    shape_refused(Shape::Linear { a: usize::MAX, b: 2 }, usize::MAX);
    shape_refused(Shape::Linear { a: usize::MAX, b: 1 }, usize::MAX);
    shape_refused(Shape::Span { len: usize::MAX }, usize::MAX);
    cyclic_len_refused(usize::MAX);
    product_refused(usize::MAX, usize::MAX);
    product_refused(usize::MAX / 2, usize::MAX / 2);
    product_refused(1, usize::MAX / 2);
    product_refused(1, usize::MAX);
    assert_eq!(find_product_digits(usize::MAX), None);
}

#[test]
fn too_large_reads_as_coefficients() {
    let msg = FftError::TooLarge { coefficients: 12345 }.to_string();
    assert!(msg.contains("12345 coefficients"), "{msg}");
    let msg = FftError::UnprovenSpectrum { len: 7 }.to_string();
    assert!(msg.contains("non-integer") && msg.contains("non-finite"), "{msg}");
    let msg = FftError::VerificationFailed { len_a: 16_384, len_b: 16_384 }.to_string();
    assert!(msg.contains("16384") && msg.contains("NTT"), "{msg}");
}

#[cfg(target_pointer_width = "64")]
mod wide {
    use super::*;

    // The largest transform: `27 * 2^31` (`2^36` has 36 twos; `45 * 2^31` is past `2^36`).
    const LARGEST: usize = 27 << 31;

    #[test]
    fn cyclic_past_the_cache_or_oracle_is_too_large() {
        // A power-of-two part of `2^32` or more: the cache has no slot for it.
        for n in [1usize << 32, 1 << 33, 3 << 32, 9 << 33, 1 << 36, 1 << 63, 3 << 62] {
            shape_refused(Shape::Cyclic { n }, n);
        }
        // More than `2^36` points: the oracle has no roots for it.
        for n in [45usize << 31, 25 << 32, 45 << 40] {
            shape_refused(Shape::Cyclic { n }, n);
        }
        // Not a size stays `NotASize`, however large.
        assert_eq!(Convolution::table_len(Shape::Cyclic { n: 11 << 40 }), Err(FftError::NotASize { n: 11 << 40 }));
    }

    #[test]
    fn linear_past_the_largest_transform_is_too_large() {
        let past = LARGEST + 1;
        shape_refused(Shape::Span { len: past }, past);
        shape_refused(Shape::Span { len: (1 << 36) + 1 }, (1 << 36) + 1);
        shape_refused(Shape::Linear { a: 1 << 35, b: (1 << 35) + 2 }, (1 << 36) + 1);
        shape_refused(Shape::Linear { a: LARGEST, b: 2 }, past);
        cyclic_len_refused(past);
        cyclic_len_refused((1 << 36) + 1);
        assert_eq!(find_product_digits(4 * ((1 << 36) + 1)), None);
    }

    #[test]
    fn the_largest_transforms_still_plan() {
        for n in [LARGEST, 1 << 31, 45 << 30, 15 << 31, 21 << 31, 25 << 31] {
            shape_measured(Shape::Cyclic { n });
        }
        shape_measured(Shape::Span { len: LARGEST });
        shape_measured(Shape::Linear { a: LARGEST - 7, b: 8 });
        assert_eq!(Convolution::cyclic_len(LARGEST), Ok(LARGEST));
        assert_eq!(SpectrumPlan::cyclic_len(LARGEST - 1), Ok(LARGEST));
        // Past a refused power of two, the least valid size above it.
        assert_eq!(Convolution::cyclic_len(1 << 32), Ok(9 << 29));
        assert_eq!(find_fft_size((25 << 31) + 1), Some(LARGEST));
        assert_eq!(find_fft_size(1 << 36), None);
        assert_eq!(find_fft_size((1 << 32) + 1), Some(9 << 29));
        assert_eq!(Convolution::table_len(Shape::Cyclic { n: 1 << 32 }), Err(FftError::TooLarge { coefficients: 1 << 32 }));
    }

    #[test]
    fn products_past_the_largest_transform_are_too_large() {
        // `m = 2^36` packed points (and every larger one) is past the oracle or the cache.
        product_refused(1, 1 << 35);
        product_refused(1, 1 << 40);
        product_refused(1 << 20, 1 << 40);
        // Past the linear buffer lines (`15 * 2^30` limbs) is `TooLarge` too.
        product_refused(1, 15 << 30);
        // Within the transform limits, pairs past the `2^50` arithmetic ceiling (`min > 262,143`)
        // are refused with `Imprecise`, while lopsided pairs with `min <= 262,143` plan.
        let t = Tuning::default();
        assert_eq!(Product::table_len(262_144, 262_144, &t), Err(FftError::Imprecise { len_a: 262_144, len_b: 262_144 }));
        assert_eq!(Product::table_len(300_000, 1 << 20, &t), Err(FftError::Imprecise { len_a: 300_000, len_b: 1 << 20 }));
        assert!(Product::table_len(1, 1 << 30, &t).is_ok());
        assert!(Product::table_len(1, 1 << 20, &t).is_ok());
    }
}

#[cfg(target_pointer_width = "32")]
mod narrow {
    use super::*;

    // Under `isize::MAX = 2^31 - 1` bytes, at most `2^27 - 1` complex points: a convolution's
    // scratch `2 n + 4` (and a product's `4 m + 8` words) caps transforms at `15 * 2^22`.
    const LARGEST: usize = 15 << 22;

    #[test]
    fn transforms_past_isize_max_bytes_are_too_large() {
        shape_refused(Shape::Cyclic { n: 1 << 26 }, 1 << 26);
        shape_refused(Shape::Cyclic { n: 1 << 27 }, 1 << 27);
        shape_refused(Shape::Cyclic { n: 1 << 31 }, 1 << 31);
        shape_refused(Shape::Span { len: LARGEST + 1 }, LARGEST + 1);
        cyclic_len_refused(LARGEST + 1);
        shape_measured(Shape::Cyclic { n: LARGEST });
        shape_measured(Shape::Span { len: LARGEST });
        assert_eq!(Convolution::cyclic_len(LARGEST - 1), Ok(LARGEST));
    }

    #[test]
    fn products_past_isize_max_bytes_are_too_large() {
        product_refused(2, 33_554_430);
        product_refused(1, 48_286_889);
        // `m = 2 * 15 * 2^21` packed points hold up to `LARGEST / 2` limbs.
        product_refused(1, LARGEST / 2);
        assert!(Product::table_len(1, LARGEST / 2 - 1, &Tuning::default()).is_ok());
    }
}
