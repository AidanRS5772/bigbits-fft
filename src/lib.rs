//! SIMD-accelerated double-precision fast Fourier transforms at two levels, mirroring `bigbits-ntt`:
//!
//! - **A product** ([`Product`]): two big integers' `u64` limbs in, their carried product's limbs
//!   out, using balanced 16-bit digits and half-length stages'-order real-FFT packing.
//! - **A convolution** ([`Convolution`]) and **spectra** ([`SpectrumPlan`]): linear or cyclic
//!   convolutions and reusable shifted/scaled spectral sums over [`Complex`] (`f64`) sequences.
//!
//! Each is a plan made for a shape, reporting what it cannot do ([`FftError`]) and how long every
//! buffer is; the caller lends every working buffer and passes a [`Tuning`]. Twiddle tables come
//! from a process-global cache (`new`, with the default `std` feature) or are built in memory the
//! caller lends (`new_in`): a lent plan takes nothing from the heap and works in `#![no_std]` with
//! zero external dependencies. Every buffer is bounded by compile-time proved linear constants
//! (`*_SLOPE` and `*_EXTRA`) for stack-sized callers.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(all(test, not(feature = "std")), allow(dead_code, unused_imports))]

mod bound;
mod convolution;
mod preset;
mod product;
mod simd;
mod size;
mod spectrum;
mod transform;
mod twiddles;

#[cfg(all(test, feature = "std"))]
mod tests;

#[cfg(all(test, feature = "std"))]
mod precision_tests;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// The public API: 10 names, with `Tuning` below.
pub use convolution::{Convolution, Shape};
pub use product::Product;
pub use simd::Complex;
pub use size::FftError;
pub use spectrum::{Sign, Spectrum, SpectrumPlan, SpectrumStorage};

// Not API: low-level transforms, reorderings, tables and diagnostics for benches, examples and tests.
#[doc(hidden)]
pub mod dev {
    pub use crate::convolution::{fft_convolution, fft_sqr_convolution};
    pub use crate::product::{product_error_bound, product_raw};
    pub use crate::simd::fft_lanes;
    pub use crate::size::{find_fft_size, find_product_digits, FFT_ODD_PARTS};
    pub use crate::transform::{fft, fft_natural_order, fft_transform_order, transform, FftSpectrum};
    pub use crate::twiddles::{FftBackward, FftDir, FftForward, FftTwiddles, SliceFftTwiddles};
    #[cfg(feature = "std")]
    pub use crate::twiddles::{dyn_fft_table, DynFftTwiddles};
}

const fn within(v: usize, least: usize, most: usize) -> usize {
    if v < least { least } else if v > most { most } else { v }
}

macro_rules! tuning {
    (@get usize, $v:expr) => { Some($v) };
    (@get u32, $v:expr) => { Some($v as usize) };
    (@get Option<usize>, $v:expr) => { $v };
    (@set usize, $v:expr) => { $v };
    (@set u32, $v:expr) => { $v.map(|v| v.min(u32::MAX as usize) as u32) };
    (@set Option<usize>, $v:expr) => { Some($v) };
    (@fmt usize, $v:expr, $f:expr) => {
        if $v == usize::MAX { $f.write_str("usize::MAX") } else { write!($f, "{}", $v) }
    };
    (@fmt u32, $v:expr, $f:expr) => { write!($f, "{}", $v) };
    (@fmt Option<usize>, $v:expr, $f:expr) => {
        match $v {
            Some(usize::MAX) => $f.write_str("Some(usize::MAX)"),
            Some(v) => write!($f, "Some({v})"),
            None => $f.write_str("None"),
        }
    };
    (
        pub { $( $(#[$doc:meta])* $field:ident, $with:ident: $ty:ident $(<$arg:ident>)? = |$v:ident| $fix:expr; )* }
        crate { $( $(#[$cdoc:meta])* $cfield:ident, $cwith:ident: $cty:ident $(<$carg:ident>)? = |$cv:ident| $cfix:expr; )* }
    ) => {
        /// Speed-only tuning knobs that differ by machine. Passed to every plan constructor.
        ///
        /// [`Tuning::preset`] returns this target's preset. Each field's setter (`with_...`) clamps
        /// its value into range so every `Tuning` yields the same mathematical results.
        ///
        /// A threshold field that can be turned off is an `Option<usize>`: `None` means never,
        /// `Some(0)` always.
        ///
        /// ```
        /// use bigbits_fft::Tuning;
        ///
        /// let tuning = Tuning::preset(1).with_leaf_log(11).with_prefetch_from(None);
        /// assert_eq!((tuning.leaf_log(), tuning.prefetch_from()), (11, None));
        /// let tuning = tuning.with_named("line", Some(128)).unwrap();
        /// assert_eq!(tuning.named("line"), Some(Some(128)));
        /// ```
        #[derive(Clone, Copy, PartialEq, Eq)]
        pub struct Tuning {
            $(pub(crate) $field: $ty $(<$arg>)?,)*
            $(pub(crate) $cfield: $cty $(<$carg>)?,)*
        }

        impl Tuning {
            $(
                $(#[$doc])*
                #[inline]
                pub const fn $field(&self) -> $ty $(<$arg>)? {
                    self.$field
                }

                #[doc = concat!("This tuning with [`", stringify!($field), "`](Self::", stringify!($field), ") set, clamped to its valid range.")]
                #[inline]
                #[must_use]
                pub const fn $with(mut self, $v: $ty $(<$arg>)?) -> Self {
                    self.$field = $fix;
                    self
                }
            )*
            $(
                $(#[$cdoc])*
                #[inline]
                #[must_use]
                pub(crate) const fn $cwith(mut self, $cv: $cty $(<$carg>)?) -> Self {
                    self.$cfield = $cfix;
                    self
                }
            )*

            /// Public field names for [`with_named`](Self::with_named) and [`named`](Self::named).
            pub const NAMES: &'static [&'static str] = &[$(stringify!($field),)*];

            /// This tuning with the named public field set; `None` for an unknown name or when
            /// `None` is passed to a plain numeric field.
            #[must_use]
            pub fn with_named(self, name: &str, value: Option<usize>) -> Option<Self> {
                match name {
                    $(stringify!($field) => Some(self.$with(tuning!(@set $ty $(<$arg>)?, value)?)),)*
                    _ => None,
                }
            }

            /// Read a public field by name; plain numbers return `Some(Some(v))`, `None` for unknown.
            pub fn named(&self, name: &str) -> Option<Option<usize>> {
                match name {
                    $(stringify!($field) => Some(tuning!(@get $ty $(<$arg>)?, self.$field)),)*
                    _ => None,
                }
            }

            #[cfg(all(test, feature = "std"))]
            pub(crate) const ALL_NAMES: &'static [&'static str] = &[$(stringify!($field),)* $(stringify!($cfield),)*];

            #[cfg(all(test, feature = "std"))]
            pub(crate) fn with_any_named(self, name: &str, value: Option<usize>) -> Option<Self> {
                self.with_named(name, value).or_else(|| match name {
                    $(stringify!($cfield) => Some(self.$cwith(tuning!(@set $cty $(<$carg>)?, value)?)),)*
                    _ => None,
                })
            }
        }

        /// Prints as the Rust calls that construct it: its base preset followed by changed setters.
        impl core::fmt::Debug for Tuning {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                let mut from: Option<(usize, Tuning, usize)> = None;
                for &(threads, row) in preset::PRESETS {
                    if true $(&& row.$cfield == self.$cfield)* {
                        let changes = 0 $(+ (row.$field != self.$field) as usize)*;
                        if from.is_none_or(|(.., least)| changes < least) {
                            from = Some((threads, row, changes));
                        }
                    }
                }
                let (threads, base) = from.map_or((1, Tuning::preset(1)), |(threads, row, _)| (threads, row));
                write!(f, "Tuning::preset({threads})")?;
                $(
                    if self.$field != base.$field {
                        write!(f, ".{}(", stringify!($with))?;
                        tuning!(@fmt $ty $(<$arg>)?, self.$field, f)?;
                        f.write_str(")")?;
                    }
                )*
                if from.is_none() {
                    $(
                        if self.$cfield != base.$cfield {
                            write!(f, " {}=", stringify!($cfield))?;
                            tuning!(@fmt $cty $(<$carg>)?, self.$cfield, f)?;
                        }
                    )*
                }
                Ok(())
            }
        }
    };
}

tuning! {
    pub {
        /// The power-of-two core's depth-first cache leaf, as `log2(points)`: 4 to 30. Blocks
        /// larger than `2^leaf_log` run top radix-4 layers depth-first so each leaf stays in cache.
        leaf_log, with_leaf_log: u32 = |v| within(v as usize, 4, 30) as u32;
        /// Leg length in complex points from which outer radix-5 and radix-7 stages issue software
        /// prefetch hints. `None`: never.
        prefetch_from, with_prefetch_from: Option<usize> = |v| v;
        /// Points ahead prefetched by outer radix-5 and radix-7 stages (0 to 2^20).
        prefetch_ahead, with_prefetch_ahead: usize = |v| within(v, 0, 1 << 20);
        /// Cache line size in bytes for spectrum reordering prefetch (8 to 4,096).
        line, with_line: usize = |v| within(v, 8, 1 << 12);
    }
    crate {
        /// Points per run in `Spectrum::mul_add_shifted`'s stack twist table (power of two, 16 to 1,024).
        twist_run, with_twist_run: usize = |v| 1 << (usize::BITS - 1 - within(v, 16, 1024).leading_zeros());
        /// Runs ahead prefetched during tiled bit-reversal reordering (0 to 64).
        tile_ahead, with_tile_ahead: usize = |v| within(v, 0, 64);
        /// Buffer size in bytes from which tiled bit-reversal issues prefetch hints. `None`: never.
        tile_ask_from, with_tile_ask_from: Option<usize> = |v| v;
    }
}

/// The one-thread preset, [`Tuning::preset(1)`](Tuning::preset).
impl Default for Tuning {
    fn default() -> Tuning {
        Tuning::preset(1)
    }
}

impl Tuning {
    /// This target's preset for `threads` threads (mirrors `bigbits-ntt::Tuning::preset`; pass 1 is
    /// single-threaded, so all thread counts currently return the single-thread preset).
    pub const fn preset(threads: usize) -> Tuning {
        let rows = preset::PRESETS;
        let (mut best, mut at) = (rows[0].1, 1);
        while at < rows.len() {
            if rows[at].0 <= threads {
                best = rows[at].1;
            }
            at += 1;
        }
        best
    }

    pub(crate) const FLOOR: Tuning = Tuning {
        leaf_log: 4,
        prefetch_from: None,
        prefetch_ahead: 0,
        line: 8,
        twist_run: 16,
        tile_ahead: 0,
        tile_ask_from: None,
    };
}
