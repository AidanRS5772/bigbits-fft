//! SIMD-accelerated double-precision fast Fourier transforms at two levels, mirroring `bigbits-ntt`:
//!
//! - **A product** ([`Product`]): two big integers' `u64` limbs in, their carried product's limbs
//!   out, using balanced 16-bit digits and half-length stages'-order real-FFT packing.
//! - **Limb spectra** ([`limb::SpectrumPlan`]): big integers' packed transforms kept between calls,
//!   their products and sums of products made in the spectrum, and a carried way back.
//! - **A convolution** ([`Convolution`]) and **spectra** ([`SpectrumPlan`]): linear or cyclic
//!   convolutions and reusable shifted/scaled spectral sums over [`Complex`] (`f64`) sequences.
//!
//! Each is a plan made for a shape, reporting what it cannot do ([`FftError`]) and how long every
//! buffer is; the caller lends every working buffer and passes a [`Tuning`]. Twiddle tables come
//! from a process-global cache (`new`, with the default `std` feature) or are built in memory the
//! caller lends (`new_in`): a lent plan takes nothing from the heap and works in `#![no_std]` with
//! zero external dependencies. Every buffer is bounded by compile-time proved linear constants
//! (`*_SLOPE` and `*_EXTRA`) for stack-sized callers. A buffer may start anywhere: plans start
//! their data on a 64-byte boundary, and on larger transforms `Product`'s scratch, spectra and
//! `Convolution`'s scratch half a 4 KiB page from their tables.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![cfg_attr(all(test, not(feature = "std")), allow(dead_code, unused_imports))]

mod bound;
mod convolution;
pub mod limb;
mod par;
mod preset;
mod product;
mod simd;
mod size;
mod spectrum;
mod transform;
mod twiddles;
mod verify;

#[cfg(all(test, feature = "std"))]
mod tests;

#[cfg(all(test, feature = "std"))]
mod precision_tests;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// The public API: 11 names, with `Tuning` below, and the `limb` module.
pub use convolution::Convolution;
pub use product::Product;
pub use simd::Complex;
pub use size::{FftError, Shape};
pub use spectrum::{Sign, Spectrum, SpectrumPlan, SpectrumStorage};
pub use verify::Verification;

// Not API: low-level transforms, reorderings, tables and diagnostics for benches, examples and tests.
#[doc(hidden)]
pub mod dev {
    pub use crate::convolution::{fft_convolution, fft_sqr_convolution};
    pub use crate::bound::{CostPlanner, ProductCostTable};
    #[cfg(feature = "std")]
    pub use crate::product::product_forced;
    pub use crate::product::{product_error_bound, product_raw};
    pub use crate::simd::fft_lanes;
    pub use crate::size::{find_fft_size, find_product_digits, FFT_ODD_PARTS};
    pub use crate::spectrum::{backward_error_factor, forward_error_factor};
    pub use crate::transform::{fft, fft_natural_order, fft_transform_order, transform, FftSpectrum};
    pub use crate::twiddles::{FftBackward, FftDir, FftForward, FftTwiddles, SliceFftTwiddles};
    #[cfg(feature = "std")]
    pub use crate::twiddles::{dyn_fft_table, DynFftTwiddles};
    pub use crate::verify::{verify_product_raw, verify_product_raw_tuned};
}

const fn within(v: usize, least: usize, most: usize) -> usize {
    if v < least { least } else if v > most { most } else { v }
}

const fn within_opt(v: Option<usize>, least: usize, most: usize) -> Option<usize> {
    match v {
        Some(n) => Some(within(n, least, most)),
        None => None,
    }
}

macro_rules! tuning {
    (@get usize, $v:expr) => { Some($v) };
    (@get u32, $v:expr) => { Some($v as usize) };
    (@get Option<usize>, $v:expr) => { $v };
    (@set usize, $v:expr) => { $v };
    (@set u32, $v:expr) => { $v.map(|v| v.min(u32::MAX as usize) as u32) };
    (@set Option<usize>, $v:expr) => { Some($v) };
    (@fmt Option<usize>, $v:expr, $f:expr) => {
        match $v {
            Some(usize::MAX) => $f.write_str("Some(usize::MAX)"),
            Some(v) => write!($f, "Some({v})"),
            None => $f.write_str("None"),
        }
    };
    (@fmt $t:ident, $v:expr, $f:expr) => { write!($f, "{}", $v) };
    (
        pub { $( $(#[$doc:meta])* $field:ident, $with:ident: $ty:ident $(<$arg:ident>)? = |$v:ident| $fix:expr; )* }
        crate { $( $(#[$cdoc:meta])* $cfield:ident, $cwith:ident: $cty:ident $(<$carg:ident>)? = |$cv:ident| $cfix:expr; )* }
    ) => {
        /// Speed-only tuning knobs that differ by machine. Passed to every plan constructor.
        ///
        /// [`Tuning::preset`] returns this target's preset. Each field's setter (`with_...`) clamps
        /// its value into range so every `Tuning` yields the same mathematical results.
        ///
        /// ```
        /// use bigbits_fft::Tuning;
        ///
        /// let tuning = Tuning::preset(1).with_line(256);
        /// assert_eq!(tuning.line(), 256);
        /// let tuning = tuning.with_named("line", Some(128)).unwrap();
        /// assert_eq!(tuning.named("line"), Some(Some(128)));
        /// assert!(Tuning::NAMES.contains(&"line"));
        /// assert!(Tuning::NAMES.contains(&"par_fft_from"));
        /// ```
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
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
                #[cfg(all(test, feature = "std"))]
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

        /// Prints as the Rust calls that construct it: `Tuning::preset(N)` followed by the setters
        /// of the public fields that differ from it, such as `Tuning::preset(1).with_line(256)`
        /// (an internal knob that differs follows as ` name=value`).
        impl core::fmt::Debug for Tuning {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                let base = preset::preset(self.threads);
                write!(f, "Tuning::preset({})", self.threads)?;
                $(
                    if self.$field != base.$field {
                        write!(f, ".{}(", stringify!($with))?;
                        tuning!(@fmt $ty $(<$arg>)?, self.$field, f)?;
                        f.write_str(")")?;
                    }
                )*
                $(
                    if self.$cfield != base.$cfield {
                        write!(f, " {}=", stringify!($cfield))?;
                        tuning!(@fmt $cty $(<$carg>)?, self.$cfield, f)?;
                    }
                )*
                Ok(())
            }
        }
    };
}

tuning! {
    pub {
        /// The bytes of a cache line, how far apart a spectrum's reordering into natural order asks
        /// for its runs ahead: 8 to 4,096. Only the crate's own tools reorder a spectrum; no plan
        /// reads this.
        line, with_line: usize = |v| within(v, 8, 1 << 12);
        /// Minimum transform length (complex points) from which two independent forward transforms
        /// (`Product::mul`, `Convolution::mul`) run in parallel. `None`: never.
        par_pair_from, with_par_pair_from: Option<usize> = |v| within_opt(v, 64, 1 << 30);
        /// Minimum transform length (complex points) from which a single FFT parallelizes its top
        /// stages and thread-local sub-blocks. `None`: never.
        par_fft_from, with_par_fft_from: Option<usize> = |v| within_opt(v, 256, 1 << 30);
        /// Target minimum complex points per worker thread (256 to 2^24).
        /// Drives graduated worker count `W = (n / par_fft_grain).min(budget)` (halved inside
        /// multi-FFT parallel scopes).
        par_fft_grain, with_par_fft_grain: usize = |v| within(v, 256, 1 << 24);
        /// Minimum total complex points across chunks (`num_chunks * chunk_points`) from which
        /// chunked lopsided `Product::mul` runs chunk bands in parallel. `None`: never.
        par_chunk_from, with_par_chunk_from: Option<usize> = |v| within_opt(v, 256, 1 << 30);
        /// Unified minimum normalized work units from which linear pre-/post-transform passes
        /// (`recombine`, `scale_and_accumulate`, `decompose_packed`, `verify_product`, `Spectrum`
        /// ops) run in parallel. `None`: never.
        par_linear_from, with_par_linear_from: Option<usize> = |v| within_opt(v, 256, 1 << 30);
    }
    crate {
        /// Target thread budget set by [`Tuning::preset`]; clamped at runtime to the active pool.
        threads, with_threads: usize = |v| within(v, 1, usize::MAX);
        /// The power-of-two core's depth-first cache leaf, as `log2(points)`: 4 to 30. Blocks
        /// larger than `2^leaf_log` run top radix-4 layers depth-first so each leaf stays in cache.
        /// The kernels round an odd value down to even (`(leaf_log & !1).max(4)`), so 11 runs as 10.
        leaf_log, with_leaf_log: u32 = |v| within(v as usize, 4, 30) as u32;
        /// Leg length in complex points from which outer radix-5 and radix-7 stages issue software
        /// prefetch hints. `None`: never.
        prefetch_from, with_prefetch_from: Option<usize> = |v| v;
        /// Points ahead prefetched by outer radix-5 and radix-7 stages (0 to 2^20).
        prefetch_ahead, with_prefetch_ahead: usize = |v| within(v, 0, 1 << 20);
        /// Points per run in `Spectrum::mul_add_shifted`'s stack twist table (power of two, 16 to 1,024).
        twist_run, with_twist_run: usize = |v| 1 << within(v, 16, 1024).ilog2();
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
    /// This target's preset for `threads` threads (mirrors `bigbits-ntt::Tuning::preset`).
    ///
    /// `0` and `1` return the single-threaded preset (equal to [`Tuning::default`]), which disables
    /// parallelism and never touches `rayon`. Counts of `2` and above enable graduated rayon
    /// parallelism capped at `threads` and at the caller's active rayon pool size (always `1`
    /// without the `rayon` feature or on `wasm32`).
    pub const fn preset(threads: usize) -> Tuning {
        preset::preset(threads)
    }
}
