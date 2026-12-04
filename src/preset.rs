//! Target presets for [`Tuning`](crate::Tuning).
//!
//! Each row is `(threads, tuning)`. Pass 1 is single-threaded, so each target defines its
//! one-thread preset; `Tuning::preset(threads)` matches `bigbits-ntt`'s signature so future
//! multi-threaded rows can drop in cleanly.

use crate::Tuning;

#[cfg(target_arch = "aarch64")]
pub(crate) const PRESETS: &[(usize, Tuning)] = &[(
    1,
    Tuning::FLOOR
        .with_leaf_log(11)
        .with_prefetch_from(Some(1 << 16))
        .with_prefetch_ahead(64)
        .with_line(128)
        .with_twist_run(256)
        .with_tile_ahead(8)
        .with_tile_ask_from(Some(8 << 20)),
)];

#[cfg(target_arch = "x86_64")]
pub(crate) const PRESETS: &[(usize, Tuning)] = &[(
    1,
    Tuning::FLOOR
        .with_leaf_log(10)
        .with_prefetch_from(Some(1 << 16))
        .with_prefetch_ahead(64)
        .with_line(64)
        .with_twist_run(256)
        .with_tile_ahead(8)
        .with_tile_ask_from(Some(8 << 20)),
)];

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) const PRESETS: &[(usize, Tuning)] = &[(
    1,
    Tuning::FLOOR
        .with_leaf_log(10)
        .with_prefetch_from(None)
        .with_prefetch_ahead(0)
        .with_line(64)
        .with_twist_run(256)
        .with_tile_ahead(0)
        .with_tile_ask_from(None),
)];
