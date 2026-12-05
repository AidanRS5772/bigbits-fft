//! Target presets for [`Tuning`](crate::Tuning): `(threads, tuning)` rows.

use crate::Tuning;

const BASE: Tuning = Tuning::FLOOR
    .with_leaf_log(if cfg!(target_arch = "aarch64") { 11 } else { 10 })
    .with_line(if cfg!(target_arch = "aarch64") { 128 } else { 64 })
    .with_twist_run(256);

pub(crate) const PRESETS: &[(usize, Tuning)] = &[(
    1,
    if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
        BASE.with_prefetch_from(Some(1 << 16))
            .with_prefetch_ahead(64)
            .with_tile_ahead(8)
            .with_tile_ask_from(Some(8 << 20))
    } else {
        BASE
    },
)];
