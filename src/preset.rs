//! Target preset for [`Tuning`](crate::Tuning).

use crate::Tuning;

const HAS_PREFETCH: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

pub(crate) const PRESET: Tuning = Tuning {
    // The kernels round `leaf_log` down to even, so AArch64's 11 runs exactly as 10 (leaves of
    // 1,024 points, 16 KiB).
    leaf_log: if cfg!(target_arch = "aarch64") { 11 } else { 10 },
    prefetch_from: if HAS_PREFETCH { Some(1 << 16) } else { None },
    prefetch_ahead: if HAS_PREFETCH { 64 } else { 0 },
    line: if cfg!(target_arch = "aarch64") { 128 } else { 64 },
    twist_run: 256,
    tile_ahead: if HAS_PREFETCH { 8 } else { 0 },
    tile_ask_from: if HAS_PREFETCH { Some(8 << 20) } else { None },
};
