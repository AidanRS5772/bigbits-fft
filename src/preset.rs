//! Target preset for [`Tuning`](crate::Tuning).

use crate::Tuning;

const HAS_PREFETCH: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

pub(crate) const PRESET: Tuning = Tuning {
    // AArch64: leaves of 4,096 points (64 KiB, half an M1 P-core's L1d). On the M1 they match
    // 1,024-point leaves on even-log2 cores and are 2-3% faster on odd ones, whose fused radix-8
    // top pass (`Lanes::TOP_RADIX8_REACH`) then reaches further. (The kernels round an odd
    // `leaf_log` down to even, so the former 11 ran as 10.)
    leaf_log: if cfg!(target_arch = "aarch64") { 12 } else { 10 },
    prefetch_from: if HAS_PREFETCH { Some(1 << 16) } else { None },
    prefetch_ahead: if HAS_PREFETCH { 64 } else { 0 },
    line: if cfg!(target_arch = "aarch64") { 128 } else { 64 },
    twist_run: 256,
    tile_ahead: if HAS_PREFETCH { 8 } else { 0 },
    tile_ask_from: if HAS_PREFETCH { Some(8 << 20) } else { None },
};
