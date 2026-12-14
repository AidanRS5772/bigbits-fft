//! Target presets for [`Tuning`](crate::Tuning).

use crate::Tuning;

const HAS_PREFETCH: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

const PRESET_1: Tuning = Tuning {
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
    threads: 1,
    par_pair_from: None,
    par_fft_from: None,
    par_fft_grain: 4096,
    par_chunk_from: None,
    par_linear_from: None,
};

// Target preset for `threads` threads: `0` and `1` stay strictly single-threaded (`PRESET_1`);
// `2+` enable graduated rayon parallelism (grain-based, so one tuned set scales smoothly across
// every core count). Empirically tuned via `examples/tune_threads.rs`:
//   - x86-64 / Linux: `par_fft_from = 24_576`, `par_fft_grain = 4096`, `par_pair_from = 32_768`,
//     `par_chunk_from = 6144`, `par_linear_from = 32_768`.
//   - Apple Silicon (macOS AArch64): higher single-core NEON+FCMA speed and macOS `pthread_cond`
//     wakeup latency shift small-size crossovers upward (`par_fft_from = 32_768`,
//     `par_chunk_from = 20_480`, `par_linear_from = 65_536`), keeping `m = 32,768` multi-FFT
//     `Product`/`Convolution`/`limb::Spectrum` parallel while eliminating <= 24k FFT, 6k chunk,
//     32k linear, and 16k `Bits40` verify regressions.
pub(crate) const fn preset(threads: usize) -> Tuning {
    if threads <= 1 {
        return PRESET_1;
    }
    const IS_APPLE_ARM: bool = cfg!(all(target_arch = "aarch64", target_os = "macos"));
    Tuning {
        threads,
        par_pair_from: Some(32_768),
        par_fft_from: Some(if IS_APPLE_ARM { 32_768 } else { 24_576 }),
        par_fft_grain: 4096,
        par_chunk_from: Some(if IS_APPLE_ARM { 20_480 } else { 6144 }),
        par_linear_from: Some(if IS_APPLE_ARM { 65_536 } else { 32_768 }),
        ..PRESET_1
    }
}
