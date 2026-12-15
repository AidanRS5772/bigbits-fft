//! Target presets for [`Tuning`](crate::Tuning).

use crate::Tuning;

const IS_APPLE_ARM: bool = cfg!(all(target_arch = "aarch64", target_os = "macos"));
const HAS_PREFETCH: bool = cfg!(any(target_arch = "aarch64", target_arch = "x86_64"));

const PRESET_1: Tuning = Tuning {
    // Apple Silicon (M1–M4) has a 128 KiB L1d and 128-byte cache lines, so 4,096-point leaves
    // (64 KiB, half of L1d) fit cleanly and extend `TOP_RADIX8_REACH`. Generic AArch64
    // (Graviton, Ampere, Cortex-A) and x86-64 typically have 32–64 KiB L1d and 64-byte lines,
    // so 1,024-point leaves (16 KiB) and 64-byte lines stay L1-resident. (The kernels round an
    // odd `leaf_log` down to even, so 11 runs as 10.)
    leaf_log: if IS_APPLE_ARM { 12 } else { 10 },
    prefetch_from: if HAS_PREFETCH { Some(1 << 16) } else { None },
    prefetch_ahead: if HAS_PREFETCH { 64 } else { 0 },
    line: if IS_APPLE_ARM { 128 } else { 64 },
    twist_run: 256,
    tile_ahead: if HAS_PREFETCH { 8 } else { 0 },
    tile_ask_from: if HAS_PREFETCH { Some(8 << 20) } else { None },
    threads: 1,
    par_pair_from: None,
    par_fft_from: None,
    par_fft_grain: if IS_APPLE_ARM { 16_384 } else { 8_192 },
    par_chunk_from: None,
    par_linear_from: None,
};

// Target preset for `threads` threads: `0` and `1` stay strictly single-threaded (`PRESET_1`);
// `2+` enable graduated rayon parallelism (grain-based, so one tuned set scales smoothly across
// every core count). Empirically tuned via `examples/tune_threads.rs`:
//   - x86-64 / Linux (and generic non-Apple targets): `par_pair_from = 24_576`,
//     `par_fft_from = 24_576`, `par_fft_grain = 8_192`, `par_chunk_from = 6144`,
//     `par_linear_from = 32_768`. Keeping `par_pair_from` at `24_576` avoids cold-pool wakeup
//     and warm `conv_cyclic 16384` regressions at 16,384 points, while `par_fft_grain = 8_192`
//     lets standalone 32,768- and 65,536-point FFTs scale across 4–6 physical cores.
//   - Apple Silicon (macOS AArch64): higher single-core NEON+FCMA speed and macOS `pthread_cond`
//     wakeup latency shift single-FFT/chunk/linear crossovers upward (`par_fft_from = 32_768`,
//     `par_chunk_from = 20_480`, `par_linear_from = 65_536`), while outer 2-way pairing opens
//     one step earlier (`par_pair_from = 16_384`, guarded above `fast_cores()` in `par::may_pair`)
//     and `par_fft_grain = 16_384` caps standalone 32,768-point FFTs at 2 workers (halved to
//     `8_192` inside `par::enter` scopes).
pub(crate) const fn preset(threads: usize) -> Tuning {
    if threads <= 1 {
        return PRESET_1;
    }
    Tuning {
        threads,
        par_pair_from: Some(if IS_APPLE_ARM { 16_384 } else { 24_576 }),
        par_fft_from: Some(if IS_APPLE_ARM { 32_768 } else { 24_576 }),
        par_fft_grain: if IS_APPLE_ARM { 16_384 } else { 8_192 },
        par_chunk_from: Some(if IS_APPLE_ARM { 20_480 } else { 6144 }),
        par_linear_from: Some(if IS_APPLE_ARM { 65_536 } else { 32_768 }),
        ..PRESET_1
    }
}
