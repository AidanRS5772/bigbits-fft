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
// every core count). Empirically tuned on x86-64 AVX2+FMA via `examples/tune_threads.rs`:
//   - `par_fft_grain = 4096`: sweet spot across 2t, 6t, and 12t (1.00–1.05x of best from 32K–192K).
//   - `par_fft_from = Some(24_576)`: crossover with >= 6% margin on both 6t and 12t pools (zero
//     regression at <= 16,384 points).
//   - `par_pair_from = Some(32_768)`: 2-way forward join wins cleanly (+7–16%) from 32,768 points
//     across 2t, 6t, and 12t (warm and cold pools).
//   - `par_chunk_from = Some(6144)`: band-parallel lopsided chunking wins +38–74% from ~6K total
//     chunk points across 2t–12t.
//   - `par_linear_from = Some(32_768)`: linear pre-/post-transform passes & prime verification win
//     +64–75% at 32K and up to 3.3x at 128K with zero regression on smaller transforms.
pub(crate) const fn preset(threads: usize) -> Tuning {
    if threads <= 1 {
        return PRESET_1;
    }
    Tuning {
        threads,
        par_pair_from: Some(32_768),
        par_fft_from: Some(24_576),
        par_fft_grain: 4096,
        par_chunk_from: Some(6144),
        par_linear_from: Some(32_768),
        ..PRESET_1
    }
}
