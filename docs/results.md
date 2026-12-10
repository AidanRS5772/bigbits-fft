# Results: `docs/analysis.md` fixes

Measured on the M1 (NEON + FCMLA) with `scripts/ab-bench.sh`: A/A-calibrated, ABAB-interleaved, 3 rounds,
`--quick`; a change counts when it passes max(2%, 3 × the A/A spread). "after" is `analysis-fixes` at
`18b572f`, the tree every x86 candidate is built on. x86-64 (AVX2+FMA) numbers come from
`scripts/x86-candidates.sh` on the i7-8750H; see the last section.

## Correctness

Every merge passed `scripts/gate.sh`'s 23 steps. The steps are:
- the debug, release and precision suites; no_std; no_heap; doctests; `api_tour`;
- clippy and rustdoc `-D warnings` on every target;
- WASI tests with simd128;
- x86-64 tests under Rosetta, generic and with AVX2+FMA forced.

A final adversarial audit found no `Ok` with a wrong value. It ran about 5.5k boundary products, 13k spectrum
chains and 160k limb-spectrum cases.

## M1: original baseline `09b417d` → `18b572f`

Every benchmark both trees have, with no regressions. 74 newer benchmarks have no baseline; the spectrum and
threaded ones are covered in the next section.

| benchmark | before | after | after/before | verdict |
|---|---:|---:|---:|---|
| `complex_convolution/bigbits-fft/1024` | 9.566 µs | 5.555 µs | 0.5807 (-41.93%) | IMPROVEMENT |
| `complex_convolution/bigbits-fft/4096` | 47.04 µs | 28.63 µs | 0.6086 (-39.14%) | IMPROVEMENT |
| `complex_convolution/bigbits-fft/16384` | 218.8 µs | 136.8 µs | 0.6253 (-37.47%) | IMPROVEMENT |
| `complex_convolution/bigbits-fft/65536` | 1.015 ms | 658 µs | 0.6480 (-35.20%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/256` | 1.141 µs | 672.7 ns | 0.5895 (-41.05%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/1024` | 5.853 µs | 3.381 µs | 0.5775 (-42.25%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/4096` | 29.08 µs | 17.15 µs | 0.5896 (-41.04%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/12288` | 102.4 µs | 63.63 µs | 0.6215 (-37.85%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/20480` | 180.4 µs | 111.6 µs | 0.6186 (-38.14%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/28672` | 270.1 µs | 163.5 µs | 0.6051 (-39.49%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/36864` | 347.9 µs | 223.7 µs | 0.6430 (-35.70%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/65536` | 634 µs | 400.5 µs | 0.6317 (-36.83%) | IMPROVEMENT |
| `complex_fwd_bwd/bigbits-fft/262144` | 2.924 ms | 1.901 ms | 0.6502 (-34.98%) | IMPROVEMENT |
| `product_limbs/mul/256` | 11.22 µs | 6.572 µs | 0.5855 (-41.45%) | IMPROVEMENT |
| `product_limbs/mul/1024` | 50.3 µs | 31.72 µs | 0.6306 (-36.94%) | IMPROVEMENT |
| `product_limbs/mul/2048` | 113 µs | 69.02 µs | 0.6106 (-38.94%) | IMPROVEMENT |
| `product_limbs/mul/4096` | 233.1 µs | 150.9 µs | 0.6474 (-35.26%) | IMPROVEMENT |
| `product_limbs/mul/8192` | 524 µs | 326 µs | 0.6221 (-37.79%) | IMPROVEMENT |
| `product_limbs/mul/15809` | 1.108 ms | 735.7 µs | 0.6639 (-33.61%) | IMPROVEMENT |
| `product_limbs/sqr/256` | 7.73 µs | 4.767 µs | 0.6167 (-38.33%) | IMPROVEMENT |
| `product_limbs/sqr/1024` | 34.92 µs | 21.93 µs | 0.6279 (-37.21%) | IMPROVEMENT |
| `product_limbs/sqr/2048` | 79.33 µs | 48.9 µs | 0.6165 (-38.35%) | IMPROVEMENT |
| `product_limbs/sqr/4096` | 161.6 µs | 106.5 µs | 0.6590 (-34.10%) | IMPROVEMENT |
| `product_limbs/sqr/8192` | 363.4 µs | 227.7 µs | 0.6265 (-37.35%) | IMPROVEMENT |
| `product_limbs/sqr/15809` | 766.3 µs | 515.6 µs | 0.6728 (-32.72%) | IMPROVEMENT |
| `product_tables/new_in/256` | 2.511 µs | 2.055 µs | 0.8185 (-18.15%) | IMPROVEMENT |
| `product_tables/new_in/1024` | 5.649 µs | 4.568 µs | 0.8086 (-19.14%) | IMPROVEMENT |
| `product_tables/new_in/4096` | 20.28 µs | 15.08 µs | 0.7437 (-25.63%) | IMPROVEMENT |

## M1: spectrum and threaded products, Wave 0 `035e8a6` → `18b572f`

`035e8a6` is the end of Wave 0. It added these benchmarks with no change to library behaviour.

| benchmark | before | after | after/before | verdict |
|---|---:|---:|---:|---|
| `mt_cached_product_6t/mul/64` | 957.8 µs | 585.9 µs | 0.6117 (-38.83%) | IMPROVEMENT |
| `mt_cached_product_6t/mul/128` | 1.74 ms | 1.173 ms | 0.6742 (-32.58%) | IMPROVEMENT |
| `mt_cached_product_6t/mul/256` | 4.026 ms | 2.546 ms | 0.6324 (-36.76%) | IMPROVEMENT |
| `spectrum/e2e_i64/1024` | 4.336 µs | 2.835 µs | 0.6540 (-34.60%) | IMPROVEMENT |
| `spectrum/e2e_i64/4096` | 19.94 µs | 12.64 µs | 0.6340 (-36.60%) | IMPROVEMENT |
| `spectrum/e2e_i64/16384` | 90.39 µs | 58.92 µs | 0.6518 (-34.82%) | IMPROVEMENT |
| `spectrum/fwd_complex/1024` | 3.423 µs | 1.9 µs | 0.5549 (-44.51%) | IMPROVEMENT |
| `spectrum/fwd_complex/4096` | 14.71 µs | 9.096 µs | 0.6184 (-38.16%) | IMPROVEMENT |
| `spectrum/fwd_complex/16384` | 69.08 µs | 43.92 µs | 0.6358 (-36.42%) | IMPROVEMENT |
| `spectrum/fwd_i64/1024` | 3.239 µs | 1.729 µs | 0.5337 (-46.63%) | IMPROVEMENT |
| `spectrum/fwd_i64/4096` | 14.11 µs | 8.297 µs | 0.5880 (-41.20%) | IMPROVEMENT |
| `spectrum/fwd_i64/16384` | 67.32 µs | 42.29 µs | 0.6282 (-37.18%) | IMPROVEMENT |
| `spectrum/fwd_real/1024` | 3.244 µs | 1.733 µs | 0.5344 (-46.56%) | IMPROVEMENT |
| `spectrum/fwd_real/4096` | 14.09 µs | 8.217 µs | 0.5833 (-41.67%) | IMPROVEMENT |
| `spectrum/fwd_real/16384` | 67.13 µs | 41.71 µs | 0.6214 (-37.86%) | IMPROVEMENT |
| `spectrum/mul_add/1024` | 944.7 ns | 880.4 ns | 0.9319 (-6.81%) | IMPROVEMENT |
| `spectrum/mul_add/4096` | 3.462 µs | 3.356 µs | 0.9696 (-3.04%) | IMPROVEMENT |
| `spectrum/mul_add/16384` | 13.43 µs | 13.24 µs | 0.9860 (-1.40%) | NEUTRAL |
| `spectrum/mul_add_shifted/1024` | 2.405 µs | 2.196 µs | 0.9129 (-8.71%) | IMPROVEMENT |
| `spectrum/mul_add_shifted/4096` | 6.169 µs | 5.37 µs | 0.8705 (-12.95%) | IMPROVEMENT |
| `spectrum/mul_add_shifted/16384` | 21.12 µs | 18.08 µs | 0.8562 (-14.38%) | IMPROVEMENT |

## M1: chunked lopsided products (PERF2-M2), `4e6f3b7` → `731f6dd`

Only cached plans (`Product::new`) are chunked.

| benchmark | before | after | after/before | verdict |
|---|---:|---:|---:|---|
| `product_lopsided/mul/22x139` | 2.311 µs | 2.089 µs | 0.9039 (-9.61%) | IMPROVEMENT |
| `product_lopsided/mul/40x300` | 5.363 µs | 4.414 µs | 0.8230 (-17.70%) | IMPROVEMENT |
| `product_lopsided/mul/64x512` | 8.584 µs | 7.715 µs | 0.8988 (-10.12%) | IMPROVEMENT |
| `product_lopsided/mul/100x800` | 14.33 µs | 11.89 µs | 0.8295 (-17.05%) | IMPROVEMENT |
| `product_lopsided/mul/100x10000` | 200.5 µs | 124.4 µs | 0.6204 (-37.96%) | IMPROVEMENT |
| `product_lopsided/mul/256x2048` | 39.69 µs | 35.25 µs | 0.8882 (-11.18%) | IMPROVEMENT |
| `product_lopsided/mul/256x16384` | 393.6 µs | 246.9 µs | 0.6272 (-37.28%) | IMPROVEMENT |
| `product_lopsided/mul/1000x2000` | 52.53 µs | 52.4 µs | 0.9974 (-0.26%) | NEUTRAL |
| `product_lopsided/mul/1000x8000` | 186.1 µs | 164.6 µs | 0.8846 (-11.54%) | IMPROVEMENT |
| `product_lopsided/mul/1000x15000` | 320 µs | 283.8 µs | 0.8868 (-11.32%) | IMPROVEMENT |
| `product_lopsided/mul/2048x16384` | 408.8 µs | 409.3 µs | 1.0012 (+0.12%) | NEUTRAL |
| `product_lopsided/mul/3000x5000` | 152.7 µs | 152.7 µs | 1.0000 (-0.00%) | NEUTRAL |
| `product_lopsided/mul_alternating/22x139+40x300` | 7.689 µs | 6.609 µs | 0.8596 (-14.04%) | IMPROVEMENT |

## Units held back

- **PERF2-L1**, fusing the digit split into the first NEON pass: built and measured at `db55a40`, not merged.
  It is bit-identical and gate-clean, but gains only 1–2.6% at 1500–4096 limbs and under 1% elsewhere, for
  +29 KB of AArch64 code. Its branch is deleted, so the hash names the commit measured; the notes are in
  `docs/analysis.md` under PERF2-L1.
- **x86-only kernels** rejected by the x86 run: `x86/pass9`, `x86/sweep16`, `x86/sweep16-skew`, `x86/aos`
  and `x86/aos-recombine` (below).

P4, u9b, r1b and the AVX2+FMA cost table are merged on `master`.

## x86-64 (i7-8750H, AVX2+FMA)

Run by `scripts/x86-candidates.sh` on 2026-12-09 at `x86/run` (`1a60819`), 9 h 26 min. The CPU had turbo off
at a fixed 2.2 GHz under the performance governor, with each run pinned to core 2 (`taskset -c 2`) and the
package at about 57 °C. The method is `ab-bench.sh` with full criterion runs (not `--quick`), 3 ABAB rounds
after an A0 warm-up, and a threshold of max(2%, 3 × the A/A spread).

Every candidate passed `cargo test --release` in the generic, `target-cpu=native` and `+avx2` builds.

**Fast and slow processes.** A process can land in a fast or a slow mode. `product_limbs/sqr/4096` runs at
either 222 or 237 µs, and 1025-, 4096- and 4097-limb products switch together, whichever binary is running.
When the counted A runs all land slow and two B runs land fast, comparing minimums reports a false gain. So a
verdict below counts only if every candidate run beats (or loses to) every base run, A0 included. Six of
u9b's seven reported gains failed that check.

| candidate | base | verdict | held up (every run) |
|---|---|---|---|
| r1b (`8c1eb05`, merged as `7c0bcb2`): AVX2+FMA `TOP_RADIX8` on | `18b572f` | **merged** | `limb/product_middle/4096` −3.4%, `product_limbs/{mul,sqr}/6000` −3.2%/−3.1%, `product_lopsided/mul/1000x2000` −2.6%, `product_limbs/mul/128` −2.2%; 38 neutral, no regressions |
| u9b (`63efa4d`, merged as `b785d8b`): AVX2 odd kernels, const `INV`, loads before stores | `18b572f` | **merged** (simpler code; speed neutral) | `complex_fwd_bwd/28672` −2.4%; its 1025/4096/4097-limb product gains (−4.5% to −8.6%) were the placement artifact above |
| P4 (`ca34d9b`, `7732a59`, merged as `a716adf`, `a0252b1`): data skewed half a page from tables | p4-base (`13f9184`, merged as `eea62df`) | **merged** | `product_lent/{mul,sqr}` 256–15809 −8.5% to −13.6%; `spectrum_lent/e2e_i64` −16.3%/−16.7%, `conv_linear` −13%, `fwd_i64` −10.6%/−10.8%, `conv_cyclic` −3.6%. Cost: cached products from about 8K limbs +2.1–2.4% (`product_limbs/{mul,sqr}/15809`, `product_lopsided/mul/{1000x8000,1000x15000,3000x5000}`) |
| `debb278`: AVX2 carry chain from stores (already merged) | `34de8c6` | **kept** | 15 neutral; `product_limbs/{mul,sqr}/256` −2.2%/−2.1% within the threshold |
| `x86/pass9` (`d6d4bd3`): AVX2 fused radix-9 on | `18b572f` | rejected (`AVX2_PASS9` stays off) | products `{mul,sqr}/6401` −3.8%, `/10753` −2.4%/−2.8%; but `complex_fwd_bwd/9216` +11.5%, `/27648` +7.2% |
| `x86/sweep16` (`b355af5`): AVX2 radix-16 sweeps on | `18b572f` | rejected | 12 regressions: `complex_fwd_bwd/262144` +15.1%, `/65536` +9.0%, `complex_convolution/16384` +9.7%, products 4096–8192 +4.7–5.6%, lopsided 3000x5000/1000x15000 +5.6–5.8% |
| `x86/sweep16-skew` (`c7ec9be`): sweep rows padded a line | `x86/sweep16` | rejected | 38 neutral (padding changes nothing); against `18b572f` still 11 regressions, up to +13.2% |
| `x86/aos` (`087da45`): AVX2+FMA `Convolution` pointwise | `18b572f` | rejected | 27 neutral (best −1.75%) |
| `x86/aos-recombine` (`c7b0564`): AVX2+FMA product recombination | `x86/aos` | rejected | `product_limbs/mul/128` +3.0%, `/256` +2.4%; other products consistently 1–2.7% slower |

The rejected candidates' branches were deleted once these results were in, so their hashes name the commits measured,
not anything still on a branch.

**Cost table.** `scripts/x86-cost.sh --generic` was re-run once the kernels were merged (at `a0252b1`), and
that table is now `AVX2_FMA_COST`. Its two sweeps agree within 0.2% (median) and 5.7% (worst), and all 35
moves were confirmed at the moved lengths: `mul` and `sqr` both 4–63% faster. The chunk model holds, with
worst optimism +7.7% against `CHUNK_MARGIN_PCT` 8%, and chunking measured 1.19–3.2× faster than whole. So it
is now on for x86-64 too. The native build's table matches within 1.1% (median) and makes the same moves but
one, so the generic build needs no separate table.
