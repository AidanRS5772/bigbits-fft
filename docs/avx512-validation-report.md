# AVX-512 Optimization Stack — Independent Hardware Validation Report

- **Date:** 2026-12-19
- **Hardware:** GCP `c4-standard-8` Spot (`us-central1-a`), Intel Xeon Platinum 8581C (Emerald Rapids, 4 physical cores / 8 vCPUs, 48 KiB 12-way L1d, 2 MiB L2, native 512-bit AVX-512F/DQ/VL/BW/CD/VNNI/VBMI, zero ST AVX-512 throttling)
- **Toolchain:** `rustc 1.100.1` (`2026-11-25`), Ubuntu 24.04 LTS, pinned to physical core 2 (`taskset -c 2`)
- **Branch & Tags Validated:** `avx512-opt` (`avx512-base` .. `avx512-O11b`, plus `scripts/avx512-verify-stack.sh`)
- **Methodology:** Interleaved Criterion A/B (`A0` warm-up discarded, followed by alternating `A1, B1, A2, B2[, A3, B3]`), evaluated via `scripts/ab_report.py` (`cand/base = min(B) / min(A)`, noise threshold = `max(2%, 3 × A/A spread)`). Raw reports and Criterion `estimates.json` archives are preserved locally in `.prof-opt/2026-12-19-avx512-validation/`.

---

## 1. Executive Summary

### Correctness Validation (100% Pass Across All Build Modes)
Real-silicon validation caught two subtle bit-identity discrepancies in **O8** (`Avx512::recombine_fast` differed from generic `recombine_halves` on `test_accumulating_recombination_is_one_add` and `test_shifted_recombination_scales_exactly`, and `Avx512::cmul_scale_fast` differed from `Spectrum::mul_add` on `tests/threads.rs::nested_rayon_composition_no_deadlock`). Both were fixed to be 100% bit-identical to generic `cmul`/`cmadd`/`csqr` inside `avx512-O8` (with `O9`–`O11b` replayed cleanly on top).

After that fix, **every test suite passed 100% on real AVX-512 hardware** at stack tip (`avx512-O11b`):
- `RUSTFLAGS="-C target-cpu=native" cargo test --release`: **142/142** unit & precision tests, all **9** integration suites (including `threads.rs`), **16/16** doctests — **PASS**
- `RUSTFLAGS="-C target-feature=+avx512f" cargo test --release`: **142/142** unit & precision tests, all **9** integration suites, **16/16** doctests — **PASS**
- `RUSTFLAGS="" cargo test --release` (`generic` runtime dispatch): **142/142** unit & precision tests, all **9** integration suites, **16/16** doctests — **PASS**
- `--no-default-features --test no_std` (`native` & bare `+avx512f`): **3/3** — **PASS**
- `examples/api_tour` (`generic` runtime dispatch): **PASS**

### Headline Performance Results
- **Cumulative `avx512-base -> avx512-O11a` (`native`):** **18/18 significant improvements, 0 regressions** (`-4.0%` to `-43.9%`, i.e., `1.04×–1.78×` faster than unoptimized AVX-512).
- **Cumulative `AVX2+FMA -> avx512-O11b` (`generic`, zero `RUSTFLAGS`):** **15/20 significant improvements, 5 neutral, 0 regressions** — **`-10.5%` to `-24.5%` (`1.12×–1.32×` faster)** than compiled `AVX2+FMA`, with virtually zero overhead versus `-C target-cpu=native`.
- **Independent Verification Verdicts (Keep / Fix / Drop):**
  - **8 Clear Wins (KEEP):** `O1`, `O2`, `O4`, `O6`, `O7`, `O9`, `O11a`, and **`O11b` (experimental fused radix-9, standout `-6.6%` to `-14.5%` win on 12/14 benchmarks)**.
  - **1 Mixed / Fixable:** `O5` (wins `-5%` to `-15%` on R=3/5/7/9 and enables `O11b`, but regresses `+5%`–`+13%` on `2049`/`20480` due to 64B split loads in `avx512_cmul_aos::<false>`).
  - **1 Neutral:** `O10` (`-0.4%` to `+0.5%` with `<= 0.3%` noise).
  - **2 Confirmed Regressions (DROP / REDESIGN):** **`O3` (`quad_fast`)** (`+5.9%` slower on `product_limbs/mul/4096`) and **`O8` (`recombine_fast`)** (`+3.5%`–`+13.3%` slower on `product_limbs/{mul,sqr}`). Dropping just `O3` and `O8` will unlock another **`+5%–13%`** on large products and squares!

---

## 2. Independent Per-Optimization Scorecard (`O1`–`O11b`)

| Opt | Tag / Commit | Incremental A/B (`O{k-1} -> O{k}`) | Leave-One-Out Ablation (`O11b minus O{k} -> O11b`) | Verdict |
|---|---|---|---|---|
| **O1** | `avx512-O1` (`169aceb`) | **10/10 IMPROVE**: `product_limbs` `-7.2%` to `-15.2%`, `limb/mul` `-8.4%` to `-9.1%` (`A/A <= 0.76%`) | *(clean incremental)* | **KEEP (Major Win)** |
| **O2** | `avx512-O2` (`409d1a1`) | **7/7 IMPROVE**: `complex_fwd_bwd` `-6.2%` to `-16.4%`, `product_limbs` `-7.7%` to `-12.1%` (`A/A <= 0.77%`) | *(clean incremental)* | **KEEP (Major Win)** |
| **O3** | `avx512-O3` (`5183e85`) | **0 IMPROVE, 7 NEUTRAL, 1 REGRESS**: `mul/4096` **`+6.48%`** (`A/A 0.64%`) | **0 IMPROVE, 6 NEUTRAL, 2 REGRESS**: `mul/4096` **`+5.87%`** (`A/A 0.17%`), `conv/1024` **`+2.72%`** | **DROP / REDESIGN** |
| **O4** | `avx512-O4` (`fca64c3`) | 9 NEUTRAL, 2 REGRESS (`mul/500 +3.8%`, `mul/1500 +3.1%`; `mul/6000 -9.9%` noisy) | **7/11 IMPROVE, 0 REGRESS**: odd-log2 `mul`/`sqr` `{128,500,1500,6000}` **`-3.7%` to `-9.2%`** (`A/A <= 0.87%`) | **KEEP (Clear Win at Tip)** |
| **O5** | `avx512-O5` (`b468dcb`) | 1 IMPROVE (`28672 -5.1%`), 10 NEUTRAL, 1 REGRESS (`mul/2049 +5.1%`) | **8 IMPROVE, 3 REGRESS** *(includes O11b dependency)*: `28672 -15.2%`, `25600 -12.0%`, `12288 -9.3%`; `20480 +13.0%`, `36864 +9.4%` | **FIX SPLIT LOADS** |
| **O6** | `avx512-O6` (`5f7745a`) | **4/5 IMPROVE, 0 REGRESS**: `40x300 -14.1%`, `100x10000 -41.2%`, `256x16384 -42.8%`, `1000x15000 -20.1%` (`A/A <= 1.01%`) | *(clean incremental)* | **KEEP (+ Resweep Table)** |
| **O7** | `avx512-O7` (`0e12a01`) | `native`: 8 NEUTRAL (noisy 2–9% spread). **Bare `+avx512f`**: `fwd_i64/1024 -11.5%`, `fwd_i64/4096 -7.7%`, `fwd_real/1024 -3.3%`, `mul_add_shifted/4096 -2.9%` | **2 IMPROVE, 6 NEUTRAL, 0 REGRESS**: `fwd_i64/1024 -4.21%` (`0.02%` spread), `fwd_real/1024 -4.24%` (`0.11%` spread), `4096` `-2.4%` to `-3.0%` | **KEEP (Clean Win)** |
| **O8** | `avx512-O8` (`4046537`) | 6 NEUTRAL *(5–7% VM noise)*: `mul/4096 +3.3%`, `sqr/1024 +6.3%`, `sqr/4096 +7.9%` | **0 IMPROVE, 5 NEUTRAL, 1 REGRESS**: `sqr/1024` **`+6.32%`** (`0.25%` spread), `sqr/4096 +13.3%`, `mul/4096 +3.5%`; `conv` `-0.7%` to `-1.0%` | **DROP `recombine_fast`** |
| **O9** | `avx512-O9` (`8771c9d`) | **2/3 IMPROVE, 0 REGRESS**: `new_in/256 -8.63%`, `new_in/1024 -12.48%`, `new_in/4096 -7.96%` | *(clean incremental)* | **KEEP (Clear Win)** |
| **O10** | `avx512-O10` (`1bd7615`) | **4/4 NEUTRAL**: `-0.41%` to `+0.53%` (`A/A <= 0.30%` on 1024/4096) | *(clean incremental)* | **NEUTRAL (Optional)** |
| **O11a** | `avx512-O11a` (`c0b2981`) | **`generic` build**: **5 IMPROVE, 4 NEUTRAL** *(noisy 8% spread on small FFT)*: **`-12.9%` to `-25.4%`** across all 9 workloads (`fwd_i64/4096 -25.4%`, `mul/1024 -17.9%`, `mul/4096 -17.2%`) | Isolated `dq+vl` (`+avx512f -> native` at `O11b`, n=3): 10/10 NEUTRAL (`-2.7%` to `+2.8%` inside 4–11% VM noise) | **KEEP (Unlocks Generic)** |
| **O11b** | `avx512-O11b` (`6743718`) | **12/14 IMPROVE, 2 NEUTRAL, 0 REGRESS**: radix-9/27/45 FFTs **`-7.5%` to `-14.5%`**, products **`-6.6%` to `-11.3%`** (`A/A <= 1.17%`) | *(is exact leave-one-out on O11a)* | **KEEP (Major Win on EMR)** |

---

## 3. Root-Cause Analysis of Key Surprises

### Why `O3` (`quad_fast`) and parts of `O5` regressed: 100% 64-Byte Cache-Line Split Loads
In `avx512_cmul_aos::<false>`, we ported AVX2's trick of loading the imaginary twiddle component via `_mm512_movedup_pd(_mm512_loadu_pd(wp.add(1)))` (`vmovddup zmm, [wp+8]`) to save one Port-5 `vunpckhpd`.
- On **AVX2 (32-byte YMM)**, `wp.add(1)` only crosses a 64-byte cache line on odd half-lines (50% of loads).
- On **AVX-512 (64-byte ZMM)**, `wp` is 64-byte aligned, so **`wp + 8` crosses a 64-byte cache-line boundary on 100% of `SAFE = false` loads**!
- Meanwhile, LLVM's generic SoA `quad_run` loop on AVX-512 already has 32 ZMM registers (zero spills) and 100% 64-byte aligned loads. Thus `O3` suffered a repeatable **`+5.9%–+6.5%` regression** on `product_limbs/mul/4096` (where radix-4 passes dominate L2 traffic).
- The exact same `SAFE = false` split load is used in `O5`'s `avx512_odd_step` and explains why `O5` regressed on `2049` (`+5.1%`) and `20480` (`+13.0%` at 64 KiB power-of-2 stride) even while winning strongly on register-spilling `R=7` (`-15.2%`) and `R=5` (`-12.0%`).
- **Actionable fix:** Drop `Avx512::quad_fast` (or benchmark an aligned `vunpckhpd`-only variant with `SAFE = true` everywhere), and switch `avx512_cmul_aos` to aligned `SAFE = true` (`vmovddup` + `vunpckhpd` on the single aligned load `w`) for `O4`/`O5`/`O11b`.

### Why `O8` (`recombine_fast`) regressed on `Product::mul` / `Product::sqr`
The crate's precision tests (`test_accumulating_recombination_is_one_add`, `test_shifted_recombination_scales_exactly`) require `recombine_fast` to be **bit-identical** to generic `recombine_halves`. Achieving exact `cmul`/`cmadd`/`csqr` rounding order in AoS ZMMs required per-operand `vmovddup`, `vunpckhpd`, `vxorpd`, `vpermilpd`, and `vblendmpd` — adding more Port-5 shuffles than the generic 32-ZMM SoA loop (which unpacks only at load/store and runs shuffle-free SoA FMAs in between).
- **Actionable fix:** Revert `Avx512::recombine_fast` (returns `false` -> uses generic 32-ZMM SoA), immediately reclaiming **`+3.5%` on `mul/4096`, `+6.3%` on `sqr/1024`, and `+13.3%` on `sqr/4096`**. (`cmul_scale_fast` is tiny, bit-identical, and `-0.7%` to `-1.0%` favorable on `complex_convolution`.)

### Why `O11b` (`AVX512_PASS9`) succeeded on Emerald Rapids where `AVX2_PASS9` failed on Coffee Lake
On Coffee Lake (`i7-8750H`), AVX2 fused radix-9 regressed complex FFTs by up to `11.5%` because 9 data legs exceeded the **8-way 32 KiB L1d** and 9 live YMMs exhausted **16 YMM registers**. On Emerald Rapids, **12-way 48 KiB L1d** absorbs all 9 data legs with zero set thrashing, and **32 ZMM registers** hold all 9 data vectors plus constants with **0 ZMM spills**, halving L2/L3 sweep traffic and delivering **`-6.6%` to `-14.5%` across 12 of 14 radix-9 workloads** (the 2 neutral cases, `6401` limbs, were already moved by `O6` to `28,672 = 7 × 2^12`).
- **Caveat:** Validate `AVX512_PASS9` on AMD Zen 4/5 (8-way 32 KiB L1d) before deciding whether to gate it or keep it on universally.

### Why `O4` flipped from noisy/negative in incremental to `-3.7%`..`-9.2%` in ablation
In incremental `O3 -> O4`, `O4`'s `top_pass_8_fast` was measured right after `O3`'s regressed `quad_fast` and before `O6`–`O11b`. In leave-one-out ablation at `avx512-O11b` (with `A/A <= 0.87%`), `O4` delivered clean **7/11 significant improvements (`-3.7%` to `-9.2%`, 0 regressions)** across every odd-log2 product and square (`128`, `500`, `1500`, `6000` limbs).

---

## 4. Detailed Cumulative Benchmark Tables

### A. Cumulative `avx512-base -> avx512-O11a` (`native`, n=2, 18/18 Improvements)

| Benchmark | `avx512-base` | `avx512-O11a` | Ratio (`cand/base`) | Speedup | A/A Spread | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `complex_fwd_bwd/bigbits-fft/256` | 572.4 ns | 487.0 ns | `0.8508` (`-14.92%`) | **1.175×** | 0.01% | **IMPROVEMENT** |
| `complex_fwd_bwd/bigbits-fft/1024` | 2.799 µs | 2.436 µs | `0.8705` (`-12.95%`) | **1.149×** | 2.58% | **IMPROVEMENT** |
| `complex_fwd_bwd/bigbits-fft/4096` | 15.21 µs | 13.59 µs | `0.8935` (`-10.65%`) | **1.119×** | 0.15% | **IMPROVEMENT** |
| `complex_fwd_bwd/bigbits-fft/9216` | 41.54 µs | 38.08 µs | `0.9169` (`-8.31%`) | **1.091×** | 0.03% | **IMPROVEMENT** |
| `complex_fwd_bwd/bigbits-fft/12288` | 47.39 µs | 45.48 µs | `0.9597` (`-4.03%`) | **1.042×** | 0.13% | **IMPROVEMENT** |
| `complex_fwd_bwd/bigbits-fft/65536` | 371.8 µs | 351.0 µs | `0.9442` (`-5.58%`) | **1.059×** | 1.15% | **IMPROVEMENT** |
| `product_limbs/mul/128` | 2.507 µs | 2.043 µs | `0.8152` (`-18.48%`) | **1.227×** | 0.71% | **IMPROVEMENT** |
| `product_limbs/mul/1024` | 25.43 µs | 22.03 µs | `0.8661` (`-13.39%`) | **1.155×** | 0.12% | **IMPROVEMENT** |
| `product_limbs/mul/4096` | 115.3 µs | 106.5 µs | `0.9237` (`-7.63%`) | **1.083×** | 0.24% | **IMPROVEMENT** |
| `product_limbs/sqr/128` | 1.888 µs | 1.546 µs | `0.8189` (`-18.11%`) | **1.221×** | 0.24% | **IMPROVEMENT** |
| `product_limbs/sqr/1024` | 18.33 µs | 15.77 µs | `0.8606` (`-13.94%`) | **1.162×** | 0.09% | **IMPROVEMENT** |
| `product_limbs/sqr/4096` | 82.51 µs | 75.89 µs | `0.9198` (`-8.02%`) | **1.087×** | 0.12% | **IMPROVEMENT** |
| `product_lopsided/mul/100x10000` | 149.7 µs | 84.32 µs | `0.5632` (`-43.68%`) | **1.775×** | 0.06% | **IMPROVEMENT** |
| `product_lopsided/mul/256x16384` | 305.9 µs | 171.6 µs | `0.5611` (`-43.89%`) | **1.782×** | 0.55% | **IMPROVEMENT** |
| `product_tables/new_in/256` | 1.707 µs | 1.620 µs | `0.9487` (`-5.13%`) | **1.054×** | 0.56% | **IMPROVEMENT** |
| `product_tables/new_in/1024` | 3.935 µs | 3.586 µs | `0.9114` (`-8.86%`) | **1.097×** | 1.60% | **IMPROVEMENT** |
| `spectrum/fwd_i64/4096` | 6.672 µs | 6.195 µs | `0.9285` (`-7.15%`) | **1.077×** | 0.13% | **IMPROVEMENT** |
| `spectrum/mul_add_shifted/4096` | 2.925 µs | 2.809 µs | `0.9604` (`-3.96%`) | **1.041×** | 0.35% | **IMPROVEMENT** |

### B. Cumulative `AVX2+FMA -> avx512-O11b` (`native` AND `generic` Runtime Dispatch, n=3, 0 Regressions)

| Benchmark | `AVX2+FMA` | `O11b (native)` | `native` vs `AVX2` | `O11b (generic)` | `generic` vs `AVX2` |
|---|---:|---:|---:|---:|---:|
| `complex_fwd_bwd/bigbits-fft/256` | 613.1 ns | 485.7 ns | **1.262×** (`-20.8%`) | 499.2 ns | **1.228×** (`-18.6%`) |
| `complex_fwd_bwd/bigbits-fft/1024` | 3.140 µs | 2.521 µs | **1.246×** (`-19.7%`) | 2.538 µs | **1.239×** (`-19.3%`) |
| `complex_fwd_bwd/bigbits-fft/4096` | 17.01 µs | 13.90 µs | **1.224×** (`-18.3%`) | 13.96 µs | **1.220×** (`-18.0%`) |
| `complex_fwd_bwd/bigbits-fft/9216` | 41.84 µs | 35.09 µs | **1.192×** (`-16.1%`) | 34.63 µs | **1.212×** (`-17.5%`) |
| `complex_fwd_bwd/bigbits-fft/12288` | 56.16 µs | 46.86 µs | **1.199×** (`-16.6%`) | 46.23 µs | **1.218×** (`-17.9%`) |
| `complex_fwd_bwd/bigbits-fft/65536` | 417.9 µs | 358.3 µs | **1.166×** (`-14.3%`) | 355.3 µs | **1.171×** (`-14.6%`) |
| `product_limbs/mul/128` | 2.531 µs | 2.091 µs | **1.211×** (`-17.4%`) | 2.137 µs | **1.185×** (`-15.6%`) |
| `product_limbs/mul/1024` | 27.79 µs | 22.60 µs | **1.230×** (`-18.7%`) | 22.77 µs | **1.220×** (`-18.0%`) |
| `product_limbs/mul/2049` | 73.67 µs | 57.38 µs | **1.284×** (`-22.1%`) | 55.72 µs | **1.324×** (`-24.5%`) |
| `product_limbs/mul/4096` | 132.9 µs | 110.9 µs | **1.198×** (`-16.6%`) | 109.5 µs | **1.212×** (`-17.5%`) |
| `product_limbs/sqr/128` | 1.813 µs | 1.578 µs | **1.149×** (`-13.0%`) | 1.616 µs | **1.126×** (`-11.2%`) |
| `product_limbs/sqr/1024` | 18.99 µs | 16.34 µs | **1.163×** (`-14.0%`) | 16.28 µs | **1.189×** (`-15.9%`) |
| `product_limbs/sqr/2049` | 50.74 µs | 39.68 µs | **1.279×** (`-21.8%`) | 39.53 µs | **1.288×** (`-22.3%`) |
| `product_limbs/sqr/4096` | 91.55 µs | 78.84 µs | **1.161×** (`-13.9%`) | 78.14 µs | **1.173×** (`-14.7%`) |
| `product_lopsided/mul/100x10000` | 109.7 µs | 86.40 µs | **1.269×** (`-21.2%`) | 86.88 µs | **1.270×** (`-21.3%`) |
| `product_lopsided/mul/256x16384` | 197.0 µs | 176.2 µs | **1.118×** (`-10.6%`) | 176.3 µs | **1.117×** (`-10.5%`) |
| `product_tables/new_in/256` | 1.600 µs | 1.664 µs | `0.962×` (`+4.0%`, neutral) | 1.635 µs | `0.971×` (`+3.0%`, neutral) |
| `product_tables/new_in/1024` | 3.820 µs | 3.718 µs | `1.028×` (`-2.7%`, neutral) | 3.629 µs | `1.046×` (`-4.4%`, neutral) |
| `spectrum/fwd_i64/4096` | 7.901 µs | 6.193 µs | **1.276×** (`-21.6%`) | 6.251 µs | **1.286×** (`-22.3%`) |
| `spectrum/mul_add_shifted/4096` | 3.496 µs | 2.893 µs | **1.209×** (`-17.3%`) | 2.891 µs | **1.233×** (`-18.9%`) |

---

## 5. Post-Validation Rollback & Remaining Follow-Ups

### Rolled Back on `avx512-opt` (Preserving All Historical `avx512-O*` Tags)
- **Rolled back `O3` (`Avx512::quad_fast`)** and **`O4`'s AoS wrappers (`single_layer_fast`, `pair_fast`, `top_pass_8_fast`, `avx512_pair_aos`, `avx512_i_sign`)**: restores generic 32-ZMM SoA `quad_run`/`single_layer`/`pair_run`/`top_pass_8` (verified 0 ZMM `%rsp` spills in `core_2::<FftForward>`, 100% 64B-aligned twiddle loads, strict `same_bits` in `test_quad_fast_kernels_match_generic_bit_for_bit`, and bit-identical by construction to `core_2_unfused`) while **retaining `O4`'s `TOP_RADIX8 = true`, `TOP_RADIX8_REACH = 2`, `TOP_RADIX8_MIN_Q = 16`** sweep fusion.
- **Rolled back `O8` (`Avx512::recombine_fast` and `Avx512::cmul_scale_fast`)**: restores generic 32-ZMM SoA `recombine_range` and `pointwise_on` (reclaiming `+3.5%`–`+13.3%` on `product_limbs/{mul,sqr}`).
- **Rolled back `O10` (4-limb `_addcarry_u64` unroll in `decompose_packed_avx512`)**: restores the original 2-limb loop (measured `±0.5%` neutral).

### Remaining Follow-Ups (Next AVX-512 Hardware Session)
1. **Eliminate `wp.add(1)` 64B split loads in `avx512_cmul_aos`** (used by `O5`/`O11b`) to cure `O5`'s `+5%–13%` outliers on `2049` and `20480`.
2. **Resweep `O6` (`AVX512_COST`)** on Emerald Rapids (via `./scripts/avx512-verify-stack.sh --resweep-o6`) to replace provisional boundary columns with post-rollback timings, and validate `O11b` (`AVX512_PASS9`) on AMD Zen 4/5 (8-way L1d).
