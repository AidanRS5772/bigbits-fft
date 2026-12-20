# AVX-512 Optimization Proposals (`bigbits-fft`)

> **Status (2026-12-19): proposed — pending approval.** No optimization candidates are implemented yet. Baseline commit `043f17160847` (`master`) plus the AVX-512 `quad_kernel` test fix in `src/tests.rs` & `src/transform.rs`.
>
> Raw profiling artifacts (full Criterion baselines, `perf stat` CSVs, 27 `perf record` profiles, 140 Intel disassemblies, 52 `perf annotate` dumps, 86 `llvm-mca` reports, and `cost_sweep` tables) are archived locally in the gitignored folder `.prof-opt/2026-12-19-avx512/` for offline implementation without the VM.

---

## 1. Target Hardware, Baseline Matrix & Noise Floor

### Profiling Hardware
- **Host:** GCP Compute Engine `c4-standard-8` Spot VM (`us-central1-a`, `--performance-monitoring-unit=standard`)
- **CPU:** `Intel(R) Xeon(R) Platinum 8581C CPU @ 2.30GHz` (Emerald Rapids / Golden Cove, Family 6 Model 207 Stepping 2)
- **Topology:** 1 socket, **4 physical cores** (`cpu0..3`) × 2 HT (`0/4, 1/5, 2/6, 3/7` = 8 vCPUs)
- **Caches:** 48 KiB 12-way L1d, 32 KiB 8-way L1i, 2 MiB 16-way L2 per core; 260 MiB 20-way shared L3
- **ISA:** `x86-64-v4` (`avx2`, `fma`, `bmi1/2`, `adx`, `avx512f`, `avx512dq`, `avx512cd`, `avx512bw`, `avx512vl`) + `avx512ifma/vbmi/vbmi2/vnni/fp16/bf16`
- **Toolchain:** `rustc 1.100.1` (`[profile.bench]`: `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`), `perf 7.0.14` (0%-multiplexed Emerald Rapids TopDown + 8 GP PMU counters), `llvm-mca` (LLVM 18.1.3, `-mcpu=emeraldrapids`)
- **Noise floor:** Single-threaded (`taskset -c 0`, 21 benches): median **`±0.78%`**, max **`±3.75%`** (pow2 FFTs & `product_limbs` within `±0.93%`). 4-thread parallel (`taskset -c 0-3`, 4 benches): median **`±1.81%`**, max **`±2.51%`**.

### Baseline Snapshot (`avx512f` vs Hand-Tuned `avx2`, Median Wall Time)

| Benchmark Group (Count) | `st_avx512f / st_avx2` | `st_v4 / st_avx2` | `st_native / st_avx2` | Key Regressions vs `avx2` |
| :--- | :---: | :---: | :---: | :--- |
| `spectrum` (18) | **1.156x faster** | **1.166x faster** | **1.170x faster** | None (`fwd_i64/1024`: `1.041x` -> `1.116x` native) |
| `complex_convolution` (12) | **1.096x faster** | **1.110x faster** | **1.100x faster** | None (`cyclic/16384`: `1.028x`) |
| `limb` (14) | **1.095x faster** | **1.117x faster** | **1.079x faster** | None (`mul_add_4/1024`: `1.397x`) |
| `complex_fwd_bwd` (26) | **1.063x faster** | **1.074x faster** | **1.065x faster** | `256` (`0.984x`), `1024` (`0.979x` vs `1.112x` v4), `36864` (`0.988x`) |
| `product_lent` (16) | **1.025x faster** | n/a | **1.030x faster** | `15809/sqr` (**`0.805x`**), `15809/mul` (**`0.886x`**), `300/sqr` (`0.943x`) |
| `product_limbs` (30) | **1.014x faster** | **1.025x faster** | **1.013x faster** | `15809/sqr` (**`0.850x`**), `10753/sqr` (**`0.850x`**), `15809/mul` (**`0.889x`**), `128/sqr` (`0.937x`), `2048/sqr` (`0.952x`) |
| `product_verify` (20) | **0.966x** (`+3.5%` slower) | **0.980x** | **0.955x** | `e2e_sqr_bits120/16384` (**`0.816x`**), `e2e_mul/16384` (**`0.875x`**); `raw_*` ~`1.00x` |
| `product_tables` (3) | **0.938x** (`+6.6%` slower) | **0.954x** | **0.932x** | `new_in/256` (**`0.884x`**), `new_in/1024` (**`0.929x`**) |
| `product_lopsided` (13) | **0.863x** (`+15.9%` slower) | **0.839x** | **0.876x** | `256x16384` (**`0.605x`**), `100x10000` (**`0.707x`**), `1000x15000` (**`0.817x`**) |
| `product_lopsided_par` (3, 4T) | **0.669x** vs `avx2_4t` | n/a | **0.686x** | `256x16384` (**`0.530x`**), `1000x15000` (**`0.611x`**) |
| `product_par` (10, 4T) | **0.931x** vs `avx2_4t` | n/a | **0.927x** | `sqr/16384` (**`0.685x`**), `mul/16384` (**`0.805x`**), `sqr/65536` (**`0.833x`**), `mul/65536` (**`0.879x`**) |
| `complex_fft_par` (4, 4T) | **0.965x** vs `avx2_4t` | n/a | **0.961x** | `8192` (**`0.865x`**; odd-`log2`, serial) |

*(Default `st_generic` currently runs **`1.000x`** vs `st_avx2` because `simd::routed(8)` redirects AVX-512 CPUs to `Avx2`. Against `rustfft`, even the unoptimized `avx512f` backend is already **`1.13x–1.53x` faster** on every FFT `>= 4608` and **`1.24x–1.39x` faster** on all complex convolutions.)*

---

## 2. Architectural Diagnosis

`Avx512` runs with **zero single-threaded frequency throttling** (`3.49–3.81 GHz` vs `3.45–3.81 GHz` on `avx2`; only `-4.8%` on 4T sustained `fft_262144`: `3.16 vs 3.32 GHz`), yet leaves **53–75% of pipeline slots Backend-Bound** (`IPC = 1.36–2.58` vs `2.28–3.57` on `avx2`) for three compounding reasons:

1. **Port-5 shuffle saturation (`0.75–0.95 uops/cyc`, `92–98.4%` bottleneck in `llvm-mca`):** `impl Lanes for Avx512` implements **zero** AoS fast hooks (`leaf_16_fast`, `quad_fast`, `single_layer_fast`, `pair_fast`, `top_pass_8_fast`, `pass_odd_fast`, `recombine_fast`, `cmul_scale_fast`). On Golden Cove/Emerald Rapids, Port 1 shuts off for 512-bit ops (`P1/c = 0.01–0.03`), leaving only **Port 0 and Port 5** for 512-bit FMAs — while **Port 5 also executes every 512-bit shuffle** (`vunpcklpd/hpd`, `vpermt2pd`, `vshuff64x2`). `core_2::<FftForward>` emits **`1,116 vunpck + 168 vpermt2pd` vs `350 FMAs` (`3.67x`)**; `narrow_run<8>` takes **`29.3–34.6 cyc/16 pts`** vs **`16.2 cyc`** on `avx2`'s `leaf_16_fast` (`SPRPort05 = 98.3%`, `SPRPort00 = 18.1%`); `quad_generic` emits **`22 vunpck` vs `6 FMAs`** (`SPRPort05 = 98.4%`).
2. **Scalar fallbacks & disabled cost table:**
   - Missing `Avx512::scale_and_accumulate_4` leaves `scale_limbs` scalar (`24.87%` of `prod_15809` with `12.8%` scalar FP vs `6.93%` / `0.6%` on `avx2`; `14.4–17.7%` of guaranteed products; `13.5–17.0%` of `65536`-limb verifiable products).
   - `bound::costs_for_mode(8)` returns `&NO_COSTS`, disabling lopsided chunking (`0.863x` ST / `0.669x` 4T).
   - `Avx512` omits `load_i64_vec` (`14.6%` of `spectrum/fwd_i64/4096` scalar), splits `store_real_as_complex` and `store_quads` into 256-bit halves, and runs `s = 4` twiddle doubling scalar (`44.2%` scalar FP on `tables_1024`).
   - `t_buf` in `src/spectrum.rs` is 8-byte aligned -> `42.3 MPKI` 64-byte split loads (`11.1%` of `add_shifted_runs`).
3. **Shipping gate (`simd::routed(8) == 4`):** Default x86-64 builds cannot benefit from AVX-512 until O1–O6 eliminate every regression vs `avx2` and `routed(8)` is flipped.

---

## 3. Ranked Optimization Proposals (Implementation Order)

| ID | Optimization | Primary Evidence | Est. Gain (targeted) | Confidence | Risk | Effort |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **O1** | 8-limb AVX-512 `scale_and_accumulate_4` (`PLAIN`/`DIST`/`GUARD`) | `24.9%` `prod_15809` (`12.8%` scalar FP), `17.7%` `prod_1024`, `17.0%` `par4_prod_65536` | **`1.20x–1.27x`** `prod_15809` (`1.26x–1.35x` `sqr`), **`1.09x–1.14x`** `prod_1024..4096` & `par4_prod_65536` | High | Low (`unsafe` intrinsics) | M |
| **O2** | Fused AoS 512-bit `leaf_16_fast` (replacing `narrow_run<8>`) | `41.3%` `fft_1024`, `31–36%` `fft_4096`, `25%` `prod_1024`; MCA `98.3%` P5 (`34.6 vs 16.2 cyc`) | **`1.24x–1.37x`** `fft_1024`, **`1.16x–1.26x`** `fft_4096`, **`1.13x–1.20x`** `prod_1024..4096` | High | Med (`unsafe` + `bound.rs` audit) | M |
| **O3** | Interleaved AoS 512-bit `quad_fast` (`pass_4` / `pass_16_range`) | `59–62%` `fft_65536`, `48–50%` `fft_4096`, `42.8%` `prod_4096`; MCA `98.4%` P5 (`22 vunpck` vs `6 FMA`) | **`1.22x–1.38x`** `fft_65536`, **`1.18x–1.30x`** `fft_4096` & `prod_4096`, **`1.14x–1.25x`** `fft_262144` | High | Med (`unsafe` + `bound.rs` audit) | M |
| **O4** | AoS 512-bit `single_layer_fast`, `pair_fast`, `top_pass_8_fast` + `TOP_RADIX8_REACH = 2` | Odd-`log2` regressions: `0.861x` `fft/8192`, `0.952x` `prod/2048/sqr`, `0.937x` `prod/128/sqr` | **`1.15x–1.28x`** odd-`log2` `512/2048/8192` FFT & products | High | Med (`unsafe` + `bound.rs` audit) | M |
| **O5** | Interleaved AoS 512-bit `pass_odd_fast::<3, 5, 7>` (32 ZMM, 0 spills) | `28.8%` `fft_9216`, `19.2%` `fft_20480`, `20.7%` `fft_28672`; `92.9%` P5, `64 KiB` code | **`1.12x–1.20x`** `fft_9216/36864`, **`1.08x–1.15x`** `fft_12288/20480/28672` & odd products | High | Med (`unsafe` + `bound.rs` audit) | M–L |
| **O6** | `AVX512_COST` table in `bound::costs_for_mode(8)` (chunking + moves) | `product_lopsided` `0.863x` ST / `0.669x` 4T; live `cost_sweep chunks` measured `1.15x–1.76x` | **`1.15x–1.76x`** `product_lopsided` ST & **`1.40x–1.85x`** 4T PAR | High | Low (safe table, re-sweep post-O1–O5) | S |
| **O7** | 8-wide `load_i64_vec` + 512b `store_real_as_complex` + 64B-aligned `RunTwists`/`t_buf` | `14.6%` `fwd_i64/4096` scalar (`96.5%` P5 in `v4`); `42.3 MPKI` split loads (`11.1%` self) in `spec_shift` | **`1.08x–1.13x`** `spectrum/fwd_i64`, **`1.04x–1.08x`** `spectrum/mul_add_shifted` | High | Low (`unsafe` intrinsics + 2-line align) | S |
| **O8** | AoS 512-bit `recombine_fast` + `cmul_scale_fast` | `6.0–8.1%` `Product` (`20` P5 shuffles/8 pairs); `5.85%` `conv_4096` (`6 vunpck` vs `2 FMA`) | **`1.03x–1.05x`** `Product` (`1.05x–1.08x` post-O1–O3), **`1.03x–1.04x`** `conv` | Med–High | Med (`unsafe` + `bound.rs` audit) | M |
| **O9** | 512-bit `store_quads` + 4-lane `s=4` twiddle doubling (`fill_core_even`/`fill_recombine_tw`) | `product_tables` `0.884x–0.929x` vs `avx2`; `44.2%` scalar FP vs `20.5%` on `avx2` | **`1.12x–1.25x`** `product_tables/new_in/{256,1024}` | Med–High | Low (`unsafe` intrinsics) | S–M |
| **O10** | 4-limb `_addcarry_u64` unroll in `decompose_packed_avx512` | `3.6–4.4%` `Product`; 2-limb loop vs 4-limb in `decompose_packed_avx2` | **`1.005x–1.015x`** `Product` (`1.01x–1.025x` post-O1–O3) | Med | Low (`unsafe` intrinsics) | S |
| **O11** | Enable `simd::routed(8)` + `avx512f+dq+vl` runtime tier (+ experimental `AVX512_PASS9`) | `st_generic == 1.000x avx2`; `v4` (`dq+vl`) drops `Int512=0`, `+5.5%` `fwd_i64`; 12-way L1d | Unlocks **full cumulative AVX-512 gain** on default x86-64 builds (+`1.02x–1.06x` vs bare `avx512f`); `PASS9` needs A/B | High (dispatch) / Low (`PASS9`) | Low (dispatch) / Med (`PASS9` on 8-way Zen) | S–M |

**Standing-constraint check:** All `unsafe` additions stay strictly inside `core::arch` SIMD backend hooks in `src/simd.rs` and `src/product.rs`, following the existing `by_arch!` closure-free inlining rule. Public API, `#![no_std]`, zero dependencies, and `Product` exactness are unchanged. AoS `vfmaddsub`/`vfmsubadd` hooks (`O2–O5, O8`) use the identical rounding model already audited in `src/bound.rs` for `Avx2`.

---

## 4. Detailed Proposal Blueprints

### O1 — Vectorized 8-limb AVX-512 `scale_and_accumulate_4` (`SCALE_PLAIN`, `SCALE_DIST`, `SCALE_GUARD`)
- **Targets:** `src/simd.rs:3997-4158` (`impl Lanes for Avx512`), `src/product.rs:1195-1232`
- **Evidence:**
  - `scale_and_accumulate_par::<1>` (`SCALE_DIST`) is **`24.87%`** of `prod_15809` (`~198.7 us`, `12.8%` scalar FP) vs **`6.93%`** (`~49.2 us`, `0.6%` scalar FP) on `avx2` (**4.04x slower**), explaining 100% of the `0.850x` (`sqr`) / `0.889x` (`mul`) regressions.
  - `scale_and_accumulate_par::<0>` (`SCALE_PLAIN`) is **`17.71%`** of `prod_1024` (`76.2 cyc/2 limbs`, `88.4%` data-dependency bound) and **`14.36%`** of `prod_4096`.
  - `scale_and_accumulate_par::<2>` (`SCALE_GUARD`) is **`13.45%`** of `prod_ver_65536` and **`17.03%`** of `par4_prod_65536` (4T).
- **Implementation sketch:** Mirror `Avx2::scale_and_accumulate_4` (`src/simd.rs:3350-3460`) widened to **8 limbs (32 `f64`s = 4 ZMMs) per iteration** (handling a trailing 4-limb block via AVX2 or the scalar tail):
  1. Load `x0..x3` (`4 × __m512d`); compute `v0..v3 = fmadd(x, inv, magic)`.
  2. For `SCALE_DIST`: compute `d_i = vabs(x_i * inv - (v_i - magic))` in 512-bit ZMMs and accumulate `dmax` via `vmax` (preserving NaN propagation). For `SCALE_GUARD`: accumulate `dmax = dmax.vmax(x_i.vabs())`.
  3. Mask low 52 bits (`_mm512_and_si512`) and transpose 4 ZMMs of `(d0, d1, d2, d3)` across 8 limbs into `(u0, u1, u2, u3)` (8 limbs' `d_k` per ZMM) using `vunpcklqdq`/`vunpckhqdq` + `_mm512_permutex2var_epi64` (or `vshufi64x2` — 8 shuffles per 8 limbs).
  4. Assemble `lo_v` (`8 × u64`) and `hi_v` (`8 × i64`) via 512-bit `vpaddq`/`vpsubq`/`vpsllq`/`vpsrlq`/`vporq`, store to 64B-aligned `[u64; 8]` / `[i64; 8]`, and ripple 8 `carry_limb`s via `read_volatile`.
- **Expected impact:** `prod_15809/mul` **`1.22x–1.25x`** (ceiling `1.331x`); `prod_15809/sqr` **`1.35x–1.42x`** (ceiling `1.59x`); `prod_1024/mul` **`1.10x–1.13x`** (ceiling `1.215x`); `prod_4096/mul` **`1.08x–1.10x`** (ceiling `1.168x`); `par4_prod_65536` **`1.11x–1.14x`** (ceiling `1.205x`).
- **Verification:** `product_limbs/{mul,sqr}/{1024,4096,10753,15809}`, `product_verify/e2e_*`, `product_par/*`; `test_simd_scale_and_accumulate_matches_i128`, `test_checked_products_*`, `no_std` digest, `nm` inlining audit. Output is **100% bit-identical** to scalar.

### O2 — Fused AoS 512-bit Radix-16 Leaf (`Avx512::leaf_16_fast`)
- **Targets:** `src/simd.rs:3997-4158`, `src/transform.rs:1012-1055` (`narrow_run`), `src/bound.rs:77-79,241-242`
- **Evidence:** `narrow_run::<Avx512, D, 8>` accounts for **`41.3%`** of `fft_1024`, **`32–36%`** of `fft_4096`, **`25–27%`** of `fft_9216..28672`, **`24.6%`** of `prod_1024`, **`21.2%`** of `prod_4096`, and **`~20%`** of `fft_65536`. `llvm-mca` reports **`29.3–34.6 cyc/16 pts`** (`SPRPort05 = 98.29%`, `SPRPort00 = 18.11%`) vs **`16.2 cyc/16 pts`** (`IPC = 4.88`) for `avx2`'s `leaf_16_fast`. Emits `168 vpermt2pd` inside `core_2`.
- **Implementation sketch:**
  1. In `narrow_run<V, D, TOP>` (`src/transform.rs:1015`), add `if TOP == 8 && V::leaf_16_fast(x, n, D::INV) { return; }`.
  2. Implement `Avx512::leaf_16_fast` in **AoS 4-complex-per-ZMM** layout: one 16-point block = 4 ZMMs (`r0..r3`).
     - **Stage 1 (stride-4 radix-4, DIF fwd / DIT bwd):** pure vertical add/sub/FMA across `(r0, r1, r2, r3)` with **0 cross-lane shuffles**; hoist all 6 compile-time twiddle ZMMs + sign mask (only 15 of 32 ZMMs live even when 2× unrolled to 32 points!).
     - **Stage 2 (4-point radix-4 per ZMM):** when unrolled across 2 blocks (`n.is_multiple_of(32)` + 16-point tail), pair two ZMMs via `vshuff64x2::<0x88>/<0xDD>` (`[a0,a1,b0,b1]`, `[a2,a3,b2,b3]`) so stride-2 needs **zero within-lane permutes**, cutting Port-5 shuffles from `~28` to `~10–12` -> **`~11–14 cyc/16 pts`** (`2.3x–2.8x` faster locally).
  3. Update `src/bound.rs` audit note (identical op graph to `Avx2::leaf_16_fast`: `s4 + c4`).
- **Expected impact:** `fft_1024` **`1.26x–1.36x`** (ceiling `1.704x`); `fft_4096` **`1.20x–1.26x`** (ceiling `1.493x`); `prod_1024` **`1.14x–1.18x`**; `prod_4096` **`1.12x–1.15x`**; `fft_65536` **`1.10x–1.14x`**.
- **Verification:** `complex_fwd_bwd/{256,1024,4096,65536}`, `product_limbs/*`, `spectrum/fwd_complex/*`; `precision_tests`, `test_large_roundtrip_and_depth_first`, `nm` audit.

### O3 — Interleaved AoS 512-bit Radix-4 Kernel (`Avx512::quad_fast`)
- **Targets:** `src/simd.rs:3997-4158`, `src/transform.rs:565-580,660-820`, `src/tests.rs:1852` (tolerance check)
- **Evidence:** `quad_generic` (`22 vunpcklpd/hpd` vs `6 FMA` per 8 butterflies; `SPRPort05 = 97.6–98.4%`, `20.1–32.1 cyc/iter`) is **`59–62%`** of `fft_65536`, **`48–50%`** of `fft_4096`, **`51–55%`** of `fft_262144`, **`42.8%`** of `prod_4096`, **`34.7%`** of `prod_15809`, and dominates `run_peeled_stage_io` (`15.4%` of `par4_fft_262144`).
- **Implementation sketch:** Implement `avx512_cmul_aos` and `Avx512::quad_fast<const ZP: bool>` mirroring `Avx2::quad_fast` (`src/simd.rs:3632-3700`) on 512-bit AoS ZMMs (2 unrolled ZMMs = 8 butterflies/iter):
  - Use `_mm512_movedup_pd(_mm512_loadu_pd(wp))` -> folds into **`vmovddup zmm, [wp]`** on **load ports P2/P3/P10 (0 Port-5 uops)** for `[wr0, wr0, wr1, wr1, wr2, wr2, wr3, wr3]`.
  - For `[wi0, wi0, ...]`, test `vmovupd` + `vpermilpd::<0xFF>` (1 P5 uop) vs `vmovddup zmm, [wp + 8]` (0 P5 uops, check split-load penalty on first half of 128B pair) with `llvm-mca` / benchmark.
  - Complex multiply in 3 instructions: `z_swap = vpermilpd(z, 0x55)`, `t = vmulpd(z_swap, wi)`, `vfmaddsub231pd(z, wr, t)` / `vfmsubadd231pd(z, wr, t)`.
  - Eliminates all 16 data-side `vunpck`s -> cuts Port-5 uops from `22` to `~7–10` (`Block RThroughput ~10–12 cyc/8 bflies`).
  - Update `test_quad_fast_kernels_match_generic_bit_for_bit`'s `agree` check to treat `"AVX-512F"` alongside `"AVX2+FMA"` (AoS FMA rounding).
- **Expected impact:** `fft_65536` **`1.23x–1.38x`** (ceiling `2.50x`); `fft_4096` **`1.20x–1.30x`** (ceiling `1.96x`); `prod_4096` **`1.17x–1.24x`**; `fft_262144` **`1.14x–1.25x`**; `par4_fft_262144` **`1.12x–1.22x`**. Combined **O2 + O3** should deliver **`~1.45x–1.65x`** over baseline `avx512f` (`~1.55x–1.80x` over `avx2`) on `fft_4096`/`fft_65536`.
- **Verification:** `complex_fwd_bwd/{4096,65536,262144}`, `complex_convolution/*`, `product_limbs/*`, `complex_fft_par/*`; `test_quad_fast_kernels_match_generic_bit_for_bit`, `test_pass_16_matches_pass_4_bit_for_bit`, `precision_tests`.

### O4 — AoS 512-bit Odd-`log2` Kernels (`single_layer_fast`, `pair_fast`, `top_pass_8_fast`) + `TOP_RADIX8_REACH = 2`
- **Targets:** `src/simd.rs:3997-4002`, `src/transform.rs:501,880-940,1339`
- **Evidence:** Systematic odd-`log2` regressions vs `avx2`: `complex_fft_par/8192` (`0.921x` 1T, **`0.865x`** 4T), `product_limbs/sqr/2048` (**`0.952x`**), `product_limbs/sqr/128` (**`0.937x`**), `product_limbs/sqr/6000` (`0.978x`). `Avx512` has `TOP_RADIX8_REACH = 0`, `TOP_RADIX8_MIN_Q = 0`, and no `single_layer_fast`/`pair_fast`/`top_pass_8_fast`.
- **Implementation sketch:** Build `avx512_pair_aos` -> `single_layer_fast` + `pair_fast` and AoS `top_pass_8_fast` (8 live data ZMMs out of 32, 0 spills, 0 `vunpck`s) on top of O3's `avx512_cmul_aos`. Set `TOP_RADIX8_REACH = 2` (`m <= 8192`, 128 KiB << 2 MiB L2; also A/B test `REACH = 3` at `m = 32768`) and `TOP_RADIX8_MIN_Q = 16`.
- **Expected impact:** **`1.15x–1.24x`** on `fft/8192`, **`1.08x–1.15x`** on odd-`log2` products (`128, 500, 1500, 2048, 6000`). Neutral on even-`log2`.
- **Verification:** `complex_fft_par/8192`, `product_limbs/{128,500,1500,2048,6000}`, `limb/middle/*`; `test_top_pass_8_matches_unfused_passes`, `precision_tests`.

### O5 — Interleaved AoS 512-bit Odd-Radix Kernels (`Avx512::pass_odd_fast::<3, 5, 7>`)
- **Targets:** `src/simd.rs:3997-4158`, `src/transform.rs:1537,1610,1785`
- **Evidence:** `pass_3` is **`28.8%`** of `fft_9216` (`16 vunpck` vs `6 FMA`, `SPRPort05 = 92.9%`) and `15.4%` of `fft_12288`; `pass_5` is **`19.2%`** of `fft_20480` (`28 vunpck` vs `14 FMA`); `pass_7` is **`20.7%`** of `fft_28672` (`40 vunpck` vs `42 FMA`). `fft_36864` regresses to **`0.988x`** vs `avx2`. `transform_with_tables::<FftForward>` is **`64.2 KiB`** with **`1,813` stack ops** (spills in SoA `pass_5`/`pass_7`).
- **Implementation sketch:** Mirror `avx2_odd_loop` / `avx2_odd_step` (`src/simd.rs:2921-3120`) on 512-bit AoS ZMMs using `avx512_cmul_aos` + `avx512_alt_sign` (`vpermilpd::<0x55>`). In AoS, `pass_7` holds all 7 data legs + 6 constants in 13 of 32 ZMMs (**0 spills**, 0 `vunpck`s). Preserve exact twiddle layout and prefetch gating from `Avx2`.
- **Expected impact:** `fft_9216`/`fft_36864` **`1.11x–1.17x`** (ceiling `1.404x`); `fft_20480` **`1.07x–1.11x`**; `fft_28672` **`1.08x–1.12x`**; `fft_12288` **`1.06x–1.08x`** (larger relative share post-O2/O3).
- **Verification:** `complex_fwd_bwd/{4608,9216,12288,20480,25600,27648,28672,36864}`, odd-radix `product_limbs`/`product_lent`; `precision_tests`, `test_zero_padded_forward_is_bit_identical`.

### O6 — Add `AVX512_COST` Table in `bound::costs_for_mode(8)`
- **Targets:** `src/bound.rs:1383-1401`, `src/precision_tests.rs:1608`
- **Evidence:** `product_lopsided` regresses to **`0.863x`** ST (`0.605x` on `256x16384`) and **`0.669x`** 4T (`0.530x` on `256x16384`). Live `cost_sweep chunks` on `avx512f` already verified **`1.15x–1.76x`** speedups (`256x16384`: `1.60x`, `3000x60000`: `1.76x`, `100x10000`: `1.47x`, `12x1500`: `1.48x`) with worst optimism **`+6.6% < 8%`**.
- **Implementation sketch:** Run `examples/cost_sweep -- table` on the VM **after O1–O5 land** (using `.prof-opt/2026-12-19-avx512/phase0/cost_sweep_avx512f.txt` as pre-hook reference) and wire `8 if cfg!(target_arch = "x86_64") => &AVX512_COSTS` (`ProductCosts::new(&AVX512_COST, true)`).
- **Expected impact:** **`1.15x–1.76x`** ST and **`1.40x–1.85x`** 4T PAR on chunkable `product_lopsided` shapes.
- **Verification:** `product_lopsided/*`, `product_lopsided_par/*`, `examples/cost_sweep -- verify && chunks`, `test_chunked_products_*`, `test_cost_table_follows_the_production_backend`.

### O7 — Vectorized `load_i64_vec` + Pure-512b `store_real_as_complex` + 64B-Aligned `RunTwists`/`t_buf`
- **Targets:** `src/simd.rs:4035-4047`, `src/spectrum.rs:2301-2304,2599`
- **Evidence:**
  - `load_i64_and_norms_par` is **`14.59%`** of `spectrum/fwd_i64/4096` on `avx512f` (scalar `vcvtsi2sd`, `77.8 cyc/iter`); `v4` (`avx512dq`) cut it to `8.89%` (`1.055x` faster), yet `llvm-mca` showed **`SPRPort05 = 96.48%`** and a redundant `vcvtqq2pd` because `store_real_as_complex` splits ZMMs into 256-bit YMMs (`vextractf64x4` + 4× `vperm2f128`).
  - `spectrum/mul_add_shifted/4096` has **`42.28 MPKI` split loads**, with **`11.09%`** of `add_shifted_runs` (`~7.5%` overall) on a single `vmovupd` reading unaligned stack `t_buf`.
- **Implementation sketch:**
  1. Implement `Avx512::load_i64_vec`: `_mm512_cvtepi64_pd` under `#[cfg(target_feature = "avx512dq")]`; 8-wide magic-bias path mirroring `Avx2::load_i64_vec` (`src/simd.rs:3282-3305`) on bare `avx512f`.
  2. Rewrite `Avx512::store_real_as_complex` with pure 512-bit ZMMs (`unpacklo`/`unpackhi` + `vshuff64x2` / `vpermt2pd` -> 2 × 64B stores).
  3. Wrap `t_buf` (`src/spectrum.rs:2599`) and `RunTwists` (`src/spectrum.rs:2301`) with `#[repr(C, align(64))]`.
- **Expected impact:** `spectrum/fwd_i64/4096` **`1.09x–1.11x`** (ceiling `1.171x`); `spectrum/fwd_real` **`1.03x–1.05x`**; `spectrum/mul_add_shifted` **`1.03x–1.07x`**.
- **Verification:** `spectrum/{fwd_i64,fwd_real,mul_add_shifted,e2e_i64}/*`, `spectrum_par/*`; `test_loaders_match_scalar_bit_for_bit`.

### O8 — Interleaved AoS 512-bit `recombine_fast` + `cmul_scale_fast`
- **Targets:** `src/simd.rs:3997-4158`, `src/product.rs:439`, `src/convolution.rs:21`
- **Evidence:** `recombine_par` is **`6.0–8.1%`** of `Product` (`20` Port-5 shuffles per 8 pairs; rises to **`~9–12%`** post-O1–O3). `pointwise_run_par` is **`5.85%`** of `conv_4096` (`6 vunpck` vs `2 FMA`; rises to `~8–9%` post-O2/O3).
- **Implementation sketch:** Implement `Avx512::cmul_scale_fast` (2× unrolled AoS `avx512_cmul_aos` + `vmulpd(scale)`, 0 `vunpck`s) and `Avx512::recombine_fast<const SQR: bool, const TW: bool>` (AoS ZMMs, `vshuff64x2::<0x1B>` only on reverse pointers, cutting Port-5 shuffles from `20 -> ~8`).
- **Expected impact:** `Product` **`1.03x–1.05x`** (`1.04x–1.07x` post-O1–O3); `conv_4096` **`1.03x–1.04x`** (`1.04x–1.06x` post-O2/O3).
- **Verification:** `product_limbs/{1024,4096}`, `complex_convolution/*`, `limb/mul/*`; `test_recombination_stays_within_mu`, `test_products_match_schoolbook`.

### O9 — Pure-512b `store_quads` + 4-Lane `s = 4` Twiddle Doubling
- **Targets:** `src/simd.rs:4050-4061`, `src/twiddles.rs:377-485,854-962`
- **Evidence:** `product_tables/new_in` regresses vs `avx2` (`0.884x` at `256`, `0.929x` at `1024`) with **`44.2%` scalar FP** vs `20.5%` on `avx2`. `fill_core_even` (`45.2%`) + `fill_recombine_tw` (`29.1%`) execute scalar quadrant loops, scalar `s = 4` doubling (`V::N = 8 > 4`), and 256-bit-split `store_quads`.
- **Implementation sketch:** Rewrite `Avx512::store_quads` as 4 pure 512-bit ZMM stores; dispatch a 4-lane `Avx2` step when `V::N == 8` and `4 <= rem < 8` in `double_roots_ptr_on` / `SoaBases::round_products`; vectorize `fill_core_even_on`'s quadrant copy loop.
- **Expected impact:** **`1.13x–1.25x`** on `product_tables/new_in/{256,1024}` (turning `0.884x–0.929x` into `1.05x–1.15x` faster than `avx2`).
- **Verification:** `product_tables/*`; `test_tables_are_bit_identical_across_backends`, `test_every_twiddle_is_within_beta` (must remain **100% bit-identical**).

### O10 — 4-Limb `_addcarry_u64` Unroll in `decompose_packed_avx512`
- **Targets:** `src/product.rs:126-148`
- **Evidence:** `decompose_packed` is **`3.6–4.4%`** of `Product` (`~5.5–6.5%` post-O1–O3). `decompose_packed_avx2` uses `as_chunks::<4>()` (won `1.02x–1.04x` on AVX2); `decompose_packed_avx512` is still at `as_chunks::<2>()`.
- **Implementation sketch:** Unroll to `as_chunks::<4>()` (4 consecutive `_addcarry_u64`s -> two 64B `_mm512_storeu_pd` stores + 2-limb/1-limb tail).
- **Expected impact:** **`1.005x–1.015x`** pre-O1–O3 (`1.01x–1.02x` post-O1–O3).
- **Verification:** `product_limbs/mul/{128,1024,4096}`, `product_lent/*`; `test_products_match_schoolbook`.

### O11 — Enable `simd::routed(8)` + `avx512f+dq+vl` Runtime Tier (+ Experimental `AVX512_PASS9`)
- **Targets:** `src/simd.rs:1030-1126,4074-4092,4161-4180`
- **Evidence:** `st_generic` currently runs `Avx2` (`1.000x`). Adding `x86-64-v4` (`dq+vl`) beats bare `avx512f` in every measured group (`+1–2%` FFT/Product, `+5.5%` `fwd_i64`) and eliminates integer-domain `Int512` bypass ops (`0` across all symbols). Emerald Rapids' 48 KiB 12-way L1d + 32 ZMMs also makes fused `pass_9_fast` worth A/B testing (unlike 8-way L1d Coffee Lake AVX2).
- **Implementation sketch:**
  1. **Only after O1–O6 pass all regression checks vs `avx2`:** flip `routed(8) -> 8`.
  2. Check CPUID `AVX512DQ` (`EBX[17]`) + `AVX512VL` (`EBX[31]`) alongside `AVX512F`, enable `#[target_feature(enable = "avx512f,avx512dq,avx512vl")]` on `by_arch!`'s `avx512` wrapper, and switch `Avx512::{vneg, vabs}` to `_mm512_xor_pd`/`_mm512_andnot_pd` under `#[cfg(target_feature = "avx512dq")]`.
  3. *(Optional A/B experiment)* Prototype `Avx512::pass_9_fast` on top of O5 and test on `fft_{4608,9216,27648,36864}` (mindful of 8-way Zen 4/5 L1d).
- **Expected impact:** Unlocks **full cumulative `~1.30x–1.55x` speedup** on default x86-64 builds (+`1.01x–1.06x` from `dq+vl`). `AVX512_PASS9`: unknown, requires A/B.
- **Verification:** Full `st_generic` vs `st_avx2` matrix; `test_the_cpu_is_asked_as_std_asks`, `test_lane_caps_select_every_backend`.

---

## 5. Considered and Rejected

1. **`Avx512::store_unbiased_i64_pair`:** Rejected — `rustc 1.100.1` already compiles the generic path into an optimal 20-insn pure-ZMM loop (`5.2 cyc/16 elems`, `IPC = 3.86`, verified in `mca__spec_e2e_i64_4096__avx512f__top3_loop1.txt`).
2. **256-bit/512-bit hybrid mode to avoid AVX-512 throttling:** Rejected — zero single-threaded frequency throttling on Emerald Rapids (`3.49–3.81 GHz`).
3. **Standalone code-size outlining of `core_2` for L1i/DSB:** Rejected — frontend is `0.8%–2.7%` (`L1i MPKI <= 0.27`, `MITE <= 0.04`); O2/O3 naturally shrink `core_2` below `32 KiB`.
4. **Vectorizing `verify::PrimeFolder::fold_blocks` with `avx512ifma`:** Rejected — 63-bit primes don't fit 52-bit IFMA without altering Rosser-Schoenfeld tiers or adding radix-2^52 conversion overhead (`< 4%` ceiling).
5. **Software prefetching in large-stride `pass_4`/`pass_3`/peeled stages:** Rejected — previously regressed x86-64 (`0.994x–0.995x`), and 2 MiB L2 keeps `L2 MPKI <= 0.86` through `65536` points.
6. **Raising `PRESET_1.leaf_log` from `10` to `12` on AVX-512:** Rejected — `4096` pts (`64 KiB`) exceeds Emerald Rapids' 48 KiB L1d and Zen 4/5's 32 KiB L1d.

---

## 6. Measurement Gaps

- **AMD Zen 4/5 AVX-512 (`c3d`/`c4d`):** Not measured here; shuffle-reduction (O2–O5, O8) and scalar-elimination (O1, O7, O9) transfer directly, while `AVX512_PASS9` (O11) needs Zen 4/5 8-way L1d validation.
- **DRAM-exceeding transforms (`> 260 MiB` L3):** All benchmarked sizes stayed L3-resident; smaller-L3 parts will compress O2/O3 at `>= 524K` points while preserving O1/O6 wins.
- **High core counts (`> 4` physical / `> 8` logical cores):** Only 1T/2T/4T/8T measured.
- **64B-aligned `complex_fwd_bwd` timing:** Caller `Vec<Complex>` (16B-aligned) in `benches/fft.rs` produces `78–102 MPKI` split loads; internal `Product`/`SpectrumPlan`/`Convolution` buffers are already 64B-aligned (`SplLd MPKI <= 0.09`).

---

## 7. Local Offline Artifact Reference (`.prof-opt/2026-12-19-avx512/`)

- `report.md` — full Phase 3 report with direct links to every local file
- `env.txt`, `pmu_events.txt` — CPU topology, caches, flags, PMU counters
- `phase0/` — `noise_floor.md`, `benchmarks_st.{md,csv}`, `benchmarks_par.{md,csv}`, `vs_rustfft.md`, `criterion/` saved baselines, `cost_sweep_{avx512f,native,avx2}.txt`, `cost_chunks_avx512f.txt`
- `phase1/perf_stat_summary.{md,csv}` + `phase1/perf_stat/*.csv` — 22 workloads × ISA TopDown + 8 GP counters
- `phase1/perf_record/` — 27 workloads `.self.txt` & `.inclusive.txt`
- `phase1/asm/` — `instruction_mix.{md,csv}`, 140 Intel `disasm__*.s` dumps, 52 `annotate__*.txt` cycle profiles, and `mca/mca_summary.md` + 86 `mca__*.txt` Emerald Rapids simulations
- `phase1/static/clippy_perf_avx512f.log` — static analysis output (0 `clippy::perf` warnings)
