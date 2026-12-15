> **Status (2026-12-14): Implemented and verified across both Apple M1 (`aarch64-apple-darwin`) and Intel Core i7-8750H (`x86_64-unknown-linux-gnu`) for `bigbits-fft` and `bigbits-ntt`.** Baseline benchmarks were collected on Apple M1 (`4P + 4E` cores, 8 GB unified memory, Apple M1 Metal GPU) against `bigbits-fft` (`267a32f`) and `bigbits-ntt` (local HEAD with `wgpu`). Post-implementation Apple M1 results are recorded in §9.2–9.3 and Intel i7-8750H x86-64 verification & crossover results in §9.4. **No public API or public `Tuning` fields were added or changed in either crate.**

# Parallel `bigbits-fft` vs. `bigbits-ntt`: Crossover Analysis & General-Hardware Threading Plan

This document records:
1. Head-to-head runtimes of parallel `bigbits-fft` (`1–8` threads) against `bigbits-ntt` (`1–8` CPU threads and Metal GPU 30-bit/60-bit, including hardware GPU utilization).
2. Exact crossovers where `bigbits-ntt` beats `bigbits-fft` across balanced products, squaring, lopsided products, and limb spectra.
3. Root causes of thread-count regressions observed when increasing available threads (`2t → 4t → 6t → 8t`).
4. A comparison of the two crates' thread-tuning architectures for general/unknown hardware.
5. Concrete, hardware-agnostic changes for both `bigbits-fft` and `bigbits-ntt` that fix the real regressions without adding `Tuning` knobs or overfitting to Apple M1.

---

## 1. Benchmark Methodology

- **Hardware:** Apple M1 (`aarch64-apple-darwin`, 4 P-cores sharing a 12 MiB L2 + 4 E-cores sharing a 4 MiB L2, ~68 GB/s unified memory, Apple M1 Metal GPU).
- **Build:** Single combined release binary (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`) linking `bigbits-fft` (`features = ["std", "rayon"]`, NEON+FCMLA 2×`f64`) and `bigbits-ntt` (`features = ["std", "wgpu"]`, 30-bit NEON 4×`u32` / 60-bit scalar + Metal), sharing `rayon 1.12.0`.
- **Correctness:** Every measured `(size, mode)` verified bit-for-bit equal across FFT, NTT CPU, NTT GPU32, and NTT GPU64 (carried big-integer equality for limb spectra).
- **Thread isolation:** Dedicated `RAYON_NUM_THREADS=T` process per thread count `T ∈ {1, 2, 4, 6, 8}`, passing `Tuning::preset(T)` to both crates (plus separate `pool8` and `--inside` rayon-worker sensitivity checks). CPU arms ran interleaved `A/B/B/A` (median of 5 batches `≥ 15 ms`).
- **Verification tiers:** Past `bigbits-fft`'s formal checked ceiling (`15,809` limbs), balanced `Product` used `Verification::Bits120` (with a separate `Bits40`–`Bits200` and adversarial high-norm digit check). `bigbits-ntt` is always deterministic/exact.
- **GPU measurement:** Verified strict GPU execution via `Convolution::gpu32`/`gpu64` (no CPU fallback) and measured `Product` GPU (`with_device_from(Some(0))`) under sustained 1.5 s steady-state load (matching batched GPU workloads and `bigbits-ntt/docs/design/gpu.md`, with live macOS `IOAccelerator` `Device Utilization %` polling) as well as short 50–80 ms bursts after idle pauses (showing Metal DVFS ramp-up).

---

## 2. Where `bigbits-ntt` Beats Parallel `bigbits-fft` (Summary)

| Workload / Regime | Threads / Device | Crossover Where NTT Wins | Peak NTT Speedup Inside FFT's Range | Root Cause |
|---|---|---|---|---|
| **Balanced `mul`/`sqr` — 1t** | `1t` CPU | **Never** inside FFT's `262,143`-limb ceiling (`Bits120`); `Bits200` tips to `1.01–1.02×` NTT at `131K–262K` | `0.98×` (`Bits120`), `1.02×` (`Bits200`) | 1-thread NEON+FCMLA `f64` FFT does fewer total arithmetic ops than 5×30-bit primes + CRT. |
| **Balanced `mul`/`sqr` — Threshold Pocket** | `2t`, `4t`, `6t`, `8t` CPU | **`2,500–7,000` limbs** (`3,500–7,000` on `8t`) | **`2.09×`** (`6,000` `mul` @ `6t`: `121.2 vs 252.8 µs`), **`1.72×`** (`sqr`) | `bigbits-fft` stays serial below `32,768` pts (`< 8,192` limbs); `bigbits-ntt` runs its 5 independent primes concurrently from `~2,500` limbs. |
| **Balanced `mul`/`sqr` — Large Parallel CPU** | `2t–8t` CPU | **`mul`:** `65K–131K` (`2t`), **`49,152`** (`4t`), **`~12K–24K`** (`6t`/`8t`, except FFT briefly wins `16K` @ `8t`)<br>**`sqr`:** `98K` (`2t`/`4t`/`8t`), `65K` (`6t`) | **`1.42×–1.50×`** (`mul` @ `98K–196K` `8t`), **`1.37×`** (`262K` `6t`: `5.78 vs 7.90 ms`), **`1.25×`** (`sqr` @ `196K` `8t`) | NTT's 5 primes use smaller per-prime buffers (`2 MiB` vs `16 MiB` at `262K`), stay L2-resident, and parallelize across primes with few barriers; FFT spills L2 into DRAM and hits per-stage barriers. |
| **Balanced `mul` — NTT Metal GPU (sustained)** | Apple M1 Metal (`gpu32`) | **vs FFT `1t`:** **`~33K` limbs**<br>**vs FFT `2t`:** **`~64K` limbs**<br>**vs ALL FFT (`1t–8t`):** **`131,072` limbs** (`98K` vs `6t`/`8t`)<br>**vs ALL NTT CPU:** **`~131K–196K` limbs** (`~393K` intermittent) | **`3.72×`** vs FFT `1t`, **`1.66×`** vs best FFT (`8t`) at `262,143` limbs (`4.75 vs 7.89 ms`); **`1.22×–1.59×`** vs NTT `6t`/`8t` CPU at `262K–1M` | M1 GPU hits `81–92%` device utilization and ~60 GB/s unified memory bandwidth once `N ≥ 131K` amortizes ~1.2 ms submission/mapping floor. |
| **Lopsided `Product::mul` (`short × long`)** | `1t–8t` CPU & Metal GPU | **Even on `1t`:** `4K×262K` (`1.11×`), `16K×262K` (`1.19×`)<br>**`4t–8t` CPU:** `1K×15K` (`1.10×–1.38×`), huge from `16K×131K+`<br>**GPU beats ALL CPU:** `64K×512K` / `64K×1M` | **`2.47×`** NTT CPU (`4t`) at `16K×524K` (`4.42 vs 10.93 ms`); **`2.50×`** NTT GPU vs best FFT at `128K×1M` (`10.51 vs 26.33 ms`) | `bigbits-fft` only chunks guaranteed-exact shapes (`short × c` under `2^76` norm bound), forcing whole multi-million-point FFTs for `short ≥ 16K`; `bigbits-ntt` chunks freely on CPU and GPU. |
| **Limb Spectra (`limb::SpectrumPlan`)** | `4t–8t` CPU (GPU past `256K`) | **1-term shifted:** **`2,048` limbs** (`4t`, `1.37×`)<br>**6-term batch:** **`1,024` limbs** (`4t`, `1.21×`; FFT caps at `2,048`) | **`1.60×`** (`4,096` `4t`: `127.3 vs 204.3 µs`), **`1.54×`** (`8,192` `4t`: `205.7 vs 315.8 µs`) | `bigbits-ntt::SpectrumPlan::scope` shares one pool entry across all ops with 5-prime concurrency; `bigbits-fft::limb` stays serial below `8,192` limbs. |

> **Key check on probabilistic verification:** At `262,143` limbs on `4t`/`8t`, `Bits120` verification costs only `402–444 µs` (~5.5% of FFT runtime). Even subtracting verification completely (`0 µs`), raw FFT (`7.56 ms` @ `4t`, `6.88 ms` @ `8t`) is still **1.16×–1.21× slower** than exact NTT (`6.23 ms` @ `4t`, `5.92 ms` @ `8t`). The large-size multithreaded crossover is memory-footprint and barrier-overhead driven, not verification-driven.

---

## 3. Selected Measurement Tables (Apple M1)

### 3.1 Pure `bigbits-fft` Scaling (Dedicated `RAYON_NUM_THREADS=T`)

| Workload | Points | `1t` | `2t` (sp) | `4t` (sp) | `6t` (sp) | `8t` (sp) |
|---|---:|---:|---:|---:|---:|---:|
| `fft_fwd` | 16,384 | 44.7 µs | 45.3 µs (0.99×) | 45.4 µs (0.98×) | 45.6 µs (0.98×) | 45.4 µs (0.98×) |
| `fft_fwd` | 32,768 | 96.7 µs | **57.8 µs (1.67×)** | 95.0 µs (1.02×) | 90.4 µs (1.07×) | 95.3 µs (1.02×) |
| `fft_fwd` | 65,536 | 211.0 µs | 124.9 µs (1.69×) | 127.6 µs (1.65×) | **96.9 µs (2.18×)** | 106.5 µs (1.98×) |
| `fft_fwd` | 131,072 | 444.9 µs | 278.9 µs (1.60×) | **211.5 µs (2.10×)** | 213.3 µs (2.09×) | 211.5 µs (2.10×) |
| `fft_fwd` | 262,144 | 983.4 µs | 613.3 µs (1.60×) | **418.6 µs (2.35×)** | 443.0 µs (2.22×) | 424.9 µs (2.31×) |
| `fft_fwd` | 524,288 | 2.24 ms | 1.28 ms (1.75×) | **881.5 µs (2.55×)** | 975.8 µs (2.30×) | 977.1 µs (2.30×) |
| `fft_fwd` | 1,048,576 | 4.88 ms | 3.26 ms (1.50×) | 2.32 ms (2.11×) | 2.23 ms (2.19×) | **2.07 ms (2.36×)** |
| `conv_cyclic` | 32,768 | 293.2 µs | 162.7 µs (1.80×) | **132.0 µs (2.22×)** | 167.5 µs (1.75×) | 211.2 µs (1.39×) |
| `conv_cyclic` | 65,536 | 663.5 µs | 367.7 µs (1.80×) | 270.5 µs (2.45×) | 236.5 µs (2.80×) | **220.1 µs (3.02×)** |
| `conv_cyclic` | 131,072 | 1.38 ms | 775.9 µs (1.78×) | **513.9 µs (2.69×)** | 592.1 µs (2.34×) | 614.3 µs (2.25×) |
| `conv_cyclic` | 262,144 | 3.12 ms | 1.74 ms (1.79×) | **1.18 ms (2.65×)** | 1.37 ms (2.28×) | 1.21 ms (2.57×) |
| `conv_cyclic` | 524,288 | 7.12 ms | 4.36 ms (1.63×) | **3.14 ms (2.27×)** | 3.18 ms (2.24×) | 3.91 ms (1.82×) |

### 3.2 Balanced `Product::mul` (FFT vs. NTT CPU vs. Sustained NTT Metal GPU)

| `N` limbs | `FFT 1t` | `FFT 2t` | `FFT 4t` | `FFT 6t` | `FFT 8t` | `NTT 1t` | `NTT 2t` | `NTT 4t` | `NTT 6t` | `NTT 8t` | `NTT GPU32` (util%) | `NTT GPU64` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 31.9 µs | **31.3 µs** | 31.5 µs | 31.9 µs | 31.8 µs | 42.0 µs | 41.7 µs | 42.3 µs | 42.5 µs | 42.6 µs | 1.01 ms† | 1.05 ms† |
| 2,048 | 70.0 µs | **68.6 µs** | 68.8 µs | 69.4 µs | 69.1 µs | 96.1 µs | 78.1 µs | **68.6 µs** | 79.9 µs | 92.1 µs | 1.25 ms† | 1.11 ms† |
| 4,096 | 149.1 µs | 149.7 µs | 151.7 µs | 151.6 µs | 151.8 µs | 209.6 µs | 111.5 µs | **90.9 µs** | 96.7 µs | 109.9 µs | 1.25 ms† | 1.13 ms† |
| 6,000 | 251.2 µs | 249.2 µs | 252.1 µs | 253.2 µs | 253.3 µs | 313.1 µs | 176.6 µs | 133.1 µs | **121.6 µs** | 137.0 µs | 1.36 ms† | 1.36 ms† |
| 8,192 | 322.5 µs | 186.2 µs | **150.0 µs** | 172.1 µs | 248.7 µs | 408.4 µs | 227.6 µs | 164.9 µs | 155.2 µs | 173.0 µs | 1.51 ms† | 1.49 ms† |
| 16,384 | 730.4 µs | 414.0 µs | 305.2 µs | 295.7 µs | **265.3 µs** | 866.4 µs | 467.6 µs | 303.7 µs | 288.4 µs | 311.0 µs | 1.30 ms (77–80%) | 1.66 ms |
| 32,768 | 1.72 ms | 938.2 µs | **565.3 µs** | 669.0 µs | 626.8 µs | 1.84 ms | 987.8 µs | 600.2 µs | 575.2 µs | 584.3 µs | 1.74 ms (78–82%) | 2.07 ms |
| 49,152 | 2.80 ms | 1.55 ms | 964.8 µs | 1.03 ms | 1.05 ms | 2.97 ms | 1.60 ms | 931.8 µs | 876.4 µs | **869.0 µs** | 1.90 ms (79–82%) | 2.28 ms |
| 65,536 | 3.69 ms | 2.09 ms | 1.34 ms | 1.40 ms | 1.29 ms | 3.91 ms | 2.09 ms | 1.21 ms | **1.12 ms** | **1.12 ms** | 2.03 ms (79–83%) | 2.23 ms |
| 98,304 | 5.87 ms | 3.25 ms | 2.31 ms | 2.60 ms | 2.70 ms | 6.36 ms | 3.39 ms | 1.98 ms | 1.94 ms | **1.80 ms** | 2.56 ms (80–83%) | 2.85 ms |
| 131,072 | 8.24 ms | 4.76 ms | 3.34 ms | 3.42 ms | 3.52 ms | 8.48 ms | 4.54 ms | 2.69 ms | **2.54 ms** | 2.58 ms | 2.60 ms (81–86%) | 3.34 ms |
| 196,608 | 13.11 ms | 8.07 ms | 5.89 ms | 5.91 ms | 5.74 ms | 13.72 ms | 7.36 ms | 4.47 ms | 4.14 ms | 4.04 ms | **3.91 ms** (82–84%) | 5.27 ms |
| 262,143 | 17.65 ms | 11.26 ms | 8.13 ms | 7.90 ms | 7.89 ms | 17.93 ms | 10.05 ms | 6.27 ms | 5.78 ms | 5.97 ms | **4.75 ms** (85–89%) | 6.27 ms |
| 524,288 | — | — | — | — | — | 38.50 ms | 21.99 ms | 14.91 ms | 13.63 ms | 13.26 ms | **9.10 ms** (86–87%) | 11.89 ms |
| 1,048,576 | — | — | — | — | — | 83.45 ms | 49.85 ms | 32.76 ms | 30.15 ms | 30.84 ms | **19.00 ms** (89–92%) | 25.75 ms |

*(†Short-burst GPU32/64 timings. In intermittent bursts after ≥ 250 ms idle pauses, M1 Metal DVFS adds ~30–60% latency for the first ~100–200 ms, moving the GPU-vs-8t-NTT crossover to ~393K limbs, matching `bigbits-ntt`'s documented `device_from = 786_431` coefficients.)*

### 3.3 NTT GPU Opt-In Contract (`Product::mul` / `Product::sqr`)

- **Off by default even with `--features wgpu`:** `wgpu` is not in `default` features (`bigbits-ntt/Cargo.toml:24-33`), `Tuning::FLOOR` sets `device_from: None` (`bigbits-ntt/src/lib.rs:731`), and **every preset** (`default()`, `preset(t)`, `preset_for_pool()`) leaves `device_from == None` (`bigbits-ntt/src/preset.rs:31-73`).
- **Automatic once opted in:** Passing `.with_device_from(Some(min_coeffs))` enables automatic GPU dispatch for **both `Product::mul` and `Product::sqr`** (direct and chunked plans via `Product::run → on_device` / `on_device_chunked`, `bigbits-ntt/src/convolution.rs:1050-1082, 1451-1485, 1893-1925`), automatically selecting 30-bit vs. 60-bit tier and falling back silently to CPU if no GPU is available or on any device fault. Level-2 `Convolution::gpu32`/`gpu64` and `SpectrumPlan::gpu32`/`gpu64` are strict GPU-only with no CPU fallback.

---

## 4. Root Causes of Thread-Count Regressions

Four distinct mechanisms produced the regressions when adding threads (`2t → 4t → 6t → 8t`):

### Cause 1 — Overloaded, too-small `par_fft_grain` in `bigbits-fft` *(hardware-agnostic bug)*
- `src/par.rs:123` computes `workers = (n / t.par_fft_grain).max(2).min(budget)` with `par_fft_grain = 4_096` (`src/preset.rs:22, 46`), and `src/transform.rs:2594, 2635, 2660` also derives `min_subblock = (t.par_fft_grain / 4).max(64)` from the same field.
- 4,096 complex points is only ~9–15 µs of compute on any modern SIMD CPU — well below the ~25–50 µs needed to amortize thread sync and cache migration. Consequently, at `n = 32,768` (`N = 8,192` limbs, `96.7 µs` serial), `n / 4,096 = 8` spawns all 4, 6, or 8 threads at once (`fft_fwd 32,768`: `57.8 µs` @ `2t` → `95.0 µs` @ `4t`).

### Cause 2 — Zero load-balancing slack in `PeelPlan` (`blocks == workers`) *(hardware-agnostic bug)*
- At `n = 32,768`, `PeelPlan::plan_pow2` (`src/transform.rs:2413-2465`) peels one `TopPass8` into **8 leaf blocks of 4,096 points**, then stops because `balance_min = 4,096`.
- With `workers = 8`, the leaf pass hands **1 indivisible block per thread** (`for_each_chunk_mut`), defeating work-stealing (`O2`). Any slow thread (E-core on hybrid CPUs, turbo skew, OS preemption) stalls the entire barrier (`product_mul 8,192`: `150 µs` @ `4t` → `249 µs` @ `8t`; `product_sqr 8,192`: `120 µs` @ `4t` → `218 µs` @ `8t`).

### Cause 3 — Binary pool switch (`1` thread vs. entire pool) in `bigbits-ntt` *(hardware-agnostic limitation)*
- `bigbits-ntt/src/lib.rs:797-815` (`placed`) flips `tuning.on_pool: bool` from `false` (`1` thread) to `true` (every thread in the active rayon pool).
- On wide or heterogeneous pools (`8t` on M1, or `32–64t` servers), preventing regressions below `1t` forces raising `pool_from` (`49,152` on `4t` → `98,304` on `8t`), which makes medium calls fall all the way back to `1t` instead of capping at `2–4` workers (e.g., `sqr 4,096`: `72.5 µs` @ `4t` → `139.2 µs` @ `8t`).

### Cause 4 — M1 heterogeneous clusters + unpinned Rayon stealing *(hardware/runtime physics)*
- On M1, crossing `4t → 6t/8t` wakes the separate E-core cluster (separate 4 MiB L2, ~2.5–3× slower cores), causing cross-cluster L2 coherence traffic at `131K–524K` points (`conv_cyclic 131K`: `514 µs` @ `4t` → `614 µs` @ `8t`) and DRAM contention once 4 P-cores already saturate ~68 GB/s.
- Moreover, **Rayon has no P-core/E-core affinity**: running `bigbits-fft` with `Tuning::preset(4)` inside macOS's default 8-thread pool (`RAYON_NUM_THREADS=8`) ran 40–75% slower than inside a dedicated 4-thread pool (`16K` limbs: `436 µs` vs. `305 µs`), because Rayon randomly hands tasks to E-core threads and `should_steal` turns off when `2 * 4 <= 8`.

---

## 5. Thread-Tuning Architecture Comparison for General Hardware

- **`bigbits-fft`'s graduated grain model (`workers = f(work, grain).min(budget)`)** is better suited for general/unknown hardware: it is scale-invariant (works from 2 cores to 64+ cores without per-core-count lookup tables) and keeps a tiny public parameter surface.
- **`bigbits-ntt`'s call-level work accounting (`placed(floor, total_work)`)** is strictly cleaner for multi-transform calls (`Product`, `SpectrumPlan::scope`): it prices the *whole* operation once and avoids paying separate entry checks on every sub-transform.
- **Target convergence:** Combine **graduated worker budgets** (from `bigbits-fft`) with **call-level work pricing and outer-before-inner parallelism** (from `bigbits-ntt`), keeping the public `Tuning` surface unchanged in both crates.

---

## 6. Actionable Implementation Plan (Zero New Public `Tuning` Knobs)

### Part A — `bigbits-fft` Changes

All changes stay internal to `src/par.rs`, `src/preset.rs`, `src/transform.rs`, and `src/product.rs`. The 11 public names and 6 public `Tuning` fields (`line`, `par_pair_from`, `par_fft_from`, `par_fft_grain`, `par_chunk_from`, `par_linear_from`) do **not** change.

1. **Decouple `min_subblock` from `par_fft_grain` and raise the per-worker grain (`src/transform.rs`, `src/preset.rs`, `src/par.rs`):**
   - Today `min_subblock = (t.par_fft_grain / 4).max(64)` (`src/transform.rs:2594, 2635, 2660`). Tie `min_subblock` to the cache leaf (`(1usize << leaf_log(t)) / 4`, i.e., `1,024` on AArch64 and `256` on x86-64, clamped `>= 64`) instead of `par_fft_grain / 4`.
   - Raise preset `par_fft_grain` from `4_096` to **`16_384`** (or `12_288–16_384`, validated on both M1 and i7-8750H via `examples/tune_threads.rs`).
   - *Effect:* `32,768` pts gets `2` workers (`32,768 / 16,384 = 2`) instead of `8`, fixing `fft_fwd 32,768` (`4t/6t/8t` drop from `95 µs` back to `~58 µs`!) and preventing `8t` from throwing 8 threads at 8 leaf blocks on `N = 8,192` limbs.
   - Distinguish cold standalone FFT (`!in_worker_pool()`) vs. in-pool multi-FFT calls (`in_worker_pool()`, as `linear_workers` already does at `src/par.rs:139`): inside an already-entered `Product`/`Convolution` (`par::enter`), a finer grain (`par_fft_grain / 2`) lets `65,536` pts saturate all `4–8` workers while standalone cold `fft_fwd 32,768` stays capped at `2`.

2. **Enable coarse outer pairing (`par_pair_from`) one step below `par_fft_from` (`src/preset.rs`):**
   - Lower `par_pair_from` from `Some(32_768)` to **`Some(16_384)`** (keeping `par_fft_from` at `Some(32_768)` on macOS/AArch64 and `Some(24_576)` on x86-64).
   - *Why:* Two independent forward FFTs (`Product::mul`, `Convolution::mul`) need only **1 barrier** on disjoint buffers (`~75 µs` each at `16,384` pts = `4,096` limbs) and only use **2 workers**. On every architecture, outer 2-way pairing pays off before inner single-FFT splitting — and it cuts the `4,096–6,000`-limb pocket where `bigbits-fft` stayed completely serial while `bigbits-ntt` ran parallel.
   - Verify cold-pool sensitivity (`tune_threads cold-check --pause-ms 2`) on both M1 and i7-8750H before finalizing `16_384` vs. `24_576`.

3. **Enforce leaf-block slack in `PeelPlan` (`src/transform.rs`):**
   - In `run_peeled_plan` / `core_2_forward_oop_par` (`src/transform.rs:2552, 2554, 2614`), never pass more workers to the leaf `for_each_chunk_mut` pass than `plan.blocks`, and when `steal` is active (heterogeneous pool) cap leaf workers to `(plan.blocks / 2).max(1)` whenever `plan.blocks < 2 * workers` (or peel one extra radix-4 stage if `plan.block_len >= 4096`).
   - *Effect:* Eliminates 1-block-per-thread straggler stalls on any CPU with uneven core speeds or OS jitter.

4. **Check `should_steal` when `workers < pool_threads` on heterogeneous pools (`src/par.rs:29-31`):**
   - Re-evaluate whether `should_steal` should remain gated on `workers * 2 > pool_threads()` or be driven by `pool_threads()` (so explicit `Tuning::preset(4)` inside a default 8-thread macOS pool still gets work-stealing protection if an E-core grabs a task, vs. waking extra threads). Validate via `pool8` vs. `pool4` ABAB check before changing.

5. **Re-calibrate `examples/cost_sweep.rs` / `search_chunk_plan_par` only if thresholds shift chunk boundaries**, and re-run `scripts/gate.sh` + `tune_threads scaling` + `tune_threads cold-check`.

---

### Part B — `bigbits-ntt` Changes *(Apply After In-Progress Cleanup Pass Lands)*

All changes preserve `bigbits-ntt`'s settled **12-type public API** and **15 public `Tuning` fields** (`CLAUDE.md` invariant).

1. **Replace binary `on_pool: bool` with a crate-private graduated worker budget (`src/lib.rs`, `src/transform.rs`, `src/convolution.rs`):**
   - Replace `Tuning::on_pool: bool` (`src/lib.rs:277`) with `pub(crate) pool_budget: usize` (`1` = off pool, `2..=pool_threads()` = active worker cap).
   - Inside `placed(floor, work, tuning, call)` (`src/lib.rs:797-815`), compute a graduated budget from `work` and `floor`:
     - e.g., when `work >= floor`, `budget = (work / floor).saturating_mul(2).clamp(2, pool_threads())` (exact factor verified with `examples/tune.rs --compare` on M1 and i7).
     - **Key payoff:** On an 8-thread (or 32-/64-thread) pool, `pool_from` no longer has to double from `49,152` to `98,304` just to survive waking all threads on a medium call. Instead, `sqr 4,096` (`81,920` pts) enters the pool with `budget = 2` or `4` workers instead of dropping all the way back to `1t` (`139 µs → ~75 µs`), AND 32–64-core servers avoid thread stampedes on `16K–32K`-limb products without needing new preset rows.
2. **Thread `budget` through `stretches`/`halves` and prime-level joins (`src/transform.rs`, `src/convolution.rs`, `src/spectrum.rs`):**
   - Update `halves(from, to, grain, budget, f)` (`src/transform.rs:1048`) to stop bisecting once `budget <= 1` (passing `left = budget / 2`, `right = budget - left` to the two halves of `join`, identical to `bigbits-fft/src/par.rs`).
   - In `Product` / `SpectrumPlan` prime fan-out, split `pool_budget` proportionally across the 5–6 primes (e.g., if `pool_budget == 4` across 5 primes, run primes in parallel capped to 4 concurrent tasks with each prime running single-threaded internally, avoiding nested inner splits until `pool_budget > num_primes`).
3. **Simplify preset rows (`src/preset.rs`):**
   - Once `placed` graduates `pool_budget`, `pool_from` and `pool_from64` should converge much closer across `2t`/`4t`/`8t`/`12t` rows (eliminating the `4t → 8t` serial-fallback cliff). Re-run `examples/tune.rs --only pool,cuts --threads 1,2,4,8` (M1) and `--threads 1,2,4,6,12` (i7) with `--pause 200` to confirm zero regressions vs. `1t` and strictly improved scaling across thread counts.
4. **Keep GPU strictly opt-in in `bigbits-ntt`, expose clear crossover guidance for BigBits:**
   - Keeping `device_from: None` in all presets is the right library contract (never silently allocate Metal/Vulkan state or initialize `wgpu` unless requested). Document both sustained-batch (`~262K–393K` coeffs on 8t M1) and intermittent (`~786K` coeffs) `device_from` guidelines for callers.

---

### Part C — BigBits Dispatch Guidelines (Connecting Both Crates)

Once both crates are wired into BigBits:

- **1-thread calls (`Tuning::preset(1)`):**
  - Balanced `mul`/`sqr`: **`bigbits-fft`** up to `262,143` limbs (or `15,809` if deterministic exactness without probabilistic verification is required); **`bigbits-ntt`** past that — or **`bigbits-ntt` GPU32** from `~33K–48K` limbs if GPU offload is enabled.
  - Lopsided `short × long`: **`bigbits-fft`** for `short ≤ 4,096` (guaranteed chunking); **`bigbits-ntt`** for `short ≥ 16,384` and `long ≥ 262,144`.
  - Limb spectra: **`bigbits-fft::limb`** up to its exact reach (`~10.6K` 1-term / `~2K` 6-term), then **`bigbits-ntt`**.
- **Multithreaded CPU calls (`≥ 4` threads):**
  - Balanced `mul`: **`bigbits-fft`** up to `~32K–48K` limbs (once Part A closes the `4K–6K` pocket via `par_pair_from = 16_384`), then **`bigbits-ntt` CPU** permanently from **`~49,152` limbs** onward.
  - Balanced `sqr`: **`bigbits-fft`** up to **`~65,536` limbs**, then **`bigbits-ntt` CPU** from **`~98,304` limbs** onward.
  - Lopsided `short × long`: **`bigbits-fft`** for `short ≤ 4,096` & `long ≤ 65K`; **`bigbits-ntt` CPU** from `16K×131K`; **`bigbits-ntt` GPU32** from `64K×512K+`.
  - Limb spectra: **`bigbits-ntt`** from **`1,024–2,048` limbs** on `4t+`, and **`bigbits-ntt` GPU32** past `~256K` limbs.
  - GPU offload (when enabled by caller): **`bigbits-ntt` GPU32** beats all 8 M1 CPU cores (both FFT and NTT) from **`~131K–196K` limbs** under sustained/batched load (`~393K` limbs for intermittent calls).

---

## 7. Explicit Non-Goals (Anti-Overfitting Guardrails)

Do **not** chase the following during implementation:
1. **Do not micro-tune `4t` vs. `6t`/`8t` ripples (5–15%) at `131K–524K` points:** These reflect Apple M1's specific 4P+4E cluster split, 12 MiB P-cluster L2, and 68 GB/s memory bus and will move on M2/M3/M4, Ryzen, and Intel hybrid CPUs.
2. **Do not add new public `Tuning` knobs** to either crate.
3. **Do not try to work around Rayon's lack of P-core pinning inside the crates:** Inside an unpinned heterogeneous `pool8`, no library threshold can stop Rayon from handing tasks to E-cores. If an application wants strict P-core-only execution for medium jobs, pool sizing belongs to the caller (`RAYON_NUM_THREADS` / `ThreadPoolBuilder`).
4. **Do not over-invest in `bigbits-fft` `8t` scaling at `65K–262K` limbs** when BigBits can simply route that regime to `bigbits-ntt` (which is already 1.15×–1.50× faster, deterministic, and lower memory footprint).

---

## 8. Cross-Machine Verification Checklist

Before finalizing Part A (`bigbits-fft`) and Part B (`bigbits-ntt`), validate on **both** target machines (Apple M1 `aarch64` and Intel i7-8750H `x86-64` AVX2) to ensure changes help general hardware rather than overfitting to one chip:

- [x] **Correctness gates (Apple M1 / cross-target):**
  - `bigbits-fft`: `scripts/gate.sh` — **28/28 PASS** (native debug/release, `threads`, `no_heap`, `limb_no_heap`, `no_std`, `std` without rayon, `precision`, doctests, `api_tour`, all 12 clippy targets, 3 rustdoc checks, WASI SIMD, Rosetta x86-64 scalar & AVX2+FMA).
  - `bigbits-ntt`: native debug/release, `no_heap`, `no_std`, `files`, `api_tour`, `NTT_FUZZ=3000 test_any_tuning`, Rosetta x86-64 (scalar, `ROSETTA_ADVERTISE_AVX=1`, `+avx2`), WASI `+simd128`, clippy `-D warnings` across all 10 targets/feature sets, and rustdoc `-D warnings` (`default` & `files,wgpu`). *(Metal GPU tests compiled clean; live Metal execution requires non-sandboxed GPU access.)*
- [x] **Correctness gates (Intel i7-8750H x86-64 Linux):**
  - `bigbits-fft`: full native debug/release, `threads`, `no_heap`, `limb_no_heap`, `no_std`, `--features std`, doctests, `api_tour`, compile-time `target-cpu=native` & `+avx2` release tests, clippy/rustdoc `-D warnings` (all host & cross targets), `nm-no-avx-closures`, and WASI `+simd128` tests — **100% PASS, 0 warnings**.
  - `bigbits-ntt`: full native debug/release (`test_graduated_pool_budget_and_bit_identity`), `no_heap`, `no_std`, `files`, doctests, `api_tour`, live Intel UHD Graphics 630 Vulkan GPU tests (30-bit & 60-bit, 22/22 PASS), `NTT_FUZZ=3000 test_any_tuning`, `target-cpu=native`, and clippy/rustdoc `-D warnings` (host + `files,wgpu` + `aarch64` + `wasm32`) — **100% PASS, 0 warnings**.
- [x] **Monotonicity check (Apple M1):**
  - On homogeneous P-cores (`1t, 2t, 4t`): zero regressions past noise (`≤ 2–3%`) across `fft_fwd`, `conv_cyclic`, `Product::mul`/`sqr`, and `SpectrumPlan`.
  - On full heterogeneous `8t` pool (plus `pool8 preset(4)`): zero regressions below `1t` both warm and cold (`200 µs` pause), the `32,768`-pt (`8K`-limb) FFT `4t → 8t` cliff is fixed (`248.7 → 179.8 µs` mul, `218.0 → 161.9 µs` sqr), and the `4,096`-limb NTT `sqr` `4t → 8t` serial-fallback cliff is fixed (`139.2 → 105.4 µs` warm, `149.0 → 109.9 µs` cold).
- [x] **Monotonicity & combined FFT vs. NTT re-sweep (Intel i7-8750H):**
  - Re-ran `tune_threads` (`scaling`, `cold-check --pause-ms 2`, `tune`), `bigbits-ntt` `examples/tune` (4-mode cold/warm/inside across all 8 work kinds, two-pass `--only pool`, `scripts/preset-check.sh`), and the combined `fft-vs-ntt` sweep (`1, 2, 4, 6, 12` threads, bit-identical verified); finalized x86-64 presets and recorded x86-64 crossovers in §9.4.

---

## 9. Post-Implementation Summary & Apple M1 Results (2026-12-14)

### 9.1 Implemented Unification

1. **`bigbits-fft` (Part A):**
   - Decoupled `PeelPlan` `min_subblock` from `par_fft_grain` (`peel_min_subblock(t) = ((1 << leaf_log(t)) / 4).max(64)` = `1,024` on Apple Silicon, `256` on generic AArch64 and x86-64).
   - Scoped Apple Silicon's 128-byte cache line and 64 KiB `leaf_log = 12` to `aarch64-apple-darwin` (`IS_APPLE_ARM`), giving generic/Linux AArch64 (Graviton, Ampere, Cortex-A) 64-byte lines and 16 KiB `leaf_log = 10` leaves (`src/preset.rs`).
   - Raised preset `par_fft_grain` from `4,096` to `16,384` on Apple Silicon and `8,192` on `!IS_APPLE_ARM` (x86-64 / generic), and set `par_pair_from` to `Some(16,384)` on Apple Silicon and `Some(24,576)` on `!IS_APPLE_ARM` (`src/preset.rs`).
   - Added zero-heap runtime heterogeneous-topology detection (`fast_cores()` / `pool_has_slow_cores()`, `src/par.rs`): queries macOS `sysctlbyname` (`hw.nperflevels`, `hw.perflevel0.logicalcpu`), x86-64 CPUID leaf `0x07` EDX[15] (`HYBRID`, plus Linux `/sys/devices/cpu_core/cpus`), and Linux ARM `/sys/devices/system/cpu/cpu*/cpu_capacity`, returning `usize::MAX` on homogeneous CPUs.
   - Split `fft_workers` / `fft_workers_for(n, budget, t, in_pool)` (`src/par.rs`): cold standalone transforms use `par_fft_grain` (plus `+from/3` cold guard on wide `> 8t` or heterogeneous `pool > fast_cores()` pools), while in-pool transforms inside `Product`/`Convolution` use `(par_fft_grain / 2).max(1)`.
   - Enabled `should_steal` (`STEAL_OVER = 4`) on heterogeneous CPUs whenever `pool > fast_cores()` (or `workers * 2 > pool`), fixing `pool8 preset(4)`, M1 Pro/Max/Ultra P-core thresholds, and hybrid Intel/ARM pools; guarded `may_pair` on `pool_has_slow_cores(pool)` to require `from.max(par_fft_from)` so 2-way indivisible pairs don't stall on slow cores.
   - Enforced leaf-block work-stealing slack in `PeelPlan::plan_pow2` (`min_blocks = workers.max(pool_threads()) * 2` when stealing) and `leaf_pass_schedule` (`src/transform.rs`), plus gated `may_pair` on `b.is_some()` and capped `linear_budget = budget.min(2)` in pair-only `Product` calls (`src/product.rs`, `src/convolution.rs`).
2. **`bigbits-ntt` (Part B):**
   - Replaced binary `Tuning::on_pool: bool` with crate-private `pool_budget: usize` (`1` = serial, `2..` = graduated task cap, `usize::MAX` = full-pool work-stealing) computed in `pool_budget_for(floor, work, pool_max)` (`src/lib.rs`) and threaded through `primes32`/`primes32_sqr`/`join3`/`halves`/`each_block`/`each_stretch`/`each_facing`/`carry_stretches`/`run_chunk_groups` and lent table builds (`src/transform.rs`, `src/convolution.rs`, `src/spectrum.rs`, `src/twiddles.rs`).
   - Native x86-64 12t SMT validation showed bare homogeneous graduation (`4..10` indivisible tasks) regressed `+14%` to `+61%` on `conv`/`square` and `+64%` to `+158%` on `spectrum` (due to SMT sibling collisions, idle cores, and uneven 3/6-prime integer splits), and even 16–20 tasks left `+9.5%` to `+18.9%` `spectrum` regressions. `pool_budget_for` now applies universal `STEAL_OVER = 4` on `w = (work * 6) / floor` (opening at `6 * 4 = 24` stealable tasks divisible by 2, 3, 4, 6, 8, and 12; promoting to `usize::MAX` once `w >= pool_max` or `tasks >= 2 * pool_max`). This promotes `2–12`-thread pools (M1 `2t/4t/8t` and i7 `2t/4t/6t/12t` alike) cleanly at `1× floor`, bounds wide `16–64+`-thread servers smoothly without wakeup storms, and removes all platform-specific `unsafe` topology probing from `bigbits-ntt`.
   - Scoped M1's 128-byte cache line (`line = 128`) to `aarch64-apple-darwin`, giving generic/Linux AArch64 (`aarch64_generic`) and `wasm32` standard 64-byte cache lines (`src/preset.rs`).
   - Included the 30-bit multi-prime CRT pass (`3/8` of a forward transform) in `Plan::work` (`src/convolution.rs`), and updated preset rows (`src/preset.rs`, keeping `device_from: None` everywhere):
     - Apple M1: `2t` `36,864`/`19,200`, `4t` `49,152`/`27,648`, `8t` `96,000`/`64,512`.
     - Intel i7-8750H (`x86_64`): `2t` `73,728`/`25,920`, `4t` `73,728`/`25,920`, `6t` `61,440`/`25,920`, `12t` `73,728`/`30,720` (`split_from = 8,192` on `12t`).

### 9.2 Key Before vs. After Wins on Apple M1

| Workload | Threads / Mode | Before | After | Delta |
|---|---|---:|---:|---:|
| `fft` `fft_fwd 32,768` | `2t / 4t / 8t` | `57.8 / 95.0 / 95.3 µs` | `60.7 / 85.4 / 93.8 µs` | `4t` -10%, zero `1t` regression |
| `fft` `conv_cyc 32,768` | `8t` | `211.2 µs` | **`167.3 µs`** | **-21%** |
| `fft` `Product::mul 4,096` | `2t / 4t` | `149.7 / 151.7 µs` | **`134.6 / 131.4 µs`** | **-10% to -13%** (outer pairing) |
| `fft` `Product::mul 6,000` | `2t / 4t` | `249.2 / 252.1 µs` | **`189.5 / 198.4 µs`** | **-21% to -24%** (outer pairing) |
| `fft` `Product::mul 8,192` | `8t` | `248.7 µs` | **`179.8 µs`** | **-28%** (cliff fixed) |
| `fft` `Product::sqr 8,192` | `8t` | `218.0 µs` | **`161.9 µs`** | **-26%** (cliff fixed) |
| `fft` `Product::mul 8,192` | `pool8 preset(4)` | `286.6 µs` | **`200.9 µs`** | **-30%** |
| `fft` `Product::sqr 16,384` | `pool8 preset(4)` | `362.3 µs` | **`229.3 µs`** | **-37%** |
| `ntt` `Product::sqr 4,096` | `8t` warm | `139.2 µs` (`1t` fallback) | **`105.4 µs`** (`1.33×`) | **-24%** (cliff fixed) |
| `ntt` `Product::sqr 4,096` | `8t` cold (`200 µs` spin) | `149.0 µs` (`1t` fallback) | **`109.9 µs`** (`1.36×`) | **-26%** (cliff fixed) |

### 9.3 Updated Crossover Guidance on Apple M1 (CPU)

- **1-thread:** unchanged (`bigbits-fft` wins balanced `mul`/`sqr` across its `262,143`-limb range under `Bits120`; `bigbits-ntt` takes over past that or when deterministic exactness is required past `15,809` limbs).
- **`2t` & `4t` P-core pools:** `par_pair_from = 16,384` narrows NTT's `4,096–6,000`-limb pocket from `1.65–1.89×` down to `1.03–1.32×` (`mul`), while `bigbits-fft` holds `8,192–49,152` limbs (`mul`) and `8,192–98,304` limbs (`sqr`); `bigbits-ntt` takes over permanently from **`65,536` limbs (`mul`)** and **`131,072` limbs (`sqr`)** on `4t`, and from **`2,048` limbs** for limb spectra (`1.41–1.99×`).
- **`6t` & `8t` full M1 pools:** `bigbits-ntt` wins the `4,096–6,000`-limb pocket (`1.39–2.07×` `mul`, `1.06–1.74×` `sqr`), is essentially tied at `8K–32K` (`0.93–1.06×`), and leads permanently from **`49,152` limbs (`mul`, `1.05–1.31×`)** and **`65,536–98,304` limbs (`sqr`, `1.03–1.14×`)** as well as limb spectra from `4,096` limbs (`1.53–2.46×`). Metal GPU guidance in §3.2 and §6 Part C is unchanged (`with_device_from(Some(262_143))`–`Some(393_215)` sustained, `Some(786_431)` intermittent).

### 9.4 Intel Core i7-8750H (x86-64 Linux AVX2+FMA) Verification & Crossover Summary

Measured on an idle **Intel Core i7-8750H** (`6c/12t` AVX2+FMA, 9 MiB L3, `no_turbo=1`, `performance` governor, AC power, Intel UHD Graphics 630 Mesa Vulkan):

#### Key x86-64 Refinements & Wins (Initial Handoff → Final Verified)

| Workload | Threads / Mode | Initial (`b7b65ad` / `71b6337`) | Final Verified | Delta |
|---|---|---:|---:|---:|
| `fft` `Product::mul 4,096` (`m=16,384`) | `2t / 6t / 12t` cold (`2 ms`) | `0.79× / 0.82× / 0.80×` (`461–483 µs`) | **`1.00× / 0.98× / 0.98×`** (`382–388 µs`) | **-18% to -21% cold regression eliminated** |
| `fft` `conv_cyclic 16,384` | `4t / 6t / 12t` warm | `0.89× / 0.92× / 0.96×` | **`0.96–0.98×`** (serial) | **warm regressions eliminated** |
| `fft` `fft_fwd 65,536` | `12t` warm | `371.6 µs` (`1.38×`) | **`304.1 µs`** (`1.68×`) | **-18%** (`par_fft_grain = 8,192`) |
| `fft` `Product::mul 8,192` | `6t / 12t` warm | `423.2 / 364.3 µs` | **`391.2 / 318.7 µs`** (`1.91× / 2.35×`) | **-8% / -13%** (`12t` cold `1.55× → 1.70×`) |
| `fft` `Product::sqr 8,192` | `6t / 12t` warm | `349.5 / 364.7 µs` | **`322.9 / 243.0 µs`** (`1.61× / 2.13×`) | **-8% / -33%** |
| `fft` `limb_e2e 8,192` | `6t / 12t` warm | `868.6 / 854.8 µs` | **`786.4 / 645.3 µs`** (`1.17× / 1.43×`) | **-9% / -25%** |
| `ntt` `30-bit spectrum 49,152` | `12t` cold (`200 µs`) / warm | `1.15×` / `1.60×` (`budget=4`) | **`2.89×` / `4.56×`** (`budget=MAX`) | **+151% to +185% speedup** |
| `ntt` `30-bit conv 32,768` | `12t` cold (`200 µs`) | `373 µs` (`1.22×`, `budget=4`) | **`252 µs`** (`1.81×`, `budget=MAX`) | **-32%** |
| `ntt` `Product 32,768` limbs | `2t / 4t / 6t / 12t` warm | — | **`1.81× / 3.40× / 4.31× / 5.03×`** | **0 pooled regressions `> 2%` across all 4 modes & `preset-check.sh`** |

#### Measured Combined FFT vs. NTT Crossovers on Intel i7-8750H (CPU, Thin LTO, `Bits120` on FFT)

Every `(size, thread_count)` verified bit-for-bit identical between `bigbits-fft` and `bigbits-ntt`:

- **1-thread (`1t`):** `bigbits-fft` wins across its entire `262,143`-limb range under `Bits120` (`1.26–1.84×` balanced `mul`, `1.21–1.90×` `sqr`, `1.08–2.96×` lopsided, `1.35–1.59×` limb spectra); `bigbits-ntt` takes over past `262,143` limbs or whenever deterministic exactness is required past `15,809` limbs.
- **2-thread (`2t`):** `bigbits-fft` holds balanced `mul` through `98,304` limbs (`1.03–1.85×`), `sqr` through `262,143` limbs (except `131,072` `NTT 1.20×`), lopsided (`1.03–2.44×`), and limb spectra (`1.24–1.63×`); `bigbits-ntt` takes over balanced `mul` from **`131,072` limbs (`1.01–1.14×`)**.
- **4-thread (`4t`):** `bigbits-ntt` wins the `4,096`-limb pocket (`1.42×` `mul`, `1.54×` `sqr`, while FFT stays serial at `m=16,384` to protect cold calls); `bigbits-fft` holds `6,000–49,152` limbs (`mul`, `1.02–1.44×`), `6,000–131,072` limbs (`sqr`, `1.07–1.52×`), lopsided `short ≤ 4,096` (`1.68–2.82×`), and limb spectra through `8,192` (`1.18–1.62×`). `bigbits-ntt` takes over permanently from **`65,536` limbs (`mul`, `1.05–1.32×`)**, **`196,608` limbs (`sqr`, `1.16–1.24×`)**, and `16,384×131,072` lopsided (`1.19×`).
- **6-thread & 12-thread (`6t`, `12t`):**
  - `bigbits-ntt` wins the `4,096–6,000`-limb pocket (`1.83–2.00×` at `4,096`, `1.23–1.28×` at `6,000` `mul`; `1.40–1.89×` at `4,096`, `1.12–1.30×` at `6,000` `sqr`).
  - Balanced `mul`: on `6t`, `bigbits-ntt` leads from `4,096` onward (`1.08–1.64×`); on `12t`, `bigbits-fft` holds `8,192–16,384` (`1.04–1.17×`) and `bigbits-ntt` leads permanently from **`32,768` limbs onward (`1.20–1.62×`)**.
  - Balanced `sqr`: `bigbits-fft` holds `8,192–65,536` limbs (`1.01–1.32×` on `12t`), and `bigbits-ntt` leads permanently from **`98,304` limbs onward (`1.17–1.51×`)**.
  - Lopsided: `bigbits-fft` dominates `short ≤ 4,096` (`1.34–2.82×`), and `bigbits-ntt` takes over at **`16,384×131,072` (`1.38–1.57×`)**.
  - Limb spectra (1-term e2e): `bigbits-fft` wins `1,024–4,096` limbs (`1.39–1.67×`), and `bigbits-ntt` takes over at **`8,192` limbs (`1.23–1.38×`)**.
