# CLAUDE.md

`bigbits-fft` is the floating-point FFT core built alongside `bigbits-ntt` to replace `rustfft` in
BigBits: SIMD-accelerated `f64` fast Fourier transforms behind the same two-level plan API
(`Product` on `u64` big-integer limbs via balanced 16-bit digits; `Convolution` and `SpectrumPlan`
on `Complex` `f64`; the `limb` module's spectra of `u64` limbs, mirroring `bigbits-ntt`'s
`SpectrumPlan` on `Product`'s transforms). The caller lends every working buffer. Without the default `std` feature the
crate is `#![no_std]` with zero dependencies: every plan is built on caller-lent twiddle tables
(`new_in`). MSRV is Rust 1.91 (`rust-version` in `Cargo.toml`).

Pass 1 is single-threaded, CPU-only and in-memory; Pass 2 adds feature-gated `rayon`
multithreading (`default = ["std", "rayon"]`, non-`wasm32` optional dependency) controlled by
`Tuning::preset(threads)` (`Tuning::default() == Tuning::preset(1)` stays strictly single-threaded
with zero rayon calls and zero heap allocations; `--no-default-features` remains pure `#![no_std]`
with zero dependencies, and `--no-default-features --features std` gives zero-dependency `std`).
Every product `Product::mul`/`sqr` return under
the default `Verification::Exact` policy is exact by an error bound (`bound.rs`) that scales with
`sqrt(len_a len_b)`:
- **guaranteed a priori**: squares to `Product::MAX_SQUARE_LIMBS` (4096), lopsided products much
  further;
- **checked per call** past that (squares to `Product::MAX_CHECKED_SQUARE_LIMBS`, 15,809), from the
  operands' exact digit norms and the measured rounding distance;
- **verifiable** further out (squares to `Product::MAX_VERIFIABLE_SQUARE_LIMBS`, 262,143; lopsided
  pairs with `min(len_a, len_b) <= 262,143`, keeping every scaled coefficient below `2^50`): formal
  checking still runs first, and when it cannot prove a product, `Verification::Exact` returns
  `FftError::Unproven` while an opt-in probabilistic tier (`Verification::Bits40`..`Bits200` via
  `with_verification`) guards `|s_k| < 2^50` and `top_carry == 0` and checks the complete carried
  candidate modulo fresh random 63-bit primes (`FftError::VerificationFailed` on any mismatch);
- **refused** further out: plans return `FftError::Imprecise` (`TooLarge` once no transform within
  the crate's linear buffer lines holds the limbs at all).

The tiers are public `const fn`s of the lengths (`Product::is_guaranteed`/`is_checked`/`is_verifiable`),
and a plan answers `guarantees(la, lb)`, `verification()`, and `transform_len()`. Any error sends
the caller to an NTT.
Supported radices are radix-2 (with fused 3-multiply radix-4 passes over the power-of-two core), and
up to three outer radix-3, radix-5 and radix-7 stages
(`FFT_ODD_PARTS = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45]`).

## Commands

```bash
cargo test                                         # unit tests + every tests/*.rs + doctests
cargo test --release                               # includes the precision suite at the proven boundary
cargo test --release precision -- --nocapture      # prints observed/bound ratios for every step
cargo test --test no_heap                          # lent plans allocate nothing
cargo test --no-default-features --test no_std     # crate built no_std, digest held to std build
cargo test --no-default-features --features std    # zero-dependency std build (no rayon)
cargo test --release --test threads                # bit-identity & nested rayon tests across thread counts
cargo test --doc                                   # rustdoc + README examples
cargo run --example api_tour                       # every public name exercised and checked
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 CARGO_TARGET_DIR=target/cost \
  cargo run --release --example cost_sweep -- table   # re-measure this machine's Product cost table (bench profile's build; minutes)
CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  cargo run --release --example tune_threads -- tune  # tune rayon parallel thresholds for src/preset.rs
cargo bench --bench fft                            # criterion benchmarks vs rustfft
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps [--no-default-features]

# x86-64 compile-time SIMD builds
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" cargo test --release
CARGO_TARGET_DIR=target/avx2 RUSTFLAGS="-C target-feature=+avx2" cargo test --release
CARGO_TARGET_DIR=target/avx512 RUSTFLAGS="-C target-feature=+avx512f" cargo check --tests --target x86_64-unknown-linux-gnu  # --target keeps build scripts off AVX-512

# AArch64 NEON compile check
cargo check --target aarch64-unknown-linux-gnu --tests
cargo check --no-default-features --target aarch64-unknown-linux-gnu

# WebAssembly under Node's WASI
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
  RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
```

Scripts (`scripts/`, bash 3.2, sharing `lib.sh`; a bench holds `/tmp/bigbits-fft-bench.lock` and
`gate.sh` waits on it):
- `gate.sh`: the full correctness gate: every command above, clippy and rustdoc `-D warnings` on
  every target (± `std`, ± `simd128`), WASI tests, x86-64 tests under Rosetta. `--quick`,
  `--only STEP`, `--allow STEP` (known failure reports XFAIL), `--list`; logs in `target/gate/`.
- `ab-bench.sh BASE CAND [filter]`: A/A-calibrated, ABAB-interleaved criterion comparison of two
  commits in detached worktrees under `target/ab/`; `ab_report.py` writes the report. Exit 2 on a
  regression.
- `x86-cost.sh [--quick] [--generic]`: on an AVX2+FMA x86-64 box, builds `examples/cost_sweep.rs`
  (bench profile; `target-cpu=native`, or `--generic` for the shipped generic build) and measures
  `bound.rs`'s `AVX2_FMA_COST` (sweeps, then every move re-timed) and the chunk model against it
  (`cost_sweep chunks`), writing `target/x86-cost-table.rs` to paste in.
- `x86-gate.sh BASE CAND`: on an AVX2+FMA Linux box, release tests generic, native and `+avx2`,
  then `ab-bench.sh`; report in `target/x86-gate-report.md`.
- `x86-candidates.sh [--quick] [--only JOB]`: on the i7, every pending x86 candidate (commits pinned,
  bases in its header) through `x86-gate.sh`, the debb278 recheck and `x86-cost.sh` native and
  `--generic`, into one `target/x86-candidates-report.md` with a summary table first; `--list`
  prints the jobs and the time estimate. Runs from any checkout holding the commits.
- `wasi-run.mjs`: the Node WASI test runner.

## Code map

| `src/` | Holds |
|---|---|
| `lib.rs` | the 11 public names and `pub mod limb`; `Tuning` (`tuning!` macro: public `line`, `par_pair_from`, `par_fft_from`, `par_fft_grain`, `par_chunk_from`, `par_linear_from`; crate-private `threads`, `leaf_log`, `prefetch_from`, `prefetch_ahead`, `twist_run`, `tile_ahead`, `tile_ask_from`); hidden `dev` module (transforms, tables, `forward_error_factor`/`backward_error_factor`, `product_error_bound`/`product_raw`, `verify_product_raw`/`verify_product_raw_tuned`; for `examples/cost_sweep.rs` `product_forced` (a plan on a chosen size) and `ProductCostTable`/`CostPlanner`); `ReadmeDoctests` |
| `par.rs` | zero-allocation `rayon` primitives (`effective_threads`, `pool_threads`, `in_worker_pool`, `fast_cores`, `pool_has_slow_cores`, `fft_workers`, `fft_workers_for`, `linear_workers`, `may_pair`, `may_chunk_par`, `should_steal`, `enter`, `join`, `for_each_range`, `reduce_range`, `for_each_chunk_mut`, `for_each_slab_mut`, `reduce_slab_mut`, `SendPtr`/`SendMutPtr`, `MAX_WORKERS = 64`, `PAR_SLAB_ALIGN = 16`, runtime heterogeneous-topology `STEAL_OVER = 4` via macOS `sysctlbyname`, x86-64 CPUID `HYBRID`, and Linux `sysfs`) with zero-overhead `#![no_std]` / non-`rayon` / `wasm32` / 1-thread fallbacks |
| `simd.rs` | `Complex` (`#[repr(C)]`, `I`, `From`/`Into` conversions, `Display`, real-scalar `Mul`/`Div<f64>`); `ALIGN`, `align_slice`, `as_complex_mut`, `PAGE_BYTES`, `DATA_SKEW`, `skew_slice`; pure-`core` `round_ties_even`, double-double `Dd`/`DdC`, `two_prod`, `sin_cos_dd_on`/`root_dd_on`, upward bound helpers (`up_add_nonneg`/`up_mul_nonneg`/`up_sqrt`); `Lanes` (`f64`, `Neon`, `Wasm`, `Avx2`, `Avx2NoFma`, `Avx512`, with `vabs`/`vmax`/`vround`, the radix-4 `quad_fast` hook (AVX2+FMA AoS; NEON `FMUL`-by-element + inline-asm `FCMLA` `neon_cmul`), NEON one-complex-per-register `FCMLA` hooks (`single_layer_fast`, `top_pass_8_fast`, `pass_odd_fast`, `pass_9_fast`, `recombine_fast`, `cmul_scale_fast`; test-only `force_neon_generic`), simd128 one-complex-per-register `leaf_16_fast` (`WASM_LEAF16_ROOTS`) and `scale_and_accumulate_4` (limbs and carry bit-identical to the generic loops, the `CHECK` distance too in range and NaN-propagating as NEON's and AVX2's; test-only `force_wasm_generic`), the recombine-quadrant store `store_quads` (every backend; `twiddles::fill_blocks_quad_on`), `TOP_RADIX8`/`_REACH`/`_MIN_Q` (AVX2+FMA's `top_pass_8_fast` from 128 points) and `SWEEP_16`; `PASS9_MIN_H`/`PASS9_MAX_H`/`PASS9_FREE_H` (fusing only on AArch64; AVX2+FMA's AoS `pass_9_fast`, `avx2_pass9_step` over `avx2_bfly3_aos`, the butterfly of its `pass_odd_fast::<3>`, is built but off (`AVX2_PASS9`: measured slower on x86-64 complex transforms)) and per-backend `PASS9_SET_SPAN`/`PASS9_GAP` (defaults the M1's); `simd::cpu` (`core` CPUID+XCR0); dispatch (`widest_mode`, `routed`, `production_mode`, `dispatch_mode`, test-only `cap_lanes`); `by_arch!` |
| `size.rs` | `FFT_ODD_PARTS`, `find_fft_size`, `find_product_digits`, `size_parts`, `plan_shape`, `Shape` (`Linear`, `Span` = alias of `Linear { a: len, b: 1 }`, `Cyclic`), `FftError`, size ceilings (`MAX_TWOS`, `ORACLE_MAX_SIZE`, `MAX_FIT_POINTS`), aligned buffer sizes (`fft_table_points`, `spectrum_points`, `complex_scratch_points`, `product_table_words`, `product_scratch_words`, `product_digit_words`) and data placement (`SKEW_FROM`, `SKEW_POINTS`/`SKEW_WORDS`, `lead_points`, `place_data`), `const`-proved `*_LINE` bounds (`PRODUCT_DIGIT_LINE` for the plan search) |
| `bound.rs` | the `Product` and `Spectrum` exactness proofs and per-call checks, per-kernel constants, `error_k(m)`, `transform_rhos(n)`, `SpectrumError` (`BETA_W`; plain-`f64` chains generic over `Ub`, rounded up once by `CHAIN_SLACK`/`CHAIN_FLOOR`), `norm_product`/`norm_within` against `EXACT_NORM_LIMIT`/`CHECKED_NORM_LIMIT`, the plan search `find_product_plan_with`/`product_plan`/`product_plan_with`/`product_reach` with "Product plan cost" (per-backend `ProductCosts`: `NEON_FCMA_COST`, `AVX2_FMA_COST` (the i7-8750H's) and `NO_COSTS`, each with its `may_move` mask and chunk frontier `chunk_sizes` (built by `chunk_frontier`; `chunked` turns the chunk model on, both measured tables); `product_costs` picks one by `simd::production_mode` (`costs_for_mode`), test-only `force_product_costs`; `COST_MARGIN_PCT`, `fastest_product_plan`/`search_faster_plan`; `dev::ProductCostTable`/`CostPlanner` (`digits`, `chunks`, `splits`)) and "Chunked lopsided products" (`may_chunk`/`search_chunk_plan` on a `ProductCosts`; `chunk_fits`/`chunk_fits_size`, `chunk_scratch_words`, `CHUNK_MARGIN_PCT`, `CHUNK_MIN_LIMBS`/`CHUNK_MIN_RATIO`; test-only `chunk_plan`/`chunk_holds`), `MAX_SQUARE_LIMBS`/`MAX_CHECKED_SQUARE_LIMBS`, `operand_bound`, `is_prescaled`, `const` proofs; limb spectra ("Limb spectra": `find_product_plan_for`, `error_k_mu`, `LIMB_K_ACC`, `LIMB_MU_EVEN`/`LIMB_MU_ODD`, `LIMB_EXACT_S`/`LIMB_CHECKED_S`) |
| `preset.rs` | target `Tuning` presets (`PRESET_1`, `preset(threads)`) |
| `twiddles.rs` | `FftDir`/`FftForward`/`FftBackward`, `SliceFftTwiddles` (lent), `ProductLent`, `RootOracle` + SIMD root generators (each entry one rounding of a double-double product), `exact_roots`, `with_tables!`, `table_anchor`; with `std` the cache (below), `dyn_fft_table`, `dyn_product_tables`. `twiddles/legacy.rs`: the pre-SIMD generators, test-only, held bit for bit |
| `transform.rs` | DIF/DIT kernels (`pass_4` = `quad_run` over `quad_fast` or portable `quad_generic`; `pass_16` radix-16 sweeps through a stack `SweepBuf`, run only where `Lanes::SWEEP_16`, off on every backend; `single_layer`, `narrow_run`, `pass_3`, `pass_5`, `pass_7`; fused radix-9 `pass_9` for odd parts 9, 27, 45, chosen per size by `fused_pairs` only where `Lanes::PASS9_MIN_H`/`PASS9_MAX_H`/`PASS9_FREE_H` allow (AArch64; AVX2+FMA once `AVX2_PASS9` is on) and `pass9_apart::<V>` keeps both tables off the data's L1 sets (`PASS9_SET_SPAN`, `PASS9_GAP` per backend); test-only `PairsMode`/`pairs_mode`) over pure `bfly3/4/5/7_core`s, `core_2` with depth-first `core_even_block`, `StageTables`/`transform_with_tables`, peeled parallel transforms (`PeelPlan`, cache-leaf `peel_min_subblock`, `leaf_pass_schedule` with work-stealing slack, L1-skewed peeled `Pass16`/`Pass8` sweeps, out-of-place Stage 0 `core_2_forward_oop_par`), `transform`/`fft`, `fft_natural_order`/`fft_transform_order`, `FftSpectrum` |
| `convolution.rs` | `Convolution`, `convolve_raw_into` (single `par::enter`, out-of-place Stage 0 on pow2 parallel transforms), SIMD complex `pointwise_run`; dev `fft_convolution`/`fft_sqr_convolution` |
| `spectrum.rs` | `SpectrumPlan` (unified around `Shape`; `invert`/`invert_band`, `invert_real`/`invert_band_real`, `invert_exact`/`invert_i64` and bands), `Spectrum` (`SpectrumError`, cached measured `MaxSq`, linear/shifted/square/correlation ops, `AddAssign`/`SubAssign`/`MulAssign`), fused loaders `load_*_and_norms`, `add_plain`/`add_linear_plain`/`add_shifted` (double-double twist roots, `ShiftBases`), `scale_round_complex`/`scale_round_i64`, sealed `SpectrumStorage`, `Sign`; `RunTwists` (limb spectra's twists by position, one run at a time) |
| `product.rs` | `Product` (tiers, `guarantees`, `transform_len`, `with_verification`, `verification`, `mul_with_rng`/`sqr_with_rng`), SIMD balanced-16-bit `decompose_packed`, exact `digit_norm_sq`, stages'-order real-FFT `recombine` (`recombine_range`; limb spectra's `recombine_acc` and shifted `recombine_shift` over `shift_halves`/`shift_endpoints`), SIMD `scale_and_accumulate` (`SCALE_PLAIN`/`SCALE_DIST`/`SCALE_GUARD` for rounding distance or `|s_k| < 2^50` guard + top carry) and signed `scale_and_carry`, `product_core`/`product_transform` (`forward_packed`, `Packed::backward`), signed carry accumulation; chunked lopsided products (`Product`'s `Chunks`: `Model` on cached plans, `Whole` on lent and forced ones, `Fixed` for `dev::product_forced`'s chunks; `chunking` over `bound::may_chunk`/`search_chunk_plan` on `product_costs()` with a per-thread last-answer memo `LAST_CHUNKING`, `product_chunked`: the short spectrum reused per chunk of the long operand, `u64` overlap-add; test-only `ChunkMode`/`chunk_mode`, `forget_chunking`, `CHUNKED_RUNS`, `inject_fault`); `dev::product_forced` |
| `verify.rs` | `Verification` (`Exact`, `Bits40`..`Bits200`, exact `const fn prime_count` from Rosser–Schoenfeld Cor. 1's `S > 2^56`), pure-`core` `Xoshiro256PlusPlus` + `SplitMix64` (OS-seeded `OnceLock` + atomic counter under `std`; atomic counter + stack mix under `no_std`), deterministic 7-base 64-bit Miller-Rabin prime sampler on `[2^62, 2^63)` (lock-free parallel `sample_primes_xoshiro_par`), L1-striped (`512`-limb) fused multi-prime (`MAX_BATCH = 6`) 64-byte-aligned 32-limb precomputed-power Montgomery folder (`PrimeFolder`, parallel `fold_all`, `verify_product`, `dev::verify_product_raw`/`verify_product_raw_tuned`) |
| `limb.rs` | `limb::{SpectrumPlan, Spectrum, SpectrumStorage, Sign}`: linear (`len + 1` limbs on the least size `Product`'s search considers) and cyclic (`B^m - 1`, exactly `4 m` digits) plans with a weight budget `terms` (`term_weight`), `const` planning (`linear_digits`/`cyclic_digits`) and pinned reach (`middle_tier`, `cyclic_square_tier`, `weight_reach`); spectra tracking the exact `S`/`Pi` sum (`account`, `class`), degree at most 2; `invert_carried` and `bigbits-ntt`-style `invert`/`invert_band` columns; test hooks `BACKWARDS`/`PERTURB` |
| `tests.rs` | unit tests (`cfg(all(test, feature = "std"))`) |
| `precision_tests.rs` | the proof's checks: `Tracked` symbolic `Lanes` deriving core constants, 124-bit fixed-point trig reference, double-double DFT, twiddle/constant/kernel/transform/recombination conformance, adversarial products at the boundary |

| `tests/` | Checks |
|---|---|
| `no_heap.rs`, `limb_no_heap.rs`, `no_std.rs` | lent plans (limb plans too) allocate nothing; the `no_std` build's digests (products, limb spectra) equal the `std` build's |
| `product_api.rs`, `spectrum_public.rs`, `complex.rs` | the Wave 1 public surface: tiers and `transform_len`; poisoned zeros, band errors, plan mixing, `invert_real`, op traits; `Complex` ergonomics and `Hash` |
| `size_limits.rs`, `lent_table_len.rs` | `FftError::TooLarge` instead of panics past the size ceilings; short lent tables panic with the documented message |
| `cache_threads.rs` | 8 threads on a cold cache match lent-table results |
| `nan_e2e.rs` | NaN/Inf inputs and scales never invert `Ok` through any op chain |
| `send_sync.rs` | every public type, `limb`'s too, is `Send + Sync` (compile time) |
| `threads.rs` | bit-identity across thread counts (including odd counts and forced low thresholds), nested rayon composition, and warm-pool zero-heap lent plans (`rayon` feature) |

## Key Invariants

- **11 public names and one module only** (`lib.rs`): `Complex`, `Product`, `Verification`, `Convolution`, `Shape`, `SpectrumPlan`, `Spectrum`, `SpectrumStorage`, `Sign`, `FftError`, `Tuning`, and `pub mod limb` with `bigbits-ntt`'s names (`limb::SpectrumPlan`, `limb::Spectrum`, `limb::SpectrumStorage` over `u64` words, and `limb::Sign`, the root's `Sign`; design in `docs/limb-spectrum-design.md`). `FftError` is `#[non_exhaustive]`, derives `Debug, Clone, PartialEq` only, and its `TooLarge { coefficients }` always counts coefficients (product limbs for `Product`; limbs, `min_len`/`m`/`min`, for `limb` plans). Any public change (item, signature, derive, const value) needs the user's approval.
- **Zero dependencies without `rayon`**: `--no-default-features` (`#![no_std]`) and `--no-default-features --features std` have zero runtime dependencies; `rayon` is an optional non-`wasm32` dependency enabled by default (`default = ["std", "rayon"]`). Pure-`core` double-double `sin_cos_dd_on`, bit-level `round_ties_even` and `up_sqrt` (hardware root plus one exact check, or a Newton search) avoid `libm` in `no_std` and give the same bits on every build.
- **Zero reordering in plans**: Forward DIF leaves stages' order; Backward DIT uses conjugate roots (`cmul_conj`) so backward after forward is `n * x` in natural order with no bit-reversal and no inverse table. `Product` uses half-length real-FFT packing with contiguous mirror-block recombination directly in stages' order.
- **No-heap lent plans**: `new_in` plans never touch `DYN_FFT_CACHE` (`CACHE_FETCHES == 0`) and never allocate (`tests/no_heap.rs`, `tests/limb_no_heap.rs`).
- **Lock-free leaked-table cache** (`std`): `DYN_FFT_CACHE` tables are allocated once, filled once and never freed, so handles are `&'static` and readers take no lock (one `Acquire` load per table). Each stage, `top_rad2` and recombine table has its own `OnceLock` slot; the one shared `core_even` sits behind an `AtomicPtr` and grows under a `Mutex` only growers take, leaking the table it replaces (bounded; see the module docs). `leak_table` starts every table at `TABLE_SKEW` (half a page) mod 4 KiB against 4K aliasing.
- **64-byte aligned data**: every lent buffer (scratch, tables, spectrum storage) is used from a 64-byte boundary, and every twiddle sub-table, lent or cached, starts on one. Tables and data buffers below `SKEW_FROM` (1024) points start on their first (`simd::align_slice`); from it, `Product`'s digits, a spectrum and `Convolution`'s scratch start `DATA_SKEW` (2048) bytes past their plan's `core_even` table mod 4 KiB (`size::place_data` over `simd::skew_slice`, anchor `twiddles::table_anchor`: the lent table's address, or `TABLE_SKEW` for the cache's), chosen per call from the addresses, so those co-aligned caller buffers never 4K-alias (PERF2-H1); a pure layout choice, bit-identical results. A chunked lopsided product (cached plans) works in its plan's placed scratch: the short spectrum starts as the digits would, and the chunk's a whole number of pages past it wherever the chunk's power-of-two part reaches 256 points, so the skew's room is never counted against a chunk (`test_chunked_products_skew_with_their_plans`). Not skewed: `limb::Spectrum` storage (plain `align_slice`), and a `Convolution` whose `len` is its transform size (every cyclic one) transforms `x` in the caller's `out` where it lies. `size.rs` counts the slack in every `*_len` and `EXTRA` (`lead_points`, `SKEW_POINTS`/`SKEW_WORDS`; `Product::SCRATCH_EXTRA` 511, the complex slopes absorb theirs). An unaligned start splits vector loads across cache lines and costs products 10-20%. A new table or buffer kind must keep this (`test_buffers_align_wherever_they_start`, `test_data_buffers_skew_from_their_tables`). `Complex` aligns only to 8, so a `Complex` view of `u64` words at an odd word never reaches 64 (documented on `Complex`); `as_complex_mut` sites `debug_assert` their alignment.
- **Compile-time proved linear bounds**: every `*_SLOPE` is even and proved against `find_fft_size` / `find_product_digits` in `size.rs`'s `const _: () = { ... }` block, except the limb plans' `TABLE_SLOPE`/`SPECTRUM_SLOPE` (and `*_EXTRA`), proved in `limb.rs`'s own `const _` block from `size.rs`'s proved `PRODUCT_TABLE_LINE`/`PRODUCT_DIGIT_LINE` plus every cyclic size. Plans are searched (`bound.rs` `within_lines`) on `PRODUCT_DIGIT_LINE` (the digit words without the skew's room), so the skew moves no plan; `PRODUCT_SCRATCH_LINE` is that line plus the room.
- **Exact products & spectra**:
  - `Product`: a pair with `K(m)^2 (4 len_a + 3)(4 len_b + 3) < 2^76` is guaranteed exact a priori. Up to `2^80` each call checks its own (`bound.rs`, "Past the guarantee"). Plans prefer a size that guarantees the pair over the least size that only checks it. `Product`'s plan may then take a faster larger size of the same tier within the lines ("Product plan cost": one table per production backend, `simd::production_mode`, never a test's `cap_lanes`, so lent and cached plans agree; measured for aarch64+fcma (M1) and x86-64 AVX2+FMA (i7-8750H, `scripts/x86-cost.sh --generic`), none elsewhere; the `const` tier queries plan without costs; re-measure with `examples/cost_sweep.rs` after a kernel, pass-choice or default-`Tuning` change); limb plans keep the least (`find_product_plan_for`). A cached plan (`Product::new`, never `new_in` or `dev::product_forced` without chunks) may run a lopsided `mul` in chunks of the long operand ("Chunked lopsided products"): only chunks guaranteed by the same bound (`K(M)^2 (4 short + 3)(4 c + 3) < 2^76`), within the plan's `scratch_len`, chosen per call by the backend table's cost model with `CHUNK_MARGIN_PCT` where that table's model is on (`ProductCosts::new`'s `chunked`: both measured tables; calibrated on the M1, and `cost_sweep chunks` held it on the i7-8750H); a chunked call is exact a priori and never `Unproven`, even for a pair only checked whole (where a lent plan may return `Unproven` on the same operands; documented). An `Unproven` after the transforms leaves `out`'s product limbs unspecified.
  - `Spectrum`: every `Spectrum` tracks `SpectrumError` (`a1, a2, ainf, e1, e2, einf`, `exact_int`, `exact_real`) with pure-`core` upward rounding (plain `f64` chains each rounded up once by `CHAIN_SLACK`, audited by `test_spectrum_chains_within_slack`), double-double shift roots (`BETA_W`), and fused SIMD `(sum_sq, max_sq)` norm tightening. A non-finite input or scale, or an overflow-risk magnitude, poisons it (`error_bound() == +Inf`, never `is_zero()`, until `clear`). `error_bound()` certifies `max_k |out[k] - exact[k]|`; `invert_exact` / `invert_i64` prove integer outputs (`B < 0.5` guaranteed, `B + d < 1` checked): `FftError::UnprovenSpectrum` before the backward FFT when `B >= 1` (`out` untouched), or after it when `B + d >= 1` or a value reaches `2^53` (`out` unspecified).
  - `limb::Spectrum`: an exact `u128` sum `S` (units of `2^-69`, `bound.rs` "Limb spectra"): `k_j w_j` a term (`w_j = 2^rho ceil(sqrt(n_x n_y))`, `k_j` = `K` with `MU`, `LIMB_MU_EVEN` for a twist or `LIMB_MU_ODD` for an odd digit) plus `LIMB_K_ACC Pi_j` an add. `S < 2^68` is exact, `< 2^69` checked (`B + d < 1`), else `Unproven` before the backward transform; a single unshifted product within a `guaranteed()` plan's budget is exact a priori. Plans refuse (`Imprecise`) once `K^2 terms^2 >= 2^80`. The reach is pinned in `const` (`limb.rs`): middle products guaranteed to `s = 2,990` and checked to 10,642, squares mod `B^m - 1` to 4,096 and 14,336. Product's outputs and speed must not change with them.
  - Change a kernel's arithmetic (an op, a fusion, a constant, a twiddle source) and update its constant in `bound.rs` and the audit in its module docs; `test_core_constants_cover_derivation`, `test_spectrum_constants_cover_derivations`, `test_limb_constants_cover_derivation`, `test_limb_shift_constants_cover_derivation`, and the conformance tests must pass. Changing `MAX_SQUARE_LIMBS` (4096) or `MAX_CHECKED_SQUARE_LIMBS` (15,809) is a public behavior change. A call must never return `Ok` with a wrong product or exact spectrum.
- **Bit-identical tables**: twiddle tables are built only from IEEE `+ - * /` and error-free `two_prod` (`fma` when fused, Dekker otherwise), so every backend builds the same bits (`test_generators_match_legacy_bit_for_bit`).
- **Backends & dispatch**: NEON (AArch64), `simd128` (wasm32), scalar `f64`; on x86-64 AVX2+FMA, AVX2 without FMA and AVX-512F, compiled in or detected at run time. Generic builds route AVX-512F CPUs to the AVX2+FMA kernels (`routed`) until AVX-512 has fast hooks; only `avx512f` builds run `Avx512`. NEON's FCMLA kernels (`quad_fast` and the one-complex-per-register hooks) need the `fcma` target feature at compile time (on by default for aarch64-apple-darwin, off for generic aarch64-linux, which keeps `quad_generic`, the generic loops and the old radix-9 limits). Tests reach every backend through `cap_lanes`, and hold the NEON FCMLA kernels bit for bit to the generic loops through `force_neon_generic`.
- **Inlining & `by_arch!`**: every kernel function called inside `by_arch!` is `#[inline(always)]` so generic x86-64 `#[target_feature]` wrappers compile full AVX2+FMA / AVX-512 code. No closure on that path may call a kernel or intrinsic: closures do not inherit `#[target_feature]`, so generic x86-64 builds compile their intrinsics as out-of-line calls (check with `nm` for `_mm256_` symbols). Unoptimized, that inlining makes the x86-64 wrappers' stack frames 2-6.5 MB (`transform_with_tables::avx2_fma` 3.3 MB), past a test thread's default 2 MiB: `.cargo/config.toml` sets `RUST_MIN_STACK` to 16 MiB for this repo's test runs, and a dependent crate running it unoptimized on x86-64 needs that room (or `opt-level = 1` for `bigbits-fft`) on any thread that transforms. Inline `asm!` that writes FPSR (NEON `FCMLA` and other FP ops) must not claim `preserves_flags`.
- **Clippy and rustdoc clean** (`-D warnings`) across `x86_64`, `aarch64`, and `wasm32` (±`simd128`), both with and without `--no-default-features` (`scripts/gate.sh`).
