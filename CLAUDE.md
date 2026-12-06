# CLAUDE.md

`bigbits-fft` is the floating-point FFT core built alongside `bigbits-ntt` to replace `rustfft` in
BigBits: SIMD-accelerated `f64` fast Fourier transforms behind the same two-level plan API
(`Product` on `u64` big-integer limbs via balanced 16-bit digits; `Convolution` and `SpectrumPlan`
on `Complex` `f64`). The caller lends every working buffer. Without the default `std` feature the
crate is `#![no_std]` with zero dependencies: every plan is built on caller-lent twiddle tables
(`new_in`).

Pass 1 is single-threaded, CPU-only and in-memory. Every product `Product::mul`/`sqr` return is
exact by an error bound (`bound.rs`) that scales with `sqrt(len_a len_b)`:
- **guaranteed a priori**: squares to 4096 limbs, lopsided products much further;
- **checked per call** past that (squares to 15,809 limbs), from the operands' exact digit norms and
  the measured rounding distance; a call that cannot prove its product returns
  `FftError::Unproven`, usually before any transform runs;
- **refused** further out: plans return `FftError::Imprecise`.

Both errors send the caller to an NTT. Supported radices are radix-2 (with fused 3-multiply radix-4 passes over the power-of-two
core), and up to three outer radix-3, radix-5 and radix-7 stages (`FFT_ODD_PARTS = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45]`).

## Commands

```bash
cargo test                                         # unit tests + no_heap + no_std
cargo test --release                               # includes the precision suite at the proven boundary
cargo test --release precision -- --nocapture      # prints observed/bound ratios for every step
cargo test --test no_heap                          # lent plans allocate nothing
cargo test --no-default-features --test no_std     # crate built no_std, digest held to std build
cargo test --doc                                   # rustdoc + README examples
cargo run --example api_tour                       # every public name exercised and checked
cargo bench --bench fft                            # criterion benchmarks vs rustfft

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

## Code map

| `src/` | Holds |
|---|---|
| `lib.rs` | the 10 public names; `Tuning` (`tuning!` macro); `dev` hidden module; `ReadmeDoctests` |
| `simd.rs` | `Complex`; `ALIGN` and `align_words`/`align_points`; pure-`core` `round_ties_even` & directed-upward bound helpers (`up_add`/`up_mul`/`up_div`/`up_sqrt`); `Lanes` (`f64`, `Neon`, `Wasm`, `Avx2`, `Avx2NoFma`, `Avx512` with `vabs`/`vmax`/`vround`); `simd::cpu` (`core` CPUID+XCR0); `by_arch!`, `Flag`/`typed!` |
| `size.rs` | `FFT_ODD_PARTS`, `find_fft_size`, `find_product_digits`, `Shape` (`Linear`, `Span`, `Cyclic`), `FftError`, aligned buffer sizes (`fft_table_points`, `product_*_words`), `const`-proved linear bounds |
| `bound.rs` | the `Product` and `Spectrum` exactness proofs and per-call checks, per-kernel constants, `error_k(m)`, `transform_rhos(n)`, `SpectrumError`, `max_norm_product`/`max_checked_norm_product`, `find_product_digits_within`, `operand_bound`, `const` proofs (including `twos == 0`) |
| `preset.rs` | target `Tuning` preset rows |
| `twiddles.rs` | `FftDir`/`FftForward`/`FftBackward`, `SliceFftTwiddles` (lent), `DynFftTwiddles` + `RwLock` cache (`std`, 64-byte `AlignedTable`s), `ProductLent`, `RootOracle` + compensated `fill_roots`/`doubled_roots` (each entry one rounding of a double-double product) |
| `transform.rs` | DIF/DIT kernels (`pass_4`, `single_layer`, `narrow_run`, `pass_3`, `pass_5`, `pass_7`) over pure `bfly3/4/5/7_core`s, depth-first `core_even_block`, `fft_natural_order`/`fft_transform_order`, `FftSpectrum` |
| `convolution.rs` | `Convolution`, SIMD complex `pointwise` |
| `spectrum.rs` | `SpectrumPlan` (unified around `Shape`), `Spectrum` (with `SpectrumError`, linear/shifted/square/correlation ops, fused SIMD norm tightening, double-double twist roots, `invert_exact`/`invert_i64`), `SpectrumStorage`, `Sign` |
| `product.rs` | `Product`, SIMD balanced-16-bit `decompose_packed`, exact `digit_norm_sq`, stages'-order real-FFT `recombine` (pure `recombine_pair`), SIMD `scale_and_accumulate` (with `CHECK` rounding distance), signed carry accumulation |
| `tests.rs` | unit tests (`cfg(all(test, feature = "std"))`) |
| `precision_tests.rs` | the proof's checks: `Tracked` symbolic `Lanes` deriving core constants, 124-bit fixed-point trig reference, double-double DFT, twiddle/constant/kernel/transform/recombination conformance, adversarial products at the boundary |

## Key Invariants

- **10 public names only** (`lib.rs`): `Complex`, `Product`, `Convolution`, `Shape`, `SpectrumPlan`, `Spectrum`, `SpectrumStorage`, `Sign`, `FftError`, `Tuning`.
- **Zero normal dependencies**: pure-`core` octant-reduced polynomial `sin_cos_turn` and bit-level `round_ties_even` avoid `libm` in `no_std`.
- **Zero reordering in plans**: Forward DIF leaves stages' order; Backward DIT uses conjugate roots (`cmul_conj`) so backward after forward is `n * x` in natural order with no bit-reversal and no inverse table. `Product` uses half-length real-FFT packing with contiguous mirror-block recombination directly in stages' order.
- **No-heap lent plans**: `new_in` plans never touch `DYN_FFT_CACHE` (`CACHE_FETCHES == 0`) and never allocate (`tests/no_heap.rs`).
- **64-byte aligned data**: every lent buffer (scratch, tables, spectrum storage) is used from its first 64-byte boundary (`simd::align_words` / `align_points`), and every twiddle sub-table, lent or cached (`AlignedTable`), starts on one. `size.rs` counts the slack in every `*_len` and `EXTRA`. An unaligned start splits vector loads across cache lines and costs products 10-20%. A new table or buffer kind must keep this (`test_buffers_align_wherever_they_start`).
- **Compile-time proved linear bounds**: every `*_SLOPE` is even and proved against `find_fft_size` / `find_product_digits` in `size.rs`'s `const _: () = { ... }` block.
- **Exact products & spectra**:
  - `Product`: a pair with `K(m)^2 (4 len_a + 3)(4 len_b + 3) < 2^76` is guaranteed exact a priori. Up to `2^80` each call checks its own (`bound.rs`, "Past the guarantee"). Plans prefer a size that guarantees the pair over the least size that only checks it.
  - `Spectrum`: every `Spectrum` tracks `SpectrumError` (`a1, a2, ainf, e1, e2, einf`, `exact_int`, `exact_real`) with pure-`core` upward rounding, double-double shift roots (`BETA_W`), and fused SIMD `(sum_sq, max_sq)` norm tightening. `error_bound()` certifies `max_k |out[k] - exact[k]|`; `invert_exact` / `invert_i64` prove integer outputs (`B < 0.5` guaranteed, `B + d < 1` checked, else `FftError::UnprovenSpectrum` before backward FFT when `B >= 1`).
  - Change a kernel's arithmetic (an op, a fusion, a constant, a twiddle source) and update its constant in `bound.rs` and the audit in its module docs; `test_core_constants_cover_derivation`, `test_spectrum_constants_cover_derivations`, and the conformance tests must pass. Changing `MAX_SQUARE_LIMBS` (4096) or `MAX_CHECKED_SQUARE_LIMBS` (15,809) is a public behavior change. A call must never return `Ok` with a wrong product or exact spectrum.
- **Bit-identical tables**: twiddle tables are built only from IEEE `+ - * /` and error-free `two_prod` (`fma` when fused, Dekker otherwise), so every backend builds the same bits.
- **Inlining & `by_arch!`**: every kernel function called inside `by_arch!` is `#[inline(always)]` so generic x86-64 `#[target_feature]` wrappers compile full AVX2+FMA / AVX-512 code.
- **Clippy clean** across `x86_64`, `aarch64`, and `wasm32` (±`simd128`), both with and without `--no-default-features`.
