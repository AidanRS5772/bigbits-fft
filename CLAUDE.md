# CLAUDE.md

`bigbits-fft` is the floating-point FFT core built alongside `bigbits-ntt` to replace `rustfft` in
BigBits: SIMD-accelerated `f64` fast Fourier transforms behind the same two-level plan API
(`Product` on `u64` big-integer limbs via balanced 16-bit digits; `Convolution` and `SpectrumPlan`
on `Complex` `f64`). The caller lends every working buffer. Without the default `std` feature the
crate is `#![no_std]` with zero dependencies: every plan is built on caller-lent twiddle tables
(`new_in`).

Pass 1 is single-threaded, CPU-only, in-memory, and unchecked (no fold-check / precision fallback
yet). Supported radices are radix-2 (with fused 3-multiply radix-4 passes over the power-of-two
core), and up to three outer radix-3, radix-5 and radix-7 stages (`FFT_ODD_PARTS = [1, 3, 5, 7, 9, 15, 21, 25, 27, 45]`).

## Commands

```bash
cargo test                                         # unit tests + no_heap + no_std
cargo test --release                               # includes large Product tests to 65,533 limbs
cargo test --test no_heap                          # lent plans allocate nothing
cargo test --no-default-features --test no_std     # crate built no_std, digest held to std build
cargo test --doc                                   # rustdoc + README examples
cargo run --example api_tour                       # every public name exercised and checked
cargo bench --bench fft                            # criterion benchmarks vs rustfft

# x86-64 compile-time SIMD builds
CARGO_TARGET_DIR=target/native RUSTFLAGS="-C target-cpu=native" cargo test --release
CARGO_TARGET_DIR=target/avx2 RUSTFLAGS="-C target-feature=+avx2" cargo test --release
CARGO_TARGET_DIR=target/avx512 RUSTFLAGS="-C target-feature=+avx512f" cargo check --tests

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
| `simd.rs` | `Complex`; pure-`core` `sin_cos_turn` & `round_ties_even`; `Lanes` (`f64`, `Neon`, `Wasm`, `Avx2`, `Avx2NoFma`, `Avx512`); `simd::cpu` (`core` CPUID+XCR0); `by_arch!`, `Flag`/`typed!` |
| `size.rs` | `FFT_ODD_PARTS`, `find_fft_size`, `find_product_digits`, `FftError`, `const`-proved linear bounds |
| `preset.rs` | target `Tuning` preset rows |
| `twiddles.rs` | `FftDir`/`FftForward`/`FftBackward`, `SliceFftTwiddles` (lent), `DynFftTwiddles` + `RwLock` cache (`std`), `ProductLent`, SIMD block-anchored root fill |
| `transform.rs` | DIF/DIT kernels (`pass_4`, `single_layer`, `narrow_run`, `pass_3`, `pass_5`, `pass_7`), depth-first `core_even_block`, `fft_natural_order`/`fft_transform_order`, `FftSpectrum` |
| `convolution.rs` | `Convolution`, `Shape`, SIMD complex `pointwise` |
| `spectrum.rs` | `SpectrumPlan`, `Spectrum`, `SpectrumStorage`, `Sign`, stages'-order shifted `add_shifted` (`twist_run`) |
| `product.rs` | `Product`, SIMD balanced-16-bit `decompose_packed`, stages'-order real-FFT `recombine`, SIMD `scale_and_round`, signed carry accumulation |
| `tests.rs` | unit tests (`cfg(all(test, feature = "std"))`) |

## Key Invariants

- **10 public names only** (`lib.rs`): `Complex`, `Product`, `Convolution`, `Shape`, `SpectrumPlan`, `Spectrum`, `SpectrumStorage`, `Sign`, `FftError`, `Tuning`.
- **Zero normal dependencies**: pure-`core` octant-reduced polynomial `sin_cos_turn` and bit-level `round_ties_even` avoid `libm` in `no_std`.
- **Zero reordering in plans**: Forward DIF leaves stages' order; Backward DIT uses conjugate roots (`cmul_conj`) so backward after forward is `n * x` in natural order with no bit-reversal and no inverse table. `Product` uses half-length real-FFT packing with contiguous mirror-block recombination directly in stages' order.
- **No-heap lent plans**: `new_in` plans never touch `DYN_FFT_CACHE` (`CACHE_FETCHES == 0`) and never allocate (`tests/no_heap.rs`).
- **Compile-time proved linear bounds**: every `*_SLOPE` is even and proved against `find_fft_size` / `find_product_digits` in `size.rs`'s `const _: () = { ... }` block.
- **Inlining & `by_arch!`**: every kernel function called inside `by_arch!` is `#[inline(always)]` so generic x86-64 `#[target_feature]` wrappers compile full AVX2+FMA / AVX-512 code.
- **Clippy clean** across `x86_64`, `aarch64`, and `wasm32` (±`simd128`), both with and without `--no-default-features`.
