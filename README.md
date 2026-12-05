# bigbits-fft

SIMD-accelerated double-precision (`f64`) fast Fourier transforms built in the same style and
two-level API as `bigbits-ntt`, designed to replace `rustfft` in BigBits: big-integer products via
balanced 16-bit digits, complex linear and cyclic convolutions, and reusable complex spectra, with
full `#![no_std]` support and zero runtime dependencies.

## Two levels

Each level is a **plan**: made for a shape, it reports at once what it cannot do (`FftError`) and
how long every buffer is, and the caller lends every working buffer. Each takes a `Tuning`
(`Tuning::default()` is this target's one-thread preset). A plan is made once and reused: it takes
every length its transforms hold (`takes`).

| Level | Type | What it does |
|---|---|---|
| 1 | `Product` | big integers' `u64` limbs in, carried product `u64` limbs out (balanced 16-bit digits, half-length stages'-order real-FFT packing) |
| 2 | `Convolution` | two `Complex` (`f64`) sequences' linear or cyclic convolution |
| 2 | `SpectrumPlan` | `Complex` operands kept as spectra in stages' order, shifted/scaled signed sums made there, inverted once |

The entire public API is 10 names: `Complex`, `Product`, `Convolution`, `Shape`, `SpectrumPlan`,
`Spectrum`, `SpectrumStorage`, `Sign`, `FftError`, and `Tuning`. `cargo run --example api_tour`
exercises every name and checks every result.

### A product

```rust
use bigbits_fft::{Product, Tuning};

fn main() -> Result<(), bigbits_fft::FftError> {
    let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, u64::MAX]);
    let product = Product::new(a.len(), b.len(), &Tuning::default())?;
    let mut out = vec![0u64; product.out_len()]; // a.len() + b.len() - 1
    let mut scratch = vec![0u64; product.scratch_len()];
    let top = product.mul(&a, &b, &mut out, &mut scratch);
    assert_eq!((out, top), (vec![0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7], 7));
    Ok(())
}
```

`out` is at least `a.len() + b.len() - 1` limbs (`out_len`, for the lengths the plan was made for):
given just those, `mul` and `sqr` return the top limb; given more, they write it after them, zero
the rest, and return `0`. `Product::new_in(a, b, &mut tables, &tuning)` builds its twiddle tables
in caller-lent memory instead of the process cache.

### A convolution

```rust
use bigbits_fft::{Complex, Convolution, Shape, Tuning};

fn main() -> Result<(), bigbits_fft::FftError> {
    let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0), Complex::new(3.0, 0.0)];
    let y = [Complex::new(4.0, 0.0), Complex::new(5.0, 0.0)];
    let conv = Convolution::new(Shape::Linear { a: x.len(), b: y.len() }, &Tuning::default())?;
    let mut out = vec![Complex::ZERO; conv.len()];
    let mut scratch = vec![Complex::ZERO; conv.scratch_len()];
    conv.mul(&x, &y, &mut out, &mut scratch);
    for (got, want) in out.iter().zip([4.0, 13.0, 22.0, 15.0]) {
        assert!((got.re - want).abs() < 1e-12 && got.im.abs() < 1e-12);
    }
    Ok(())
}
```

`Shape::Cyclic { n }` convolves mod `z^n - 1` for any supported size `n = o * 2^k` with `o` in
`{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}`; `Convolution::cyclic_len(min)` returns the least valid `n >= min`.

### Spectra

```rust
use bigbits_fft::{Complex, Sign, SpectrumPlan, Tuning};

fn main() -> Result<(), bigbits_fft::FftError> {
    let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
    let y = [Complex::new(3.0, 0.0), Complex::new(4.0, 0.0)];
    let plan = SpectrumPlan::new(4, &Tuning::default())?;
    let w = plan.spectrum_len();
    let mut store = vec![Complex::ZERO; 3 * w];
    let (xs, rest) = store.split_at_mut(w);
    let (ys, acc) = rest.split_at_mut(w);
    let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
    let mut sum = plan.zeroed(acc);
    sum.mul_add(&sx, &sy);
    sum.mul_add_shifted(&sy, &sy, 1, 2.0, Sign::Minus);
    let mut out = [Complex::ZERO; 4];
    plan.invert(sum, &mut out);
    for (got, want) in out.iter().zip([3.0, -8.0, -40.0, -32.0]) {
        assert!((got.re - want).abs() < 1e-11 && got.im.abs() < 1e-11);
    }
    Ok(())
}
```

## Static callers & `no_std`

With `default-features = false`, the crate is `#![no_std]` with **zero dependencies** and zero heap
allocations. Every plan has a `new_in` constructor on caller-lent twiddle tables, and every buffer
is bounded at compile time by linear `SLOPE` / `EXTRA` constants (even slopes counting elements or
words per element/limb of each of two `N`-length operands: `SLOPE * N + EXTRA`):

| Plan | Buffer | Element | Constants | Bound (`N` by `N`) |
|---|---|---|---|---|
| `Product` | tables | `u64` | `TABLE_SLOPE`, `TABLE_EXTRA` | `14 N + 0` |
| `Product` | scratch | `u64` | `SCRATCH_SLOPE`, `SCRATCH_EXTRA` | `20 N + 0` |
| `Convolution` | tables | `Complex` | `TABLE_SLOPE`, `TABLE_EXTRA` | `4 N + 0` |
| `Convolution` | scratch | `Complex` | `SCRATCH_SLOPE`, `SCRATCH_EXTRA` | `6 N + 0` |
| `SpectrumPlan` | tables | `Complex` | `TABLE_SLOPE`, `TABLE_EXTRA` | `4 N + 0` |
| `SpectrumPlan` | spectrum | `Complex` | `SPECTRUM_SLOPE`, `SPECTRUM_EXTRA` | `4 N + 1` |

```rust
use bigbits_fft::{FftError, Product, Tuning};

#[repr(C)]
struct Words<const N: usize, const K: usize, const E: usize> {
    rows: [[u64; N]; K],
    extra: [u64; E],
}

impl<const N: usize, const K: usize, const E: usize> Words<N, K, E> {
    const fn new() -> Self {
        Words { rows: [[0; N]; K], extra: [0; E] }
    }
    fn words(&mut self) -> &mut [u64] {
        unsafe { std::slice::from_raw_parts_mut((self as *mut Self).cast(), K * N + E) }
    }
}

fn mul<const N: usize>(a: &[u64; N], b: &[u64; N]) -> Result<[[u64; N]; 2], FftError> {
    let mut tables = Words::<N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new();
    let mut scratch = Words::<N, { Product::SCRATCH_SLOPE }, { Product::SCRATCH_EXTRA }>::new();
    let mut out = [[0u64; N]; 2];
    let product = Product::new_in(N, N, tables.words(), &Tuning::preset(1))?;
    product.mul(a, b, out.as_flattened_mut(), scratch.words());
    Ok(out)
}

fn main() -> Result<(), FftError> {
    assert_eq!(mul(&[u64::MAX; 2], &[u64::MAX; 2])?, [[1, 0], [u64::MAX - 1, u64::MAX]]);
    Ok(())
}
```

## Targets & SIMD

- **AArch64**: NEON (`float64x2_t`, 2 `f64` lanes, hardware FMA, `vld2q_f64`/`vst2q_f64`, `vrndnq_f64`).
- **x86-64**: AVX-512F (8 `f64` lanes, FMA) and AVX2+FMA (4 `f64` lanes, in-lane unpack layout with zero cross-lane permutes in wide passes), either compiled in (`-C target-cpu=native` / `-C target-feature=+avx512f`) or detected at runtime via `core`-only CPUID + XCR0 (works in `no_std`).
- **WebAssembly**: `wasm32` with `simd128` (`v128`, 2 `f64` lanes) and scalar fallback without `simd128`.
- **Supported sizes (Pass 1)**: `o * 2^k` for `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}` (radix-2/4 core under up to three outer radix-3, radix-5 and radix-7 stages).

## Building and testing

```bash
cargo test
cargo test --release
cargo test --test no_heap
cargo test --no-default-features --test no_std
cargo test --doc
cargo run --example api_tour
cargo bench --bench fft
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
  RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
```
