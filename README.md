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
| 2 | `limb::SpectrumPlan` | big integers' `u64` limbs kept as spectra on `Product`'s transforms (`bigbits-ntt`'s `SpectrumPlan`), shifted signed sums of products made there, each proven exact and inverted once into limbs or `bigbits-ntt`'s columns |

The entire public API is 11 names: `Complex`, `Product`, `Verification`, `Convolution`, `Shape`,
`SpectrumPlan`, `Spectrum`, `SpectrumStorage`, `Sign`, `FftError`, and `Tuning`, and the `limb`
module, whose `SpectrumPlan`, `Spectrum`, `SpectrumStorage` and `Sign` are `bigbits-ntt`'s names
(so BigBits switches with `use bigbits_fft::limb as fft`). `cargo run --example api_tour`
exercises every name and checks every result.

### A product

```rust
use bigbits_fft::{Product, Tuning};

fn main() -> Result<(), bigbits_fft::FftError> {
    let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, u64::MAX]);
    let product = Product::new(a.len(), b.len(), &Tuning::default())?;
    let mut out = vec![0u64; product.out_len()]; // a.len() + b.len() - 1
    let mut scratch = vec![0u64; product.scratch_len()];
    let top = product.mul(&a, &b, &mut out, &mut scratch)?;
    assert_eq!((out, top), (vec![0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7], 7));
    Ok(())
}
```

`out` is at least `a.len() + b.len() - 1` limbs (`out_len`, for the lengths the plan was made for):
given just those, `mul` and `sqr` return the top limb; given more, they write it after them, zero
the rest, and return `0`. `mul` and `sqr` return a `Result`: past the guaranteed range below, a
call can return `FftError::Unproven`. `Product::new_in(a, b, &mut tables, &tuning)` builds its
twiddle tables in caller-lent memory instead of the process cache.

#### Exact by proof

Every product `mul` and `sqr` return is exact, on every backend and under every `Tuning`.
`bound.rs` bounds each coefficient's distance from its integer before rounding by
`K(m) u ||a||_2 ||b||_2`, where `u = 2^-53`, `a` and `b` are the balanced digit vectors, and `m` is
the transform length. The bound is built from:

- **Per-stage constants.** Each butterfly's rounding constant is derived mechanically: a symbolic
  `Lanes` runs the real kernel code and tracks every rounding.
- **Twiddles.** Every table entry is a once-rounded double-double product, within
  `(sqrt(2)/2) u + 2^-83` of its root.
- **Composition.** A 2-norm recurrence covers the forward transforms, a bilinear bound the
  recombination, and a one-path-per-output argument the backward transform, so that `K` grows only
  with `log m`.

With the worst-case digit norm `2^30 (4 len + 3)`, the bound sets three ranges by lengths alone.
It scales with `sqrt(len_a len_b)`:

- **Guaranteed** (worst-case bound below `1/2`): every operand's product is exact, so every call
  returns `Ok`. Squares go up to 4096 limbs per operand, and lopsided products much further
  (`64 x 160,000`, `1000 x 15,000`). When the least transform size cannot guarantee a pair, the
  plan moves to a larger one within the same table and scratch slopes, if one can. Where a
  target's measured costs show a larger size of the same tier, within the same slopes, to be
  faster (AArch64 with `fcma`), the plan takes it; a pair's tier never changes.
- **Checked** (worst-case bound below `2`): squares up to 15,809 limbs, and lopsided products to
  `1000 x 162,000` or `64 x 2,000,000`. Each call computes the bound from its operands' actual
  digit norms, exactly. Below `1/2` the product is exact. In `[1/2, 1)`, the scale step measures
  every coefficient's distance `d` from the integer it rounds to, and `bound + d < 1` proves every
  coefficient exact. In testing, random operands have always passed, with at least a third of the
  margin to spare, because their digit norms sit about 3x below the worst case. Operands with long
  runs of near-`±2^15` balanced digits (`0x7FFF..`, `0x8000..`) can fail formal checking: under
  the default `Verification::Exact` they return `FftError::Unproven` (send to `bigbits-ntt`), or
  with `with_verification(Verification::Bits*)` they fall back to probabilistic prime verification.
- **Verifiable** (past the formal checked range, within the safe `2^50` coefficient-magnitude
  carry ceiling): squares up to `Product::MAX_VERIFIABLE_SQUARE_LIMBS` (262,143 limbs) and lopsided
  products with `min(len_a, len_b) <= 262,143`. The formal rounding certificate still runs first
  (certifying sparse/small-digit operands at zero extra cost); otherwise `Verification::Exact`
  returns `FftError::Unproven` before any transform, while an opted-in probabilistic tier
  (`Bits40`, `Bits80`, `Bits120`, `Bits160`, `Bits200`, bounding worst-case false-accept
  probability by `2^-b` via random 63-bit primes from `[2^62, 2^63)`) runs the FFT with a `2^50`
  coefficient-range guard and checks the complete carried candidate, returning
  `FftError::VerificationFailed` on any mismatch so the caller can retry with `bigbits-ntt`.
- **Refused**: past the `2^50` arithmetic ceiling `Product::new` and its siblings return
  `FftError::Imprecise` (or `FftError::TooLarge` once no transform within the crate's linear
  buffer bounds holds the limbs at all); multiply with `bigbits-ntt`.

`takes` applies the `2^50` arithmetic check to every pair of lengths the transform holds.

The tiers are public and decided by the plan's own search, from lengths alone, in `const` context
too. A dispatcher can ask before planning:

```rust
use bigbits_fft::{Product, Tuning, Verification};

const SQ: usize = Product::MAX_SQUARE_LIMBS; // 4096: the longest guaranteed square
const _: () = assert!(Product::is_guaranteed(SQ, SQ) && Product::is_checked(SQ + 1, SQ + 1));

fn main() -> Result<(), bigbits_fft::FftError> {
    assert_eq!(Product::MAX_CHECKED_SQUARE_LIMBS, 15_809); // formal checked tier ceiling
    assert_eq!(Product::MAX_VERIFIABLE_SQUARE_LIMBS, 262_143); // safe 2^50 candidate ceiling
    assert!(Product::is_verifiable(65_536, 65_536));
    assert!(!Product::is_verifiable(300_000, 300_000)); // refused (Imprecise)

    // A plan guarantees the lengths it was made for, yet `takes` longer pairs that it checks or verifies.
    let plan = Product::new(1000, 15_000, &Tuning::default())?;
    assert!(Product::is_guaranteed(1000, 15_000) && plan.guarantees(1000, 15_000));
    assert!(plan.takes(8192, 8192) && !plan.guarantees(8192, 8192));
    // Opt into probabilistic prime verification (e.g., <= 2^-120 false-accept bound).
    let prob = plan.with_verification(Verification::Bits120);
    assert_eq!(prob.verification(), Verification::Bits120);
    // Its transform, to price it: 32,768 complex points of two 16-bit digits each.
    assert_eq!(plan.transform_len(), 32_768);
    Ok(())
}
```

`transform_len` counts complex points: a limb is four balanced 16-bit digits, each point packs two
into the half-length real FFT, so a plan takes pairs with `4 (len_a + len_b) <= 2 transform_len`.
A `mul` runs at most two forward transforms of that length and one backward; a `sqr` one of each.
A cached plan (`Product::new`) may instead multiply a lopsided pair in chunks of the longer
operand, on smaller transforms: the shorter operand is transformed once, and each chunk is one
forward, one backward and an exact overlap-add of its limbs. Every chunk is guaranteed exact by
the same bound, so a chunked call never returns `Unproven`, and the product is the same. It is
chosen per call from the target's measured costs where it is faster by a margin (AArch64 with
`fcma`, measured on an Apple M1: 1.1-1.2x at `len_b = 8 len_a`, up to 1.6x at `100 x 10,000`);
targets whose chunk costs are not measured, and lent plans (`new_in`), always run the whole
product, so past the guaranteed range they may return `Unproven` where a chunked call returns `Ok`.

The precision suite (`src/precision_tests.rs`) checks every step against independent
high-precision references:

- a 124-bit fixed-point trigonometry with π from Machin's formula;
- a double-double DFT;
- adversarial digit families (constant, alternating, square waves at stage frequencies, lifted
  top digits, operand times its reverse, and hill-climbed signs), at each odd part's largest
  accepted square.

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
use bigbits_fft::{Complex, Shape, Sign, SpectrumPlan, Tuning};

fn main() -> Result<(), bigbits_fft::FftError> {
    let x = [Complex::new(1.0, 0.0), Complex::new(2.0, 0.0)];
    let y = [Complex::new(3.0, 0.0), Complex::new(4.0, 0.0)];
    let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &Tuning::default())?;
    let w = plan.spectrum_len();
    let mut store = vec![Complex::ZERO; 3 * w];
    let (xs, rest) = store.split_at_mut(w);
    let (ys, acc) = rest.split_at_mut(w);
    let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
    let mut sum = plan.zeroed(acc);
    sum.mul_add(&sx, &sy);
    sum.sqr_add_shifted(&sy, 1, 2.0, Sign::Minus);
    assert!(sum.error_bound() < 1e-12);
    let mut out = [0i64; 4];
    plan.invert_i64(sum, &mut out)?;
    assert_eq!(out, [3, -8, -40, -32]);
    Ok(())
}
```

`SpectrumPlan` takes the same [`Shape`] as `Convolution`: `Shape::Linear { a, b }` or
`Shape::Span { len }` for non-wrapping linear/middle-product spectra, and `Shape::Cyclic { n }`
for wraparound spectra mod `z^n - 1` (including `conj`, `mul_conj_assign`, and `mul_conj_add`).
Every `Spectrum` tracks a rigorous upper bound on its post-inversion floating-point error
(`error_bound`, tightened dynamically via fused SIMD norm measurements across chained products
and cancelling sums). Integer-valued and Gaussian-integer spectra can be inverted with an
exactness proof via `invert_exact`, `invert_band_exact`, `invert_i64`, and `invert_band_i64`.
They return `FftError::UnprovenSpectrum` before running the backward FFT if `error_bound() >= 1`,
leaving `out` untouched, or after it if a bound in `[0.5, 1)` plus the measured rounding distance
reaches 1 or a value reaches `2^53`; `out` is then unspecified. `invert`, `invert_band`,
`invert_real` and `invert_band_real` invert approximately. `Sign` composes with a signed `scale`:
`add_shifted(&x, 0, -2.0, Sign::Minus)` adds `2 x`.

### Limb spectra

```rust
use bigbits_fft::limb::{Sign, SpectrumPlan};
use bigbits_fft::Tuning;

fn main() -> Result<(), bigbits_fft::FftError> {
    // x = 3 + 2^64 and y = 5, on a plan of 3 limbs for the weight of `x y` and `y^2`.
    let (x, y) = ([3u64, 1], [5u64]);
    let terms = SpectrumPlan::term_weight(2, 1) + SpectrumPlan::term_weight(1, 1);
    let plan = SpectrumPlan::new(3, terms, &Tuning::default())?;
    let w = plan.spectrum_len();
    let mut store = vec![0u64; 3 * w];
    let (xs, rest) = store.split_at_mut(w);
    let (ys, acc) = rest.split_at_mut(w);
    let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
    // x y + 2^64 y^2 = 15 + 30 B (B = 2^64), carried into limbs.
    let mut sum = plan.zeroed(&mut *acc);
    sum.mul_add(&sx, &sy);
    sum.mul_add_shifted(&sy, &sy, 64, Sign::Plus);
    assert!(sum.error_bound() < 0.5);
    let mut out = [0u64; 4];
    assert_eq!(plan.invert_carried(sum, 0, &mut out)?, 0);
    assert_eq!(out, [15, 30, 0, 0]);
    // x y - 2^64 y^2 = 15 - 20 B, as `bigbits-ntt`'s columns: limbs under a signed 192-bit top.
    let mut sum = plan.zeroed(acc);
    sum.mul_add_terms(&[(&sx, &sy, 0, Sign::Plus), (&sy, &sy, 64, Sign::Minus)]);
    let (mut lo, mut mid, mut hi) = ([0u64; 2], [0u64; 2], [0u64; 2]);
    plan.invert(sum, &mut lo, &mut mid, &mut hi)?;
    assert_eq!((lo, mid, hi), ([15, 20u64.wrapping_neg()], [0, u64::MAX], [0, u64::MAX]));
    Ok(())
}
```

`bigbits_fft::limb` keeps big integers' spectra between calls, as `bigbits-ntt`'s `SpectrumPlan`
does: each operand is transformed once (`forward`: `Product`'s balanced 16-bit digits and
half-length packing, the same kernels and bits), products and sums of products, shifted by any
number of bits and signed, are made in the spectrum (`mul_assign`, `square`, `mul_add`,
`mul_add_shifted`, `mul_add_terms`), and each result is brought back once: carried into limbs with
a signed carry (`invert_carried`, for middle products and `B^m - 1` folds), or as `bigbits-ntt`'s
`(lo, mid, hi)` columns (`invert`, `invert_band`), so the same accumulation code takes either.
`SpectrumPlan::new(len, terms)` plans results of `len` limbs on the least transform `Product`'s
search considers for `len + 1` (`Product` itself may take a faster one);
`cyclic(m, terms)` plans them modulo `B^m - 1` on exactly `4 m` digits (`cyclic_len` gives the
sizes). `transform_len` counts complex points, as `Product`'s does: at least `2 (len + 1)` on a
linear plan, exactly `2 m` on a cyclic one. A spectrum's degree is at most 2: an operand's
transform multiplies once.

`terms` is a weight budget: a product of `a`- and `b`-limb operands weighs
`term_weight(a, b) = ceil(sqrt((4a + 3)(4b + 3)))`, and a shift of `16 j + rho` bits `2^rho` times
that. Every spectrum carries an exact upper bound on its error (`error_bound`), and every inversion
proves its limbs or returns `FftError::Unproven`, from the bound alone before any transform (the
limbs untouched) or after it from the measured rounding (the limbs then unspecified):
- **guaranteed** (`guaranteed()`): every single product within the budget, always `Ok`;
- **checked** per call: sums and shifted terms, and plans past the guarantee, from the operands'
  norms: on a guaranteed plan each operand's bound from its length alone (`2^30 (4 limbs + 3)`, the
  most its digits reach), on any other its exact digit norm, summed as it is decomposed (so a plan
  with a larger `terms`, past the guarantee, can prove a sum or shifted term that a guaranteed plan
  refuses);
- **refused** at plan time past what a check can reach: `FftError::Imprecise`.

| Use | Guaranteed | Checked |
|---|---|---|
| middle product `long[2s - 1] x short[s]` (`new(2s, term_weight(2s - 1, s))`) | `s` to 2,990 | to 10,642 |
| square modulo `B^m - 1` (`cyclic(m, term_weight(m, m))`) | `m` to 4,096 | to 14,336 |

Past them, and for every `Unproven`, use an NTT.

## Multithreading (`rayon`)

With the default `rayon` feature (a no-op on `wasm32`, or omitted via `--no-default-features --features std`
for zero-dependency `std`), pass `Tuning::preset(threads)` (`threads >= 2`) to parallelize across the
caller's active `rayon` thread pool:

- **`Tuning::default()` (`Tuning::preset(1)`)** is strictly single-threaded: it never touches `rayon`,
  never initializes a thread pool, and allocates nothing on lent plans.
- **Outer work first, then inside transforms**: `Product::mul` and `Convolution::mul` run both forward
  transforms in parallel (`par_pair_from`), lopsided chunked products partition chunks into contiguous
  parallel bands inside the caller's `scratch` (`par_chunk_from`), single large FFTs peel cache-line-aligned
  top slabs and run depth-first thread-local sub-blocks (`par_fft_from`, `par_fft_grain`), and linear
  pre-/post-transform passes (`decompose`, `recombine`, `scale_and_accumulate`, `verify`, `Spectrum` ops)
  scale past `par_linear_from`.
- **Bit-identical**: every output is bit-identical across thread counts (`1, 2, 3, 4, ...`).

## Static callers & `no_std`

With `default-features = false`, the crate is `#![no_std]` with **zero dependencies** and zero heap
allocations. Every plan has a `new_in` constructor on caller-lent twiddle tables, and every buffer
is bounded at compile time by linear `SLOPE` / `EXTRA` constants (even slopes counting elements or
words per element/limb of each of two `N`-length operands: `SLOPE * N + EXTRA`). A buffer may
start anywhere: each plan starts its data on a 64-byte boundary, so vector loads never straddle a
cache line. On transforms of 1024 points and more, `Product`'s scratch, `SpectrumPlan`'s spectra
and `Convolution`'s scratch also start half a 4 KiB page from the plan's tables, so that no
twiddle load waits on an unrelated store at the same page offset (4K aliasing on x86-64). That
start is chosen on each call from where the buffers are, so wherever they are lent those buffers
run alike, and every placement gives the same bits; the room it takes is in the lengths and the
bounds (`Product`'s scratch `EXTRA` of 511 words is mostly that room). Two buffers are used where
they lie: a `Convolution` whose length is its transform size (every cyclic one) transforms one
operand in the caller's `out`, and `limb::Spectrum` storage starts on its first 64-byte boundary
only. Smaller transforms also start their data on the first boundary, so their speed may still
depend on where the caller puts the buffers.

| Plan | Buffer | Element | Constants | Bound (`N` by `N`) |
|---|---|---|---|---|
| `Product` | tables | `u64` | `TABLE_SLOPE`, `TABLE_EXTRA` | `14 N + 49` |
| `Product` | scratch | `u64` | `SCRATCH_SLOPE`, `SCRATCH_EXTRA` | `20 N + 511` |
| `Convolution` | tables | `Complex` | `TABLE_SLOPE`, `TABLE_EXTRA` | `4 N + 18` |
| `Convolution` | scratch | `Complex` | `SCRATCH_SLOPE`, `SCRATCH_EXTRA` | `6 N + 3` |
| `SpectrumPlan` | tables | `Complex` | `TABLE_SLOPE`, `TABLE_EXTRA` | `4 N + 18` |
| `SpectrumPlan` | spectrum | `Complex` | `SPECTRUM_SLOPE`, `SPECTRUM_EXTRA` | `4 N + 4` |
| `limb::SpectrumPlan` | tables | `u64` | `TABLE_SLOPE`, `TABLE_EXTRA` | `7 len + 56` (`len` limbs) |
| `limb::SpectrumPlan` | spectrum | `u64` | `SPECTRUM_SLOPE`, `SPECTRUM_EXTRA` | `5 len + 12` (`len` limbs) |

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
        unsafe { core::slice::from_raw_parts_mut((self as *mut Self).cast(), K * N + E) }
    }
}

fn mul<const N: usize>(a: &[u64; N], b: &[u64; N]) -> Result<[[u64; N]; 2], FftError> {
    let mut tables = Words::<N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new();
    let mut scratch = Words::<N, { Product::SCRATCH_SLOPE }, { Product::SCRATCH_EXTRA }>::new();
    let mut out = [[0u64; N]; 2];
    let product = Product::new_in(N, N, tables.words(), &Tuning::preset(1))?;
    product.mul(a, b, out.as_flattened_mut(), scratch.words())?;
    Ok(out)
}

fn main() -> Result<(), FftError> {
    assert_eq!(mul(&[u64::MAX; 2], &[u64::MAX; 2])?, [[1, 0], [u64::MAX - 1, u64::MAX]]);
    Ok(())
}
```

## Targets & SIMD

- **AArch64**: NEON (`float64x2_t`, 2 `f64` lanes, hardware FMA, `vld2q_f64`/`vst2q_f64`, `vrndnq_f64`).
- **x86-64**: AVX-512F (8 `f64` lanes, FMA) and AVX2+FMA (4 `f64` lanes, in-lane unpack layout with zero cross-lane permutes in wide passes), either compiled in (`-C target-cpu=native` / `-C target-feature=+avx512f`) or detected at runtime via `core`-only CPUID + XCR0 (works in `no_std`). Runtime detection runs AVX-512F CPUs on the AVX2+FMA kernels; only builds compiled with `avx512f` use AVX-512.
- **WebAssembly**: `wasm32` with `simd128` (`v128`, 2 `f64` lanes) and scalar fallback without `simd128`.
- **Supported sizes (Pass 1)**: `o * 2^k` for `o` in `{1, 3, 5, 7, 9, 15, 21, 25, 27, 45}` (radix-2/4 core under up to three outer radix-3, radix-5 and radix-7 stages).

## Building and testing

```bash
cargo test
cargo test --release
cargo test --release precision -- --nocapture  # prints how close each step comes to its bound
cargo test --test no_heap
cargo test --no-default-features --test no_std
cargo test --no-default-features --features std
cargo test --release --test threads
cargo test --doc
cargo run --example api_tour
cargo run --release --example tune_threads -- scaling
cargo bench --bench fft
CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings scripts/wasi-run.mjs" \
  RUSTFLAGS="-C target-feature=+simd128" cargo test --release --target wasm32-wasip1 --lib
```
