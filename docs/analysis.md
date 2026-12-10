# `bigbits-fft` Codebase Analysis

**Scope:** Read-only audit of `/home/aidan/Programing/bigbits-fft` across four independent review tracks: **API Consistency**, **Backend Performance**, **BigBits Integration**, and **Correctness & Soundness**.  
**Tree state:** Analyzed against the current working tree (`HEAD` `43edcc9` plus uncommitted working-tree refactors across all 12 `src/*.rs` files). All line numbers, symbols, and code paths were verified directly against the current `src/` files.  
**External repo note:** `bigbits-ntt` and `BigBits` are outside this workspace. Parity and integration expectations are inferred from in-repo documentation, comments, and examples, with items requiring direct verification against `bigbits-ntt` / `BigBits` explicitly marked **[Cross-check]** and collected in [Section 5](#5-items-to-cross-check-against-bigbits-ntt--bigbits).

> **Second pass (2026-12-07):** [Section 6](#6-second-pass-2026-12-07-verification-against-bigbits-ntt-and-bigbits) re-checks every finding below against `bigbits-ntt` and `BigBits`, which are both available beside this repo, and gives a verdict and corrected severity for each ID. It adds new findings (`API2-`, `PERF2-`, `INT2-`, `COR2-`), answers every Section 5 cross-check, and replaces the priority table below with [§6.2](#62-revised-priorities). Where Section 6 disagrees with Sections 1–5, Section 6 wins.

---

## Executive Summary

The crate has a strong foundation: a compact 10-name public surface, zero runtime dependencies, sound `Product` exactness proofs and SIMD lane layouts, and three rounds of profile-guided optimization. However, the audit uncovered **several confirmed soundness bugs in `Spectrum`'s error-bound machinery**, **size-validation holes that turn promised `FftError::TooLarge` errors into panics**, **significant friction points for integrating into `BigBits` alongside `bigbits-ntt` and replacing `rustfft`**, and **clear remaining performance bottlenecks** (including a few post-pass cleanup regressions and an unoptimized AVX-512F backend).

### Top Priority Findings Across All Categories

| ID | Category | Severity | Summary | Primary Locations |
|---|---|---|---|---|
| **COR-C1** | Correctness / API | **Critical** | Poisoned zero-reach `Spectrum` loses `POISON` on subsequent accumulation, letting `invert_i64`/`invert_exact` return `Ok(())` after absorbing `NaN`/`Inf`. | `src/spectrum.rs:290,459,538,560,607,708,741`; `src/bound.rs:465,580` |
| **COR-C2** | Correctness | **Critical** | `SpectrumError::scale_real` & `add_linear` set `floor = 0.0` for `is_exact_pow2(scale)` even when `\|scale\| < 1`, violating `error_bound()` on subnormal/zero underflow (amplifiable to `8.1e126` actual error with `error_bound() == 0.0`). | `src/bound.rs:377-379,468-471` |
| **COR-C3** | Correctness | **Critical** | `SpectrumError::mul_add_term`/`accumulate_term` fails to scale pre-scaling `cmul`/`csqr` subnormal underflow by `\|scale\|` (`9.3e14x` `error_bound()` violation). | `src/bound.rs:437,606`; `src/spectrum.rs:1335,1677` |
| **COR-C4** | Correctness | **Critical** | `ShiftBases` when `!prescaled` (`\|scale\| < 2^-500` or `> 2^500`) collapses subnormal scales (`1.09e7x` violation), omits `+1u` rounding, and can overflow to `±Inf` without poisoning `tighten_measured`. | `src/spectrum.rs:1520,1582,1684`; `src/bound.rs:346` |
| **API-C2 / INT-H9** | API / Correctness / Integration | **Critical** | `plan_shape` / `find_fft_size` accept sizes exceeding `DYN_FFT_CACHE` (`MAX_TWOS = 32`), `RootOracle` (`64^6`), and `isize::MAX` bytes, and `complex_scratch_points` silently saturates — causing panics instead of `FftError::TooLarge`. | `src/size.rs:92-103,167-204`; `src/twiddles.rs:165,843,885-941` |
| **INT-C1 / API-H1** | Integration / API | **Critical** | No up-front Guaranteed vs. Checked vs. Refused dispatch API or `const fn` sizing (`MAX_SQUARE_LIMBS`/`MAX_CHECKED_SQUARE_LIMBS` are `#[cfg(test)]`; `Product::takes` silently crosses from Guaranteed into Checked). | `src/product.rs:576-641`; `src/bound.rs:684,742-745` |
| **INT-C2 / API-H3** | Integration / API | **Critical** | `invert_exact`/`invert_i64` consume `Spectrum` by value even on pre-FFT `Err`, clobber `out` on late rejection, and collapse 6 failure modes into `UnprovenSpectrum { len }` (`Product::mul` also leaves `out` partially clobbered on late `Unproven`). | `src/spectrum.rs:305-373`; `src/product.rs:486,521`; `src/size.rs:30-34,53-56` |
| **INT-C3** | Integration | **Critical** | Missing `alloc` feature blocks `#![no_std]` + `alloc` builds (no `Vec<Complex>` `SpectrumStorage`, no heap-owned plans). | `Cargo.toml:11-16`; `src/spectrum.rs:418-423` |
| **INT-C4** | Integration / Performance | **Critical** | `SpectrumPlan` lacks half-length real-FFT packing (2× work & RAM), `u64`-limb ingestion/carry-out, and owned/storable spectra — major gap for replacing `rustfft` in BigBits. | `src/spectrum.rs:71-80,195-223,305-338,429-436` |
| **COR-H1** | Correctness | **High** | `vmax` / `reduce_max_vec` / `f64::max` silently swallow `NaN` across scalar, x86-64, and Wasm backends, defeating `max_sq*.is_nan()` checks and certified rounding guards. | `src/simd.rs:804,1020,1398,1853`; `src/spectrum.rs:864-872`; `src/bound.rs:346,533,581` |
| **PERF-H1..H5** | Performance | **High** | Top remaining backend bottlenecks: radix-4/leaf-16 + 4K-aliasing (`69–81%` of FFT/Prod), scalar twiddle post-passes (`69%` of `new_in_fft_65536`), `Spectrum` norm/shuffle overhead (`35%` of `add_plain`), scalar `forward_real`/`i64` stores (`23–27%`), and AVX-512F missing every fast hook (`3.6x` shuffles:FMAs, scalar `scale_and_accumulate`). | `src/transform.rs`, `src/twiddles.rs`, `src/spectrum.rs`, `src/simd.rs` |

---

## 1. API Analysis

### Cross-Plan Public Surface Matrix

The public API exports 10 top-level names (`Complex`, `Product`, `Convolution`, `Shape`, `SpectrumPlan`, `Spectrum`, `SpectrumStorage`, `Sign`, `FftError`, `Tuning`) plus `#[doc(hidden)] pub mod dev`.

| Aspect | `Product<'t>` | `Convolution<'t>` | `SpectrumPlan<'t>` |
|---|---|---|---|
| Constructor (`std`) | `new(len_a, len_b, &Tuning)` | `new(Shape, &Tuning)` | `new(Shape, &Tuning)` |
| Lent constructor | `new_in(len_a, len_b, &mut [u64], &Tuning)` | `new_in(Shape, &mut [Complex], &Tuning)` | `new_in(Shape, &mut [Complex], &Tuning)` |
| Table sizing | `table_len(len_a, len_b, _tuning: &Tuning)` | `table_len(Shape)` | `table_len(Shape)` |
| Buffer unit | `u64` words | `Complex` points | `Complex` points |
| Output length query | `out_len(&self)` (no `is_empty()`, no `lens()`) | `len(&self)`, `is_empty()`, `shape()` | `len(&self)`, `is_empty()`, `shape()` |
| `out.len()` contract | `>= a.len() + b.len() - 1` (call-dependent) | `== self.len()` (exact plan len) | `<= self.len()` (prefix/band) |
| Capability query | `takes(&self, len_a, len_b)` | `takes(&self, x, y)` | `takes(&self, len)` |
| Cyclic helper | N/A | `cyclic_len(min)` | `cyclic_len(min)` |
| Internal FFT size | Private (`digits`) | Private (`size`) | Private (`size`, yet referenced in `shift` docs) |
| Error/precision query | None (hidden in `dev::product_error_bound`) | None | `forward_error_factor()`, `backward_error_factor()`, `Spectrum::error_bound()` |
| Operation return | `Result<u64, FftError>` | `()` | `()` (`invert*`) / `Result<(), FftError>` (`invert*_exact`, `invert*_i64`) |

### Critical

#### API-C1. Poisoned zero-reach `Spectrum` violates its `is_zero()` / `POISON` state machine
- **Locations:** `src/spectrum.rs:290-293, 459-461, 538-544, 560-566, 607-620, 708-715, 741-759`; `src/bound.rs:465, 580`
- **Issue:** `Spectrum::is_zero()` returns `self.reach == 0` even when `self.err == SpectrumError::POISON`, so `is_zero() == true` coexists with `error_bound() == +Inf`, `invert_band` writes finite zeros instead of `NaN`, and any subsequent accumulation treats `self` as `fresh == true` and erases `POISON`. *(Full root cause, repro trace, and fix in [COR-C1](#cor-c1-poisoned-zero-reach-spectrum-loses-poison-on-subsequent-accumulation-allowing-invert_i64invert_exact-to-return-ok-on-a-nan-spectrum).)*

#### API-C2. `Convolution` and `SpectrumPlan` accept sizes at plan time that panic at execution or silently saturate `scratch_len()`
- **Locations:** `src/size.rs:92-103, 132-145, 167-169, 199-204`; `src/twiddles.rs:106, 165, 843, 885-890, 911, 940-941`; `src/simd.rs:359-362`
- **Issue:** `README.md:10` and `src/size.rs:11` promise plan constructors reject unsupported sizes up front via `FftError::TooLarge`. However, `plan_shape` and `find_fft_size` ignore four hard lower-level limits:
  1. `DynFftTables` fixes `MAX_TWOS = 32` (`top_rad2` len 16, `stages` len 32): `Shape::Cyclic { n: 1 << 33 }` returns `Ok`, then panics OOB at `src/twiddles.rs:911, 941`; `3 << 32` panics at `unreachable!` in `stage_slot` (`src/twiddles.rs:888`).
  2. `RootOracle::init` fixes `ORACLE_LEVELS = 6` (`64^6 = 2^36`): any `n > 2^36` returns `Ok` from `new`/`table_len`/`cyclic_len` and panics at `assert!(levels <= ORACLE_LEVELS)` (`src/twiddles.rs:165`).
  3. `sin_cos_dd_on` requires `(n as u64) < (1u64 << 53)` (`src/simd.rs:359-362`).
  4. `complex_scratch_points`, `fft_table_points`, and `spectrum_points` (`src/size.rs:167-204`) use `saturating_*`, silently saturating to `usize::MAX` instead of returning `TooLarge` (and never check `isize::MAX` byte limits on 32-bit/`wasm32`).
- **Recommendation:** Enforce a single checked ceiling inside `plan_shape` and `find_fft_size` covering `MAX_TWOS`, `64^6`, `< 2^53`, and non-overflowing byte/element counts (`<= isize::MAX` bytes).

### High

#### API-H1. Missing pre-flight precision-tier queries and square-limit constants on `Product`
- **Locations:** `src/product.rs:591-729, 733`; `src/bound.rs:684, 742-745`; `src/lib.rs:49`; `CLAUDE.md:75`; `examples/api_tour.rs:273`; `benches/fft.rs:106`
- **Issue:** `CLAUDE.md:75` treats `MAX_SQUARE_LIMBS` (`4096`) and `MAX_CHECKED_SQUARE_LIMBS` (`15_809`) as public contracts, yet both are `#[cfg(test)] pub(crate)`. There is no public API (static or on `Product`) to ask whether `(len_a, len_b)` is Guaranteed vs. Checked vs. Refused without constructing a plan (and even after construction you cannot query which tier applies). `Product::takes` (`src/product.rs:636-641`) tests `CHECKED_NORM_LIMIT`, silently accepting calls that drop out of Guaranteed mode into Checked mode.
- **Recommendation:** Export `Product::MAX_SQUARE_LIMBS`, `Product::MAX_CHECKED_SQUARE_LIMBS`, `Product::guarantees(&self, len_a, len_b)`, and static `const fn` pre-flight queries (`can_guarantee` / `can_check` / `exactness`).

#### API-H2. `SpectrumStorage<'a>` disables implicit `&mut` reborrowing and is narrower than `&'a mut [Complex]`
- **Locations:** `src/spectrum.rs:171, 180, 195, 211, 395-425`; `tests/no_std.rs:155, 176, 195`; `tests/no_heap.rs:159, 164`
- **Issue:** Every other lent-buffer API takes `&mut [u64]` or `&mut [Complex]` (supporting automatic coercions and reborrowing). `SpectrumPlan::{zeroed, forward*}` take generic `impl SpectrumStorage<'a>`, which disables automatic `&mut` reborrowing — forcing callers to write `&mut *acc_s` when reusing a slice (seen in `tests/no_std.rs:155, 176, 195` and `tests/no_heap.rs:159, 164`) — while rejecting `&mut Box<[Complex]>`, `alloc::vec::Vec<Complex>` in `no_std`, and custom `DerefMut` wrappers.
- **Recommendation:** **[Cross-check]** against `bigbits-ntt`. If `bigbits-ntt` does not need a generic trait for multi-prime/owned storage, prefer plain `&'a mut [Complex]` (or `&'a mut (impl SpectrumStorage + ?Sized)` so `&'a mut` preserves automatic reborrowing).

#### API-H3. `invert_exact`/`invert_i64` consume `Spectrum` on fast-fail `Err` and overload `UnprovenSpectrum`
- **Locations:** `src/spectrum.rs:305-373`; `src/size.rs:30-34, 53-56`
- **Issue:**
  1. Even when `invert_band_certified` rejects *before* running the backward FFT (`src/spectrum.rs:353-355`, leaving `s.points` untouched), `s` was moved by value and dropped — callers cannot inspect why it failed or fall back to approximate `plan.invert(s, ...)`. There is also no `Spectrum::can_invert_exact()` / `can_invert_i64()` pre-check.
  2. `FftError::UnprovenSpectrum { len }` always records `self.len` (even for short bands) and prints `"...; use an NTT"` (`src/size.rs:55`), merging six distinct causes: `bound >= 1.0`, post-IFFT `bound + max_dist >= 1.0` (which clobbers `out`), `!is_exact_int()`, `!is_exact_real()` on `invert_i64`, `|val| >= 2^53`, and `NaN`/`Inf`. Advising `"use an NTT"` when the user passed `1.5` or `1 + 2i` is misleading.
- **Recommendation:** Add `Spectrum::can_invert_exact()` / `can_invert_i64()` pre-checks, consider returning `(s, err)` or non-destructive fallback when pre-FFT rejected, and clarify `UnprovenSpectrum` (which is already `#[non_exhaustive]`) with a reason or cleaner message.

#### API-H4. `SpectrumPlan::check_plan` and `Spectrum::same` ignore `len` differences between linear/span plans sharing `size`
- **Locations:** `src/spectrum.rs:375-392, 486-488, 801-808`
- **Issue:** Both check only `size == other.size && is_cyclic() == other.is_cyclic()`, omitting `len`. Thus `Shape::Span { len: 10 }` (`size = 12`) and `Shape::Span { len: 12 }` (`size = 12`) can be freely mixed: `s2.will_wrap(0)` reports `false` (using `s2.plan.len == 12`) yet `p1.invert(s2, &mut out[..10])` panics on wraparound (`p1.len == 10`), and `s1.add_assign(&s2)` succeeds despite `same()`'s panic text referencing `shape`.
- **Recommendation:** Require `s.plan.len == self.len` in both `check_plan` and `same`.

#### API-H5. `Tuning::leaf_log` silently floors odd values to even (nullifying AArch64's preset `11`) and `Tuning::line` is a dead knob in the public API
- **Locations:** `src/lib.rs:92-95, 189-198`; `src/preset.rs:8, 11`; `src/transform.rs:282, 700-702, 778, 848`; `examples/api_tour.rs:34, 36`
- **Issue:**
  1. `transform::leaf_log` (`src/transform.rs:701`) computes `(t.leaf_log & !1).max(4)`, so `leaf_log = 11` behaves identically to `10` for every size. Yet `src/preset.rs:8` sets `leaf_log: 11` on AArch64, and doctests/examples (`src/lib.rs:92`, `examples/api_tour.rs:34`) showcase `.with_leaf_log(11)` and assert `leaf_log() == 11`.
  2. `Tuning::line` (`src/lib.rs:197-198`) is one of only four public tuning knobs (`Tuning::NAMES`), yet it is only read by `bit_reverse` (`src/transform.rs:282`), which is unreachable from `Product`, `Convolution`, or `SpectrumPlan` (`CLAUDE.md:68`).
- **Recommendation:** Clamp `leaf_log` to even in `with_leaf_log` (and update AArch64 preset to `10` or `12`, plus docs/examples) OR make `core_block` honor odd `leaf_log`. Move `line` to `crate` visibility unless `bigbits-ntt::Tuning::NAMES` requires it **[Cross-check]**.

#### API-H6. `SpectrumPlan` lacks `invert_real` / `invert_band_real`
- **Locations:** `src/spectrum.rs:195-207, 280-338`
- **Issue:** `SpectrumPlan` provides `forward_real` / `forward_real_into` (`&[f64]`) and both `forward_i64` + `invert_i64`, but has no `invert_real` / `invert_band_real` into `&mut [f64]`, forcing real-float callers to allocate a `Complex` output buffer and project `.re`.
- **Recommendation:** Add `invert_real(&self, s, out: &mut [f64])` and `invert_band_real`.

### Medium

#### API-M1. Cross-plan signature, query, and contract inconsistencies
- **Locations:** `src/product.rs:595-680`; `src/convolution.rs:125-210`; `src/spectrum.rs:86-164`; `src/size.rs:76-89`
- **Findings:**
  1. `Product::table_len(len_a, len_b, _tuning: &Tuning)` (`src/product.rs:601`) takes an unused `&Tuning`, whereas `Convolution::table_len(shape)` and `SpectrumPlan::table_len(shape)` do not **[Cross-check]**.
  2. `Product` lacks `is_empty()` and `lens(&self) -> (usize, usize)` (already stored at `src/product.rs:569`), unlike `Convolution` and `SpectrumPlan` (`shape()`, `len()`, `is_empty()`).
  3. `out.len()` contracts differ across all three plans: `Product` requires `>= a.len() + b.len() - 1`; `Convolution` requires `== self.len()`; `SpectrumPlan::invert` accepts `<= self.len()`.
  4. None of the three plans expose `transform_len(&self)` or `tuning(&self)` — yet `Spectrum::shift`/`mul_add_shifted` docs define wraparound `"mod the plan's transform size"` without letting callers inspect it.
  5. `cyclic_len` is duplicated verbatim on `Convolution` and `SpectrumPlan`, while `Shape` has zero methods (`len`, `is_cyclic`, `is_empty`, `cyclic_len`).

#### API-M2. Sizing methods and constants live on `impl Plan<'static>` instead of `impl<'t> Plan<'t>` and aren't `const fn`
- **Locations:** `src/product.rs:591-618`; `src/convolution.rs:121-156`; `src/spectrum.rs:82-116`
- **Issue:** `table_len`, `cyclic_len`, and all `*_SLOPE`/`*_EXTRA` constants are on `impl Plan<'static>`, breaking type aliases like `type MyProd<'t> = Product<'t>; MyProd::TABLE_SLOPE`. Moreover, none of `table_len`, `cyclic_len`, or pure getters (`len`, `out_len`, `scratch_len`, `spectrum_len`, `takes`) are `const fn`, even though all underlying helpers in `size.rs` and `bound.rs` already are!
- **Recommendation:** Move everything except `#[cfg(feature = "std")] pub fn new` to `impl<'t> Plan<'t>` and make `table_len`, `cyclic_len`, and pure getters `const fn`.

#### API-M3. `Sign` redundancy and `Spectrum` operation naming/symmetry gaps
- **Locations:** `src/spectrum.rs:29-33, 451-698`
- **Issue:**
  1. `add_shifted` / `mul_add_shifted` / `sqr_add_shifted` accept both signed `scale: f64` and `sign: Sign` (silently double-negating `(-2.0, Sign::Minus)`), whereas `scale(f64)` takes no `Sign` **[Cross-check vs. `bigbits-ntt`]**.
  2. `Spectrum::square(&mut self)` (`src/spectrum.rs:681`) breaks the `sqr` naming used everywhere else (`Product::sqr`, `Convolution::sqr`, `sqr_add`, `sqr_sub`, `sqr_add_shifted`).
  3. Missing ops: `mul_conj_sub`, `mul_conj_add_shifted`, in-place autocorrelation (`|X|^2` — impossible via `s.mul_conj_assign(&s)` due to borrow aliasing), complex-scaled add (`add_scaled_complex`), and `Spectrum::{len, shape, is_cyclic}`.
  4. `reach()` on cyclic plans is undocumented (`conj()` leaves `reach` unchanged; repeated `square()` saturates it to `usize::MAX`, `src/tests.rs:948-952`).

#### API-M4. Missing standard trait implementations
- **Locations:** `src/simd.rs:8-102`; `src/size.rs:13-89`; `src/spectrum.rs:29-33, 429-449, 595-698`; `src/lib.rs:97-101`
- **Missing:**
  - `Hash` on `Shape`, `Tuning`, `Sign`, `FftError` (all derive `PartialEq, Eq`, preventing use as `HashMap` keys).
  - On `Complex`: `Complex::I`, `Display`, `Div`/`DivAssign`, scalar `Mul<f64>`/`MulAssign<f64>`/`Div<f64>`/`Mul<Complex> for f64`, `Sum`/`Product`, and `From<f64>` / `From<(f64, f64)>` / `From<[f64; 2]>` / `Into<[f64; 2]>` (despite `src/simd.rs:7` documenting `"matching [f64; 2]"`).
  - On `Spectrum`: `core::ops::{AddAssign, SubAssign, MulAssign}` (inherent `add_assign`/`sub_assign`/`mul_assign` exist, so `+=`/`-=`/`*=` unexpectedly fail).
  - On `Sign`: `Neg` (and `Default`).

#### API-M5. `ProductLent` derives `Debug`, dumping up to 65,536 `Complex` entries on `{product:?}`
- **Locations:** `src/twiddles.rs:718-722, 812-816`; `src/product.rs:565`
- **Issue:** `SliceFftTwiddles` uses a compact manual `Debug`, but `ProductLent` derives `Debug` and dumps its entire `recombine: &'t [Complex]` slice.

#### API-M6. Broken rustdoc link and stale/incomplete API docs
- **Locations:** `src/product.rs:531`; `src/size.rs:11, 18-20, 41-44`; `src/convolution.rs:144-145, 173, 178, 189-190`; `src/spectrum.rs:170-223, 278-279, 594-698`; `README.md:18, 110, 179`
- **Findings:**
  - Broken intra-doc link ``[`bigbits_ntt::Product`]`` at `src/product.rs:531` (`bigbits_ntt` is not a dependency).
  - `FftError` doc (`src/size.rs:11`) says `"Why a plan cannot be made"` despite runtime `Unproven`/`UnprovenSpectrum`; `NotASize` omits `SpectrumPlan::cyclic_len`.
  - `Convolution` docstrings and `README.md:18, 110` omit `Shape::Span` despite supporting it.
  - `SpectrumPlan::{zeroed, forward*}` and binary `Spectrum` ops lack `# Panics` sections; `invert` docs omit why `s` is consumed and inaccurately say wraparound panics only onto `[0..out.len())` (it panics even when `out.is_empty()` if `s.reach > self.len`).
  - `README.md:179` uses `std::slice::from_raw_parts_mut` inside the `no_std` section (should be `core::slice`).

#### API-M7. `FftError::TooLarge { len }` uses inconsistent units
- **Locations:** `src/size.rs:17, 40`; `src/product.rs:583-587`
- **Issue:** `Display` always says `"a transform of {len} points..."`, but `plan_product` populates `len` with `usize::MAX`, limbs (`len_a + len_b`), or 16-bit digits depending on which check overflowed.

#### API-M8. Subtle `std` vs. `no_std` divergence in `up_sqrt` (1 ULP)
- **Locations:** `src/simd.rs:173-218`
- **Issue:** Under `std`, `up_sqrt` unconditionally adds +1 ULP (`f64::from_bits(x.sqrt().to_bits() + 1)`), even on exact squares like `4.0`, whereas `no_std`'s Newton + Dekker path returns `2.0` exactly. Both are sound upper bounds, but borderline `invert_exact`/`invert_i64` calls can pass in `no_std` and fail in `std`.

### Low

- **API-L1 (`#[must_use]`):** `Complex::conj(self)` and `Complex::scale(self, s)` return new values without `#[must_use]`, sharing exact names with mutating `Spectrum::conj(&mut self)` and `Spectrum::scale(&mut self, s)`.
- **API-L2 (Stale internal names & minor text):** `CLAUDE.md` still names removed/renamed internals (`align_words`/`align_points`, `Flag`/`typed!`, `up_add`/`up_mul`/`up_div`, `find_product_digits_within`, `doubled_roots`, `recombine_pair`, `sin_cos_turn`); `src/product.rs:700` panic says `"limbs of scratch"` instead of `"u64 words"`; `Spectrum`'s `Debug` (`src/spectrum.rs:442`) prints private `size`/`fresh` and omits `exact_int`/`exact_real`; `forward_i64(&[1i64 << 54])` sets `exact_int = false` while `forward_real(&[(1u64 << 54) as f64])` sets `exact_int = true`.
- **API-L3 (`dev` hygiene):** `dev::FftDir` is unsealed; `FftForward`/`FftBackward`/`FftSpectrum`/`DynFftTwiddles` lack `Debug`/`Clone`/`Copy`; `src/twiddles.rs:31` links ``[`dyn_fft_table`]`` unconditionally (broken under `--no-default-features`).
- **API-L4 (`Convolution::sqr` & `Tuning::preset(0)`):** `Convolution::sqr` asserts full `2*n + 3` scratch even when cyclic `sqr` touches 0 entries (`src/convolution.rs:206, 214, 226`); `Tuning::preset(0)` silently returns preset 1 without documenting `0`.

---

## 2. Performance Analysis

*Evidence tags: **[Measured]** derives from 4 kHz `samply` PMU profiles, cycle counters, and `objdump`/`nm` on `.prof-opt/2026-12-06-correctness/final_generic` and `.prof-opt/2026-12-05-small-products/final_generic`, verified against current `src/`. **[Code-Inspection]** covers unmeasured targets (AVX-512F, AArch64 NEON, WASM `simd128`, `#![no_std]`) and uncommitted post-`2026-12-06` cleanup changes.*

### High-Impact Bottlenecks

#### PERF-H1. Core Radix-4 / Leaf-16 Pass Traffic & 4K-Aliasing / L1d Set Conflicts
- **Locations:** `src/transform.rs:744-768`; `src/simd.rs:1096-1138, 1641-1724, 1948`; `src/twiddles.rs:846`; `src/product.rs:469`
- **Evidence [Measured]:**
  - Core FFT dominates end-to-end runtime: `core_2` is **`80.5%`** of `prod_chk_full_15809`, **`75.4%`** of `spec_fwd_c_4096`, and **`75.7%`** of `spec_inv_i64_chk_4096`; `pass_4` (`24–54%`) + `leaf_16` (`18–28%`) are **`69–74%`** of `100..1000`-limb power-of-two products.
  - Small complex FFTs still trail `rustfft`: `256` (`841.5 ns` vs. `742.3 ns`, `0.88x`), `1024` (`4.985 µs` vs. `4.551 µs`, `0.91x`).
  - 4K-aliasing / 8-way L1d set conflicts cause **`10–25%`** regressions on `sweep/448` (`pass_7`, `leg = 256` = 4096 B: 13 lines competing for 8 ways, `L1m% 18.4% -> 27.0%`) and `prod/256` (`+20%` cycles), and up to **`+100–149%`** cycles on large page-aligned `Spectrum` ops (`65536..262144`).
- **Root causes:**
  - `leaf_even` (`src/transform.rs:744-768`) makes 3–4 full sweeps (`q = 256, 64, 16`, then `leaf_16_fast`) over the 16 KiB leaf while `core_even` twiddles occupy 15.75 KiB (`31.75 / 32 KiB` L1d).
  - `leaf_16_fast` + `avx2_pair_4_{fwd,inv}` emit **26 Port-5 shuffles per 16 points** (16 cross-lane `vperm2f128`) and execute full `cmul_k` on lane `j = 0` where all three twiddles are `1 + 0i`.
  - `product_core` (`src/product.rs:469`) places `za` and `zb_buf` back-to-back at exact stride `16 * m` (a multiple of 4096 B whenever `256 | m`).
- **Opportunities:** Fuse `q = 16` + `leaf_16_fast` into a depth-first `leaf_64` (or pair two 16-point blocks to drop `j = 0` muls and cut cross-lane permutes); stagger 64 B/128 B cache-line offsets between `za`/`zb_buf` and between `pass_5`/`pass_7` twiddle legs; consider size-gated radix-8 bottom leaf for large odd-`log2` sizes (`n >= 32768`, where prior pass measured `1.06–1.12x` wins).

#### PERF-H2. Unvectorized Scalar Twiddle Post-Passes & Scalar `RootOracle` Generation
- **Locations:** `src/twiddles.rs:117-133, 158-174, 439-530, 536-578, 641-645, 775-777`
- **Evidence [Measured]:**
  - `finish_core_even_down` is **`69.3%`** of `new_in_fft_65536` (`70.81 µs`), **`40.1%`** of `new_in_prod_4096` (`25.26 µs`), and **`15.3%`** of `new_in_fft_12288`. `objdump` confirms **0 AVX/AVX2 instructions** (579 scalar/SSE2 instructions).
  - `fill_oracle_digits::avx2_fma` is **`58.2%`** of `new_in_prod_128` (`2.49 µs`), **`21.1%`** of `new_in_fft_12288`, and **`11.2%`** of `new_in_prod_4096`. `objdump` confirms **100% scalar `*sd` instructions** (`374 vaddsd`, `219 vsubsd`, `91 vmulsd`, `29 vfmsub213sd`).
  - `fill_stage::avx2_fma` is **`51.5%`** of `new_in_fft_12288` and compiles to **`34.8 KiB` (`> 32 KiB` L1i)**; `fill_recombine_tw::avx2_fma` is **`29.2%`** of `new_in_prod_4096` (scalar `write_quad` alone is `8.4%`).
- **Root causes:** `finish_core_even_down` (`src/twiddles.rs:536-578`) sits outside `by_arch!` and scans L2/L3-resident `w1` three separate times scalarly (`w2`, `w3`, `prev_w1`). `fill_dd_powers_on` (`src/twiddles.rs:117-133`) runs scalar `DdC::mul_on` across all 63 entries per level and `RootOracle::init` builds 72–144 DD entries even for small or power-of-two sizes where ~8–14 squarings suffice. Octant reflection, quadrant rotation, and `write_quad` are also scalar.
- **Opportunities:** Put `finish_core_even_down` under `by_arch!`, vectorize and L1-tile `w1 -> (w2, w3, prev_w1)` (**est. `1.5–2.0x`** on large `new_in`); split `RootOracle` digits into SoA `(hi, lo)` populated via SIMD `dd_products_on` and bypass `RootOracle` with direct squaring chains on power-of-two sizes (**est. `1.5–2.0x`** on small `new_in`); outline `fill_stage_on` leg loops to fit under 32 KiB L1i.

#### PERF-H3. `Spectrum` Pointwise/Shifted Loops: Mandatory Redundant Norm Work + SoA Shuffles
- **Locations:** `src/spectrum.rs:1328-1342, 1671-1695`; `src/convolution.rs:14-38`
- **Evidence [Measured]:**
  - `add_plain` + `add_shifted` consume **`20.9%`** of `spec_e2e_exact_12288`, **`17.4%`** of `spec_e2e_i64_12288`, and **`75–99%`** of isolated spectrum ops.
  - In `spec_mul_add_fresh_65536`, `_mm256_max_pd` alone is **`20.9%`** (`21.6%` at `1024`) and `_mm256_unpacklo/hi_pd` is **`14.2%`**; in `spec_mul_add_shift_46080/65536`, `_mm256_max_pd` is **`17.8%`**.
- **Root causes:** Every 4-op complex multiply executes 6 extra FP ops (`|x|^2`, `|y|^2`, `|out|^2`) + 3 `vmax` + 1 `vadd` + 6–8 `vunpck`s. `max_k |x[k]|^2` / `|y[k]|^2` are recomputed from scratch every time an immutable `Spectrum` is reused across calls. In `SQR = true`, `xr^2` and `xi^2` are computed twice; in `FRESH && UNIT`, `|x*y|^2` is recomputed instead of derived from `sq_x * sq_y`. All `Spectrum` arithmetic loops and `convolution::pointwise_on` use SoA load/store instead of interleaved AoS `vfmaddsub`.
- **Opportunities:** Cache `meas_max_sq` on `Spectrum` (skip `mx`/`my` tracking when already tight), reuse `xr^2, xi^2` in `SQR` and `sq_x * sq_y` in `FRESH && UNIT`, and add interleaved AoS AVX2+FMA fast paths (**est. `1.20–1.50x`** on isolated ops, `1.05–1.10x` E2E).

#### PERF-H4. `SpectrumPlan::forward*` Loaders: Scalar Stores, Unspecialized `exact_int`, and 2× Real-FFT Overhead
- **Locations:** `src/spectrum.rs:195-215, 895-924, 978-1004, 1057-1105`
- **Evidence [Measured]:**
  - `load_complex_and_norms` is **`23.2%`** of `spec_fwd_c_4096`; `load_i64_and_norms` is **`27.2%`** of `spec_fwd_i64_4096`; `spec_fwd_i64_big/4096` (`|v| > 2^53`) is **`1.94x` slower** (`27.44 µs` vs. `14.17 µs`).
  - `objdump` shows `load_real_and_norms::avx2_fma` loads 2× `vmovupd`, then **re-loads 6 scalar `vmovsd` from the same addresses** and performs **16 scalar 8-byte stores** per 8 reals; `load_i64_and_norms` emits scalar `neg + cmovs + vcvtsi2sd + movq $0` per element; `load_complex_and_norms` spills `vbroadcastsd` inside the loop and keeps running `vroundpd` (`3.9%`) even after `exact_int` becomes `false`.
- **Evidence [Code-Inspection]:** `forward_real`, `forward_i64`, and `invert_i64` embed real values into full-length `Complex` (`im = 0`), running **2× the FFT work and 2× the memory** vs. half-length real-FFT packing (as `Product` uses).
- **Opportunities:** Add `Lanes::store_real_as_complex`, add SIMD `i64 -> f64` (`|v| < 2^51` AVX2 magic-bias, AVX-512 `_mm512_cvtepi64_pd`, NEON `vcvtq_f64_s64`), specialize loaders to drop `vround` once `exact_int == false` (**est. `1.15–1.40x`** on `forward_*`), and long-term add half-length real-FFT spectrum mode (**est. `~2x`** on real/`i64` spectra).

#### PERF-H5. AVX-512F Backend Missing Every Fast Hook & Suffering Heavy Permute Overhead
- **Locations:** `src/simd.rs:1774-1888`; `src/transform.rs:571-596, 627-667, 705-707`; `src/product.rs:345-368`; `src/bound.rs:169-170`
- **Evidence [Code-Inspection + `objdump` on `final_generic`]:**
  - `core_2::avx512::<FftForward>` (`33.2 KiB > 32 KiB` L1i) emits **`1,116` `vunpcklpd/hpd` + `168` `vpermt2pd` vs. only `350` FMAs (`3.6x` more shuffles than FMAs)**.
  - `scale_and_accumulate::avx512::<true>` falls back to scalar `limb_value` + scalar `CHECK` (`20` scalar `vcvtsi2sd` + `20` `vmulsd` + `20` `vmaxsd` per chunk), likely **slower than AVX2** on `Product` finalization.
- **Root causes:** `impl Lanes for Avx512` overrides **zero** fast hooks (`narrow_radix4`, `leaf_16_fast`, `single_layer_fast`, `pass_4_fast`, `pass_odd_fast`, `scale_and_accumulate_4`). Because `min_q(8) == 16`, every 16-point leaf runs `narrow_run<8>` (16 cross-lane `vpermt2pd` + 3 full `cmul`s including against `[1, -i]`). `vneg`/`vabs` cross into the integer domain (`_mm512_xor_si512` / `_mm512_and_si512`).
- **Collateral global cost:** Because `Avx512` runs two twiddled radix-2 layers (`H = 8, 4`) at the bottom, `src/bound.rs:169-170` adds `2*s2 - s4 = 3.12u` to **both** forward and backward bounds for **all** backends (`~+9.5%` looser `error_k` globally).
- **Opportunities:** Implement `Avx512::leaf_16_fast` (16 points = 4 ZMMs, 32 registers, 0 `vpermt2pd` — also eliminates the global `bound.rs:169` penalty), AoS `pass_4/single_layer/pass_odd_fast`, `scale_and_accumulate_4` (even delegating to AVX2 immediately eliminates the scalar cliff), and `fmsub`-based `two_prod` (**est. `1.5–2.5x`** on AVX-512 CPUs).

### Medium-Impact Bottlenecks

- **PERF-M1 (Post-pass cleanup regressions in `src/simd.rs:1215-1322, 1554-1556`) [Code-Inspection]:**
  1. `avx2_odd_loop` is a non-`#[inline(always)]` `#[target_feature]` function taking runtime `inv: bool`, introducing up to 24 `if inv` branches per `R = 7` iteration inside `avx2_odd_step` unless LLVM IPA-clones it (fix: make `const INV: bool`).
  2. `avx2_odd_step` (`R = 5`, lines 1248–1250; also `R = 3, 7`) re-introduced storing `p(0)` / `p(1)` *before* loading remaining twiddles `w(2..3)`, reverting a prior 4K-aliasing fix (`2026-12-05/final.md` Sec. 5 item 3).
  3. `Avx2::single_layer_fast` (`src/simd.rs:1554, 1556`) hardcodes `SAFE = true` on `!ZP`, emitting an extra Port-5 `vunpckhpd` per 4 points even though `top_rad2` is 64-byte aligned.
- **PERF-M2 (`SpectrumError` bookkeeping on small spectra, `src/bound.rs:345-520`, `src/simd.rs:148-162`) [Measured]:** `SpectrumError::mul_add_term` (`13.1%`) + `tighten_measured` (`6.6%`) + wrappers (`3.0%`) = **`22.7%`** of `spec_mul_add_fresh_1024` and **`~50%`** at `n = 256`. `mul_add_term` executes ~70 `up_*_nonneg` bit-casts (`182` XMM↔GPR `movq`s). Replacing intermediate `up_*` chains with plain FP ops scaled once by a rigorous `(1 + k*u)` slack (+ floor) keeps all 70 ops in XMMs (**est. `1.15–1.80x`** on small spectra).
- **PERF-M3 (`Product::recombine` SoA shuffles, `src/product.rs:200-237, 269, 469`) [Measured]:** `10.2–13.9%` of `100..1000`-limb products (`7.6%` at `15,809`); emits 20 Port-5 shuffles per 4 mirror pairs on AVX2 (`!SQR`). Adding an AoS AVX2+FMA fast path + staggering `za`/`zb_buf` yields `1.02–1.05x` across all `Product`s. (Also, at `m = 90`, `exact_roots.len() = 18 < 22` falls back to 5 `root_dd_on` trig calls per multiply.)
- **PERF-M4 (`DYN_FFT_CACHE` `RwLock` + up to 12 `Arc` atomic RMWs per call, `src/twiddles.rs:989-1031`) [Measured]:** `~300` cycles per call (`~10–13%` of `spec_fwd_c_int/256`; lent `prod/128/mul` beats cached by **`8.9%`**). Replacing write-once cache slots with lock-free `OnceLock<&'static [Complex]>` eliminates all atomic RMWs and multi-thread contention.
- **PERF-M5 (`Convolution::convolve_raw` omits existing zero-padded top forward pass, `src/convolution.rs:14-38, 66-91, 226`) [Code-Inspection]:** Unlike `Product` and `SpectrumPlan`, `convolve_raw` unconditionally fills the full buffer with zeros and runs `zp = false` on both forward FFTs, even though all `ZP` kernels already exist (`est. 1.03–1.08x` on linear convolutions). `pointwise_on` is also un-unrolled SoA, and `self.len == self.size` transforms in-place on potentially unaligned caller `out`.
- **PERF-M6 (`Spectrum::add_shifted` `.text` bloat & small-`n` setup, `src/spectrum.rs:1498-1510, 1684, 1740-1749`) [Measured]:** 7 monomorphized const-generic wrappers × 4 ISAs compile to **`~1.1 MiB` generic `.text`** (`34–55 KiB` per wrapper, exceeding 32 KiB L1i) with `ShiftBases::init` inlined into each. `spec_mul_add_shift/256` is **`3.87x` slower** than `fresh/256` (`2.37x` at `1024`). Outlining `ShiftBases::init` into a single non-generic `by_arch!` helper recovers `~500–800 KiB` `.text`; skipping `cmul(t_run, bv)` when `runs_per_block == 1 && scale == 1.0` speeds up small shifts.
- **PERF-M7 (Checked `Product` / `invert_i64` redundant work, `src/product.rs:158-161`, `src/simd.rs:1468-1472`, `src/spectrum.rs:1856-1864`) [Measured]:**
  - `decompose_packed::<true>` calls `digit_norm_sq_lanes` separately in 512-limb chunks (124 dispatches + 124 `vzeroupper`s at `15,809` limbs; `digit_norm_sq_lanes` is **`22.7%`** of `prod_unproven_15809`). Fusing in-register norm accumulation saves `1.20–1.30x` on early-rejected products.
  - `Avx2::scale_and_accumulate_4::<true>` computes both `x.fmadd(inv, magic)` and `x.vmul(inv)` (`8` muls/fmas instead of `s = x * inv; v = s + magic`).
  - `scale_round_i64_on::<true, false>` (`12.4%` of `spec_inv_i64_chk_4096`) executes 8-cycle `vroundpd` even when `|s_re| < 2^51` (where `magic` bias/unbias avoids `vroundpd`).
- **PERF-M8 (Cross-architecture gaps: `#![no_std]` `up_sqrt`, AArch64 NEON, WASM `simd128`) [Code-Inspection]:**
  - `#![no_std]` `up_sqrt` (`src/simd.rs:185-218`) executes 6 Newton-Raphson `divsd`s + Dekker loop (~`120–150` cycles × 4–6 calls per `Spectrum` op); `core::arch` hardware `sqrt` (`_mm_sqrt_sd`, `fsqrt`, `f64x2_sqrt`) keeps zero deps with 1 instruction.
  - AArch64 NEON (`src/simd.rs:819-947`) lacks `leaf_16_fast`, `scale_and_accumulate_4` (falls back to scalar `CHECK` + scalar `limb_value`), and native `vcvtq_f64_s64`/`vcvtnq_s64_f64` in `load_i64`/`scale_round_i64`; `top_pass_8` is gated off above `n = 4096` (`src/transform.rs:848`).
  - WASM `simd128` (`src/simd.rs:956-1071`) pays 2 `i64x2_shuffle`s per `load/store_complex`, lacks `leaf_16_fast`/`scale_and_accumulate_4`, and runs 17-op Dekker `two_prod`.

### Low-Impact & Verified Already-Resolved

- **Low:** Scalar `round_ties_even` bit-twiddling (`src/simd.rs:110-133`) on scalar targets/tails; oversized static `COMPLEX_*_LINE` slopes (`TABLE_SLOPE = 4` / `SPECTRUM_SLOPE = 4` are `1.93–2.00x` actual, `src/size.rs:207-212`); `Product` `+24.1%` cliff from `n = 4096` (`o = 1`, guaranteed) to `4097` (`o = 9`, checked); `Product` unbalanced deep zero-padding (`zp` only skips top layer); `AlignedTable::filled` zero-initializing before overwriting.
- **Verified already-resolved (not bottlenecks anymore):** `plan_product` (`79–174 ns`, `0.4–3.3%` of `new_in`), `Product` upper-half zero-fill (`0.1–0.9%`), `load_complex_raw_on` load CSE, `scale_round_i64` `ctmp` stack SROA on AVX2, and `find_product_plan` guaranteed-mode size jumps (capped to `<= 1.143x` across `n <= 15,809`).

---

## 3. BigBits Integration Analysis

### Critical

#### INT-C1. No up-front Guaranteed vs. Checked vs. Refused dispatch API (runtime or `const fn`)
- **Locations:** `src/product.rs:576-641, 660, 733`; `src/bound.rs:684-721, 742-745`
- **Integration friction:**
  - Dynamic `BigUint::mul` routing between Schoolbook / Karatsuba / Toom / `bigbits-fft` / `bigbits-ntt` needs an O(1), allocation-free check to decide whether `(len_a, len_b)` is **Guaranteed** (no norm pass, never fails), **Checked** (norm-pass overhead + `Unproven` fallback risk — around `4097..15,809` limbs `bigbits-ntt` may be preferable), or **Refused**. Today `Product::new`/`table_len` treat Guaranteed and Checked identically, `MAX_SQUARE_LIMBS`/`MAX_CHECKED_SQUARE_LIMBS` are `#[cfg(test)]`, and `Product::takes` silently crosses into Checked mode.
  - Static fixed-size `BigBits<const N>` cannot use `if const { Product::is_guaranteed(N, N) }` to eliminate dead NTT fallback code/buffers for `N <= 4096`, nor query `scratch_len` in `no_std` without first running full double-double twiddle generation in `Product::new_in`.
- **Recommendation:** Expose `pub const fn` queries wrapping `find_product_plan` (`Product::exactness(a, b)`, `is_guaranteed(a, b)`, `table_len_const(a, b)`, `scratch_len_const(a, b)`, `takes_guaranteed(&self, a, b)`) and public `MAX_SQUARE_LIMBS` / `MAX_CHECKED_SQUARE_LIMBS`.

#### INT-C2. Destructive `Spectrum` inversion and inconsistent `out` clobbering on `Unproven` / `UnprovenSpectrum`
- **Locations:** `src/spectrum.rs:341-373`; `src/product.rs:486-488, 521-522, 705-715`; `src/size.rs:30-34`
- **Integration friction:**
  - When `Product::mul`/`sqr` fails early (`bound >= 1.0`, `src/product.rs:486`), `out` is untouched; when it fails late (`0.5 <= bound < 1.0 && bound + dist >= 1.0`, `src/product.rs:521`), `out[..a.len() + b.len() - 1]` is **overwritten with unverified garbage** while the tail is untouched. BigBits's NTT fallback must never assume `out` stayed clean/zeroed on `Err(Unproven)`.
  - On `SpectrumPlan::invert_exact`/`invert_i64`, early rejection destroys `s` by move even though `s.points` was never touched, while late rejection destroys both `s.points` and `out`. Callers cannot inspect the failure cause or fall back cleanly.
- **Recommendation:** Document `out` clobbering on `Product::mul`/`sqr` explicitly; add pre-flight `Spectrum::can_invert_exact`/`can_invert_i64`, recoverable/non-consuming failure options, and richer `UnprovenSpectrum` diagnostics.

#### INT-C3. Missing `alloc` feature blocks `#![no_std]` + `alloc` BigBits builds
- **Locations:** `Cargo.toml:11-16`; `src/lib.rs:15`; `src/spectrum.rs:418-423`; `src/twiddles.rs:842-1031`
- **Integration friction:** `Cargo.toml` only provides `std` vs. pure `no_std`. Dynamic `BigUint`/`BigInt` in `#![no_std]` + `alloc` environments (bare-metal WASM, kernels, embedded, zkVMs) cannot pass `&mut alloc::vec::Vec<Complex>` to `SpectrumStorage` (`src/spectrum.rs:418` gates on `std`) and cannot construct heap-owned plans without self-referential lifetimes around `Product<'t>`/`new_in`.
- **Recommendation:** Add `alloc = []` and `std = ["alloc"]`; gate `Vec<Complex>` storage on `alloc`; provide owned table storage (e.g., `TableBuf` or boxed plans) under `alloc`.

#### INT-C4. `SpectrumPlan` lacks real-FFT / `u64`-limb support and owned/storable spectra (major `rustfft` replacement gap)
- **Locations:** `src/spectrum.rs:71-80, 179-223, 305-338, 429-436, 987-1085`
- **Integration friction:**
  1. **2× FFT length & memory penalty on real integers:** `forward_real`/`forward_i64` place 1 real per `Complex` (`im = 0`) instead of `Product`'s half-length real-FFT packing.
  2. **No `u64` limb loader or carry-propagating band inverter:** BigBits algorithms needing spectrum reuse (overlap-add lopsided multiplication, Barrett/Newton-Raphson division, middle products, half-GCD 2×2 matrix products, base conversion) cannot reuse a transformed `Product` operand and would have to duplicate balanced-16-bit decomposition + carry propagation on top of 2×-slower complex `SpectrumPlan`.
  3. **Cannot store `Spectrum<'a>` in a struct or return it:** `Spectrum<'a>` borrows both `plan: &'a SpectrumPlan<'a>` and `points: &'a mut [Complex]` (even though `Cargo.toml:14` claims `"spectra in a Vec"`, `SpectrumStorage` only borrows `&'a mut Vec<Complex>`). Precomputing a divisor/modulus spectrum inside a `BarrettReducer` struct is impossible without self-referential hacks.
- **Recommendation:** Add a limb-level / real-packed spectrum API (or split `Product` forward/multiply/invert) and decouple `Spectrum` from `&'a SpectrumPlan<'a>` (storing `(size, len, is_cyclic, rho_b)` by value — ~24 bytes — plus supporting owned `Vec<Complex>`/`Box<[Complex]>` under `alloc`).

### High

#### INT-H5. Scratch-pool element-type mismatch (`&mut [u64]` vs. `&mut [Complex]`) and silent 64-byte alignment failure
- **Locations:** `src/product.rs:624, 672`; `src/convolution.rs:162, 200`; `src/spectrum.rs:122, 395-425`; `src/simd.rs:1948-1957`; `src/tests.rs:605-609`
- **Integration friction:** `Product` takes `&mut [u64]` while `Convolution` and `SpectrumPlan` require `&mut [Complex]`. If BigBits shares a unified `Vec<u64>` scratch arena across Karatsuba/Toom/NTT/FFT **[Cross-check]** and casts `&mut [u64]` → `&mut [Complex]`, `align_slice<Complex>` (`src/simd.rs:1949`) computes:
  ```rust
  let skip = ((buf.as_ptr() as usize).wrapping_neg() % ALIGN / size_of::<T>()).min(buf.len());
  ```
  When the `u64` slice starts at `64k + 8` (8 mod 16 — 50% of offsets), `56 / 16 = 3` (48 bytes), landing at `56 mod 64` — **silently defeating 64-byte alignment** (10–20% perf loss per `CLAUDE.md:70`; `src/tests.rs:607` even skips odd word offsets!).
- **Recommendation:** Provide safe `&mut [u64]`-backed adapters/helpers for `Convolution` and `SpectrumPlan` that align to 64 bytes in `u64` units *before* reinterpreting as `&mut [Complex]`.

#### INT-H6. `DYN_FFT_CACHE` lifecycle: unbounded retention, write-lock stalls, and eager builds before early `Unproven`/zero exit
- **Locations:** `src/twiddles.rs:842-1031`; `src/product.rs:463, 486, 709`
- **Integration friction:**
  1. **Unbounded process-lifetime retention:** No `clear`, `shrink`, cap, or byte-count query; transient large convolutions/lopsided products retain hundreds of MiB permanently.
  2. **Global exclusive write lock held across full table builds** (`src/twiddles.rs:1005-1007, 1025-1030`), stalling all unrelated threads on cache misses, plus per-call `RwLock::read` + `Arc` refcount contention (see also PERF-M4).
  3. **Eager table allocation before early `Unproven` or zero exit:** `Product::run` (`src/product.rs:709`) calls `dyn_product_tables(digits / 2)` *before* `product_core` trims trailing zeros (`src/product.rs:463`) or checks `bound >= 1.0` (`src/product.rs:486`), allocating and generating ~1.5 MiB of tables on a `15_809 × 15_809` call that immediately fails with `Unproven`.
- **Recommendation:** Defer `dyn_product_tables` until after zero-trim and `bound >= 1.0` check; compute tables outside any lock (or use lock-free `OnceLock`); add cache management / caller-owned cache options.

#### INT-H7. Static fixed-size `no_std` ergonomics: stack blowup, hidden 20–27 KiB internal frames, mandatory `unsafe`, no `M × N` helpers
- **Locations:** `README.md:147-196`; `src/size.rs:166-213`; `src/twiddles.rs:112, 381-392`; `src/spectrum.rs:1643-1645`; `src/transform.rs:283`
- **Integration friction:**
  1. **Massive static stack buffers:** `TABLE_SLOPE (14) + SCRATCH_SLOPE (20) = 34*N + 56` `u64`s (`272*N + 448` bytes): `279 KiB` at `N = 1024`, **`1.11 MiB`** at `N = 4096` (overflowing default 1 MiB Windows/WASM and 512 KiB macOS secondary thread stacks).
  2. **Hidden internal stack frames:** `RootOracle` + `fill_roots_on` use **~20 KiB** on stack during `new_in`; `add_shifted_on` uses **~27 KiB** (`t_buf` + `ShiftBases`); `bit_reverse` uses **16 KiB**.
  3. **Per-call twiddle rebuild in README pattern:** Because `Product::new_in` borrows `&'t mut [u64]` and isn't `const`, static `mul<const N>` rebuilds all double-double twiddles on every multiply.
  4. **Mandatory `unsafe` for static callers:** `README.md:168-181`, `tests/no_heap.rs:205-220`, and `examples/api_tour.rs:220-233` force callers to hand-roll `#[repr(C)] struct Words` with `unsafe { slice::from_raw_parts_mut(...) }`, breaking `#![forbid(unsafe_code)]` crates. And `Words<N, K, E>` only handles symmetric `N × N`, not `M × N`.
- **Recommendation:** Expose `const fn` exact buffer lengths (`API-M2`) so concrete fixed-size types can avoid `SLOPE` over-allocation and `unsafe` `Words`; document stack requirements; consider a safe buffer helper or split-slice API.

#### INT-H8. Undeclared Rust ≥ 1.91 MSRV and `publish = false` / missing crate metadata
- **Locations:** `Cargo.toml:1-8`; `src/product.rs:24, 32, 82, 116, 292, 326-327, 738`; `src/bound.rs:737`; `src/size.rs:61`; `src/twiddles.rs:169, 311, 897`; `src/transform.rs:50-54`
- **Integration friction:** `Cargo.toml` omits `rust-version`, `license`, and `repository`, and sets `publish = false` (blocking crates.io publishing of `BigBits`), while unconditionally using very recent Rust APIs: `u64::carrying_add` (**1.91**), `slice::as_chunks`/`as_chunks_mut` (**1.88**), `is_multiple_of` (**1.87**), `u128::isqrt` (**1.84**), `&raw mut` (**1.82**), `core::error::Error` (**1.81**), `const { None }` (**1.79**).
- **Recommendation:** Align MSRV with `BigBits`/`bigbits-ntt` **[Cross-check]** (replacing the 1.84–1.91 helpers is trivial if targeting 1.81/1.82), set `rust-version`, `license`, `repository`, and clear `publish = false` before release.

#### INT-H9. 32-bit (`wasm32`) and huge-shape `isize::MAX` / `MAX_TWOS` panics
- **Locations:** `src/size.rs:92-103, 167-204`; `src/product.rs:583-588`; `src/twiddles.rs:165, 843`
- **Integration friction:** On `wasm32` (`isize::MAX = 2 GiB - 1`), `Product::new(1, 50_000_000, &t)` returns `Ok` with `scratch_len() = 402,653,191` `u64`s (`3.22 GiB > isize::MAX`), panicking on `vec![0u64; prod.scratch_len()]` instead of returning `FftError::TooLarge`. Same for `Convolution`/`SpectrumPlan` above `n = 2^27 - 1` on 32-bit and `n >= 2^33` on 64-bit (see `API-C2`).

### Medium & Low

- **INT-M1 (`dev` module & unsupported cyclic lengths):** Raw FFT primitives (`fft`, `transform`, `find_fft_size`, `product_error_bound`) live in `#[doc(hidden)] pub mod dev` (`// Not API`, `src/lib.rs:45-56`), and cyclic transforms only support `o * 2^k` (`o ∈ {1,3,5,7,9,15,21,25,27,45}`) rather than arbitrary `rustfft` lengths (no Bluestein/Rader). Audit `BigBits`'s `rustfft` call sites **[Cross-check]** so `BigBits` never relies on `dev::*`.
- **INT-M2 (`Complex` interop):** `Complex` (`src/simd.rs:6-102`) lacks `From`/`Into` for `(f64, f64)`/`[f64; 2]`/`f64`, safe slice casts to `&[f64]`, and optional `num-complex`/`bytemuck` interop when migrating off `rustfft::num_complex::Complex<f64>`.
- **INT-M3 (`Tuning::preset(threads)` Pass 2 compatibility):** `Tuning::preset(threads)` (`src/lib.rs:218-223`) discards `threads`, so `Tuning::preset(8) == Tuning::preset(1)` and `Debug` hardcodes `preset(1)`. Adding `threads` in Pass 2 will change `Eq`/`Debug` semantics for any plan cache keyed on `Tuning`, and `mul`/`sqr` currently take no executor/pool.
- **INT-M4 (`Product::mul` runtime contracts):** `takes(a.len(), b.len())` runs *before* `trim()` (`src/product.rs:684` vs. `463`), panicking on unnormalized slices with trailing zero limbs; `scratch.len()` is asserted even on empty operands (`src/product.rs:700`); `mul(a, a, ...)` works safely (aliasing allowed) but does not fast-path to `sqr` via `ptr::eq`; `Shape::Cyclic { n: 0 }` returns `Err(NotASize)` while `Linear { a: 0, b: 0 }` and `Span { len: 0 }` return `Ok` and `cyclic_len(0)` returns `Ok(1)`.
- **INT-L1 (Target compilation edge cases):**
  - AArch64 enables NEON unconditionally (`#[cfg(target_arch = "aarch64")]` without `target_feature = "neon"`, `src/simd.rs:814`), failing on `-neon` targets like `aarch64-unknown-none-softfloat`.
  - x86-64 builds with `-C target-cpu=x86-64-v3` (`+avx2,+fma`) compile out runtime AVX-512F detection (`src/simd.rs:638` gates `mod cpu` on `not(all(target_feature = "avx2", target_feature = "fma"))`), locking `x86-64-v3` binaries to AVX2 on AVX-512 CPUs whereas baseline `x86-64` upgrades to AVX-512F at runtime.
- **INT-L2 (`Send`/`Sync` & true `#![no_std]` linking):** All 10 public types are currently `Send + Sync` (and plans are `Copy`), but no compile-time `assert_send_sync` test guards against regressions. Also, `tests/no_std.rs` links `std` in the test binary and `src/lib.rs:15` enables `std` under `cfg(test)`.

---

## 4. Correctness & Soundness Analysis

### Critical (Confirmed Soundness Bugs)

#### COR-C1. Poisoned zero-reach `Spectrum` loses `POISON` on subsequent accumulation, allowing `invert_i64`/`invert_exact` to return `Ok(())` on a `NaN` spectrum
- **Locations:** `src/spectrum.rs:290-293, 459-461, 538-544, 560-566, 607-612, 620, 708-716, 741-746, 759`; `src/bound.rs:465, 580`
- **Root cause:** `Spectrum::is_zero()` checks only `self.reach == 0`. Five paths leave `(reach == 0, err == SpectrumError::POISON)`:
  1. `zeroed().scale(f64::NAN)` / `scale(f64::INFINITY)` (`src/spectrum.rs:538-544`)
  2. `zeroed().scale_complex(Complex::new(f64::NAN, 0.0))` (`src/spectrum.rs:560-566`)
  3. `poisoned.mul_assign(&zero)` (`src/spectrum.rs:709-711` explicitly sets `self.err = POISON; self.reach = 0;`)
  4. `zeroed().add_shifted(&zero, 0, f64::NAN, Sign::Plus)` (`src/spectrum.rs:607-612`)
  5. `zeroed().mul_add_shifted(&poisoned, &sy, 0, 0.0, Sign::Plus)` (`src/spectrum.rs:741-746`)
  
  On any subsequent accumulation (`add_assign`, `add_shifted`, `mul_add`, `mul_add_shifted`, `sqr_add`, `mul_conj_add`), `let fresh = self.is_zero();` is `true`. Both `SpectrumError::add_linear` (`src/bound.rs:465`) and `SpectrumError::mul_add_term` (`src/bound.rs:580`) guard with `(!fresh && !acc.is_finite())`, skipping the check when `fresh == true`. `accumulate_term` then discards `acc`, restoring a finite `error_bound() < 0.5` and `exact_int == true`. Furthermore, `invert_band` (`src/spectrum.rs:290`) hits `if s.is_zero()` and fills `Complex::ZERO` instead of propagating `NaN` (and `add_shifted(&zero, 0, NaN, Plus)` on a *non-zero* `self` sets `self.err = POISON` without poisoning `self.points`).
- **Verified repro:**
  ```rust
  let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &Tuning::default()).unwrap();
  let sx = plan.forward_i64(&[1, 2], &mut bx);
  let mut acc = plan.zeroed(&mut ba);
  acc.scale(f64::NAN);           // 0 * NaN = NaN -> err = POISON, reach = 0
  acc.add_assign(&sx);           // fresh == true -> overwrites points & erases POISON!
  let mut out = [0i64; 4];
  plan.invert_i64(acc, &mut out).unwrap(); // BUG: returns Ok(()) with [1, 2, 0, 0]!
  ```
- **Recommended fix:** Remove `!fresh &&` from `!acc.is_finite()` checks in `src/bound.rs:465, 580`; define `is_zero()` as `self.reach == 0 && self.err.is_finite()`; and when entering `POISON`, poison `self.points` (or handle `!s.err.is_finite()` before `s.is_zero()` in `invert_band`).

#### COR-C2. `SpectrumError::scale_real` and `add_linear` set `floor = 0.0` for `is_exact_pow2(scale)`, breaking `error_bound()` on underflow
- **Locations:** `src/bound.rs:377-379, 468-471`
- **Root cause:** Multiplying by an exact power of two is rounding-free only when it cannot underflow into subnormals or zero. Both `scale_real` and `add_linear` set `floor = 0.0` whenever `is_exact_pow2(scale)` — including subnormal powers of two and small normal powers of two (`0.5`, `2^-530`). Underflow leaves `e1 == 0.0` and `error_bound() == 0.0`, which subsequent power-of-two scalings amplify arbitrarily.
- **Verified counterexamples:**
  - *Minimal (`n = 1`):* `x = [Complex::new(f64::from_bits(3), 0.0)]`, `s.scale(0.5)` → rounds to `2 * 2^-1074` (error `2^-1075`), while `s.error_bound() == 0.0`.
  - *Arbitrarily large error (all normal inputs & scales, `n = 1`):* `x = [Complex::new(3.0 * 2.0f64.powi(-550), 0.0)]`; `s.scale(2.0f64.powi(-530))` (flushes to `0.0`, `e1 = 0.0`); `s.scale(2.0f64.powi(1000))`; `s.scale(2.0f64.powi(500))`. Exact value is `3 * 2^420 ≈ 8.123e126`, computed value is `0.0`, and **`s.error_bound() == 0.0`**. *(Note: `is_exact_int(scale)` is `false` for `|scale| < 1`, so `invert_i64`/`invert_exact` do not return false `Ok`, but `error_bound()` is broken.)*
- **Recommended fix:** Only allow `floor = 0.0` when `is_exact_pow2(scale) && abs_f64(scale) >= 1.0`; whenever `abs_f64(scale) < 1.0`, charge `floor = SUBNORMAL_FLOOR`.

#### COR-C3. `SpectrumError::mul_add_term` / `accumulate_term` omits scaling pre-scaling `cmul`/`csqr` subnormal underflow by `|scale|`
- **Locations:** `src/bound.rs:437, 606`; `src/spectrum.rs:1335-1337, 1677-1686`
- **Root cause:** `add_plain_on` and `add_shifted_on` evaluate `p = cmul(x, y)` (or `csqr(x)`) *before* multiplying by `scale`. If `p` underflows into subnormals/zero (error up to `2^-1074`), multiplying by `scale` scales that error to `|scale| * 2^-1074`. Yet `accumulate_term` (`src/bound.rs:437`) adds an unscaled `floor = SUBNORMAL_FLOOR` (`2^-1000`) *after* multiplying by `s = abs_f64(scale)`.
- **Verified counterexample (all normal `f64`s):** `Shape::Span { len: 1 }`, `x = y = [Complex::new(2.0f64.powi(-538), 0.0)]`, `acc.mul_add_shifted(&x, &y, 0, 2.0f64.powi(1000), Sign::Plus)`. `cmul` underflows to `0.0`, so output is `0.0` vs. exact `2^-76 ≈ 1.323e-23`, while `acc.error_bound() ≈ 1.419e-38` — a **`9.33e14`x** bound violation.
- **Recommended fix:** Charge `floor = up_add_nonneg(up_mul_nonneg(abs_f64(scale), SUBNORMAL_FLOOR), SUBNORMAL_FLOOR)` in `mul_add_term` (and similarly whenever a subnormal-prone op precedes scaling by `scale`).

#### COR-C4. `ShiftBases` when `!prescaled` (`|scale| < 2^-500` or `> 2^500`) violates `BETA_W` and can overflow to `±Inf` without poisoning `SpectrumError`
- **Locations:** `src/spectrum.rs:1520-1523, 1581-1582, 1684-1694`; `src/bound.rs:101-106, 345-354`
- **Root cause:** Outside `[2^-500, 2^500]`, `ShiftBases` computes `base = unit.round().scale(self.scale)` and then `w = cmul(t_run, base)`, breaking the `BETA_W` proof three ways:
  1. **Subnormal scale collapse (`1.09e7`x violation):** For `n = 8, d = 1, x = [Complex::new(2.0f64.powi(490), 0.0)], scale = 2.0f64.powi(-1050)`, `base` loses ~25 bits in subnormal rounding (`actual error = 3.21e-177` vs. `error_bound() = 2.94e-184`). Even normal `scale = 2^-1022` at `n = 1024` gives base error `0.883 u > BETA (0.707 u)`.
  2. **Unaccounted `+1 u` rounding error:** For normal non-power-of-two `|scale| > 2^500` or `< 2^-500`, `.scale(self.scale)` adds `+1.0 u` on top of `BETA` (true worst-case `~4.83 u` vs. `BETA_W ≈ 3.83 u`).
  3. **Unpoisoned intermediate overflow to `±Inf`:** `tighten_measured` (`src/bound.rs:346`) checks only `sum_sq.is_nan() || max_sq.is_nan()`, not `!is_finite()`. For `Shape::Cyclic { n: 192 }, d = 3, scale = f64::MAX, x = [Complex::new(2.0f64.powi(-800), 2.0f64.powi(-800))]` (under `Tuning::default()`, both FMA and unfused), `cmul(t_run, base)` overflows to `(-9.98e291, -inf)` at `r_b = 1, h = 0, i = 40`, producing `sum_sq = +inf, max_sq = +inf` without `NaN`; `tighten_measured` keeps `a1 ≈ 2^224 < OVERFLOW_CEIL`, returning a finite `error_bound()` (`~2^177`) on a spectrum full of `±Inf` that inverts to `NaN`/`±Inf`!
- **Recommended fix:**
  1. Poison in `tighten_measured`, `product`, and `mul_add_term` whenever `!sum_sq.is_finite() || !max_sq.is_finite()`.
  2. When `!prescaled`, keep `base` unit-magnitude (`w = cmul(t_run, base)` has zero overflow/underflow and satisfies `BETA_W`) and multiply by `scale` after `cmul(p, w)` (or poison in `SpectrumError`), charging the extra `+1 u` and scaled floor.

### High

#### COR-H1. `vmax` / `reduce_max_vec` / `f64::max` silently swallow `NaN` across backends
- **Locations:** `src/simd.rs:804, 1020, 1398, 1853`; `src/spectrum.rs:864-872, 1134, 1140, 1354-1356, 1708-1711, 1780-1812, 1859-1905`; `src/bound.rs:346, 533, 581`; `src/product.rs:359, 375`
- **Root cause:** Rust `f64::max` (IEEE `maxNum`), x86-64 `VMAXPD(a, b)` (returns `b` when either operand is `NaN`), and Wasm `f64x2_pmax(0.0, NaN) == 0.0` all drop `NaN`. Even on AArch64 NEON (`vmaxq_f64` propagates `NaN`), `reduce_max_vec` (`src/spectrum.rs:869`, starting from `0.0`) strips `NaN` back to `0.0`.
- **Impact:** `max_sq.is_nan()`, `max_sq_x.is_nan()`, and `max_sq_y.is_nan()` in `src/bound.rs:346, 533, 581` are ineffective dead checks, and `scale_round_complex_on`/`scale_round_i64_on` would swallow `NaN` in `max_abs`/`max_dist` (defeating defense-in-depth at `src/spectrum.rs:368`). (Currently `sum_l1`/`sum_sq` save `load_*` and output-side `add_*` via `vadd`, which propagates `NaN`, though not `x`/`y` inputs independently.)
- **Recommended fix:** Use NaN-propagating reductions in `reduce_max_vec` and scalar max updates, and propagate `NaN` in `Lanes::vmax` (or track `NaN` via `vadd`/mask in `scale_round_*` and `add_*`).

#### COR-H2. Debug-build panic on `debug_assert_eq!(carry, 0)` in `Product` checked path before `Err(Unproven)` can return
- **Locations:** `src/product.rs:384-391, 521-522`
- **Root cause:** In the checked range (`0.5 <= bound < 1.0`), `product_core` runs `scale_and_accumulate::<true>` *before* checking `bound + dist < 1.0`. Inside `scale_and_accumulate_on` line 386, `debug_assert_eq!(carry, 0)` executes unconditionally. If operands in the checked range have exact top limb `0` (e.g. `a[last] = 1, b[last] = 1`) and a top-limb digit has rounding error `-0.51` (legal when `0.51 <= bound < 1.0`), it rounds to `-1`, making `carry == -1` and panicking in debug builds instead of returning `Err(FftError::Unproven)`.
- **Recommended fix:** Guard lines 386 and 389 with `if !CHECK` (or assert carry validity in `product_core` only after proving exactness).

### Medium

- **COR-M1 (`finish_float_norms` poisons valid subnormals `0 < max_abs <= 2^-1024`, `src/spectrum.rs:835-845`):** When `max_abs < EXTREME_LO` (`2^-400`), `let inv = 1.0 / max_abs;` overflows to `+Inf` for all subnormals `<= 2^-1024` (e.g., `[f64::from_bits(1)]`), turning `0.0 * inv` into `NaN` and poisoning the spectrum (`error_bound() == +Inf`). Fix: rescale by exact powers of two (`2^540` / `2^-540`).
- **COR-M2 (`plan_shape` vs. `DYN_FFT_CACHE` / `RootOracle` / `complex_scratch_points`):** See [API-C2](#api-c2-convolution-and-spectrumplan-accept-sizes-at-plan-time-that-panic-at-execution-or-silently-saturate-scratch_len) and [INT-H9](#int-h9-32-bit-wasm32-and-huge-shape-isizemax--max_twos-panics).
- **COR-M3 (`SpectrumPlan::check_plan` / `Spectrum::same` ignoring `len`):** See [API-H4](#api-h4-spectrumplancheck_plan-and-spectrumsame-ignore-len-differences-between-linearspan-plans-sharing-size).

### Low & Test Blind Spots

- **COR-L1 (x86-64 `cpu::features()` missing explicit `AVX` and `AVX2`-before-`AVX512F` checks, `src/simd.rs:684-694`, `src/product.rs:122`):** Sets `AVX2` without checking `CPUID.01H:ECX[28]` (`AVX`) and sets `AVX512F` without checking `CPUID.07H:EBX[5]` (`AVX2`), even though `decompose_packed_avx512` calls `_mm256_cvtepi16_epi32`. Safe on real silicon, risky under custom hypervisor CPUID masking.
- **COR-L2 (ZST divide-by-zero in `dev::fft_*_order`, `src/transform.rs:281, 298`):** Passing `&mut [()]` with `tile_ask_from == Some(0)` divides `line / size_of::<T>()` by `0`. Guard with `size_of::<T>() > 0`.
- **COR-L3 (Test blind spots in `src/tests.rs` & `src/precision_tests.rs`):**
  1. `each_backend` (`src/precision_tests.rs:38-44`) only runs `cap = 1` and `cap = usize::MAX`, skipping `Avx2` on AVX-512 CPUs and never exercising `Avx2NoFma` on FMA CPUs.
  2. No tests cover: poisoned zero-reach `Spectrum` + accumulation (`COR-C1`); extreme/subnormal `scale` & inputs (`< 2^-500`, `<= 2^-1024`, `> 2^500`, `f64::MAX`, `pow2` underflow, `cmul` underflow before huge `scale`, `COR-C2/C3/C4/M1`); `NaN` propagation through `vmax`/`reduce_max_vec` (`COR-H1`); `no_std` `up_sqrt` boundary values; or checked-range `Product` with zero exact top limb in debug mode (`COR-H2`).

### Subsystems Audited and Verified Sound

The following were independently audited and verified mathematically/mechanically sound:
- **Directed-upward arithmetic (`src/simd.rs:148-218`):** `up_add_nonneg`, `up_mul_nonneg`, `up_div_pos`, and both `std` and `no_std` `up_sqrt` (verified via exact rational arithmetic across 10,184 floats including subnormals, thresholds, exact squares, and `f64::MAX`).
- **`round_ties_even` (`src/simd.rs:111-133`):** Bit-exact across `±0.0`, subnormals, halfways, `2^52 ± 0.5`, `±Inf`, and `NaN`.
- **`Product` exactness proof (`src/bound.rs`, `src/product.rs`, `src/precision_tests.rs`):** Balanced 16-bit decomposition (`balance_limb`, top-digit lift `<= 2^16`), sharp `||a||_2^2 <= 2^30 (4 len + 3)`, exact `digit_norm_sq_on` block sums (`< 2^53`) into `u128`, upward-rounded `operand_bound`, checked-path `s - n` Sterbenz exactness, `limb_value`/`carry_limb`/AVX2 `scale_and_accumulate_4` transpose & bias algebra, `Tracked` symbolic derivation (`kappa` complex-pair coupling), `K(m)` covering AVX-512 narrow layers, AVX2 `leaf_16_fast` constants/signs, `avx2_cmul_aos::<false>` bounds, and `ZP = true` kernels never reading uninitialized scratch past `cutoff`.
- **Memory safety, SIMD lane layouts, and tables (`src/simd.rs`, `src/twiddles.rs`, `src/transform.rs`):** `AlignedTable` layout/alignment/`Drop`/`Send`/`Sync`, `MaybeUninit` initialization in `RootOracle`/`SoaBases`/`ShiftBases` (`len_sq <= 22 <= MAX_SQ_LEN`), `FFT_TABLE_PAD` & `ProductLent` sizing, `DYN_FFT_CACHE` panic/OOM safety, `sin_cos_dd_on` Taylor constants, `fill_stage_on` overlap safety, and all `Lanes` forward/reverse load/store/split/join implementations (`f64`, `Neon`, `Wasm`, `Avx2`, `Avx2NoFma`, `Avx512`).

---

## 5. Items to Cross-Check Against `bigbits-ntt` & `BigBits`

Because `bigbits-ntt` and `BigBits` are outside this workspace, verify the following directly before finalizing API changes:

1. **`bigbits-ntt` API parity:**
   - Does `bigbits-ntt::Product::table_len` take `&Tuning`, and do `Convolution::table_len` / `SpectrumPlan::table_len` omit it? (`API-M1`)
   - Does `bigbits-ntt` export `SpectrumStorage<'a>` (e.g., for multi-prime/owned storage) and `Sign` alongside signed scale? (`API-H2`, `API-M3`)
   - Does `bigbits-ntt::Tuning` include `"line"` in `Tuning::NAMES`, a `threads()` getter, or Pass-2 parallel knobs? (`API-H5`, `INT-M3`)
   - Does `bigbits-ntt` use `Product::out_len()` (`a + b - 1` + returned `top`), `Shape::Span`, `Spectrum::square` vs. `sqr`, and `Product::lens()`/`is_empty()`? (`API-M1`, `API-M3`)
2. **`BigBits` `rustfft` replacement inventory:**
   - List every current `rustfft` call site in `BigBits` (raw FFTs, real-packed FFTs, middle products, Barrett/Newton division, half-GCD, base conversion, irrational-base DWT) to confirm whether real-packed/limb-level `SpectrumPlan` and owned spectra (`INT-C4`) or promoted low-level FFT APIs (`INT-M1`) are required.
3. **`BigBits` scratch allocator & memory architecture:**
   - Confirm whether `BigBits` uses a unified `Vec<u64>` scratch arena across multiplication backends (`INT-H5`), and whether static `no_std` bigints require `#![forbid(unsafe_code)]` or `const fn` buffer sizing (`API-M2`, `INT-H7`).
4. **MSRV, features, and FFT↔NTT crossover:**
   - Confirm `BigBits` / `bigbits-ntt` MSRV (currently `bigbits-fft` requires Rust ≥ 1.91, `INT-H8`) and whether `#![no_std]` + `alloc` is supported (`INT-C3`).
   - Benchmark `bigbits-fft` (guaranteed `<= 4096`, checked `4097..15,809`) vs. `bigbits-ntt` on target CPUs to decide whether `BigBits` cuts over to NTT at the guaranteed boundary (`INT-C1`).

---

## 6. Second Pass (2026-12-07): Verification Against `bigbits-ntt` and `BigBits`

**Method.** The first pass could not see `bigbits-ntt` or `BigBits`. Both sit beside this repo, at `../bigbits-ntt` and `../BigBits`. This pass re-checked every earlier finding against them and against the same working tree (`HEAD` `43edcc9` plus the uncommitted diff).
- Four independent reviews (API, performance, integration, correctness) each gave a verdict on every earlier ID in their area, then looked for new issues.
- Nothing in any repo was modified. Probes, fuzzers and timing harnesses were built in a session scratch directory (`/tmp/claude-1000/s/952350770122/scratchpad/{api,perf,integ,cor}/`), which may since have been cleared.
- COR-C1 was re-run independently for this write-up, and the code facts behind PERF-M1 were re-checked against `git show HEAD`.

**Evidence tags:**
- **[run]**: reproduced with a program.
- **[measured]**: timed on an i7-8750H (AVX2+FMA), generic x86-64 build with runtime dispatch. Runs were pinned to one core, the builds were alternated over 3–5 rounds and the minimum kept, and buffer offsets were held fixed. ±2–3% is noise.
- **[asm]**: read in disassembly.
- **[code]**: read in source.
- **[doc]**: read in a repo's docs.
- **[inference]**: reasoned, not checked.

### 6.1 Assessment of the first pass

**What held up:**
- Its line references match the tree.
- The headline correctness bug COR-C1 is real; it was reproduced exactly as written.
- Also real: the size-limit holes, the `leaf_log` flooring, the `#[cfg(test)]` square limits, the scalar table post-passes, and the per-call `RwLock`/`Arc` cost.

**Severity was inflated.** 9 of the 11 rows in its Top Priority table come down by at least one level. There are two causes.
- It counted as defects several things `bigbits-ntt` does exactly the same way, which BigBits already accepts:
  - the sealed `SpectrumStorage` trait;
  - `Product::table_len(.., &Tuning)`;
  - sizing items on `impl X<'static>`;
  - no `alloc` feature;
  - `publish = false`;
  - a consuming `invert`.
- It scored static, `no_std` and wasm32 problems against code paths BigBits never takes with the FFT:
  - BigBits's `no_std` static family uses only the NTT;
  - BigBits builds no wasm32 target.

**Overstated or wrong:**
- COR-C2 and COR-C3 hold only on 1-point plans.
- COR-C4's `±Inf` case is refuted: an overflow does poison the spectrum, through the double-double sum.
- COR-H2 cannot fire in practice, and COR-L2 is unreachable.
- PERF-M1.3 predates the cleanup.
- PERF-M7.1 and PERF-M7.2 are immaterial.
- PERF-H5's 1.5–2.5× AVX-512 estimate is likely ≤ 1.15×.
- The claim that it "trails rustfft at 256/1024" is stale: it ties at 256 and is 1.26× faster at 1024.
- INT-C4's complaint that a `Spectrum` cannot be stored applies equally to `bigbits-ntt`.
- API-H4's example is wrong, because `find_fft_size(10) == 10`.

**What it missed:**
1. **Most of the integration gap.** 3 of BigBits's 5 FFT entry points have no packed replacement at all: middle products, squares mod Bᵐ−1, and batched quadratic forms ([INT2-1](#651-bigbits-fft-call-sites--bigbits-fft)).
2. **The reach change is two-dimensional.** It shrinks BigBits's square range 4×, and BigBits's 1-D limit constants cannot express it (INT2-2).
3. **The cached-table lock is the worst performance problem under threads.** It costs 2.3–2.5× per call at ≤ 128 limbs on 6 threads, not 1–3% (PERF2-H2).
4. **The 4K aliasing that matters is twiddle table against data.** glibc's default placement causes it for every product of ≥ 4096 limbs, costing 12–17% (PERF2-H1).
5. **`cargo doc` fails under `-D warnings`.** That includes a broken link in public `Shape` docs (API2-L1).

### 6.2 Revised priorities

| # | ID | Area | Severity | Summary | Effort |
|---|---|---|---|---|---|
| 1 | INT2-1 / API2-H1 | Integration / API | **Critical** for retiring `rustfft` | No limb-level, real-packed spectrum. Middle products, cyclic squares mod Bᵐ−1 and batches have no replacement except routes at ~1.5–2× the work | Large |
| 2 | COR-C1 | Correctness | **High** | A spectrum poisoned by NaN/Inf at reach 0 has its poison erased by the next accumulation, and `invert_i64`/`invert_exact` return `Ok` | Small |
| 3 | PERF2-H2 | Performance | **High** | Each cached call takes the global `RwLock` and does 2–4 `Arc` clone/drop pairs: 2.3–2.5× slower per call at ≤ 128 limbs on 6 threads | Small–Medium |
| 4 | PERF2-H1 | Performance | **High** | The twiddle table and the data are congruent mod 4096 under glibc's default placement: 1.15–1.17× slower on ≥ 4096-limb products, 1.12–1.16× on ≥ 16K-point spectra | Small |
| 5 | COR-C2 / C3 / C4.1 | Correctness | **High** (the bound is violated; no false `Ok`) | `error_bound()` is violated when a scale or product underflows to subnormal: on 1-point plans, and on any shifted op with a subnormal `\|scale\|` | Small |
| 6 | INT2-2 / INT2-3 / API-H1 | Integration / API | Medium | The exactness reach is a 2-D frontier held inside the crate. There is no public query for tier, transform size or limits, so BigBits's dispatch and cost model can't use it | Small |
| 7 | API-C2 (= COR-M2) | Correctness / API | Medium | Plans return `Ok` for sizes that later panic (from 9·2³³ points on 64-bit) or whose buffers exceed `isize::MAX` (wasm32) | Small |
| 8 | API2-M1 / API-H5 | API | Medium | `Tuning` makes three knobs public that `bigbits-ntt` keeps private, and `with_leaf_log` keeps odd values that the kernels then floor | Small |
| 9 | PERF2-H3 | Performance | High impact | The radix-4 passes above the leaf are 52–66% of products of ≥ 1024 limbs. Fusing them into radix-16 sweeps is estimated at 1.10–1.15× | Large |
| 10 | INT2-4 | Integration | Medium | The FFT is single-threaded; on BigBits's pool the NTT probably wins from about 2–4k limbs | Pass 2 |
| 11 | API2-L1 | API / docs | Low | `RUSTDOCFLAGS="-D warnings" cargo doc` fails: 2 errors with `std`, 3 without | Trivial |
| 12 | PERF2-L3 (= PERF-M1.1/M1.2) | Performance | Low | The uncommitted refactor made `inv` a runtime `bool` and moved stores ahead of twiddle loads: 1–4% on odd-radix products of ≤ 720 limbs | Trivial |

### 6.3 API (second pass)

#### Verdicts on first-pass API findings

| ID | Verdict | Severity (was → now) | Note |
|---|---|---|---|
| API-C1 | Confirmed [run] | Critical → High | The same bug as COR-C1 (§6.6). |
| API-C2 | Confirmed [run] | Critical → Medium | The failures are safe panics, reached only after lending ≥ 128 GiB per buffer on 64-bit. Exact thresholds are in §6.6. `bigbits-ntt` caps at `NTT_MAX_LEN` with `TooLarge`. |
| API-H1 | Confirmed [run] | High → Medium | `Product::new(1000, 15_000)` is guaranteed exact (a-priori bound 0.479), yet its `takes` accepts squares up to 8192 limbs (bound 1.013). `sqr` of 8192 limbs of `0x7FFF…` then returns `Unproven`. The only tier query is `dev::product_error_bound`. |
| API-H2 | Parity: not a defect | High → none | `bigbits-ntt` has the same sealed `SpectrumStorage<'a>` with a blanket impl (`bigbits-ntt/src/spectrum.rs:456-498`), and its callers need the same `&mut *x` reborrow. |
| API-H3 | Partially confirmed | High → Low | All three pre-FFT failure conditions are public getters (`is_exact_int`, `is_exact_real`, `error_bound`), and `bigbits-ntt`'s `invert` also consumes `s`. One part is real: `UnprovenSpectrum { len }` reports the plan's length, not the band's. `forward_real(&[1.5])` → `invert_i64` into one element gives `len: 2` [run]. |
| API-H4 | Parity (a panic, never a wrong value) | High → Low | `bigbits-ntt` also identifies plans by transform size alone. The real flaw is `will_wrap` (COR2-1). The first pass's example is wrong: `Span{11}`/`Span{12}` share size 12; `Span{10}` does not. |
| API-H5 | Partially confirmed | High → Medium | The `leaf_log` part is confirmed: `with_leaf_log(11).leaf_log() == 11`, but the kernels floor it to 10. The `line` part is parity: it is public in `bigbits-ntt` too, documented there as "no plan reads this" (`bigbits-ntt/src/lib.rs:446-449`). Copy that note. |
| API-H6 | Confirmed | High → Low | `invert` + `.re` works, and `bigbits-ntt` has no analogue. |
| API-M1 | Parity | Medium → none | `bigbits-ntt` has the same `table_len(a, b, &Tuning)` asymmetry (there the tuning picks the tier), no `Product::is_empty`/`lens`, and identical `out` contracts. |
| API-M2 | Parity | Medium → none | `bigbits-ntt` puts the same items on `impl X<'static>`, none of them `const fn`. Making them `const` later would be additive. |
| API-M3 | Partially confirmed | Medium → Low | `square` is `bigbits-ntt`'s own name (`spectrum.rs:570`). A real wart: `add_shifted(.., -2.0, Sign::Minus)` adds +2·x [run]. |
| API-M4 | Mostly parity | Medium → Low | `bigbits-ntt`'s `Shape`, `Sign`, `Tuning` and `NttError` don't derive `Hash` either. |
| API-M5 | Confirmed [run] | Low | `{:?}` of a lent 2000×2000 `Product` prints 251,110 bytes. `bigbits-ntt`'s lent tables have a compact manual `Debug`. |
| API-M6 | Confirmed [run], plus one link it missed | Low | See API2-L1. The README's `std::slice` in the `no_std` example is copied verbatim from `bigbits-ntt`'s README. |
| API-M7, M8, L1 | Confirmed | Low | — |
| API-L2 | Partially confirmed | Low | The stale CLAUDE.md names are confirmed: `align_words`/`align_points`, `Flag`/`typed!`, `doubled_roots`, `recombine_pair`, `sin_cos_turn`. But `up_*` and `find_product_digits_within` do exist, and "limbs of scratch" is `bigbits-ntt`'s exact panic text. |
| API-L3 | Parity | none | — |
| API-L4 | Partially confirmed | Low | `bigbits-ntt` asserts the same, but this crate's doc claims "a square touches only the transform size". |

#### Parity with `bigbits-ntt`

- **Same:**
  - Every `Product` item: `new`/`new_in`, `table_len(.., &Tuning)`, the `TABLE_*`/`SCRATCH_*` `_SLOPE`/`_EXTRA` constants (in words per limb), `takes`, `out_len`, `scratch_len`, and the `out` contract with the same panic text (`out` of at least a+b−1 limbs, the top limb returned, or zeros written after it).
  - Which items sit on `'static` and which on `'t`.
  - `SpectrumStorage`; `Sign` (identical derives).
  - `Spectrum::{mul_add, mul_add_shifted, mul_assign, square}`.
  - `Tuning`'s mechanics: `const` getters, clamping `#[must_use]` setters, `NAMES`/`with_named`/`named`, `Default = preset(1)`.
  - Every plan is `Send + Sync`, checked by compiling.
  - Adding pool knobs later would be additive: the fields are private and `preset(threads)` already exists.
- **Justified by the FFT:**
  - `mul`/`sqr` return `Result` (`Unproven`).
  - Convolutions and spectra are over `Complex`.
  - A dynamic error bound replaces `bigbits-ntt`'s `Bound`.
  - A shift is in elements plus an `f64` scale, not bits.
  - The FFT-only error variants.
  - `SpectrumPlan::cyclic_len`.
- **Gratuitous:**
  - Linear `Convolution` leaves rounding noise past x+y−1 where `bigbits-ntt` writes zeros (API2-L2).
  - `Shape::Span` (API2-L4).
  - `FftError`'s `Copy`/`Eq` derives and its `TooLarge { len }` field, where `bigbits-ntt` has `coefficients` (API2-L3).
  - `with_leaf_log` does not round to even, and the knob publicity differs (API2-M1).
- **Structural gap:** `bigbits-ntt`'s level-2 API takes `u64` limbs and returns exact carried limbs (`forward(&[u64])`, `invert(s, lo, mid, hi)`). This crate's takes `Complex`. That is the part BigBits actually uses (API2-H1).

#### New API findings

**API2-H1 — High (Critical for integration; same gap as INT2-1). No limb-level spectrum.**
- `src/spectrum.rs:180-338` and `src/lib.rs:39-43`; compare `bigbits-ntt/src/spectrum.rs:213-301`.
- BigBits uses `bigbits-ntt`'s limb spectrum for middle products (`invert_band`, `BigBits/src/utils/mul.rs:5221`) and batches (`mul_add_shifted(.., bits, sign)`, `mul.rs:8342`). The `rustfft` versions of those calls have no counterpart here: `Product` only does whole products, and level 2 only takes `Complex`.
- Today's workaround: balanced 16-bit digits → `forward_i64` → `mul_add_shifted(shift = bits/16, scale = 2^(bits%16))` → `invert_band_i64` → carry. It is certified, but it does about 2× the work and storage of `Product`'s packing, and every caller must re-implement the digit split and the carry.
- **Recommendation:** mirror `bigbits-ntt`'s limb `SpectrumPlan` call for call:
  - `forward(&[u64], storage)` and `zeroed`, on balanced digits packed two to a point, reusing `decompose_packed`/`recombine`;
  - `mul_add`, `mul_add_shifted(x, y, shift_bits: u64, Sign)`, `mul_assign`, `square`;
  - `invert`/`invert_band(s, [from,] lo, mid, hi) -> Result<(), FftError>`, with `bigbits-ntt`'s per-limb layout and `Unproven` as the per-call failure;
  - a plan taking `(min_len, terms)` that returns `Imprecise` past the checked limit (`K(m)²·norm` on the summed norms), preferring a guaranteed size as `Product::new` does.

**API2-M1 — Medium. `Tuning` makes public knobs that `bigbits-ntt` keeps private.**
- `src/lib.rs:188-199`, `src/preset.rs:8-10`; compare `bigbits-ntt/src/lib.rs:479-504`.
- `leaf_log`, `prefetch_from` and `prefetch_ahead` are in `bigbits-ntt`'s `crate` group. Publishing them commits their names, setters and `with_named` strings; removing them later would be breaking.
- **Recommendation:** move all three to `crate` and keep `line`. If `leaf_log` stays public, round it to even in the setter and change the AArch64 preset from 11 to 10.

**API2-L1 — Low. rustdoc fails under `-D warnings`** [run].
- `src/size.rs:86`: the `Shape::Cyclic` doc links `[`Convolution::cyclic_len`]`, which is out of scope there; the first pass missed this one.
- Also `src/product.rs:531` (`bigbits_ntt::Product`), and `src/twiddles.rs:31` without `std`.
- `bigbits-ntt` passes the same command.
- **Fix:** link `(crate::Convolution::cyclic_len)`, make the `bigbits_ntt` reference a code span, and gate the `dyn_fft_table` link with `cfg_attr`.

**API2-L2 — Low.** `src/convolution.rs:198-233`: a linear `Convolution` leaves rounding noise past the call's own x+y−1. A `Linear{40,40}` plan called with 3×3 inputs left `|out[5..]|` up to 4.7e-16 [run]. `bigbits-ntt` documents and writes zeros there.

**API2-L3 — Low.** `src/size.rs:13-35`: deriving `Copy`/`Eq` on `FftError` makes any later non-`Copy` variant a breaking change. `bigbits-ntt` derives only `Debug`. `TooLarge { len }` holds mixed units (API-M7), where `bigbits-ntt` names the field `coefficients`. Settle both before release.

**API2-L4 — Low.** `Shape::Span{len}` is `Linear{a: len, b: 1}` on every code path. It is absent from `bigbits-ntt` and from the `Convolution` docs and README. Drop it, or document it as an alias.

**API2-L5 — Low.** `src/spectrum.rs:301-338` vs `367-372`: the `invert_exact`/`invert_i64` docs say `Err` comes "before running the backward FFT". It can also come after: a bound in [0.5, 1) with bound + rounding distance ≥ 1, or `|value| ≥ 2^53`. By then `out` is overwritten. Document both cases, and that `out` is unspecified on `Err`.

**API2-L6 — Low.** `src/spectrum.rs:155-163`: `forward_error_factor`/`backward_error_factor` expose the proof's current ρ factorization as public API. Nothing outside `error_bound()` uses them, and `bigbits-ntt` has no analogue. Move them to `dev`.

`cargo clippy --all-targets` is clean with and without default features [run]. Every precision-tier example in the README and docs reproduces exactly [run]:
- 4096² has bound 0.458; 15,809² has 2.000; 15,810² is `Imprecise`.
- 1000×162,000 is accepted; 1000×170,000 is `Imprecise`.
- 64×2,000,000 is accepted; 64×2,100,000 is `Imprecise`.

### 6.4 Performance (second pass)

#### Verdicts on first-pass performance findings

| ID | Verdict | Impact (corrected) | Note |
|---|---|---|---|
| PERF-H1 | Partially confirmed | High; see PERF2-H1 and H3 | The 4K aliasing is real, but the collision that matters is twiddle table against data, not `za` against `zb`: skewing only the data start recovered all of it [measured]. The "trails rustfft" claim is stale: fwd+bwd ties at 256 (2725 vs 2689 cyc) and is 1.26× faster at 1024, 1.39× at 4096, 1.51× at 16,384 and 1.56× at 65,536 [measured]. `leaf_log` 8 or 12 is no better than 10 [measured]. |
| PERF-H2 | Confirmed | Low for BigBits (the `std` path uses the cache); Medium for `new_in` per call | `finish_core_even_down` is 38% of `new_in` at 4096 limbs and 48% at 15,809. `fill_dd_powers` + `root_dd` are 51% at 256 limbs. `new_in` costs 46% of one `mul` at 256 limbs and 10–12% at ≥ 4096 [measured]. |
| PERF-H3 | Partially confirmed | Low end-to-end; Medium for accumulate-heavy use | `mul_add` is only 6–8% of a full fwd/fwd/`mul_add`/`invert` at 1024–4096. The page-aligned "+100–149%" did not reproduce [measured]. |
| PERF-H4 | Confirmed | Medium–High once BigBits's batches move to spectra | `load_i64_and_norms` is scalar at about 3.3 cyc/element: 27.7% of `forward_i64` and 18.6% of the end-to-end i64 case at 4096 [measured]. |
| PERF-H5 | Partially confirmed | Unknown; likely ≤ 1.05–1.15×, not 1.5–2.5× | AVX-512 overrides no fast hook. As a proxy, disabling the AVX2 hooks costs only 1.05–1.15× on products [measured]. The 3.12u that AVX-512's bottom layers add to the bound (`bound.rs:166-168`) is real. |
| PERF-M1.1 | Confirmed | Low (≤ 4%) | HEAD had no `avx2_odd_loop`; the uncommitted refactor added it with a runtime `inv: bool` (`src/simd.rs:1288-1295`). In asm the loop is out of line, with 5 `test dil,dil` per iteration, and the prefetch variant spills `inv` to the stack [asm]. |
| PERF-M1.2 | Confirmed | Low | Forward R=3/5/7 store `p(0)`/`p(1)` before loading the later twiddles; HEAD loaded every twiddle first. Fixing M1.1 and M1.2 together: −3 to −4% at 100 limbs, −2.4% at 180, −1.6% at 720 [measured]. |
| PERF-M1.3 | Refuted as a regression | Low, pre-existing | HEAD's `single_layer_fast` already used `avx2_cmul_aos::<true>` for both steps (`git show HEAD:src/simd.rs`, around line 1546). |
| PERF-M2 | Confirmed | Medium for small spectra | `SpectrumError` is 22% of `mul_add` at n = 1024 and 7% at 4096 [measured]. |
| PERF-M3 | Confirmed | Low–Medium (1.02–1.04×) | Recombine is 8–14% of products [measured]. |
| PERF-M4 | Confirmed, under-rated | **High under threads** | See PERF2-H2. |
| PERF-M5 | Confirmed | Low for BigBits | — |
| PERF-M6 | Partially confirmed | Low / unknown | 34–55 KiB per `add_shifted` monomorphization per ISA [asm]. Not re-timed. |
| PERF-M7.1 | Refuted as material | ≤ 0.2% | 62 norm dispatches at 15,809 limbs is about 6k of 3.4M cycles. |
| PERF-M7.2 | Refuted | 0% | The uop count is the same either way. |
| PERF-M7.3 | Partially confirmed | Low | `vround` is needed on the CHECK path. `scale_round` is 2.3% of the end-to-end i64 case. |
| PERF-M8 | Confirmed | Low–Medium on NEON | The NEON SoA path is native (`ld2`/`st2`), so it matters less there. WASM part (not used by BigBits): `leaf_16_fast` (one complex per register) and `scale_and_accumulate_4` added (the leaf bit-identical to the generic loops; the scale's limbs and carry too, its `CHECK` distance in range and NaN-propagating as NEON's and AVX2's); about 5-15% off transforms and products under Node on the M1, an arm64 host only and measured under heavy load (an x64 host is unmeasured). The two shuffles per `load/store_complex` stay: that is already one shuffle per complex, the minimum for a 2x2 de-interleave, and an AoS `quad_fast` without FMA costs more ops (3 shuffles and a sign flip per twiddle) and measured no gain. Dekker `two_prod` stays: simd128 has no deterministic FMA. |
| Low: 4096→4097 cliff | Confirmed | Inherent | 705–713k → 878–892k cycles (+25%). |
| Low: unbalanced zero padding | Upgraded | Medium for lopsided shapes | See PERF2-M2. |

#### New performance findings

**PERF2-H1 — High. Twiddle table against data, 4K aliasing, in glibc's default placement.**
- **Where:** `src/product.rs:469`, `src/simd.rs:1948` (`align_slice`), `src/twiddles.rs:858` (`AlignedTable::filled`), `src/size.rs:188`, `src/spectrum.rs:175`.
- **Why it happens:** `pass_4_fast` reads `w1` 64 bytes behind its data. When the table and the data are congruent mod 4096, the next iteration's twiddle loads alias the stores just made.
- **Default placement [measured]:** allocations of ≥ 256 KiB come from fresh mmaps. Cached tables of ≥ 16,384 points land at 64 mod 4096. A `Vec<u64>` scratch lands at 16 mod 4096 and is aligned up to 64. So every product of ≥ 4096 limbs, and every spectrum of n ≥ 16,384, collides by default.

| Case [measured] | Aliased | Skewed | Ratio |
|---|---|---|---|
| Cached product, 4096 limbs | 812k cyc | 705k | 1.15× |
| Cached product, 8192 limbs | 1.82M | 1.56M | 1.17× |
| Cached product, 15,809 `mul` / `sqr` | 3.91M / 2.74M | 3.36M / 2.34M | 1.16× / 1.17× |
| Lent product, co-aligned tables, 256 → 15,809 limbs | | | 1.09× → 1.14× |
| Spectrum n = 16,384: `forward_i64` / end-to-end i64 | | | 1.12× / 1.16× |
| Bare FFT, table ≡ data, n = 1024–32,768 | | | fwd 1.10–1.15×, bwd 1.14–1.29× |

- **Prototype:** add 512 words to the scratch and start `za` where `(za − core_even) ≡ 2048 (mod 4096)`. Every layout then runs the same (15,809 `mul`: 3.41–3.43M cycles), at +0.4–2.5% in layouts that were already good, so tune the skew value.
- **Recommendation:** do the same for spectra (about +256 points in `SPECTRUM_EXTRA`) and `Convolution`, or place cached tables at a deliberate offset such as 2048 + 64 mod 4096. Either changes the public `*_EXTRA` constants. Once done, PERF-M1.2 no longer matters.

**PERF2-H2 — High for BigBits. Cached calls take shared locks and atomics.**
- **Where:** `src/twiddles.rs:993-1031` (`dyn_fft_table`, `dyn_product_tables`), `src/product.rs:709`, and `with_tables!` in every `SpectrumPlan` op.
- **Cost:** each call does an `RwLock` read plus 2–4 `Arc` clone/drop pairs, all on cache lines shared across threads. A lookup costs 161 cycles for a power of two and 300 for an odd size.
- **Under 6 threads [measured], cached vs lent `mul` per call:**
  - 64 limbs: 5.6–6.0 µs vs 2.1–2.3 µs (2.5×);
  - 128 limbs: 11.2–11.5 µs vs 4.8–5.0 µs (2.3×);
  - 256 limbs: +4%;
  - 1024 limbs: +0–3%.
- BigBits runs FFT work inside rayon tasks: `FFTCache` hands out `Arc` handles because "its transforms can be tasks on the pool", and `batch.fft_par` exists [doc].
- **Recommendation:** leak cached tables as `&'static`. Only the grown `core_even` is ever replaced, so the leak is bounded by 2×. Resolve the handles once in `Product::new`/`SpectrumPlan::new`, so calls touch no shared state. At minimum, use a per-slot `OnceLock` read.

**PERF2-H3 — High impact, large effort. The radix-4 passes above the 1024-point leaf dominate large products.**
- **Where:** `src/transform.rs:775-818` (`core_even_block`), `src/simd.rs:1574` (`pass_4_fast`).
- **Share:** 52% of a 1024-limb `mul`, 62% at 4096 and 66% at 15,809 [measured].
- **Why:** each level that streams through L2/L3 costs about 2.15–2.3 cyc/point, against about 1.28 in L1. The top level's twiddles add 75% read traffic.
- **Recommendation:** fuse two radix-4 levels per sweep (radix-16) through an L1 gather buffer. Estimated 1.10–1.15× at ≥ 4096 limbs. Generating `w2`/`w3` on the fly would change the constants in `bound.rs`.

**PERF2-M1 — Medium. Odd-part and odd-log sizes pay extra full sweeps on AVX2** (`transform.rs:845-879`).
- At 4097 limbs (m = 9·2048) the two radix-3 passes are 29% and the radix-2 top layer 9%.
- 55,296 points (27·2¹¹) is slower than the larger 57,344 (7·2¹³), and 18,432 costs 1.31× a 16,384 transform [measured].
- **Recommendation:** a fused radix-8 top pass on AVX2 (`TOP_RADIX8` is AVX-512/NEON only today) and fused radix-9/25 passes. Estimated 5–8% across the 4097–15,809 checked range.

**PERF2-M2 — Medium. Lopsided products transform the short operand at full size and never reuse it** (`src/product.rs:468-510`).
- 100×10,000 costs 916–937k cycles, the same as a 4097² product.
- 25 chunks of 100×400 cost 737k even without reuse (1.25× faster). With the short operand's spectrum reused across chunks, the estimate is about 525k (1.8×) [measured/estimate].
- This matters only if BigBits routes l > 8s shapes to the FFT; its current FFT fit covers l ≤ 8s.

**PERF2-M3 — Medium (restates PERF-H4 with a ranking).**
- A SIMD `load_i64` (magic-bias conversion for `|v| < 2^51` plus AoS stores): 1.15–1.25× on `forward_i64`. Small effort.
- A half-length real-input spectrum mode: about 1.8–2×. Large effort; overlaps API2-H1.

**PERF2-L1 — Low–Medium.** Decompose, recombine and scale+carry are 19% of a 15,809-limb `mul` and 25–35% at ≤ 256 limbs. Fuse decompose into the first forward pass and scale+carry into the last inverse pass, and replace the per-limb `extract_epi64` in `scale_and_accumulate_4` (`simd.rs:1502-1508`). Estimated 3–5%.
  - **Status (wave 4).** The per-limb `extract_epi64` part landed in `debb278`. Fusing decompose into the first forward pass was built on NEON (`fcma`) and not merged: the gain did not pay for 29 KB more AArch64 code. It is commit `db55a40`, whose branch is deleted, so the hash names the commit measured and the names below are that commit's, not `master`'s. `transform::forward_limbs` ran the pass the transform would run first (`pass_4` level 0, `top_pass_8`, `single_layer`, outer radix 3/5/7, `pass_9`; zero-padded or not) on each row's balanced digits converted in registers (`product::DigitRows`: one carry chain a row from `carry_into` its start, the top limb precomputed), bit-identical to decomposing then the pass, so `bound.rs` was unchanged. On the M1 (under load) it took 17–25% off decompose + first pass and 0–2.5% off whole products from 192 points up (48-limb squares; below that it was even to 1.5% slower, so `Neon::FIRST_LIMBS_MIN = 192`): interleaved A/B against `731f6dd`, median ratios 0.984–1.003 at 128–1,024 limbs (mostly 0.99–0.995; 1,024-limb squares even), 0.974–0.989 at 1,500–4,096, and 0.976–0.992 for `limb::Spectrum` forwards of 1,024 and 4,096 limbs. Checked-tier operands (squares past 4,096 limbs) were decomposed for their norms first and stayed unfused, so they were even (0.997–1.003). Other backends kept the separate decompose (no x86/Wasm measurement on the M1). The rest of the transform ran through `core_2_from`/`transform_from` past the pass that ran (`done`), so it was not instantiated twice: the AArch64 release `api_tour` grew 29 KB (+3.2%, 910,260 -> 939,212 bytes of `__text`, the `neon_first_*` kernels; a first cut that inlined a second forward continuation grew it 79 KB and needed a 1.65 MiB debug stack frame). The `single_layer` variant (`FirstPass::Radix2`) was reached with the production preset only by odd-log2 power-of-two transforms of 2^19 points and more (`leaf_log` 12, `TOP_RADIX8_REACH` 4: very lopsided lent products, past every square and balanced product the plans take); it was tested bit for bit but not measured.
  - Scale + round + carry fused into the last inverse pass was prototyped on NEON (`quad_fast` backward with four row carry chains stitched by exact ripple, bit-identical limbs and `CHECK` distance) and measured even to 8% slower than the separate passes at 64–16,384 limbs (`CHECK` and not): both passes are SIMD-throughput bound there, so the saved loads and stores buy nothing. Dropped.
  - A carry-lookahead decompose (carries from `x > P`, a scalar fallback only where some limb is `P`) measured 28% faster than today's `decompose_packed_neon` on its own (M1, under load); unexplored for the checked tier's `NORM` decomposition and the other backends.

**PERF2-L2 — Low.** `find_product_plan` picks the fewest digits, not the fastest size; 27·2^k sizes can lose to the next larger size. A per-size cost table would gain 0–5% at specific sizes. Preferring the guaranteed size costs 0–2%.

**PERF2-L3 — Low, trivial.** Make `INV` a const generic again and defer the stores (PERF-M1.1/M1.2): 1–4% on odd-radix products of ≤ 720 limbs [measured].

**PERF2-L4 — Low (a risk to check).** Generic builds dispatch to the hook-less AVX-512 path on any AVX-512F CPU (`simd.rs:700`). Until the hooks exist, either route mode 8 to the AVX2 kernels or confirm on AVX-512 hardware that the generic path is faster.

#### Where the time goes

Cached plans, generic AVX2+FMA build, samply at 4 kHz, minimum cycles. Cycles ÷ 3.4 ≈ ns.

| Case | Cycles | Radix-4 passes | Leaf 16 | Odd / radix-2 top | Recombine | Scale + carry | Decompose |
|---|---|---|---|---|---|---|---|
| `mul` 64 | 6.4k | 29% | 28% | — | 14% | 15% | 6% |
| `mul` 256 | 29.6k | 42% | 26% | — | 11% | 13% | 5% |
| `mul` 1024 | 145k | 52% | 21% | — | 11% | 10% | 4% |
| `sqr` 1024 | 101k | 50% | 20% | — | 11% | 14% | 3% |
| `mul` 4096 | 705–713k | 62% | 17% | — | 9% | 8% | 3% |
| `mul` 4097 | 878–892k | 25% | 17% | radix-3 29%, radix-2 9% | 6% | 6.5% | 2.5% |
| `mul` 15,809 | 3.36M | 66% | 14% | — | 8% | 7% | 4% |
| `sqr` 15,809 | 2.30–2.35M | 61% | 13% | — | 10% | 11% | 3% |
| `mul` 100×10,000 | 916–937k | 40% | 17% | radix-5 19%, radix-3 2% | 10% | 7.5% | 4% |

| Spectrum / plan case | Cycles | Breakdown |
|---|---|---|
| `forward_i64`, n = 4096 | 46–51k | FFT 70%, `load_i64` 28% |
| `mul_add`, n = 4096 / 1024 | 13–18.5k / 3.5k | `SpectrumError` 7% / 22% |
| End-to-end i64 (2 fwd + `mul_add` + `invert_i64`), 4096 | 148–160k | FFT 68%, `load_i64` 19%, `mul_add` 8% |
| `Product::new_in` 256 / 4096 / 15,809 | 13.7k / 91k / 357k | `finish_core_even_down` 12% / 38% / 48% |
| `Product::new` (cached) | 284–771 | — |
| Cached table lookup per call | 161 (pow2) / 300 (odd) | — |

#### FFT against NTT

On a single thread, `bigbits-fft` beats `bigbits-ntt` at every size inside its range [measured, `bigbits_ntt::Tuning::preset(1)`]:

| Case | `mul` speedup over the NTT | `sqr` speedup |
|---|---|---|
| 64 limbs | 2.8× | |
| 256 limbs | 2.2× | |
| 1024 limbs | 2.0× | |
| 4096 limbs | 1.8× | |
| 15,809 limbs | 1.54× | 1.62× |
| 100×10,000 | 1.9× | |

On BigBits's 12-thread pool the picture flips. The crate NTT takes 0.32× the old `rustfft` FFT's single-thread time at 4000 limbs and 0.24× at 16,000 [doc: `BigBits/docs/tuning_implementation.md:1555-1561`]. This crate's FFT is about 1.3–1.5× faster than `rustfft` at those transform sizes [measured, raw FFT], so on a pool the NTT still very likely wins from about 2–4k limbs [inference]. That makes PERF2-H2 and threading (INT2-4) matter more than single-thread speed for BigBits.

### 6.5 Integration (second pass)

#### 6.5.1 BigBits FFT call sites → `bigbits-fft`

All BigBits lines are in `BigBits/src/utils/mul.rs` unless noted, at BigBits `25084e4`.

| BigBits entry | What it does | Replacement | Gap |
|---|---|---|---|
| `fft_entry` (3125), from `mul_dyn` | l×s product, l+s−1 ≤ 131,066; fold check and NTT redo | `Product::new(l, s)` → `mul`; `Imprecise` or `Unproven` → `ntt_entry_dyn` | Shorter reach (INT2-2); no size query for pricing (INT2-3) |
| `fft_sqr_entry` (4273), from `sqr_dyn` | n² for n ≤ 65,533 | `Product::new(n, n)` → `sqr` | Reach falls to 15,809 |
| `fft_mid_mul` (5144), used by division (`div.rs:1864, 2042`) | Middle product on a wrapped 4(2n+1)-digit transform, n ≤ 65,533 | **None.** Stopgaps: a full `Product(2n−1, n)` at 1.5× the digits (n ≤ 10,923 checked, ≤ 2,820 guaranteed); or a `Cyclic` spectrum + `invert_band_i64` at ~2× (proven to n = 8,192 on worst digits, 16,384 on random) [run] | INT2-1 |
| `fft_sqr_mod_bnm1` (4362), used by sqrt (`sqrt.rs:272-286`) | a² mod Bᵐ−1, a cyclic transform of half a full square's size, m ≤ 57,344 | **None** (`Product` is linear only). Stopgaps: `sqr` + fold at ~2× (m ≤ 15,809); or a `Cyclic{4m}` i64 spectrum at ~2× (m ≤ 16,384 worst, 32,768 random) [run] | INT2-1 |
| `fft_batch_mul` (7987), `fft_batch` (7335), `fft_batch_apart` (7228); used by series, theta, ln, AGM | Quadratic forms on shared packed transforms; pool tasks; per-output checks | A `Span` spectrum: `forward_i64` per input, `mul_add_shifted(x, y, digits, 2^ρ, Sign)`, `invert_band_i64` per output. The per-output proof replaces `fft_batch_sound` and the fold check | ~2× (one digit per point); BigBits keeps the digit split and carry (INT2-1) |
| `FFTCache` / `FFT_CACHE` / `fft_twidles` (1839-1940) | Per-thread `rustfft` plans and cis tables | Delete; use the crate's process cache. All public types are `Send + Sync` [run] | None; the same model as the NTT, already accepted (`ntt_integration.md`, Open #9) |
| `find_fft_size`, `fft_mul_size`/`fft_sqr_size`/`fft_mid_size` (1975-1990), `bnm1_size` (4337) | Sizes 4·o·2^a, o ∈ {1,3,5,7,9} | Only `dev::find_fft_size` (hidden) and `SpectrumPlan::cyclic_len`. A `Product`'s chosen size is private | INT2-3 |
| `FFT_ODD_COST`, `fft_transform_work`, `MulEq::fft_ns`, knob `mul.fft_scale` | `rustfft`'s measured price per odd part | Nothing; must be re-measured on this crate's kernels and actual plan sizes | INT2-3 |
| Fold check (`FFT_FOLD_TRIGGER`, `fft_fold_agrees`) | Probabilistic check past 0.25 rounding | Products and squares: replaced by the proof (`Unproven`). Wrapped shapes: only through `invert_*_i64` | The failure model changes (below) |
| Residue check (`verify.rs`) | Debug / opt-in release oracle | Keep as an independent oracle | — |

#### 6.5.2 Reach: BigBits today against `bigbits-fft`

All `bigbits-fft` figures are [run].

| Shape | BigBits now (`rustfft` + fold check) | Guaranteed | Checked per call |
|---|---|---|---|
| Square, n limbs | ≤ 65,533 | ≤ 4,096 | ≤ 15,809; `Imprecise` from 15,810 |
| Lopsided, max l at s = 128 / 1,024 / 2,048 / 4,096 / 8,192 | 130,939 / 130,043 / 129,019 / 126,971 / 122,875 | 89,205 / 15,360 / 7,768 / 4,096 / none | 1,048,448 / 162,816 / 89,696 / 46,885 / 24,920 |
| BigBits's lopsided region fully covered | — | for s ≤ 95 | for s ≤ 1,549 |
| Thin products past BigBits's FFT today | NTT | s = 16: l ≤ 524,272 | s = 16: l ≤ 6,291,440; s = 64: ≤ 2,097,088 (**the FFT's range grows here**) |
| Middle product, n | ≤ 65,533 | no API; as a full `Product`, ≤ 2,820 | as a full `Product`, ≤ 10,923; as a digit spectrum, 8,192 (worst digits) / 16,384 (random) |
| Cyclic square mod Bᵐ−1 | m ≤ 57,344 | no API | as a digit spectrum, m ≤ 16,384 (worst) / 32,768 (random) |
| Worst-digit squares (`0x8000_8000_8000_8000` limbs) | run, fold-checked | always `Ok` to 4,096 | `Ok` at 6,000; `Unproven` from 8,000 (half-worst digits from 12,000); random digits `Ok` to 15,809 |

**The failure model changes.**
- **Today:** the transform always runs. Past 0.25 rounding a one-prime fold check runs, and the NTT redoes the call on a mismatch. This is not a proof: Rosetta produced two wrong middle products, both caught (`BigBits/docs/fft_precision.md:174-178`).
- **With `bigbits-fft`:**
  - every `Ok` is proven, on every backend;
  - `Imprecise` depends only on the lengths and is known at plan time;
  - `Unproven` depends on the operands' digits and usually comes before any transform runs. Structured worst-case operands now go to the NTT deterministically, from about 8k-limb squares.
- A late `Unproven` (bound in [0.5, 1) plus rounding distance ≥ 1) overwrites `out[..la+lb−1]` (`src/product.rs:513-523`). That is harmless for BigBits, because the NTT redo rewrites `out`.

#### 6.5.3 Verdicts on first-pass integration findings

| ID | Verdict | Severity (was → now) | Note |
|---|---|---|---|
| INT-C1 | Partially confirmed | Critical → Medium (→ INT2-3) | `Product::new` is already a cheap length-only check that returns `Imprecise` at plan time. Guaranteed vs checked matters only for pricing and for test constants. The `const fn` / static use is irrelevant because the static family has no FFT. |
| INT-C2 | Partially confirmed | Critical → Low | The overwrite of `out` on a late `Unproven` is real, but BigBits's fallback rewrites all of `out`, batch redos start from the inputs, and BigBits uses no diagnostics beyond counters. |
| INT-C3 | Not applicable | Critical → none (Low for the crate) | BigBits is `std`, or a `core`-only static family that uses the NTT alone; `bigbits-ntt` has the identical feature layout. |
| INT-C4 | Partially confirmed; rescoped as INT2-1 | Critical | The 2× cost is confirmed: 1.98–2.18× `Product::sqr` at 1,024–15,809 limbs [run]. It matters for middle, cyclic and batch only. Item 3 is refuted: `bigbits-ntt`'s `Spectrum<'a>` also borrows its plan (`spectrum.rs:400-401`), and every BigBits spectrum lives inside one call. |
| INT-H5 | Partially confirmed | High → Low | `Product` takes `&mut [u64]` + `scratch_len()`, exactly as BigBits's NTT glue feeds `DynScratch::get` (`mul.rs:3331-3340`). A `Complex` view at an odd word offset (after an odd-length `get_splits`) would lose alignment [code + inference]. |
| INT-H6 | Partially confirmed | High → Low | (1) and (2) are identical in `bigbits-ntt`'s cache (`twiddles.rs:540-560`), already accepted (Open #9). (3) is confirmed but a one-time cached cost. The per-call lock cost is PERF2-H2. |
| INT-H7 | Not applicable | High → none | The static family has no FFT, and BigBits already uses `unsafe` `StaticScratch`. |
| INT-H8 | Partially confirmed | High → Low | None of the three crates declares `rust-version`, and the machine has Rust 1.99.1. This crate needs ≥ 1.91, `bigbits-ntt` ≥ 1.88. `publish = false` matches `bigbits-ntt`, and BigBits's git dependency already rules out crates.io. |
| INT-H9 | Not applicable to BigBits | High → none (Low for the crate) | BigBits builds no wasm32 target. Crate-side thresholds are in §6.6. |
| INT-M1 | Partially confirmed | Medium → Low | BigBits's sizes are a subset of the crate's; size queries are the real need (INT2-3). |
| INT-M2 | Not applicable | Medium → Low | `Complex` is `#[repr(C)]` and layout-compatible with `num_complex`. |
| INT-M3 | Confirmed | Low | BigBits keys nothing on `Tuning`. |
| INT-M4 | Partially confirmed | Low | BigBits trims, returns early on empty operands, and has separate square entries. |
| INT-L1 | Not applicable | none | BigBits targets x86-64 Linux, Rosetta, M1 and aarch64 Linux. |
| INT-L2 | Confirmed | Low | `Send + Sync` holds for all 10 types and `FftError` [run]; there is no regression test for it. |

#### 6.5.4 New integration findings

**INT2-1 — Critical for retiring `rustfft`; High if a partial integration is acceptable.**
- **Issue:** 3 of BigBits's 5 FFT entries have no real-packed replacement: `fft_mid_mul` (5144), `fft_sqr_mod_bnm1` (4362) and `fft_batch_mul` (7987). They are the hot paths for division's Newton and Burnikel–Ziegler steps, sqrt's remainder, and series, theta, ln and AGM.
- **Evidence:** the spectrum route costs 1.98–2.18× `Product::sqr` before BigBits's own split and carry. Its proven reach is middle n ≤ 8,192 (worst digits) and cyclic m ≤ 16,384, against BigBits's 65,533 and 57,344 [run].
- **Recommendation:** add the limb-level spectrum from API2-H1, with `Shape::Cyclic` counted in limbs for mod Bᵐ−1. A minimum alternative is a `Product::mid` and a cyclic `Product`. Until then, integrate only `fft_entry` and `fft_sqr_entry`, and either keep `rustfft` for the other three or route them to the NTT and the existing `sqr_dyn` + fold path.

**INT2-2 — High.**
- **Where:** `BigBits/src/utils/mod.rs:175-195` (the four `FFT_*16BIT_CUTOFF` constants and their `const` asserts), `mul.rs:2845-2855`, `sqrt.rs:272`, `test_mul.rs:4818-4858`, `examples/nn_collect.rs:271`.
- **Issue:** BigBits's soundness limits are 1-D constants. The crate's limit is a 2-D frontier in (la, lb), held inside the crate.
- **Effect:** squares fall from 65,533 to 15,809. Lopsided coverage is complete only for s ≤ 1,549, but it extends beyond BigBits's FFT range for thin products.
- **Recommendation:** make dispatch ask the crate (`Product::new(..).is_ok()` today, or a `const` query, INT2-3). Retire the constants for products and squares, and rewrite the boundary tests against the crate's predicate.

**INT2-3 — Medium.**
- **Where:** `src/product.rs:654` (`digits()` is `pub(crate)`), `src/bound.rs:743-745`, `src/lib.rs:51`; `BigBits/src/utils/mul.rs:1948-1990, 3583-3591`.
- **Issue:** BigBits's cost model cannot price the plan it will get. The plan picks its own size and prefers a guaranteed size, which can be up to about 2× the least checked size.
- **Recommendation:** add `Product::transform_len()`, a `pub const fn` reach query returning `Option<Guaranteed | Checked>`, public `MAX_SQUARE_LIMBS`/`MAX_CHECKED_SQUARE_LIMBS`, and a limb-cyclic size query for `bnm1_size`. This mirrors `ntt_integration.md` Open #4.

**INT2-4 — Medium.** `src/lib.rs:220` has no pool, and BigBits's `dyn_large_priced` (`mul.rs:3651`) reads no thread count. On a pool the NTT probably wins from about 2–4k limbs (§6.4). Make the FFT/NTT dispatch thread-aware. When Pass 2 adds rayon, use BigBits's rayon version and `bigbits-ntt`'s "the crate places its own work" rule.

**INT2-5 — Medium.** The failure model now depends on operand digits, so tests asserting the FFT route or fold counters will break. Replace the fold counters with `Unproven` counters, and point the FFT soundness tests at the reroute path. Guard `src/product.rs:386` with `!CHECK` before integrating; COR-H2 is refuted in practice, but it is cheap insurance.

**INT2-6 — Low.**
- `BigBits/scripts/no_std.sh` (step 2) expects only `big_bits` and `bigbits-ntt`, so declare the dependency as `bigbits-fft = { git, rev, default-features = false, optional = true }` and enable it inside BigBits's `std` feature.
- Nothing can be pinned yet: local `master` is one commit ahead of `origin` (`43edcc9` unpushed), with a +3.5k/−4.7k-line uncommitted diff [run].
- Add `repository` to `Cargo.toml`, as `bigbits-ntt` has.

**INT2-7 — Low.** `BigBits/src/utils/mul.rs:5` imports `Product`, `Sign`, `Spectrum`, `SpectrumPlan` and `Tuning` unqualified from `bigbits_ntt`, and this crate exports the same names. Qualify the imports, e.g. `use bigbits_fft as fft;`.

**INT2-8 — Low.** Mirroring `Tuning` into `BigBits/src/tuning/schema.rs` would give an `fft` section holding only `leaf_log` and the two `prefetch_*` knobs. A sweep over `leaf_log` sees flat steps, because odd values are floored. Every BigBits FFT knob (`mul.fft_scale`, `fft_sqr`, `fft_mid`, `sqr_bnm1_fft`, `batch.fft_par`) needs the retune BigBits already plans.

### 6.6 Correctness (second pass)

#### Verdicts on first-pass correctness findings

| ID | Verdict | Severity (was → now) | Evidence |
|---|---|---|---|
| COR-C1 / API-C1 | **Confirmed** [run; re-run for this write-up] | Critical → **High** | `zeroed().scale(NAN)` gives `error_bound() = inf`. After `add_assign(&sx)` the bound is 9.9e-16 with `exact_int = true`, and `invert_i64` returns `Ok([1, 2, 0, 0])`. The same happens via `forward_real(&[INFINITY])` → `mul_assign(&zero)` → `add_assign`, and via `add_shifted(&zero, 0, NAN)` → `sqr_add` (`Ok([9, 24, 16, 0])`). `invert` of a poisoned zero spectrum writes `0.0`, not NaN. This breaks the documented contract (a non-finite input or scale gives `UnprovenSpectrum`); the integers returned are the "0·NaN = 0" answer. |
| COR-C2 | Partially confirmed: 1-point plans only | Critical → High (bound broken; no false `Ok`) | n = 1, x = [3·2^-550], then `scale(2^-530)`, `scale(2^1000)`, `scale(2^500)`: the output is 0, the exact value 8.12e126, and `error_bound() = 0`. For n ≥ 2 the bound holds, but only because the 2^-1000 floor in `from_forward` and `up_mul_nonneg`'s ulp bump keep e ≥ 2^-1074. The cause, charging no floor for any power of two (`bound.rs:377-379, 468-471`), is real. The first pass's `from_bits(3)` example does not reproduce, because a subnormal input is poisoned at forward (COR-M1). |
| COR-C3 | Partially confirmed: n = 1 only | Critical → High (no false `Ok`) | `Span{1}`, x = y = [2^-538], `mul_add_shifted(.., 0, 2^1000)`: the output is 0, the exact value 1.32e-23, the bound 1.42e-38. For n ∈ {2, 4, 16, 64} the bound holds, by the same artefacts. The floor is added unscaled at `bound.rs:437`. |
| COR-C4 | Part 1 confirmed and **broader than stated**; part 2 not observed; part 3 **refuted** | Critical → High (no false `Ok`) | **Part 1:** any shifted op with shift % n ≠ 0 and a subnormal `\|scale\|`, even an exact power of two, on every backend tested. `Cyclic{8}`, x = [2^200], `add_shifted(&sx, 1, 2^-1060, Plus)` gives error 1.33e-264 against a bound of 2.67e-274; the worst fuzz ratio was 5.9e12. Cause: `ShiftBases` rounds `c.scale(self.scale)` into subnormals (`spectrum.rs:1581-1582`). Normal tiny scales (2^-1022 … 2^-1000, n up to 2^20) do not violate. **Part 3:** the `Cyclic{192}`, `f64::MAX` case gives `error_bound() = inf`, because `Dd::add`'s two-sum (`simd.rs:266-270, 427-431`) turns an `±Inf` lane sum into a NaN low part. A scan of 10,995 large-scale cases found no non-finite output under a finite bound. |
| COR-H1 | Behaviour confirmed, no impact found | High → Low (defence in depth) | No path puts NaN/Inf into points under a finite bound. All 87k certified inversions that returned `Ok` were exact. |
| COR-H2 | **Refuted in practice** | High → Low (hygiene) | The assert fires only if some coefficient rounds wrongly, and the worst observed error/bound is 0.0274 (precision suite) or 0.0014 (hill-climbed). 663 debug-build checked-range products up to 15,809², including adversarial families and 105 `Unproven`, never fired it. Guard it with `!CHECK` anyway. |
| COR-M1 | Confirmed [run] | Medium → Low (a false poison, not unsound) | `forward_real([x, 0])` gives bound `inf` for x ∈ {5e-324, 1e-310, 2^-1024}, while 2^-1023 is fine. Cause: `1.0 / max_abs` overflows (`spectrum.rs:836`). |
| COR-M2 (= API-C2 / INT-H9) | Confirmed [run] | Medium | Thresholds below. |
| COR-M3 (= API-H4) | Confirmed [run] | Medium → Low (a panic only) | See COR2-1. |
| COR-L1 | Confirmed [code] | Low | Harmless on real silicon. |
| COR-L2 | Refuted via the public API | none | `tile_ask_from` is crate-private and the preset is `Some(8 MiB)`, so a zero-sized type never reaches the division. |
| COR-L3 | Confirmed | Low | `each_backend` never runs `Avx2NoFma` on FMA CPUs. Forcing it in this pass's fuzzers found nothing. |

#### Size-limit holes: the smallest failing sizes [run]

- **64-bit, every plan (`new`, `new_in`, `table_len`):** the table builder handles n ≤ 64⁶ = 2³⁶. The smallest valid size above that is 9·2³³ = 77,309,411,328 points, reached by `Cyclic{9 << 33}` or by any `Span{len}` with len ≥ 2³⁶ + 1. The plan returns `Ok`, then the first table fetch panics at `twiddles.rs:165` ("no table has … points"), before allocating anything. `new_in` builds the oracle before checking the buffer length, so it panics there too.
- **64-bit, `std` cache:** `Cyclic{2³³}` overflows `top_rad2[16]` (`twiddles.rs:941`), and `Cyclic{3·2³²}` hits `unreachable!` in `stage_slot` (`twiddles.rs:888`). Both panic only after building a 2³²-point table (64 GiB), so neither was run. The `sin_cos_dd_on` 2⁵³ limit is unreachable because the oracle fails first.
- **64-bit:** `Cyclic{2⁶³}` makes `Convolution::scratch_len()` saturate to `usize::MAX`.
- **wasm32** (run under Node's WASI). The plans return `Ok`, but their buffers exceed `isize::MAX`:

| Plan | Buffer | Size |
|---|---|---|
| `Convolution` `Cyclic{2²⁶}` | scratch | 2,147,483,696 bytes |
| `SpectrumPlan` n = 2²⁷ | spectrum | (n + 3)·16 > 2³¹ bytes |
| `Product::new(2, 33,554,430)` | scratch | 2,147,483,704 bytes |
| `Product::new(1, 48,286,889)` | scratch | 3.76 GB |
| n ≥ 2³¹ | `scratch_len()` | saturates to 4,294,967,295 |

- **Fix:** in `plan_shape`, `find_fft_size` and `find_product_plan`, cap the size at 2³⁶ (or raise the oracle's limit), keep twos below `MAX_TWOS`, and keep bytes ≤ `isize::MAX`. Make the `*_len` math checked rather than saturating, and return `TooLarge`.

#### New correctness findings

No new bug at Critical, High or Medium. Every fuzzer came back clean outside the known classes above.

**COR2-1 — Low.** `src/spectrum.rs:486-488` vs `382-391`: `Spectrum::will_wrap(from)` uses the spectrum's own plan `len`, while inversion checks the inverting plan's `len`.
- `Span{11}` and `Span{12}` share transform size 12. Plan 11's invert accepts a spectrum from plan 12, `s.will_wrap(0)` says `false`, and then `invert_i64` panics at `spectrum.rs:386` [run].
- **Fix:** compare `len` in `same`/`check_plan`, or document that `will_wrap` applies only to the spectrum's own plan.

#### Recommended fixes

| Finding | Fix |
|---|---|
| COR-C1 | Set `fresh = reach == 0 && err.is_finite()`, or drop `!fresh &&` at `bound.rs:465, 580`. Check for poison before the zero shortcut in `invert_band`, and write NaN. |
| COR-C2 | Charge no floor only when the scale is a power of two **and** `\|scale\| ≥ 1`; otherwise charge `SUBNORMAL_FLOOR`. |
| COR-C3 | Use `floor = \|scale\|·SUBNORMAL_FLOOR + SUBNORMAL_FLOOR` for the mul and sqr terms. |
| COR-C4.1 | For `\|scale\| < 2^-500`, keep the twist at unit modulus and apply the scale to `p`, charging u plus the floor; or poison. |
| COR-H2 | Gate `product.rs:386/389` on `!CHECK`. |
| COR-M1 | Rescale by an exact power of two rather than `1/max_abs`. |
| Size holes | As above. |

#### Suspected, unconfirmed

- **COR-C4 part 2:** a normal, non-power-of-two `|scale|` outside [2^-500, 2^500] adds one rounding (≤ u) that `BETA_W` does not cover. It is a gap in the proof, but no case exceeded the bound.
- **AVX-512 and NEON were never executed:** the `Avx512` lanes, `decompose_packed_avx512`, and the generic kernels at lane width 8. There is no hardware or emulator here.
- **Bit-identity:** the cache extends `core_even` by copying a prefix built by an oracle for a different n, and the lent odd-log path derives `core_even` from `top_rad2`. A near-tie rounding could differ from lent tables. 0 differences were observed in 12.5k comparisons.

#### What was run

- **Existing suites:** all pass. `cargo test --release` (41 + 5 + 2 + 9 tests); debug `cargo test` (same counts); `--no-default-features --test no_std` (2); `--test no_heap` (5).
  - Precision suite: the worst product reached 0.0274 of its bound, the hill-climbed worst 0.0014, and the checked range gave "12 proven, 4 false negatives".
- **`Product` against schoolbook and a two-prime modular oracle:** about 80k random cases on the scalar, `Avx2NoFma` and `Avx2+FMA` backends, 0 wrong, 0 `Unproven`. They covered:
  - 13 operand families (all-ones, all-0x8000, 0x7FFF, alternating, sparse, high-bit, …);
  - trailing zeros; lengths 0–2000;
  - a longer `out`; `mul(a, a)` against `sqr`; odd scratch offsets.
- **`Product` at the boundaries:**
  - 4096², 4097², 6000² … 15,809², and lopsided (1, 10⁶), (3, 4·10⁵), (64, 10⁵), in release and debug: 0 wrong; 84–105 `Unproven`, all from adversarial families;
  - 702 edge pairs around `takes()`: 0 wrong;
  - every `leaf_log` 4–30 and prefetch variant, lent against cached: 2,160 cases, all exact;
  - wasm32: 3,958 cases, 0 wrong;
  - plan consistency over 400k (la, lb) pairs (253,596 plans): 0 issues.
- **Spectrum op chains against an exact i128 oracle:** linear and cyclic, all shapes, lent and cached, 3 backends, 17 ops including shifts ≥ n, `conj` and `mul_conj`.
  - About 87k inversions in release, 7.2k in debug and 7.3k on wasm, each through `invert_band`, `invert_band_exact` and `invert_band_i64`.
  - 0 wrong `Ok`, 0 bound violations, 0 reach/wrap mismatches. Certified inversions returned `Unproven` in 2–11% of cases.
- **Extreme-magnitude single terms** (exponents −1074 … 1021): 129k checks with 1,870 violations, all in the known classes: 1,794 from subnormal-scale shifted ops (C4.1) and 76 on n = 1 (C2/C3).
- **Convolution** against an exact oracle: 4,500 cases, 0 bad.
- **Large shifts** up to n = 2²⁰ (`twist_run` 16/64/1024): 0 violations.
- **Bit-identity** across public tunings and lent vs cached: 12.5k comparisons, identical.

### 6.7 Answers to the Section 5 cross-checks

1. **`bigbits-ntt` parity:**
   - `Product::table_len` takes `&Tuning` in `bigbits-ntt` too (there it picks the tier). `Convolution::table_len32/64(shape)` and `SpectrumPlan::table_len32/64(min_len, Bound)` take none.
   - `SpectrumStorage<'a>` is the same sealed trait.
   - `Sign` is identical, but `bigbits-ntt` has **no scale**: `mul_add_shifted(x, y, shift_bits: u64, sign)`.
   - `Tuning::NAMES` has 15 entries in `bigbits-ntt`, including `line` (documented as unread). There is no `threads()` getter. Its pool knobs are public, while `leaf_log` and `prefetch_*` are crate-private.
   - The `out_len` contract and its panic text are identical.
   - `bigbits-ntt` has no `Shape::Span`, no `Product::lens()`/`is_empty()`, and uses `Spectrum::square` alongside `Product::sqr`, as this crate does.
2. **BigBits's `rustfft` usage:**
   - In production code, only `src/utils/mul.rs` uses `rustfft`. Its five entries are `fft_entry`, `fft_sqr_entry`, `fft_mid_mul`, `fft_sqr_mod_bnm1` and the batch engines (§6.5.1). Elsewhere it appears only in tests (`test_mul.rs`, `test_batch.rs`) and probes (`benches/probes/fft_precision.rs`, `fft_sizes.rs`).
   - There are no raw FFTs, half-GCD, base conversion or DWT.
   - Division reaches the FFT through `mid_mul_dyn` and `mul`/`sqr`; sqrt through `sqr_mod_bnm1_dyn`; series and trans through `batch_mul_dyn`.
   - So a limb-level, real-packed spectrum is required. Owned spectra and promoting `dev::*` are not.
3. **Scratch:**
   - There is no unified arena. Dynamic code uses `DynScratch` (`BigBits/src/utils/mod.rs:450-480`), a thread-local pool of `Vec<u64>` with `get`/`get_splits`. Static code uses `StaticScratch<N, K, E, C>`.
   - The FFT views `u64` scratch as `Complex` through an `unsafe` `as_points`.
   - NTT scratch is sized by the plan's `scratch_len()` in dynamic code, and by `SLOPE`/`EXTRA` in static code.
   - `Product` fits the dynamic model unchanged. Its `SLOPE`/`EXTRA` go unused by BigBits, because the static family has no FFT. BigBits has no `#![forbid(unsafe_code)]`.
4. **MSRV, features, crossover:**
   - No crate declares an MSRV. This crate needs ≥ 1.91 (`carrying_add`), `bigbits-ntt` ≥ 1.88.
   - Neither BigBits nor `bigbits-ntt` supports `no_std` + `alloc`.
   - Crossover: on one thread this crate wins everywhere in its range (§6.4); on BigBits's 12-thread pool the NTT very likely wins from about 2–4k limbs. BigBits's `dyn_large_priced` has no NTT price, so it does not read this crossover today.

## Status after the analysis-fixes branch

Performance items still open or newly closed at `analysis-fixes` 448443d. Commit hashes are on `analysis-fixes`. Branch names are the local, unpushed work branches planned for each open item; when this was written some held candidate commits and others were still in progress, so check a branch before relying on it. "Pending x86" means the item merges only after the user's `scripts/x86-gate.sh` numbers on an AVX2+FMA machine.

- **PERF-H2**: power-of-two squaring chains closed, won't fix. They would change twiddle rounding, and tables must stay bit-identical on every backend (9202d04). SIMD `write_quad` has a candidate on `wave4/write-quad`.
- **PERF2-M1**: radix-25 closed, measured slower on the M1 (fused, 1.5-2.3x slower from 12,800 points; 059e676). The AVX2 fused radix-9 (removed in 594e5ed) was measured on the i7-8750H and stays off: products of 6401 and 10753 limbs 2–4% faster, complex 9216 and 27648 points 11.5% and 7.2% slower (`x86/pass9`). The AVX2+FMA `TOP_RADIX8` is on: 2–3.4% faster at some product sizes, no regressions (r1b, merged as 7c0bcb2).
- **PERF2-H3**: radix-16 sweeps are built and off on every backend (slower on the M1; 52915e7). AVX2 sweeps measured 2–15% slower on the i7-8750H, with or without rows padded off one L1d set (`x86/sweep16`, `x86/sweep16-skew`), and stay off.
- **PERF2-L2**: done on AArch64 with `fcma` (per-size cost table; 1307127) and on x86-64 AVX2+FMA (the i7-8750H's table, the chunk model on; a3d9fbe).
- **PERF-M3 / PERF-H3**: the NEON AoS hooks are done (1a3725e). The AVX2 AoS recombine and pointwise paths were measured on the i7-8750H and not merged: the pointwise product is neutral (`x86/aos`), the recombination 1–3% slower on products (`x86/aos-recombine`).
- **PERF-M8**: the NEON items are done. The WASM items (complex load/store shuffles, `leaf_16_fast`, `scale_and_accumulate_4`) are on `wave4/wasm-kernels`. Dekker `two_prod` on wasm is closed, won't fix: `simd128` has no deterministic FMA, and bit-identical tables need an error-free product.
- **COMPLEX slopes and the lent 4K skew (PERF2-H1, lent side)**: P4 is merged (a716adf, a0252b1). On the i7-8750H, lent products are 8.5–13.6% faster and lent spectra up to 16.7%, while cached products from about 8K limbs are 2.1–2.4% slower (the cached plans are skewed too).
- **PERF-M1 / PERF2-L3 (AVX2 odd kernels)**: merged (u9b, b785d8b): direction a const generic, every load before the first store. Neutral on the i7-8750H except `complex_fwd_bwd/28672` −2.4%.
- **PERF2-L1**: the per-lane extract change is merged (debb278); the x86 recheck against its parent is neutral. Fusing decompose into the first NEON pass was built and not merged (db55a40, its branch deleted): 1–2.6% faster at 1,500–4,096 limbs and mostly under 1% below, for 29 KB more AArch64 code. Fusing scale+carry into the last inverse pass was prototyped and dropped: even to 8% slower. The numbers are under PERF2-L1 above.
- **PERF2-M2**: chunked lopsided products are on `wave3/m2-chunked-lopsided`.
