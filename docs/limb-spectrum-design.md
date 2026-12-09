> **Status (2026-12-07): approved by the user** with every recommendation: `pub mod limb` with a separate sealed storage trait; `terms` is an L2 weight budget; carried window plus signed top; `invert_carried`; degree cap 2; N ≥ 4(len+1) digits; guarantee scope A; refusal line 2^80; the reach is accepted; cyclic scope as specified; error fields as specified. Implementation is scheduled after the Wave 1 merges (it depends on U4, U5 and U6).
>
> **Note (2026-12-08, R2 / PERF2-L2).** `Product`'s plan may now take a larger, faster transform of the same tier where a target has measured costs (AArch64 with `fcma`; `bound.rs` "Product plan cost"). Limb plans keep the least size: a linear plan's `N` is the least size Product's search `find_product_plan_for(len + 1, terms^2)` takes at the plan's own weight budget. That is not always a size `Product` takes for some pair: for one term of weight `term_weight(a, b)` with `a + b = len + 1`, `terms^2 = ceil(sqrt(p))^2` can exceed `Product`'s `p = (4a + 3)(4b + 3)` and cross a tier threshold, so `N` can differ from `Product`'s least or own size for `(a, b)`, in either direction. Below, "the least size Product's search takes" means that search at the plan's budget.

# Final design: `bigbits_fft::limb`, a limb-level real-packed spectrum that mirrors `bigbits-ntt`

**Basis.** The engine is product-reuse's: Product's own packed state, exact kernels and bit-identity. On top of it:
- the output contract is literal-mirror's carried band with a signed top, with its window repaired;
- the bound is proof-first's exact `u128` S, with an early skip.

Every fatal flaw the judges raised is fixed or answered in §9. I checked the code at `product.rs:196-600`, `bound.rs:60-770`, `size.rs:161,223`, BigBits `mul.rs` at HEAD `2fc5d8a` (lines 1921, 4294, 5021-5175, 8233-8330), and `bigbits-ntt/src/spectrum.rs:104-280,500-720`.

## Decisions for the user

1. **Placement.** A: `pub mod limb` with the NTT's names (`limb::{SpectrumPlan, Spectrum, SpectrumStorage, Sign}`), so the root keeps 10 names plus one module and BigBits switches with `use bigbits_fft::limb as fft`. B: three new root names (`LimbSpectrumPlan`, …). **Recommend A.**
2. **Storage trait.** A: a separate sealed `limb::SpectrumStorage` over `u64` words. B: add `u64` impls to the existing one, which would also let the complex `SpectrumPlan` accept `&mut [u64]`. **Recommend A.**
3. **Meaning of `terms`.** A: an L2 weight budget, Σ 2^ρ·`term_weight(len_a, len_b)`. B: an NTT-style term count with worst-case norms per term. B misclassifies the middle product by 2× and loses about √2 of reach. **Recommend A.**
4. **`invert`/`invert_band` layout.** A: a carried window plus one signed 192-bit top coefficient. This gives the NTT's identity exactly, the NTT's bits on full inverts, and `ntt_batch_accumulate` works unchanged. B: signed per-limb `V_i` triples. **Recommend A.**
5. **Add `invert_carried(s, from, out) -> Result<i64>`**, a single-buffer carried band with a signed carry, for the middle product and bnm1. **Recommend yes.**
6. **Degree cap of 2.** Products of products, and inverting a bare `forward`, panic. **Recommend yes.** BigBits never chains, and this removes the unproven chain paths.
7. **Linear transform size.** A: N ≥ 4(len+1) digits. That is the least size Product's search takes for len+1 limbs at the plan's weight budget (Product itself may take a larger one of the same tier where faster; a limb plan does not), and the band rule is checked in digits; it equals the NTT's rule unless a term's shift has `shift % 64 ≥ 32` and the band is tight. B: pad to 4(len+1)+3 so the NTT rule holds for every shift, at +12.5% on power-of-two full products. **Recommend A.**
8. **Guarantee scope.** A: `guaranteed()` covers one unshifted term of weight ≤ `terms`, and sums or shifted terms are decided per call by the exact S. B: add a term-count parameter for a-priori guarantees on sums. **Recommend A.**
9. **Refusal line.** A: Product's 2^80. B: a spectrum-only 2^82; it is sound because every Ok still needs per-call B < 1, and it gives about 1.4× random-digit reach. **Recommend A now**, with B as a separate later change.
10. **Accept reach below rustfft.** Middle product: 2,990 guaranteed / 10,642 checked, against rustfft's 65,533. bnm1: 4,096 / 14,336, against 57,344. BigBits routes the rest to the NTT. **Recommend yes.**
11. **Cyclic scope.** m only where 2m points is a transform size (`cyclic_len`); any band in [0, m); shifts mod 64m. **Recommend yes.**
12. **Error fields.** `Unproven{len_a, len_b}` carries the heaviest term's operand lengths. `Imprecise{len_a: min_len, len_b: terms}` with `terms` saturated to usize. **Recommend yes.**

## 1. Public API

```rust
// src/limb.rs; lib.rs: `pub mod limb;`
pub use crate::Sign;
pub trait SpectrumStorage<'a>: sealed::Words<'a> {}   // &'a mut [u64], &'a mut [u64; N], &'a mut Vec<u64> (std)
#[derive(Clone, Copy, Debug)] pub struct SpectrumPlan<'t> { /* digits, len, cyclic, terms, k_sq, lent: Option<ProductLent<'t>>, tuning */ }
pub struct Spectrum<'a> { /* private */ }             // Debug; SpectrumPlan and Spectrum are Send + Sync

impl SpectrumPlan<'static> {
    #[cfg(feature = "std")] pub fn new(min_len: usize, terms: u64, t: &Tuning) -> Result<Self, FftError>;
    #[cfg(feature = "std")] pub fn cyclic(m: usize, terms: u64, t: &Tuning) -> Result<Self, FftError>;
    pub fn table_len(min_len: usize, terms: u64) -> Result<usize, FftError>;
    pub fn cyclic_table_len(m: usize, terms: u64) -> Result<usize, FftError>;
    pub fn cyclic_len(min: usize) -> Result<usize, FftError>;          // least m >= min, 2m points a size
    pub const fn term_weight(len_a: usize, len_b: usize) -> u64;       // ceil(sqrt((4a+3)(4b+3))), saturating
    pub const TABLE_SLOPE: usize = 2 * PRODUCT_TABLE_LINE.0;           // 14
    pub const TABLE_EXTRA: usize = PRODUCT_TABLE_LINE.1 + PRODUCT_TABLE_LINE.0;
    pub const SPECTRUM_SLOPE: usize = PRODUCT_SCRATCH_LINE.0;          // 10: N + 8 <= 5(len+1) + 8
    pub const SPECTRUM_EXTRA: usize = ALIGN_WORDS + PRODUCT_SCRATCH_LINE.0 / 2;
}
impl<'t> SpectrumPlan<'t> {
    pub fn new_in(min_len: usize, terms: u64, tables: &'t mut [u64], t: &Tuning) -> Result<Self, FftError>;
    pub fn cyclic_in(m: usize, terms: u64, tables: &'t mut [u64], t: &Tuning) -> Result<Self, FftError>;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn is_cyclic(&self) -> bool;
    pub fn terms(&self) -> u64;
    pub fn guaranteed(&self) -> bool;
    pub fn transform_len(&self) -> usize;   // N / 2, complex points (as Product::transform_len)
    pub fn spectrum_len(&self) -> usize;    // u64 words: N + ALIGN_WORDS
    pub fn forward<'a>(&'a self, x: &[u64], storage: impl SpectrumStorage<'a>) -> Spectrum<'a>;
    pub fn zeroed<'a>(&'a self, storage: impl SpectrumStorage<'a>) -> Spectrum<'a>;
    pub fn invert(&self, s: Spectrum<'_>, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) -> Result<(), FftError>;
    pub fn invert_band(&self, s: Spectrum<'_>, from: usize, lo: &mut [u64], mid: &mut [u64], hi: &mut [u64]) -> Result<(), FftError>;
    pub fn invert_carried(&self, s: Spectrum<'_>, from: usize, out: &mut [u64]) -> Result<i64, FftError>;
}
impl Spectrum<'_> {
    pub fn mul_add(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>);
    pub fn mul_add_shifted(&mut self, x: &Spectrum<'_>, y: &Spectrum<'_>, shift: u64, sign: Sign); // shift in bits
    pub fn mul_add_terms(&mut self, terms: &[(&Spectrum<'_>, &Spectrum<'_>, u64, Sign)]);
    pub fn mul_assign(&mut self, y: &Spectrum<'_>);
    pub fn square(&mut self);
    pub fn error_bound(&self) -> f64;       // B that invert will test; +inf once unprovable
}
```

**Lines.** Every slope and extra is proved in `size.rs`'s `const _` block, in the NTT's convention (words ≤ SLOPE·len/2 + EXTRA).
- A linear plan works at the least size Product's search takes for len+1 limbs at its weight budget, which may grow to a guaranteed size within those lines. Its tables are `product_table_words(N)` ≤ 7(len+1) + E, and its spectrum is N+8 ≤ 5(len+1)+8.
- Cyclic plans sit under the same lines with len = m.

## 2. Semantics

**Values.**
- `forward(x)` (with `x.len() ≤ max(1, len)`, or ≤ m on cyclic plans) stands for x as balanced 16-bit digits.
- A term is ±2^shift·x·y. The shift is split into d = ⌊shift/16⌋ digits, which move the coefficients (cyclically at N), and ρ = shift mod 16, applied as an exact 2^ρ scale. Sign is exact.
- On cyclic plans everything is mod B^m − 1, because N = 4m and 2^{16N} = B^m.

**Reach and band rule.**
- Each spectrum tracks its digit reach R: `forward` gives the trimmed digit count, and a term gives R_x + R_y − 1 + d.
- `invert_band` and `invert_carried` assert the NTT's checks with the NTT's messages: equal lo/mid/hi lengths, the plan matches, `from + len ≤ len()` (`≤ len()+1` for `invert_carried` on linear plans), and `fresh || R ≤ 4(from + len() + 1)`.
- Because N ≥ 4(len()+1), every wrapped digit lands below 4·from.
- For terms with `shift % 64 < 32` the rule is exactly the NTT's `from + len ≥ a + b − 1 + ⌊shift/64⌋`. Cyclic plans assert only `from + len ≤ m`.

**Output layout.** Let c_D be the exact (wrapped) digit coefficients, and let the window be W = [4·from, min(4(from+len+1), N)), with V = Σ_{D∈W} c_D·2^{16(D−4from)}.
- **`invert_band` / `invert` (from = 0).** On `Ok`, `lo[j]` for j < len−1 is limb j of V, with `mid[j] = hi[j] = 0`. The last entry, `(lo, mid, hi)[len−1]`, is ⌊V/B^{len−1}⌋ in 192-bit two's complement; its magnitude is under 2^162 (8 digits plus a carry), so it always fits. Hence Σ_j (lo_j + mid_j·B + hi_j·B²)·B^j = V **exactly**, which is the identity the NTT's columns satisfy.
- **`invert_carried`** uses W′ = [4·from, 4(from+len)) (clipped to 4m on cyclic plans). It writes `out` = V′ mod B^len and returns ⌊V′/B^len⌋, which is below 2^34 in magnitude.

**Relation to `bigbits-ntt`.**
- A full invert gives the same integer. Under the band rule V is the whole value, and the bits are identical wherever the NTT's lower columns lie in [0, 2^64). The NTT doctest `x·y − 2^64·y²` gives lo = [15, −20], mid = [0, MAX], hi = [0, MAX] in both crates.
- Prefixes agree mod B^{len+1}.
- Bands differ only at their edges: V omits digits below 4·from, a spill of under 2^34 units of B^from, which is `fft_mid_mul`'s existing contract. Columns cannot be recovered from digits, so this cannot be avoided.

**BigBits recipes.**
- **Middle product** (`long[2s−1] × short[s]`):
  1. Plan `new(2s, term_weight(2s−1, s))`; N = `fft_mid_size(s)`.
  2. `x = forward(long)`, then `x.mul_assign(&forward(short))`.
  3. `invert_carried(x, s−1, &mut t[..s+2])?`. Here from + len = 2s+1 = len()+1, and R ≤ 12s−5 ≤ 12s.
  4. `out = t[..s]`. Apply `fft_accumulate_mid`'s tail (`mul.rs:5036-5044`): subtract `next_col` and `next_next_col_lo` from `(t[s], t[s+1])` to get the `(u64, u64)` column-carry state that `nr_rcp`'s `mul_elem` continues (`div.rs:1532`).
  5. There is no `middle_correction` and no `ntt_mid_accumulate`. `Unproven` goes to `ntt_mid_mul_dyn`. About 15 lines change.
- **bnm1 square:**
  1. Plan `cyclic(m, term_weight(m, m))`; `x = forward(a)`; `x.square()`.
  2. `c = invert_carried(x, 0, out)?`.
  3. Fold c end-around and canonicalize, as `fft_sqr_mod_bnm1_impl` does (`mul.rs:4307-4317`).
- **Batch:**
  1. Plan `new(span, max_k Σ 2^ρ·term_weight)`.
  2. Per output: `zeroed`, then `mul_add_shifted` for each term.
  3. `invert` into `ntt_batch_accumulate`, unchanged; or `invert_carried(.., 0, acc)` with the carry sign-extended when `acc.len() ≤ span+1`.
  4. `Unproven` reroutes that output. If a term has `shift % 64 ≥ 32` at a tight top, the assert asks for span+1.

**Errors and empties.**
- **`Unproven`** is returned before the backward FFT if S ≥ 2^69. It is returned after it if B + dist ≥ 1, and the outputs are then unspecified (as in `Product`).
- **Plan errors** are `Imprecise`, `NotASize { n: m }` and `TooLarge`.
- **`fresh` and empty operands** behave as in the NTT (`spectrum.rs:233,238,503-720`).

## 3. Representation and algorithms

**State.**
- The storage is `align_slice` viewed as m = N/2 points z_j = d_{2j} + i·d_{2j+1}, in stages' order.
- A deg-1 spectrum is F_m·z, Product's `za` after the forward pass. A deg-2 spectrum is `recombine`'s 4·Zc.
- Per spectrum the plan stores:
  - deg, R, fresh and doomed;
  - S and Π (`u128`);
  - the norm² (deg 1: exact `u128`, or the length bound 2^30(4a+3));
  - the heaviest lengths;
  - on std plans, the table handle fetched once in `forward`/`zeroed`, so later calls make no further cache lookup.

**Operations.**
- **`forward`:** `trim`, then `decompose_packed::<NORM = !guaranteed>` (`product.rs:150`), zero-fill to the cutoff, then `forward_packed`. That last step is `product_core`'s forward half (`product.rs:468-498`), split out.
- **`mul_assign` / `square`:** `recombine::<false/true>` in place, bit-identical to Product.
- **`mul_add_shifted`:** a new kernel `recombine_acc_range<V, SQR, TW, FRESH, ODD, TWIST>`, extending `recombine_range` (`product.rs:200-237`) with a separate accumulator. For each mirror pair (k, m−k) it:
  1. forms ec and oc exactly as `recombine_range` does;
  2. if d is odd, sets (ec, oc) ← (w·oc, ec), using the `rec_tw` w already in a register. Shifting by one digit maps (E, O) → (ω^k·O, E), wrap included;
  3. twists both by τ_k = ω_m^{⌊d/2⌋k}, conjugated for the mirror slot;
  4. scales by ±2^ρ, folded into τ when `is_prescaled`;
  5. stores (fresh) or adds;
  6. writes back with the existing mirror formula.
  The endpoints are special:
  - Slot 0 (w = 1): an odd shift swaps re and im.
  - Slot 1 (w = −1, τ = (−1)^e): E′ = −τ·O and O′ = τ·E.
  τ comes from `ShiftBases` (`spectrum.rs:1424`) through a new positional accessor over the forward half-ranges [2h, 3h) and the residue blocks: double-double roots, error BETA_W, no tables. `mul_add(x, x)` takes the SQR path.
- **`mul_add_terms`:** version 1 is sequential. Version 2 fuses up to 4 terms per accumulator block in the same op order per element, so it is bit-identical and keeps the same S.
- **Inverts:**
  1. Fresh: write zeros. deg 1: panic. Doomed: `Unproven`.
  2. Otherwise run the backward core in place, then `scale_and_carry::<CHECK>`. This generalizes `scale_and_accumulate_on` (`product.rs:333-392`): it starts at point 2·from, uses scale 4m, returns a signed carry, and reuses `V::scale_and_accumulate_4`.
  3. `invert_band` then builds the top from `limb_value` of the extra limb plus the carry, and zero-fills the other mid/hi entries.
- **Cyclic plans:** exactly 4m digits with no padding. The unsigned top-digit lift in `decompose_packed` (`product.rs:166-189`) keeps an m-limb operand within 4m digits. d is taken mod 4m.

## 4. Exactness proof, per-call check, reach

**Bound.** S is in units of 2^−69 (`bound.rs` `UNIT_BITS`), and B = S·2^−69.
- For each term j: w_j = 2^{ρ_j}·⌈√(n_x·n_y)⌉ and Π_j = Σ_{i≤j} w_i.
- **S = Σ_j k_j·w_j + k_acc·Σ_{j≥2, non-fresh} Π_j**, with saturating `u128` arithmetic.
- k_j is `error_k_parts` with MU replaced by the constant for that kind of term:
  - μ_plain = MU, with Product's op graph;
  - μ_even = MU + BETA_W + GAMMA, for the twist;
  - μ_odd = μ_even + BETA_W + GAMMA. In odd-part blocks w is `cmul(w, block_tw)`, so it carries BETA_W, not BETA;
  - square and accumulate variants use CSQR_GAMMA and CMADD_TERM.
- k_acc = ⌈2·CMADD_ACC·(1+ρ_b)⌉, with ρ_b ≤ 2^−21.
- All constants are derived by `Tracked` on the new kernel, with `test_limb_constants_cover_derivation`.

**Why the bound holds.**
- Product's argument (`bound.rs:16-30`) is linear. Forward errors are relative, ‖Φ(P,Q)‖₁ ≤ 8‖P‖‖Q‖ = 8m·w, and the backward error is proportional to ‖W̃‖₁, so per-term errors and 1-norms add.
- Twists have unit modulus and the odd swap permutes |E| and |O|, so the factor 8 survives.
- Each accumulator add errs by at most CMADD_ACC·|acc|. Summed over the points that is at most 8m·Π_j, and after (1+ρ_b)/(4m) it becomes k_acc·Π_j.
- The cyclic case needs no padding: the proof never used it.

**Check per call.**
- S < 2^68: exact.
- S < 2^69: the CHECK kernels measure dist over the window, and the call is Ok iff fl(B + dist) < 1.
- Otherwise: `Unproven` before any backward transform. A spectrum is marked doomed once S ≥ 2^69, and later kernels are skipped.
- Because every k_j > 16u (`bound.rs:759`), S < 2^69 implies Σw < 2^49, hence |c_D| < 2^49. That keeps magic rounding and `limb_value` valid, the top below 2^162, and the carry below 2^34.

**Plan.**
- `find_product_plan` (`bound.rs:687`) is refactored to take p directly. Product passes `norm_product`. The limb plan passes W² with limbs = len+1, and W² ≥ P, so it is never more optimistic than Product.
- It picks the least size within the lines with K²W² < 2^76; else the least with < 2^80; else `Imprecise`. Cyclic plans test their one size.
- `guaranteed()` is K_plain²·W² < 2^76. Such plans skip the norm pass, as Product does. Sums only enter the checked range once accumulation pushes S past 2^68, and fail only past 2^69 (about 25 or more maximal terms).

**Reach.** Computed from `error_k`; the model reproduces 4096 / 15,809. Shifted terms lose about 5%. These figures get pinned in `const` tests.

| Use | Guaranteed | Checked | BigBits today |
|---|---|---|---|
| Middle product s | 2,990 | 10,642 | 65,533 (rustfft) |
| bnm1 m | 4,096 | 14,336 | 57,344 |

Batch weight budget W, guaranteed / checked:

| Transform (limbs) | 1k | 4k | 16k | 64k |
|---|---|---|---|---|
| W, guaranteed / checked | 21,200 / 84,803 | 18,350 / 73,402 | 16,175 / 64,703 | 14,462 / 57,848 |

**Cost**, as a fraction of `Product::mul` at the same N:
- forward ≈ 0.28×;
- mul_assign ≈ 0.09×, shifted accumulate ≈ 0.12–0.14×;
- `invert_carried` ≈ 0.34×.

Overall:
- One product ≈ 1.00×.
- A middle product costs about 0.7× of a full Product, and bnm1 about 0.5× of sqr plus fold.
- Against today's complex-spectrum stopgap: about 2.1× faster with half the memory.

## 5. Reuse map

**Reused:**
- `decompose_packed`, `trim` and digit norms;
- `product_core`, split into `forward_packed` and `backward_scale`;
- `recombine` and `recombine_on`'s block loop;
- `exact_roots`, `ProductLent::build` and `dyn_product_tables` (`twiddles.rs:1009`); no new table or cache kind;
- `limb_value`, `carry_limb` and `scale_and_accumulate_4`;
- `ShiftBases` and the `is_prescaled` / DD_SCALE constants;
- `error_k_parts`, `norm_within`, `find_product_digits` and `product_*_words`.

**New:**
- `recombine_acc_range` plus endpoint fix-ups (~300 lines over all `Lanes` backends);
- the positional `ShiftBases` accessor (~60);
- `scale_and_carry` and the top composition (~100);
- the μ/k_acc constants, S bookkeeping and the plan refactor (~150);
- `limb.rs` (~500).

## 6. Divergences from bigbits-ntt

1. **Constructors.** `new`/`new_in`/`cyclic`/`cyclic_in(len, weight)` replace `cpu32`/`cpu64`[`_in`]`(len, Bound)`. There is one tier, `terms` is an L2 weight, and the constants carry no 32/64 suffix.
2. **Layout.** A carried digit window replaces limb columns: same value on full inverts, different band edges. The top is always signed.
3. **Middle product.** The plan is 2s, not 2s+1. BigBits keeps the rustfft edge glue and drops `middle_correction`.
4. **Shift granularity.** Shifts move by 16-bit digits plus 2^ρ with ρ < 16. A term with `shift % 64 ≥ 32` may need one more limb of plan when the band is tight.
5. **Errors.** `Unproven` per call and `Imprecise` per plan. The NTT has only device faults.
6. **Degree cap.** Degree is at most 2, and a bare forward cannot be inverted.
7. **Additions.** `cyclic*`, `cyclic_len`, `invert_carried`, `term_weight`, `guaranteed`, `transform_len`, `error_bound`. `transform_len` counts complex points, `N / 2` (changed 2026-12-08 from `N` digits, before release, to match `Product::transform_len`): at least 2(len+1) on a linear plan, exactly 2m on a cyclic one.
8. **Not mirrored.** GPU, `DeviceStorage`, and the pool.

## 7. Test plan

**Bit identity.** `forward`, `forward`, `mul_assign`, then `invert_carried` must equal `Product::mul` at equal N:
- every odd part;
- lengths 1..2,048 (release: up to 15,809);
- random digits and the worst `0x8000…` and `0x7FFF…` digits.

**Oracle.** An independent balanced split with an `i128` digit convolution, checked against V and V′ for every legal (from, len). Cyclic results are checked against the fold mod B^m − 1.

**Shifts.**
- Every d < 4m at small cyclic m.
- Every ρ in 0..16, both signs, 1..32 terms.
- `mul_add_terms` must be bit-identical to the sequential calls, S included.
- Brute-force τ against `twist_factors_for_test`.

**Mirror.**
- The NTT doctests are ported with identical (lo, mid, hi).
- Each copied assert gets a `should_panic` test, at the limit and one past it.
- `Send + Sync`.

**Precision.**
- `Tracked` derivations for every flag combination and the endpoints.
- Adversarial frontiers: a middle product at s = 2,990 must return Ok. At the checked edge, worst digits must return `Unproven` before the backward pass (asserted with a `dev` counter) and random digits must return Ok.
- A `dev` hook perturbs a point by more than B and must never get Ok.
- `error_bound()` must cover the observed error.
- `const` tests pin the reach figures.

**Plumbing.**
- `no_heap`: `new_in`/`cyclic_in` allocate nothing and `CACHE_FETCHES == 0`.
- The `no_std` digest.
- Alignment at storage offsets 0..7.
- The CLAUDE.md builds (AVX2, AVX-512, NEON, wasm) and `api_tour`.

**BigBits.** Compare `mid_mul_buf`, sqr plus fold, and `ntt_batch_mul_dyn` by value; count reroutes; benchmark against Product and rustfft.

## 8. Effort and risks

**Effort.** About 1.6k lines of source and 0.9k of tests, roughly 2.5–3 weeks.

**Risks.**
1. **Twist addressing.** Stages'-order twist addressing in odd-part blocks is the main bug risk. Exhaustive small-m tests cover it.
2. **New constants.** A wrong constant would break "never Ok when wrong". `Tracked` derivation plus the perturbation test cover it.
3. **Accumulation cost.** Accumulation grows with the number of terms: about +7% to S at 8 equal terms and +25% at 32.
4. **Heavy batches** may prefer storing unpacked spectra (one cmul per term). Measure before adding that mode.
5. **A late `Unproven` wastes the forwards.** Callers can test `error_bound()` early.
6. **Docs.** CLAUDE.md's "10 public names" invariant and the README must name `limb`.

## 9. Judges' flaws and how they are resolved

- **Literal-mirror's top could need about 2^225 bits.** The window is clipped to band + 1 limb, so the top stays below 2^162 and the identity is exact rather than mod 2^192.
- **Chain proofs (Young's inequality, tier-2 `SpectrumError`).** Removed by the degree cap.
- **The plan norm model misclassified the middle product.** Weights now come from the real operand shapes.
- **Odd-shift BETA undercount.** Replaced by BETA_W + GAMMA, set by `Tracked`.
- **Accumulation term loosely stated.** k_acc = 2·CMADD_ACC·(1+ρ_b) is now explicit.
- **Storage trait leak.** A separate trait.
- **Middle-product glue unspecified, and proof-first's `ntt_mid_accumulate` sign bug.** The recipe is explicit: `invert_carried` plus the `next_col` subtraction.
- **span+1 for batches.** Not needed with the carried layout, except for tight terms with sub-limb shift ≥ 32 bits.
- **12.5% padding cost.** Gone: N is the least size Product's search takes at the plan's budget, with no +3 padding.
- **Per-call cache lookups.** Each spectrum holds its table handle.
- **Effort estimates.** Revised to 2.5–3 weeks.
