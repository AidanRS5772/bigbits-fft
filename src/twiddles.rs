//! Twiddle tables: each outer stage's root powers and the power-of-two core's radix-4/radix-2
//! tables, plus the bit-reversed recombine roots for `Product`. Backward is forward's conjugate
//! transpose on the same roots, so there is no inverse table.
//!
//! With `std`, plans without lent tables read a process-global cache (`dyn_fft_table`,
//! `dyn_product_tables`) that lives as long as the process: its tables are built on first use,
//! never freed, and read without locks. One table per stage, `top_rad2` and recombine slot (at most
//! a few hundred slots) plus one shared, growing `core_even`. Growth leaks the table it replaces,
//! because handles may still read it. The even cores are `4^k - 4` points, so everything growth ever
//! leaks stays below a third of the largest even core (about 4/3 of it in all). Every table also
//! carries up to 4 KiB of padding that starts it half a page past a 4 KiB boundary, and each growth
//! leaks a 16-byte box.

use core::f64::consts::FRAC_1_SQRT_2;
use core::mem::MaybeUninit;

use super::simd::{align_slice, as_complex_mut, by_arch, root_dd_on, two_sum_v, Complex, Dd, DdC, Lanes, ALIGN};
#[cfg(feature = "std")]
use super::simd::PAGE_BYTES;
use super::size::{fft_table_points, product_table_words, recombine_tw_len, size_parts, FFT_ODD_PARTS, ORACLE_LEVELS};
#[cfg(feature = "std")]
use super::size::MAX_TWOS;
use super::transform::{fft_radix, turned_bits, ODD_MAX};
#[cfg(feature = "std")]
use std::sync::{atomic::{AtomicPtr, Ordering}, Mutex, OnceLock};

/// Transform direction marker: [`FftForward`] or [`FftBackward`].
pub trait FftDir {
    const INV: bool;
}

/// Forward DIF transform (`X[k] = sum x[j] e^(-2 pi i j k / n)`).
pub struct FftForward;
impl FftDir for FftForward {
    const INV: bool = false;
}

/// Backward DIT transform (exact conjugate transpose of forward; unscaled sum with `e^(+2 pi i j k / n)`).
pub struct FftBackward;
impl FftDir for FftBackward {
    const INV: bool = true;
}

/// Tables for a complex transform: the process's cache (`dyn_fft_table`, with `std`) or ones built
/// in lent memory ([`SliceFftTwiddles`]). Sealed.
pub trait FftTwiddles: Tables {}

pub trait Tables: Send + Sync {
    /// Outer stage `(radix, len)` twiddles: `(radix - 1)` contiguous legs of `len / radix` points.
    fn stage(&self, radix: usize, len: usize) -> &[Complex];
    /// Top radix-2 layer when the power-of-two core has an odd `log2` (`core / 2` points); empty
    /// when `log2(core)` is even.
    fn top_rad2(&self) -> &[Complex];
    /// Even-power radix-4 core table: layer with quarter size `q` (`q = 4, 16, 64, ...`) starts at
    /// `q - 4` with `3 * q` entries (`w1`, `w2`, `w3` of length `q` each).
    fn core_even(&self) -> &[Complex];
}

// Maximum outer odd-radix stages over `FFT_ODD_PARTS` (3: `27` and `45`). Every odd part must
// factor over the stage radices 3, 5 and 7.
pub(crate) const MAX_STAGES: usize = {
    let (mut most, mut part) = (0, 0);
    while part < FFT_ODD_PARTS.len() {
        let (mut odd, mut count) = (FFT_ODD_PARTS[part], 0);
        while odd > 1 {
            assert!(fft_radix(odd) != 2, "an odd part in `FFT_ODD_PARTS` has a factor past 7");
            odd /= fft_radix(odd);
            count += 1;
        }
        if count > most {
            most = count;
        }
        part += 1;
    }
    most
};

// Per odd part in `FFT_ODD_PARTS`: `(radix, len_mult, leg_mult)` for up to `MAX_STAGES` outer stages.
const ODD_STAGES: [[(usize, usize, usize); MAX_STAGES]; FFT_ODD_PARTS.len()] = {
    let mut out = [[(0, 0, 0); MAX_STAGES]; FFT_ODD_PARTS.len()];
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        let (mut cur, mut cnt) = (FFT_ODD_PARTS[part], 0);
        while cur > 1 {
            let r = fft_radix(cur);
            let next = cur / r;
            out[part][cnt] = (r, cur, next);
            cur = next;
            cnt += 1;
        }
        part += 1;
    }
    out
};

// Extract outer odd stages `(radix, len, leg)` (outermost first) and power-of-two core length.
#[inline(always)]
pub(crate) fn stages(n: usize) -> ([(usize, usize, usize); MAX_STAGES], usize) {
    if n <= 1 {
        return ([(0, 0, 0); MAX_STAGES], n);
    }
    let Some((part, twos)) = size_parts(n) else {
        unreachable!("a transform size is an odd part in `FFT_ODD_PARTS` times a power of two")
    };
    let row = ODD_STAGES[part];
    let mut outer = [(0, 0, 0); MAX_STAGES];
    let mut i = 0;
    while i < MAX_STAGES {
        let (r, lm, gm) = row[i];
        outer[i] = (r, lm << twos, gm << twos);
        i += 1;
    }
    (outer, 1usize << twos)
}

// Near-correctly-rounded root tables: compensated DD products (<= 13 oracle roots -> < 2^-86
// error; `bound.rs` charges `beta` with `2^-83`). Error-free transforms keep bits identical across backends.
pub(crate) const ANCHOR_BLOCK: usize = 64;

// Base-64 DD digit tables for `w_n^e` (`e < n < 64^6`; error < 2^-90).
struct RootOracle {
    n: usize,
    levels: usize,
    digits: [DigitRow; ORACLE_LEVELS],
}

// One oracle level's digits `g^d` (`d < 64`) split by part, so `V::N` digits load as one vector per part.
struct DigitRow([[MaybeUninit<f64>; ANCHOR_BLOCK]; 4]);

// `DigitRow` part order: `(re.hi, re.lo, im.hi, im.lo)`.
type DdLanes<V> = ((V, V), (V, V));

impl DigitRow {
    #[inline(always)]
    unsafe fn get(&self, d: usize) -> DdC {
        let p = &self.0;
        let part = |k: usize| p[k][d].assume_init();
        DdC { re: Dd { hi: part(0), lo: part(1) }, im: Dd { hi: part(2), lo: part(3) } }
    }

    #[inline(always)]
    unsafe fn set(&mut self, d: usize, z: DdC) {
        let p = &mut self.0;
        p[0][d].write(z.re.hi);
        p[1][d].write(z.re.lo);
        p[2][d].write(z.im.hi);
        p[3][d].write(z.im.lo);
    }

    #[inline(always)]
    unsafe fn load<V: Lanes>(&self, d: usize) -> DdLanes<V> {
        let p = |k: usize| self.0[k].as_ptr().add(d) as *const f64;
        ((V::load(p(0)), V::load(p(1))), (V::load(p(2)), V::load(p(3))))
    }

    #[inline(always)]
    unsafe fn store<V: Lanes>(&mut self, d: usize, ((rh, rl), (ih, il)): DdLanes<V>) {
        let p = &mut self.0;
        rh.store(p[0].as_mut_ptr().add(d) as *mut f64);
        rl.store(p[1].as_mut_ptr().add(d) as *mut f64);
        ih.store(p[2].as_mut_ptr().add(d) as *mut f64);
        il.store(p[3].as_mut_ptr().add(d) as *mut f64);
    }
}

// `Dd::mul_on` lane for lane (`x * o`): the same IEEE operations and an exact `two_prod`, so each
// lane holds the scalar product's bits on every backend.
#[inline(always)]
fn dd_mul_v<V: Lanes>((hi, lo): (V, V), o: Dd) -> (V, V) {
    let (p, e) = V::two_prod(hi, V::splat(o.hi));
    let t = e.vadd(hi.vmul(V::splat(o.lo)).vadd(lo.vmul(V::splat(o.hi))));
    let s = p.vadd(t);
    (s, t.vsub(s.vsub(p)))
}

// `Dd::add` lane for lane.
#[inline(always)]
fn dd_add_v<V: Lanes>((ah, al): (V, V), (bh, bl): (V, V)) -> (V, V) {
    let (s, e) = two_sum_v(ah, bh);
    let (t, f) = two_sum_v(al, bl);
    let u = e.vadd(t);
    let s1 = s.vadd(u);
    let e1 = u.vsub(s1.vsub(s));
    let w = e1.vadd(f);
    let s2 = s1.vadd(w);
    (s2, w.vsub(s2.vsub(s1)))
}

// `DdC::mul_on` lane for lane (`x * g`).
#[inline(always)]
fn ddc_mul_v<V: Lanes>((re, im): DdLanes<V>, g: DdC) -> DdLanes<V> {
    let rr = dd_mul_v(re, g.re);
    let (nh, nl) = dd_mul_v(im, g.im);
    (
        dd_add_v(rr, (nh.vneg(), nl.vneg())),
        dd_add_v(dd_mul_v(re, g.im), dd_mul_v(im, g.re)),
    )
}

// `row[d] = g^d` (`d < need`) by binary doubling, `V::N` products at a time: bit for bit
// `fill_dd_powers_on(row, DdC::ONE, g)`.
#[inline(always)]
unsafe fn fill_digit_row_on<V: Lanes>(row: &mut DigitRow, need: usize, mut g: DdC) {
    debug_assert!((1..=ANCHOR_BLOCK).contains(&need));
    row.set(0, DdC::ONE);
    let mut s = 1;
    while s < need {
        let lim = s.min(need - s);
        let whole = lim - lim % V::N;
        let mut i = 0;
        while i < whole {
            let z = ddc_mul_v::<V>(row.load::<V>(i), g);
            row.store::<V>(s + i, z);
            i += V::N;
        }
        while i < lim {
            row.set(s + i, row.get(i).mul_on::<V>(g));
            i += 1;
        }
        s *= 2;
        if s < need {
            g = g.mul_on::<V>(g);
        }
    }
}

// Fill `dst[k] = seed * g^k` (`k < dst.len()`) by binary doubling.
#[inline(always)]
pub(crate) unsafe fn fill_dd_powers_on<V: Lanes>(dst: &mut [MaybeUninit<DdC>], seed: DdC, mut g: DdC) {
    let need = dst.len();
    dst[0].write(seed);
    let mut s = 1;
    while s < need {
        let lim = s.min(need - s);
        let mut i = 0;
        while i < lim {
            dst[s + i].write(dst[i].assume_init().mul_on::<V>(g));
            i += 1;
        }
        s *= 2;
        if s < need {
            g = g.mul_on::<V>(g);
        }
    }
}

#[inline(always)]
unsafe fn fill_oracle_digits_on<V: Lanes>(n: usize, levels: usize, digits: &mut [DigitRow; ORACLE_LEVELS]) {
    let mut weight = 1usize;
    for row in digits.iter_mut().take(levels) {
        let need = n.div_ceil(weight).min(ANCHOR_BLOCK);
        if need > 1 {
            fill_digit_row_on::<V>(row, need, root_dd_on::<V>(weight, n));
        } else {
            row.set(0, DdC::ONE);
        }
        weight = weight.saturating_mul(ANCHOR_BLOCK);
    }
}

by_arch!(fn fill_oracle_digits<>(n: usize, levels: usize, digits: &mut [DigitRow; ORACLE_LEVELS]) => fill_oracle_digits_on);

impl RootOracle {
    fn init(slot: &mut MaybeUninit<Self>, n: usize) -> &Self {
        assert!(n >= 1);
        let (mut levels, mut span) = (1usize, ANCHOR_BLOCK as u128);
        while span < n as u128 {
            levels += 1;
            span *= ANCHOR_BLOCK as u128;
        }
        assert!(levels <= ORACLE_LEVELS, "no table has {n} points");
        // SAFETY: `n`, `levels`, and `digits[..levels][..need]` are initialized before returning `&Self`.
        unsafe {
            let p = slot.as_mut_ptr();
            (&raw mut (*p).n).write(n);
            (&raw mut (*p).levels).write(levels);
            fill_oracle_digits(n, levels, &mut (*p).digits);
            slot.assume_init_ref()
        }
    }

    // `w_order^e` for `order | self.n`.
    #[inline(always)]
    unsafe fn root_of_on<V: Lanes>(&self, e: usize, order: usize) -> DdC {
        debug_assert!(order > 0 && self.n.is_multiple_of(order));
        let mut idx = (e % order) * (self.n / order);
        let mut acc: Option<DdC> = None;
        for row in &self.digits[..self.levels] {
            let d = idx % ANCHOR_BLOCK;
            idx /= ANCHOR_BLOCK;
            if d != 0 {
                let rd = row.get(d);
                acc = Some(match acc {
                    None => rd,
                    Some(a) => a.mul_on::<V>(rd),
                });
            }
        }
        acc.unwrap_or(DdC::ONE)
    }
}

// `a * (b_hi + b_lo)` for `V::N` deinterleaved lanes -> `((re, re_tail), (im, im_tail))`.
#[inline(always)]
pub(crate) unsafe fn dd_product_parts_v<V: Lanes>(bhr: V, bhi: V, blr: V, bli: V, a: DdC) -> ((V, V), (V, V)) {
    let (ahr, alr, ahi, ali) = (V::splat(a.re.hi), V::splat(a.re.lo), V::splat(a.im.hi), V::splat(a.im.lo));
    let (p1, e1) = V::two_prod(bhr, ahr);
    let (p2, e2) = V::two_prod(bhi, ahi);
    let (s, es) = two_sum_v(p1, p2.vneg());
    let cross = bhr.vmul(alr).vadd(blr.vmul(ahr)).vsub(bhi.vmul(ali).vadd(bli.vmul(ahi)));
    let re_tail = es.vadd(e1.vsub(e2)).vadd(cross);
    let (p3, e3) = V::two_prod(bhr, ahi);
    let (p4, e4) = V::two_prod(bhi, ahr);
    let (t, et) = two_sum_v(p3, p4);
    let cross = bhr.vmul(ali).vadd(blr.vmul(ahi)).vadd(bhi.vmul(alr).vadd(bli.vmul(ahr)));
    let im_tail = et.vadd(e3.vadd(e4)).vadd(cross);
    ((s, re_tail), (t, im_tail))
}

#[inline(always)]
pub(crate) unsafe fn mul_dd_lanes<V: Lanes, const KEEP_LO: bool>(
    hi: *const Complex,
    lo: *const Complex,
    a: DdC,
    dst_hi: *mut Complex,
    dst_lo: *mut Complex,
) {
    let (bhr, bhi) = V::load_complex(hi);
    let (blr, bli) = V::load_complex(lo);
    let ((s, re_tail), (t, im_tail)) = dd_product_parts_v(bhr, bhi, blr, bli, a);
    if KEEP_LO {
        let (re, re_lo) = two_sum_v(s, re_tail);
        let (im, im_lo) = two_sum_v(t, im_tail);
        V::store_complex(dst_hi, re, im);
        V::store_complex(dst_lo, re_lo, im_lo);
    } else {
        V::store_complex(dst_hi, s.vadd(re_tail), t.vadd(im_tail));
    }
}

#[inline(always)]
pub(crate) unsafe fn dd_products_on<V: Lanes>(n: usize, (hi, lo): (*const Complex, *const Complex), a: DdC, (dh, dl): (*mut Complex, *mut Complex)) {
    let whole = n - n % V::N;
    let mut i = 0;
    while i < whole {
        mul_dd_lanes::<V, true>(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i));
        i += V::N;
    }
    if V::N == 8 && n - i >= 4 && V::dd_products_half(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i)) {
        i += 4;
    }
    while i < n {
        mul_dd_lanes::<f64, true>(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i));
        i += 1;
    }
}

#[inline(always)]
pub(crate) unsafe fn round_products_raw_on<V: Lanes>(
    hi: *const Complex,
    lo: *const Complex,
    a: DdC,
    dst: *mut Complex,
    len: usize,
) {
    let whole = len - len % V::N;
    let mut i = 0;
    while i < whole {
        mul_dd_lanes::<V, false>(hi.add(i), lo.add(i), a, dst.add(i), dst.add(i));
        i += V::N;
    }
    if V::N == 8 && len - i >= 4 && V::round_products_half::<false>(hi.add(i), lo.add(i), a, dst.add(i)) {
        i += 4;
    }
    while i < len {
        mul_dd_lanes::<f64, false>(hi.add(i), lo.add(i), a, dst.add(i), dst.add(i));
        i += 1;
    }
}

// Fill DD roots `(hi, lo)[..head]` by doubling from `1` (`!TURNED`: `step = param`; `TURNED`: bit-reversed `s << param`).
#[inline(always)]
unsafe fn double_roots_ptr_on<V: Lanes, const TURNED: bool>(
    head: usize,
    hi: *mut Complex,
    lo: *mut Complex,
    oracle: &RootOracle,
    order: usize,
    param: u128,
) {
    debug_assert!((1..=ANCHOR_BLOCK).contains(&head));
    *hi = Complex::ONE;
    *lo = Complex::ZERO;
    let mut s = 1;
    while s < head {
        let e = if TURNED {
            turned_bits(s << param as u32, order.trailing_zeros())
        } else {
            ((param * s as u128) % order as u128) as usize
        };
        dd_products_on::<V>(s.min(head - s), (hi, lo), oracle.root_of_on::<V>(e, order), (hi.add(s), lo.add(s)));
        s *= 2;
    }
}

// Pre-deinterleaved `bases` in each backend's `load_complex` lane order.
struct SoaBases {
    hr: [MaybeUninit<f64>; ANCHOR_BLOCK],
    hi: [MaybeUninit<f64>; ANCHOR_BLOCK],
    lr: [MaybeUninit<f64>; ANCHOR_BLOCK],
    li: [MaybeUninit<f64>; ANCHOR_BLOCK],
}

impl SoaBases {
    #[inline(always)]
    unsafe fn init<V: Lanes>(
        out: &mut MaybeUninit<Self>,
        bases_hi: *const Complex,
        bases_lo: *const Complex,
        len: usize,
    ) -> &Self {
        let p = out.as_mut_ptr();
        let hr = (&raw mut (*p).hr) as *mut f64;
        let hi = (&raw mut (*p).hi) as *mut f64;
        let lr = (&raw mut (*p).lr) as *mut f64;
        let li = (&raw mut (*p).li) as *mut f64;
        let whole = len - len % V::N;
        let mut i = 0;
        while i < whole {
            let (bhr, bhi) = V::load_complex(bases_hi.add(i));
            let (blr, bli) = V::load_complex(bases_lo.add(i));
            bhr.store(hr.add(i));
            bhi.store(hi.add(i));
            blr.store(lr.add(i));
            bli.store(li.add(i));
            i += V::N;
        }
        out.assume_init_ref()
    }

    // `dst[i] = round(bases[i] * a)` (`i < len`), or with `QUAD` each product's quadrant
    // `[z, -z, -i z, +i z]` at `dst[4 i..4 i + 4]` (`Lanes::store_quads`: the same bits either way).
    #[inline(always)]
    unsafe fn round_products<V: Lanes, const QUAD: bool>(
        &self,
        bases_hi: *const Complex,
        bases_lo: *const Complex,
        a: DdC,
        dst: *mut Complex,
        len: usize,
    ) {
        let hr = self.hr.as_ptr() as *const f64;
        let hi = self.hi.as_ptr() as *const f64;
        let lr = self.lr.as_ptr() as *const f64;
        let li = self.li.as_ptr() as *const f64;
        let whole = len - len % V::N;
        let mut i = 0;
        while i < whole {
            let ((s, re_tail), (t, im_tail)) = dd_product_parts_v(
                V::load(hr.add(i)),
                V::load(hi.add(i)),
                V::load(lr.add(i)),
                V::load(li.add(i)),
                a,
            );
            if QUAD {
                V::store_quads(dst.add(4 * i), s.vadd(re_tail), t.vadd(im_tail));
            } else {
                V::store_complex(dst.add(i), s.vadd(re_tail), t.vadd(im_tail));
            }
            i += V::N;
        }
        if V::N == 8 && len - i >= 4 {
            let dst_at = if QUAD { dst.add(4 * i) } else { dst.add(i) };
            if V::round_products_half::<QUAD>(bases_hi.add(i), bases_lo.add(i), a, dst_at) {
                i += 4;
            }
        }
        while i < len {
            if QUAD {
                let mut z = Complex::ZERO;
                let zp = &raw mut z;
                mul_dd_lanes::<f64, false>(bases_hi.add(i), bases_lo.add(i), a, zp, zp);
                f64::store_quads(dst.add(4 * i), z.re, z.im);
            } else {
                mul_dd_lanes::<f64, false>(bases_hi.add(i), bases_lo.add(i), a, dst.add(i), dst.add(i));
            }
            i += 1;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn dd_at_ptr(hi: *const Complex, lo: *const Complex, idx: usize) -> DdC {
    let (h, l) = (*hi.add(idx), *lo.add(idx));
    DdC { re: Dd { hi: h.re, lo: l.re }, im: Dd { hi: h.im, lo: l.im } }
}

// `dst[j] = w_order^(step * j)` (`order | oracle.n`), 64^2-blocked via oracle + doubled steps/bases.
#[inline(always)]
unsafe fn fill_roots_on<V: Lanes>(oracle: &RootOracle, order: usize, step: usize, dst: &mut [Complex]) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    let (step_u, block) = (step as u128, ANCHOR_BLOCK as u128);
    if len <= ANCHOR_BLOCK {
        let mut blo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
        double_roots_ptr_on::<V, false>(len, dst.as_mut_ptr(), blo.as_mut_ptr() as *mut Complex, oracle, order, step_u);
        return;
    }
    let mut bhi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut blo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut shi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut slo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let (bhp, blp) = (bhi.as_mut_ptr() as *mut Complex, blo.as_mut_ptr() as *mut Complex);
    let (shp, slp) = (shi.as_mut_ptr() as *mut Complex, slo.as_mut_ptr() as *mut Complex);
    double_roots_ptr_on::<V, false>(ANCHOR_BLOCK, bhp, blp, oracle, order, step_u);
    double_roots_ptr_on::<V, false>(len.div_ceil(ANCHOR_BLOCK).min(ANCHOR_BLOCK), shp, slp, oracle, order, step_u * block);
    let mut soa_slot = MaybeUninit::<SoaBases>::uninit();
    let soa = SoaBases::init::<V>(&mut soa_slot, bhp, blp, ANCHOR_BLOCK);
    let mut ahi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut alo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let (ahp, alp) = (ahi.as_mut_ptr() as *mut Complex, alo.as_mut_ptr() as *mut Complex);
    let anchor_step = step_u * block * block;
    for (b, block_dst) in dst.chunks_mut(ANCHOR_BLOCK * ANCHOR_BLOCK).enumerate() {
        let chunks = block_dst.len().div_ceil(ANCHOR_BLOCK);
        let (ch_hi, ch_lo) = if b == 0 {
            (shp as *const Complex, slp as *const Complex)
        } else {
            let a_b = oracle.root_of_on::<V>(((anchor_step * b as u128) % order as u128) as usize, order);
            dd_products_on::<V>(chunks, (shp, slp), a_b, (ahp, alp));
            (ahp as *const Complex, alp as *const Complex)
        };
        for (c, chunk) in block_dst.chunks_mut(ANCHOR_BLOCK).enumerate() {
            if b == 0 && c == 0 {
                core::ptr::copy_nonoverlapping(bhp, chunk.as_mut_ptr(), chunk.len());
            } else {
                soa.round_products::<V, false>(bhp, blp, dd_at_ptr(ch_hi, ch_lo, c), chunk.as_mut_ptr(), chunk.len());
            }
        }
    }
}

// Block roots `Product` recombination reads: `w_n^r` for `r <= (odd - 1) / 2` (`odd <= ODD_MAX`).
pub(crate) const BLOCK_ROOTS: usize = ODD_MAX / 2 + 1;

// Where `w_n^r` (`n` even and not a power of two, `0 < r < n / 2`) sits in `n`'s outer stage
// tables, up to an exact symmetry: `(stage, at, conj, neg)` with
// `w_n^r = (-1)^neg conj^conj(tw.stage(stage)[at])`. Leg `k` of a `(radix, len, leg)` stage holds
// `w_len^(k j) = w_n^(k j n / len)` at `(k - 1) leg + j` (`j < leg`); the targets are `w_n^r`,
// `w_n^(n - r) = conj(w_n^r)`, `w_n^(r + n/2) = -w_n^r` and `w_n^(n/2 - r) = -conj(w_n^r)`.
// `test_block_roots_are_table_entries` checks every odd part and power of two holds every `r`.
pub(crate) fn block_root_slot(n: usize, r: usize) -> Option<(usize, usize, bool, bool)> {
    debug_assert!(n.is_multiple_of(2) && 0 < r && r < n / 2);
    let (outer, _) = stages(n);
    let half = n / 2;
    for (stage, &(radix, len, leg)) in outer.iter().enumerate() {
        if radix == 0 {
            break;
        }
        let step = n / len;
        for (e, conj, neg) in [(r, false, false), (n - r, true, false), (r + half, false, true), (half - r, true, true)] {
            if !e.is_multiple_of(step) {
                continue;
            }
            let e = e / step;
            for k in 1..radix {
                if e.is_multiple_of(k) && e / k < leg {
                    return Some((stage, (k - 1) * leg + e / k, conj, neg));
                }
            }
        }
    }
    None
}

// `w_n^r` for `r <= (odd - 1) / 2` (`odd`: `n`'s odd part; `1` past it, and for a power of two),
// each an outer stage table entry up to an exact sign or conjugation (`block_root_slot`), so within
// `beta` like every table root. Usually the head of the first stage's first leg; a short leg
// (`n = 2 odd` with a first radix of 5 or 7) reads further legs or later stages.
pub(crate) fn exact_roots(tw: &impl Tables, n: usize) -> [Complex; BLOCK_ROOTS] {
    let mut roots = [Complex::ONE; BLOCK_ROOTS];
    let radix = fft_radix(n);
    if radix == 2 {
        return roots;
    }
    let (part, _) = size_parts(n).expect("a transform size is an odd part in `FFT_ODD_PARTS` times a power of two");
    let half_odd = (FFT_ODD_PARTS[part] - 1) / 2;
    let first = tw.stage(radix, n);
    let head = (n / radix).min(half_odd + 1);
    roots[..head].copy_from_slice(&first[..head]);
    for (r, root) in roots.iter_mut().enumerate().take(half_odd + 1).skip(head) {
        *root = match block_root_slot(n, r) {
            Some((stage, at, conj, neg)) => {
                let (radix, len, _) = stages(n).0[stage];
                let w = tw.stage(radix, len)[at];
                let w = if conj { Complex { re: w.re, im: -w.im } } else { w };
                if neg { Complex { re: -w.re, im: -w.im } } else { w }
            }
            // Unreachable (`test_block_roots_are_table_entries`); still a root within `beta`.
            None => root_dd_on::<f64>(r, n).round(),
        };
    }
    roots
}

// `(odd_log2, even_size)` split of a power-of-two core.
const fn core_split(core: usize) -> (bool, usize) {
    let odd_log = !core.trailing_zeros().is_multiple_of(2);
    (odd_log, if odd_log { core / 2 } else { core })
}

// `dst[j] = -i * src[j]` (`j < len`; the ranges are disjoint).
#[inline(always)]
unsafe fn rotate_on<V: Lanes>(src: *const Complex, dst: *mut Complex, len: usize) {
    let whole = len - len % V::N;
    let mut j = 0;
    while j < whole {
        let (re, im) = V::load_complex(src.add(j));
        V::store_complex(dst.add(j), im, re.vneg());
        j += V::N;
    }
    if V::N == 8 && len - j >= 4 && V::rotate_half(src.add(j), dst.add(j)) {
        j += 4;
    }
    while j < len {
        *dst.add(j) = rot_neg_i(*src.add(j));
        j += 1;
    }
}

// The second octant of a first quadrant `dst[0..q]` (`q` even, `dst[..q/2]` filled): `w^(q/2)` and
// `w^(q/2 + j) = -conj(i * w^(q/2 - j))`, i.e. `(-im, -re)` of the mirrored entry.
#[inline(always)]
unsafe fn reflect_octant_on<V: Lanes>(dst: &mut [Complex]) {
    let gen = dst.len() / 2;
    debug_assert!(dst.len() == 2 * gen && gen >= 1);
    let dp = dst.as_mut_ptr();
    *dp.add(gen) = Complex { re: FRAC_1_SQRT_2, im: -FRAC_1_SQRT_2 };
    // Reads `dst[gen - j - l]` (`>= 1`) as it writes `dst[gen + j + l]` (`l < V::N`).
    let mut j = 1;
    while j + V::N <= gen {
        let (re, im) = V::load_complex_rev(dp.add(gen - j));
        V::store_complex(dp.add(gen + j), im.vneg(), re.vneg());
        j += V::N;
    }
    if V::N == 8 && j + 4 <= gen && V::reflect_octant_half(dp.add(gen - j), dp.add(gen + j)) {
        j += 4;
    }
    while j < gen {
        let z = *dp.add(gen - j);
        *dp.add(gen + j) = Complex { re: -z.im, im: -z.re };
        j += 1;
    }
}

// Fill first quadrant `dst[0..q]` with `w_{4q}^0 .. w_{4q}^{q-1}` using octant reflection when `q` is even.
#[inline(always)]
unsafe fn fill_quadrant_on<V: Lanes>(oracle: &RootOracle, order: usize, dst: &mut [Complex]) {
    let q = dst.len();
    debug_assert!(order == 4 * q && q >= 1);
    let even = q.is_multiple_of(2);
    let gen = if even { q / 2 } else { q };
    fill_roots_on::<V>(oracle, order, 1, &mut dst[..gen]);
    if even {
        reflect_octant_on::<V>(dst);
    }
}

// Fill outer stage `(radix, len)`: each leg from the oracle, or (`4 | len`) the first quadrant from
// it and every leg from that quadrant (`stage_legs`). One `fill_roots_on` call site keeps the
// function small (PERF-H2).
#[inline(always)]
unsafe fn fill_stage_on<V: Lanes>(oracle: &RootOracle, radix: usize, len: usize, dst: &mut [Complex]) {
    let m = len / radix;
    debug_assert!(dst.len() == (radix - 1) * m);
    let quarter = len.is_multiple_of(4);
    let q = len / 4;
    let (jobs, gen) = match (quarter, q.is_multiple_of(2)) {
        (false, _) => (radix - 1, m),
        (true, true) => (1, q / 2),
        (true, false) => (1, q),
    };
    let mut k = 0;
    while k < jobs {
        fill_roots_on::<V>(oracle, len, k + 1, &mut dst[k * m..k * m + gen]);
        k += 1;
    }
    if quarter {
        if gen < q {
            reflect_octant_on::<V>(&mut dst[..q]);
        }
        stage_legs(radix, len, dst);
    }
}

by_arch!(fn fill_stage<>(oracle: &RootOracle, radix: usize, len: usize, dst: &mut [Complex]) => fill_stage_on);

// Every leg `k` (`w_len^(k j)`, `j < m = len / radix`) of an outer stage with `4 | len` from its
// first quadrant `dst[0..q]` (`q = len / 4`): strided copies, quarter turns and sign flips.
#[inline(always)]
unsafe fn stage_legs_on<V: Lanes>(radix: usize, len: usize, dst: &mut [Complex]) {
    let (m, q) = (len / radix, len / 4);
    // The safe `stage_legs` wrapper writes through raw pointers: real asserts (O(1) per stage).
    assert!(
        matches!(radix, 3 | 5 | 7) && len > 0 && len.is_multiple_of(4 * radix) && dst.len() >= (radix - 1) * m,
        "radix-{radix} stage of {len} points lent {}",
        dst.len()
    );
    let dp = dst.as_mut_ptr();
    // Legs `k = radix - 1 ..= 3` live at `(k - 1) * m >= 2m > 7m/4 >= q`, disjoint from `dst[0..q]`.
    let mut k = radix - 1;
    while k >= 3 {
        let leg = dp.add((k - 1) * m);
        let (mut j, mut rem) = (0usize, 0usize);
        for quad in 0..4u8 {
            let end = j + (q - rem).div_ceil(k).min(m - j);
            match quad {
                0 => while j < end { *leg.add(j) = *dp.add(rem); rem += k; j += 1; },
                1 => while j < end { let z = *dp.add(rem); *leg.add(j) = Complex { re: z.im, im: -z.re }; rem += k; j += 1; },
                2 => while j < end { let z = *dp.add(rem); *leg.add(j) = Complex { re: -z.re, im: -z.im }; rem += k; j += 1; },
                _ => while j < end { let z = *dp.add(rem); *leg.add(j) = Complex { re: -z.im, im: z.re }; rem += k; j += 1; },
            }
            if j == m {
                break;
            }
            rem -= q;
        }
        k -= 1;
    }
    // Leg `k = 2` (`dst[m..2m]`): backward walk never overwrites unread `dst[0..q]` (`quad <= 2`).
    let leg2 = dp.add(m);
    let e0 = 2 * (m - 1);
    let (mut quad, mut rem) = ((e0 / q) as u8, e0 % q);
    let mut j = m;
    while j > 0 {
        let start = j - (rem / 2 + 1).min(j);
        match quad {
            0 => while j > start { j -= 1; *leg2.add(j) = *dp.add(rem); rem = rem.wrapping_sub(2); },
            1 => while j > start { j -= 1; let z = *dp.add(rem); *leg2.add(j) = Complex { re: z.im, im: -z.re }; rem = rem.wrapping_sub(2); },
            _ => while j > start { j -= 1; let z = *dp.add(rem); *leg2.add(j) = Complex { re: -z.re, im: -z.im }; rem = rem.wrapping_sub(2); },
        }
        if j == 0 {
            break;
        }
        rem = rem.wrapping_add(q);
        quad -= 1;
    }
    // Leg 1 past the first quadrant: `w^(q + j) = -i * w^j`.
    if m > q {
        rotate_on::<V>(dp, dp.add(q), m - q);
    }
}

by_arch!(#[inline(never)] fn stage_legs<>(radix: usize, len: usize, dst: &mut [Complex]) => stage_legs_on);

// Fill top radix-2 layer (`w_{core}^0 .. w_{core}^{core/2 - 1}`) using octant + quadrant symmetry.
#[inline(always)]
unsafe fn fill_top_rad2_on<V: Lanes>(oracle: &RootOracle, core: usize, dst: &mut [Complex]) {
    let h = core / 2;
    assert!(core >= 2 && core.is_power_of_two() && dst.len() == h, "top radix-2 layer of {core} lent {}", dst.len());
    if h == 1 {
        dst[0] = Complex::ONE;
        return;
    }
    let q = h / 2;
    fill_quadrant_on::<V>(oracle, core, &mut dst[..q]);
    let dp = dst.as_mut_ptr();
    rotate_on::<V>(dp, dp.add(q), q);
}

by_arch!(fn fill_top_rad2<>(oracle: &RootOracle, core: usize, dst: &mut [Complex]) => fill_top_rad2_on);

#[inline(always)]
fn rot_neg_i(z: Complex) -> Complex {
    Complex { re: z.im, im: -z.re }
}

#[inline(always)]
fn negated(z: Complex) -> Complex {
    Complex { re: -z.re, im: -z.im }
}

// One radix-4 core layer of quarter size `q` (`q = 4^k`, so `q % 3 == 1` and `q % 12 == 4`) from its
// `w1 = w^j` (`w = w_{4q}`, `j < q`): `w2[j] = w^(2j)`, `w3[j] = w^(3j)` and, unless `prev` is null,
// the next layer's `w1[j] = w^(4j)`. One pass over `w1`, each entry read once: `w1[i]` is `w2[i/2]`
// and `-i * w1[i] = w2[q/2 + i/2]` (even `i`); by `i % 3` it is `w3[i/3]` (0), `-i * w1[i] =
// w3[(i + q)/3]` (2) or `-w1[i] = w3[(i + 2q)/3]` (1); and `prev[i/4]` (`4 | i`). Copies and sign
// flips only, so the bits are the old three-pass derivation's.
#[inline(always)]
unsafe fn derive_core_layer(q: usize, w1: *const Complex, w2: *mut Complex, w3: *mut Complex, prev: *mut Complex) {
    debug_assert!(q >= 4 && q % 12 == 4);
    let (h, blocks) = (q / 2, q / 12);
    let (rot_at, neg_at) = (w3.add(q.div_ceil(3)), w3.add((2 * q).div_ceil(3)));
    let mut b = 0;
    while b < blocks {
        let src = w1.add(12 * b);
        let z = |k: usize| *src.add(k);
        let (lo2, hi2) = (w2.add(6 * b), w2.add(h + 6 * b));
        let mut c = 0;
        while c < 6 {
            let v = z(2 * c);
            *lo2.add(c) = v;
            *hi2.add(c) = rot_neg_i(v);
            c += 1;
        }
        let (d0, d1, d2) = (w3.add(4 * b), rot_at.add(4 * b), neg_at.add(4 * b));
        let mut c = 0;
        while c < 4 {
            *d0.add(c) = z(3 * c);
            *d1.add(c) = rot_neg_i(z(3 * c + 2));
            *d2.add(c) = negated(z(3 * c + 1));
            c += 1;
        }
        if !prev.is_null() {
            let p = prev.add(3 * b);
            *p = z(0);
            *p.add(1) = z(4);
            *p.add(2) = z(8);
        }
        b += 1;
    }
    // The last four entries `i = q - 4 .. q` (`q - 4 = 12 * blocks`).
    let mut i = 12 * blocks;
    while i < q {
        let v = *w1.add(i);
        if i % 2 == 0 {
            *w2.add(i / 2) = v;
            *w2.add(h + i / 2) = rot_neg_i(v);
        }
        match i % 3 {
            0 => *w3.add(i / 3) = v,
            2 => *w3.add((i + q) / 3) = rot_neg_i(v),
            _ => *w3.add((i + 2 * q) / 3) = negated(v),
        }
        if i % 4 == 0 && !prev.is_null() {
            *prev.add(i / 4) = v;
        }
        i += 1;
    }
}

// Derive `w2, w3` and subsampled lower radix-4 levels from `q_top` (whose `w1` is populated) down to
// `have_size` (layers of size `<= have_size` are kept). The safe `finish_core_even_down` wrapper
// writes through raw pointers, so its bounds are real asserts (O(1) per table).
#[inline(always)]
unsafe fn finish_core_even_down_on<V: Lanes>(have_size: usize, q_top: usize, dst: &mut [Complex]) {
    assert!(
        q_top >= 4 && q_top.is_power_of_two() && q_top.trailing_zeros().is_multiple_of(2) && have_size >= 4,
        "even core from {q_top} down to {have_size}: not powers of four of at least 4"
    );
    assert!(dst.len() >= 4 * q_top - 4, "even core of {} points lent {}", 4 * q_top, dst.len());
    let base = dst.as_mut_ptr();
    let mut q = q_top;
    loop {
        let more = q > have_size;
        let w1 = base.add(q - 4);
        let prev = if more { base.add(q / 4 - 4) } else { core::ptr::null_mut() };
        derive_core_layer(q, w1, w1.add(q), w1.add(2 * q), prev);
        if !more {
            break;
        }
        q /= 4;
    }
}

by_arch!(fn finish_core_even_down<>(have_size: usize, q_top: usize, dst: &mut [Complex]) => finish_core_even_down_on);

// Fill radix-4 core layers from `have_size` up to `target_size` (powers of 4 >= 4).
#[inline(always)]
unsafe fn fill_core_even_on<V: Lanes>(oracle: &RootOracle, have_size: usize, target_size: usize, dst: &mut [Complex]) {
    debug_assert!(have_size >= 4 && target_size >= 4 && dst.len() == target_size - 4);
    if target_size <= have_size {
        return;
    }
    let q_top = target_size / 4;
    fill_quadrant_on::<V>(oracle, target_size, &mut dst[q_top - 4..2 * q_top - 4]);
    finish_core_even_down_on::<V>(have_size, q_top, dst);
}

by_arch!(fn fill_core_even<>(oracle: &RootOracle, have_size: usize, target_size: usize, dst: &mut [Complex]) => fill_core_even_on);

// Expand `groups` base roots into bit-reversed 4-point quadrants `[z, -z, -i*z, +i*z]` in `dst[0..4*groups]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn fill_blocks_quad_on<V: Lanes>(
    bases_hi: *const Complex,
    bases_lo: *const Complex,
    soa: &SoaBases,
    steps_hi: *const Complex,
    steps_lo: *const Complex,
    oracle: &RootOracle,
    core: usize,
    base: usize,
    dst: &mut [Complex],
    groups: usize,
) {
    debug_assert!(dst.len() == 4 * groups);
    let (dp, bits) = (dst.as_mut_ptr(), core.trailing_zeros());
    if groups == 1 {
        let z = oracle.root_of_on::<V>(turned_bits(base, bits), core).round();
        f64::store_quads(dp, z.re, z.im);
        return;
    }
    let mut ahi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut alo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let (ahp, alp) = (ahi.as_mut_ptr() as *mut Complex, alo.as_mut_ptr() as *mut Complex);
    let block_groups = ANCHOR_BLOCK * ANCHOR_BLOCK;
    let (mut b, mut done) = (0, 0);
    while done < groups {
        let b_groups = (groups - done).min(block_groups);
        let chunks = b_groups.div_ceil(ANCHOR_BLOCK);
        let a_b = oracle.root_of_on::<V>(turned_bits(base + (b << 14), bits), core);
        if chunks > 1 {
            dd_products_on::<V>(chunks, (steps_hi, steps_lo), a_b, (ahp, alp));
        }
        let (mut c, mut c_off) = (0, 0);
        while c < chunks {
            let clen = (b_groups - c_off).min(ANCHOR_BLOCK);
            let a = if chunks == 1 { a_b } else { dd_at_ptr(ahp, alp, c) };
            soa.round_products::<V, true>(bases_hi, bases_lo, a, dp.add(4 * (done + c_off)), clen);
            c += 1;
            c_off += clen;
        }
        b += 1;
        done += b_groups;
    }
}

// Bit-reversed core roots for `Product` recombination using 4-point quadrant symmetry `[z, -z, -i*z, +i*z]`.
#[inline(always)]
unsafe fn fill_recombine_tw_on<V: Lanes>(oracle: &RootOracle, m: usize, dst: &mut [Complex]) {
    debug_assert!(m >= 2 && m.is_multiple_of(2) && dst.len() == recombine_tw_len(m));
    let core = 1usize << m.trailing_zeros();
    let max_groups = if m != core {
        if core == 2 {
            dst[0] = Complex::ONE;
            dst[1] = Complex { re: -1.0, im: 0.0 };
            return;
        }
        core / 4
    } else {
        dst[0] = Complex::ONE;
        if core >= 4 {
            dst[1] = Complex { re: 0.0, im: -1.0 };
        }
        if core >= 8 {
            dst[2] = Complex { re: FRAC_1_SQRT_2, im: -FRAC_1_SQRT_2 };
            dst[3] = Complex { re: -FRAC_1_SQRT_2, im: FRAC_1_SQRT_2 };
        }
        if core < 16 {
            return;
        }
        core / 16
    };
    let mut bhi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut blo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut shi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut slo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let (bhp, blp) = (bhi.as_mut_ptr() as *mut Complex, blo.as_mut_ptr() as *mut Complex);
    let (shp, slp) = (shi.as_mut_ptr() as *mut Complex, slo.as_mut_ptr() as *mut Complex);
    let blen = max_groups.min(ANCHOR_BLOCK);
    double_roots_ptr_on::<V, true>(blen, bhp, blp, oracle, core, 2);
    if max_groups > ANCHOR_BLOCK {
        double_roots_ptr_on::<V, true>(max_groups.div_ceil(ANCHOR_BLOCK).min(ANCHOR_BLOCK), shp, slp, oracle, core, 8);
    }
    let mut soa_slot = MaybeUninit::<SoaBases>::uninit();
    let soa = SoaBases::init::<V>(&mut soa_slot, bhp, blp, blen);
    if m != core {
        fill_blocks_quad_on::<V>(bhp, blp, soa, shp, slp, oracle, core, 0, dst, max_groups);
    } else {
        let mut h = 4;
        while h < core / 2 {
            fill_blocks_quad_on::<V>(bhp, blp, soa, shp, slp, oracle, core, 2 * h, &mut dst[h..2 * h], h / 4);
            h *= 2;
        }
    }
}

by_arch!(fn fill_recombine_tw<>(oracle: &RootOracle, m: usize, dst: &mut [Complex]) => fill_recombine_tw_on);

// The generators as they were before PERF-H2, held bit for bit against the ones above.
#[cfg(all(test, feature = "std"))]
mod legacy;

// --- Lent twiddle tables (zero allocation, `no_std` and `std` `*_in` constructors) ---

/// Twiddle tables for one complex transform built in caller-lent memory: its `n - 1` roots, each
/// sub-table starting on a 64-byte boundary.
#[derive(Clone, Copy)]
pub struct SliceFftTwiddles<'t> {
    tw: &'t [Complex],
    outer: [(usize, usize, usize); MAX_STAGES],
    top_rad2: (usize, usize),
    core_even: (usize, usize),
}

impl core::fmt::Debug for SliceFftTwiddles<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "SliceFftTwiddles {{ {} points }}", self.tw.len())
    }
}

impl<'t> SliceFftTwiddles<'t> {
    /// Build twiddle tables for a transform of `n` points inside `buf` (at least
    /// `Convolution::table_len` of a cyclic `n`: `n - 1` points and a few to align them; need not be
    /// zeroed). Panics, before building anything, if `buf` is shorter or no transform has `n` points.
    pub fn build(n: usize, buf: &'t mut [Complex]) -> Self {
        if n <= 1 {
            return SliceFftTwiddles { tw: &[], outer: [(0, 0, 0); MAX_STAGES], top_rad2: (0, 0), core_even: (0, 0) };
        }
        let need = fft_table_points(n);
        assert!(buf.len() >= need, "a transform of {n} points takes {need} table points and was lent {}", buf.len());
        assert!(
            size_parts(n).is_some() && n as u64 <= super::size::ORACLE_MAX_SIZE,
            "no table has {n} points"
        );
        let mut oracle_slot = MaybeUninit::<RootOracle>::uninit();
        let oracle = RootOracle::init(&mut oracle_slot, n);
        Self::build_with(oracle, n, buf)
    }

    fn build_with(oracle: &RootOracle, n: usize, buf: &'t mut [Complex]) -> Self {
        let need = fft_table_points(n);
        assert!(buf.len() >= need, "a transform of {n} points takes {need} table points and was lent {}", buf.len());
        debug_assert!(n >= 2);
        let buf = align_slice(&mut buf[..need]);
        // Each sub-table starts on a boundary of its own (`FFT_TABLE_PAD` covers the gaps).
        let next = |at: usize| at.next_multiple_of(ALIGN / 16);
        let (stage_list, core) = stages(n);
        let mut outer = [(0, 0, 0); MAX_STAGES];
        let mut at = 0;
        for (slot, (radix, len, leg)) in outer.iter_mut().zip(stage_list) {
            if radix != 0 {
                let sz = (radix - 1) * leg;
                at = next(at);
                fill_stage(oracle, radix, len, &mut buf[at..at + sz]);
                *slot = (radix, len, at);
                at += sz;
            }
        }
        let (odd_log, even_size) = core_split(core);
        let top_rad2 = if odd_log {
            let h = core / 2;
            at = next(at);
            fill_top_rad2(oracle, core, &mut buf[at..at + h]);
            let span = (at, h);
            at += h;
            span
        } else {
            (at, 0)
        };
        let even_len = even_size.saturating_sub(4);
        at = next(at);
        debug_assert!(at + even_len <= buf.len());
        if even_len > 0 {
            if odd_log {
                let (head, tail) = buf.split_at_mut(at);
                let top = &head[top_rad2.0..top_rad2.0 + top_rad2.1];
                let q_top = even_size / 4;
                for (j, slot) in tail[q_top - 4..2 * q_top - 4].iter_mut().enumerate() {
                    *slot = top[2 * j];
                }
                finish_core_even_down(4, q_top, &mut tail[..even_len]);
            } else {
                fill_core_even(oracle, 4, even_size, &mut buf[at..at + even_len]);
            }
        }
        let buf = &buf[..at + even_len];
        SliceFftTwiddles { tw: buf, outer, top_rad2, core_even: (at, even_len) }
    }
}

impl FftTwiddles for SliceFftTwiddles<'_> {}

impl Tables for SliceFftTwiddles<'_> {
    fn stage(&self, radix: usize, len: usize) -> &[Complex] {
        for (r, l, at) in self.outer {
            if (r, l) == (radix, len) {
                return &self.tw[at..at + (r - 1) * (l / r)];
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn top_rad2(&self) -> &[Complex] {
        let (at, len) = self.top_rad2;
        &self.tw[at..at + len]
    }

    fn core_even(&self) -> &[Complex] {
        let (at, len) = self.core_even;
        &self.tw[at..at + len]
    }
}

// What a plan's data buffers are skewed against (`simd::skew_slice`): the address of its `core_even`
// table, which the radix-4 passes read beside every point, from `lent` tables, or else its offset in
// a page, `TABLE_SKEW`, where every cached table starts (`leak_table`). A data buffer of a plan on
// the cache so starts `DATA_SKEW` past the cached tables, as one on lent tables does past its own.
#[inline(always)]
pub(crate) fn table_anchor(lent: Option<&SliceFftTwiddles<'_>>) -> usize {
    match lent {
        Some(tw) => tw.core_even().as_ptr() as usize,
        #[cfg(feature = "std")]
        None => TABLE_SKEW,
        // Every plan holds lent tables without `std`.
        #[cfg(not(feature = "std"))]
        None => 0,
    }
}

// Lent tables for `Product`: complex tables for `m = digits / 2` plus bit-reversed recombine roots.
#[derive(Clone, Copy)]
pub(crate) struct ProductLent<'t> {
    pub(crate) complex: SliceFftTwiddles<'t>,
    pub(crate) recombine: &'t [Complex],
}

// Compact, like `SliceFftTwiddles`: a lent `Product`'s `Debug` names its tables' sizes, not their roots.
impl core::fmt::Debug for ProductLent<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ProductLent {{ complex: {:?}, recombine: {} points }}", self.complex, self.recombine.len())
    }
}

impl<'t> ProductLent<'t> {
    pub(crate) fn build(digits: usize, words: &'t mut [u64]) -> Self {
        let need_words = product_table_words(digits).expect("checked at plan time");
        assert!(words.len() >= need_words, "a product's tables take {need_words} words and were lent {}", words.len());
        let m = digits / 2;
        let points = as_complex_mut(align_slice(&mut words[..need_words]));
        debug_assert_eq!(points.as_ptr() as usize % ALIGN, 0, "product tables not on a 64-byte boundary");
        let (c_buf, r_buf) = points.split_at_mut(fft_table_points(m));
        let mut oracle_slot = MaybeUninit::<RootOracle>::uninit();
        let oracle = RootOracle::init(&mut oracle_slot, m);
        let complex = SliceFftTwiddles::build_with(oracle, m, c_buf);
        let r_len = recombine_tw_len(m);
        let r_buf = &mut align_slice(r_buf)[..r_len];
        fill_recombine_tw(oracle, m, r_buf);
        ProductLent { complex, recombine: r_buf }
    }
}

// --- Process-global cached twiddle tables (`std` feature only) ---

#[cfg(all(test, feature = "std"))]
thread_local! {
    pub(crate) static CACHE_FETCHES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

// The cache's tables are allocated once, filled once and never freed, so every handle is a plain
// `&'static` view: a reader takes no lock and does no atomic read-modify-write, only an `Acquire` load
// per table (`OnceLock::get`, `AtomicPtr::load`). Every table but `core_even` has a slot of its own,
// built by the first size that needs it (`OnceLock`: a size waits only on a slot it needs that
// another thread is building). `core_even` is one table shared by every size, each reading its own
// prefix; it grows to the largest power-of-four core asked for. Growth copies the old prefix into a
// new table, fills the new layers and publishes it (`Release`), under a mutex only growers take, so
// two threads never both build it; the superseded table stays valid for handles still reading it.
// The module docs give the memory this keeps.

// Every cached table starts at this address mod `PAGE_BYTES`: never at the same 4 KiB offset as a
// page-aligned data buffer, whose loads and stores the table's would otherwise falsely alias
// (Intel 4K aliasing). It is a multiple of `ALIGN`, so tables stay on a 64-byte boundary. Plans on
// the cache skew their own data buffers against it (`table_anchor`).
#[cfg(feature = "std")]
pub(crate) const TABLE_SKEW: usize = PAGE_BYTES / 2;
#[cfg(feature = "std")]
const _: () = assert!(TABLE_SKEW.is_multiple_of(ALIGN) && TABLE_SKEW < PAGE_BYTES);

// Allocate a table of `len` points starting at `TABLE_SKEW` mod `PAGE_BYTES`, let `fill` write it,
// and keep it for the life of the process. The allocation is zeroed and asks only `Complex`'s own
// alignment, so the allocator can serve it with `calloc` (large tables then come from fresh zero
// pages with no memset); it is `PAGE_BYTES` longer than the table, room for any skew.
#[cfg(feature = "std")]
fn leak_table(len: usize, fill: impl FnOnce(&mut [Complex])) -> &'static [Complex] {
    use core::mem::{align_of, size_of};
    use std::alloc::{alloc_zeroed, handle_alloc_error, Layout};
    if len == 0 {
        return &[];
    }
    let bytes = len.checked_mul(size_of::<Complex>()).and_then(|b| b.checked_add(PAGE_BYTES));
    let layout = bytes.and_then(|b| Layout::from_size_align(b, align_of::<Complex>()).ok());
    let layout = layout.unwrap_or_else(|| panic!("a cached table of {len} points does not fit in memory"));
    // SAFETY: `layout` has a nonzero size.
    let base = unsafe { alloc_zeroed(layout) };
    if base.is_null() {
        handle_alloc_error(layout);
    }
    // `base` and `TABLE_SKEW` are multiples of `align_of::<Complex>()`, so `skip` is too.
    let skip = TABLE_SKEW.wrapping_sub(base as usize) & (PAGE_BYTES - 1);
    // SAFETY: `skip < PAGE_BYTES`, so the table's `len * size_of::<Complex>()` bytes lie inside the
    // allocation; it starts on a multiple of `align_of::<Complex>()` (and of `ALIGN`); all-zero
    // bytes are valid points; and the allocation is never freed or handed out elsewhere, so this
    // exclusive borrow may last for `'static`.
    let table: &'static mut [Complex] = unsafe { core::slice::from_raw_parts_mut(base.add(skip).cast::<Complex>(), len) };
    debug_assert_eq!(table.as_ptr() as usize % PAGE_BYTES, TABLE_SKEW);
    fill(table);
    table
}

#[cfg(feature = "std")]
type Table = &'static [Complex];

#[cfg(feature = "std")]
struct DynFftTables {
    // Null until the first even core is built, then a leaked `Box` holding the current `core_even`.
    core_even: AtomicPtr<Table>,
    core_even_grow: Mutex<()>,
    top_rad2: [OnceLock<Table>; MAX_TWOS / 2],
    stages: [[OnceLock<Table>; MAX_TWOS]; FFT_ODD_PARTS.len() - 1],
    recombine: [[OnceLock<Table>; MAX_TWOS]; 2],
}

#[cfg(feature = "std")]
fn stage_slot(len: usize) -> (usize, usize) {
    match size_parts(len) {
        Some((part, twos)) if part > 0 && twos < MAX_TWOS => (part - 1, twos),
        _ => unreachable!("no stage has {len} points"),
    }
}

#[cfg(feature = "std")]
impl DynFftTables {
    const fn new() -> Self {
        DynFftTables {
            core_even: AtomicPtr::new(core::ptr::null_mut()),
            core_even_grow: Mutex::new(()),
            top_rad2: [const { OnceLock::new() }; MAX_TWOS / 2],
            stages: [const { [const { OnceLock::new() }; MAX_TWOS] }; FFT_ODD_PARTS.len() - 1],
            recombine: [const { [const { OnceLock::new() }; MAX_TWOS] }; 2],
        }
    }

    // The current `core_even`, if one has been published.
    #[inline]
    fn core_even_now(&self, order: Ordering) -> Option<Table> {
        let p = self.core_even.load(order);
        // SAFETY: a non-null `p` came from `Box::leak` in `grow_core_even`, which wrote the `Box`
        // before publishing it with `Release`. An `Acquire` load, or any load under
        // `core_even_grow` (which every store holds), sees that write. The `Box` is never freed or
        // written again.
        (!p.is_null()).then(|| unsafe { *p })
    }

    // `core_even` for an even core of `even_size` points (its first `even_size - 4`), if cached.
    #[inline]
    fn find_core_even(&self, even_size: usize) -> Option<Table> {
        if even_size <= 4 {
            return Some(&[]);
        }
        self.core_even_now(Ordering::Acquire).filter(|t| t.len() >= even_size - 4)
    }

    #[cold]
    fn grow_core_even(&self, oracle: &RootOracle, even_size: usize) -> Table {
        let _grow = self.core_even_grow.lock().unwrap_or_else(|e| e.into_inner());
        // Every store holds `core_even_grow`, so this sees the latest table and its contents.
        let old = self.core_even_now(Ordering::Relaxed);
        let have_size = old.map_or(4, |t| t.len() + 4);
        if let Some(old) = old.filter(|_| even_size <= have_size) {
            return old;
        }
        let grown = leak_table(even_size - 4, |dst| {
            if let Some(old) = old {
                dst[..old.len()].copy_from_slice(old);
            }
            fill_core_even(oracle, have_size, even_size, dst);
        });
        // The old table and its `Box` stay leaked: handles taken before this store still read them.
        self.core_even.store(Box::leak(Box::new(grown)), Ordering::Release);
        grown
    }

    // Handles for a transform of stages `outer` over a power-of-two `core`, if every table is cached.
    #[inline]
    fn find(&self, outer: [(usize, usize, usize); MAX_STAGES], core: usize) -> Option<DynFftTwiddles> {
        let (odd_log, even_size) = core_split(core);
        let core_even = self.find_core_even(even_size)?;
        let top_rad2 = if odd_log { *self.top_rad2[(core.trailing_zeros() as usize) / 2].get()? } else { &[] };
        let mut found: [OuterTable; MAX_STAGES] = [((0, 0), &[]); MAX_STAGES];
        for (slot, (radix, len, _)) in found.iter_mut().zip(outer) {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                *slot = ((radix, len), *self.stages[kind][twos].get()?);
            }
        }
        Some(DynFftTwiddles { core_even, top_rad2, outer: found })
    }

    // Handles for the same transform, building the tables not yet cached from `oracle` (this
    // transform's own).
    #[cold]
    fn build(&self, oracle: &RootOracle, outer: [(usize, usize, usize); MAX_STAGES], core: usize) -> DynFftTwiddles {
        let (odd_log, even_size) = core_split(core);
        let core_even = self.find_core_even(even_size).unwrap_or_else(|| self.grow_core_even(oracle, even_size));
        let top_rad2 = if odd_log {
            let slot = (core.trailing_zeros() as usize) / 2;
            *self.top_rad2[slot].get_or_init(|| leak_table(core / 2, |tbl| fill_top_rad2(oracle, core, tbl)))
        } else {
            &[]
        };
        let mut found: [OuterTable; MAX_STAGES] = [((0, 0), &[]); MAX_STAGES];
        for (slot, (radix, len, leg)) in found.iter_mut().zip(outer) {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                let tw = self.stages[kind][twos].get_or_init(|| leak_table((radix - 1) * leg, |tbl| fill_stage(oracle, radix, len, tbl)));
                *slot = ((radix, len), *tw);
            }
        }
        DynFftTwiddles { core_even, top_rad2, outer: found }
    }
}

#[cfg(feature = "std")]
type OuterTable = ((usize, usize), Table);

/// Cached twiddle table handles from the process-global cache (`std` feature): `Copy` views of
/// tables that live for the rest of the process.
#[cfg(feature = "std")]
#[derive(Clone, Copy)]
pub struct DynFftTwiddles {
    core_even: Table,
    top_rad2: Table,
    // `((radix, len), table)` per outer stage; unused entries are `((0, 0), &[])`.
    outer: [OuterTable; MAX_STAGES],
}

#[cfg(feature = "std")]
impl FftTwiddles for DynFftTwiddles {}

#[cfg(feature = "std")]
impl Tables for DynFftTwiddles {
    fn stage(&self, radix: usize, len: usize) -> &[Complex] {
        for (key, tw) in self.outer {
            if key == (radix, len) && radix != 0 {
                return tw;
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn top_rad2(&self) -> &[Complex] {
        self.top_rad2
    }

    fn core_even(&self) -> &[Complex] {
        self.core_even
    }
}

#[cfg(feature = "std")]
static DYN_FFT_CACHE: DynFftTables = DynFftTables::new();

/// Fetch or build twiddle tables for a complex transform of `n` points from the process cache.
#[cfg(feature = "std")]
pub fn dyn_fft_table(n: usize) -> DynFftTwiddles {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    if n <= 1 {
        return DynFftTwiddles { core_even: &[], top_rad2: &[], outer: [((0, 0), &[]); MAX_STAGES] };
    }
    let (outer, core) = stages(n);
    if let Some(tw) = DYN_FFT_CACHE.find(outer, core) {
        return tw;
    }
    let mut oracle_slot = MaybeUninit::<RootOracle>::uninit();
    let oracle = RootOracle::init(&mut oracle_slot, n);
    DYN_FFT_CACHE.build(oracle, outer, core)
}

// `Product`'s cached tables for its half-length transforms of `m` points: the complex tables and
// the recombine roots.
#[cfg(feature = "std")]
pub(crate) fn dyn_product_tables(m: usize) -> (DynFftTwiddles, &'static [Complex]) {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    let (outer, core) = stages(m);
    let recombine = &DYN_FFT_CACHE.recombine[usize::from(m != core)][m.trailing_zeros() as usize];
    if let (Some(tw), Some(&rec)) = (DYN_FFT_CACHE.find(outer, core), recombine.get()) {
        return (tw, rec);
    }
    let mut oracle_slot = MaybeUninit::<RootOracle>::uninit();
    let oracle = RootOracle::init(&mut oracle_slot, m);
    let tw = DYN_FFT_CACHE.build(oracle, outer, core);
    let rec = *recombine.get_or_init(|| leak_table(recombine_tw_len(m), |tbl| fill_recombine_tw(oracle, m, tbl)));
    (tw, rec)
}

// Run `$body` with `$tw` bound to lent tables if present, else the process's cached tables (`std`).
macro_rules! with_tables {
    ($lent:expr, $n:expr, |$tw:ident| $body:expr) => {
        match $lent {
            Some(lent) => {
                let $tw = &lent;
                $body
            }
            #[cfg(feature = "std")]
            None => {
                let $tw = &$crate::twiddles::dyn_fft_table($n);
                $body
            }
            #[cfg(not(feature = "std"))]
            None => unreachable!("a plan without lent tables in a build without `std`"),
        }
    };
}
pub(crate) use with_tables;
