//! Twiddle tables: each outer stage's root powers and the power-of-two core's radix-4/radix-2
//! tables, plus the bit-reversed recombine roots for `Product`. Backward is forward's conjugate
//! transpose on the same roots, so there is no inverse table.

use super::simd::{align_points, align_words, as_complex_mut, by_arch, cmul, root_dd, two_sum_v, Complex, Dd, DdC, Lanes, ALIGN};
use super::size::{fft_table_points, product_table_words, recombine_tw_len, FFT_ODD_PARTS};
#[cfg(feature = "std")]
use super::size::size_parts;
use super::transform::{fft_radix, turned_bits};
#[cfg(feature = "std")]
use std::sync::{Arc, RwLock};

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

/// Tables for a complex transform: the process's cache ([`dyn_fft_table`]) or ones built in lent
/// memory ([`SliceFftTwiddles`]). Sealed.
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
pub(crate) fn stages_with_legs(n: usize) -> ([(usize, usize, usize); MAX_STAGES], usize) {
    if n <= 1 {
        return ([(0, 0, 0); MAX_STAGES], n);
    }
    let twos = n.trailing_zeros();
    let core = 1usize << twos;
    let odd = n >> twos;
    let mut part = 0;
    while part < FFT_ODD_PARTS.len() {
        if FFT_ODD_PARTS[part] == odd {
            let row = ODD_STAGES[part];
            let mut outer = [(0, 0, 0); MAX_STAGES];
            let mut i = 0;
            while i < MAX_STAGES {
                let (r, lm, gm) = row[i];
                outer[i] = (r, lm << twos, gm << twos);
                i += 1;
            }
            return (outer, core);
        }
        part += 1;
    }
    unreachable!("a transform size is an odd part in `FFT_ODD_PARTS` times a power of two")
}

// Extract outer odd stages `(radix, len)` (outermost first) and power-of-two core length.
#[inline(always)]
pub(crate) fn stages(n: usize) -> ([(usize, usize); MAX_STAGES], usize) {
    let (raw, core) = stages_with_legs(n);
    let mut outer = [(0, 0); MAX_STAGES];
    let mut i = 0;
    while i < MAX_STAGES {
        outer[i] = (raw[i].0, raw[i].1);
        i += 1;
    }
    (outer, core)
}

#[inline(always)]
fn stage_tw_len(radix: usize, len: usize) -> usize {
    (radix - 1) * (len / radix)
}

// Near-correctly-rounded root tables.
//
// Every entry is `round(anchor * base)`: the compensated complex product of two double-double roots,
// each a product of oracle roots (`fill_blocks_on`: at most 13 in all), rounded once to `Complex`.
// The double-double value is within `13 (2^-90 + 2^-101) + 2^-103 < 2^-86` of the exact root, so
// each part is within 1/2 ulp (at most `2^-54`) plus `2^-86`. `bound.rs` charges every table
// twiddle `beta`, with `2^-83`.
// All arithmetic is IEEE-754 `+ - * /` or error-free (`Lanes::two_prod`), so every backend builds
// the same bits.
pub(crate) const ANCHOR_BLOCK: usize = 64;
const ORACLE_LEVELS: usize = 6;

/// Double-double `w_n^e` for every `e < n < 64^6` from base-64 digit tables: `digits[l][d] =
/// w_n^(d 64^l)` (one `root_dd` and 63 double-double products a level, absolute error below
/// `2^-93`), multiplied over at most six digits (below `2^-90`).
pub(crate) struct RootOracle {
    n: usize,
    levels: usize,
    digits: [[DdC; ANCHOR_BLOCK]; ORACLE_LEVELS],
}

impl RootOracle {
    pub(crate) fn new(n: usize) -> Self {
        assert!(n >= 1);
        let (mut levels, mut span) = (1usize, ANCHOR_BLOCK as u128);
        while span < n as u128 {
            levels += 1;
            span *= ANCHOR_BLOCK as u128;
        }
        assert!(levels <= ORACLE_LEVELS, "no table has {n} points");
        // Row `j` holds `w_n^(d 64^j)` for the digits `d` that `e < n` uses. By doubling,
        // `row[s + i] = row[i] g_s` with `g_s = w^s` squared up from `g_1 = root_dd`: `row[d]` is
        // within `d (eps_w + eps_mul) + 6 eps_mul` (`eps_w = 2^-100`, `eps_mul = 2^-101`), as a
        // chain of `d` products would be, with independent products in each round.
        let mut digits = [[DdC::ONE; ANCHOR_BLOCK]; ORACLE_LEVELS];
        let mut weight = 1usize;
        for row in digits.iter_mut().take(levels) {
            let need = n.div_ceil(weight).min(ANCHOR_BLOCK);
            let (mut s, mut g) = (1, root_dd(weight, n));
            while s < need {
                for i in 0..s.min(need - s) {
                    row[s + i] = row[i].mul(g);
                }
                (s, g) = (2 * s, g.mul(g));
            }
            weight = weight.saturating_mul(ANCHOR_BLOCK);
        }
        RootOracle { n, levels, digits }
    }

    // `w_n^e` for `e < n`.
    fn root(&self, mut e: usize) -> DdC {
        debug_assert!(e < self.n);
        let mut acc: Option<DdC> = None;
        for row in &self.digits[..self.levels] {
            let d = e % ANCHOR_BLOCK;
            e /= ANCHOR_BLOCK;
            if d != 0 {
                acc = Some(acc.map_or(row[d], |a| a.mul(row[d])));
            }
        }
        acc.unwrap_or(DdC::ONE)
    }

    // `w_order^e` for an `order` dividing `n`.
    pub(crate) fn root_of(&self, e: usize, order: usize) -> DdC {
        debug_assert!(order > 0 && self.n.is_multiple_of(order));
        self.root((e % order) * (self.n / order))
    }
}

// `a * (hi[i] + lo[i])` for `V::N` points, as main parts and tails `((re, re_tail), (im, im_tail))`:
// the main parts are `fl` of exact `two_prod` sums (`two_sum`), the tails carry those sums' errors
// and the rounded cross terms (all but `lo * lo`).
#[inline(always)]
unsafe fn dd_product_parts<V: Lanes>(hi: *const Complex, lo: *const Complex, a: DdC) -> ((V, V), (V, V)) {
    let (bhr, bhi) = V::load_complex(hi);
    let (blr, bli) = V::load_complex(lo);
    let (ahr, alr, ahi, ali) = (V::splat(a.re.hi), V::splat(a.re.lo), V::splat(a.im.hi), V::splat(a.im.lo));
    // re = b.re a.re - b.im a.im
    let (p1, e1) = V::two_prod(bhr, ahr);
    let (p2, e2) = V::two_prod(bhi, ahi);
    let (s, es) = two_sum_v(p1, p2.vneg());
    let cross = bhr.vmul(alr).vadd(blr.vmul(ahr)).vsub(bhi.vmul(ali).vadd(bli.vmul(ahi)));
    let re_tail = es.vadd(e1.vsub(e2)).vadd(cross);
    // im = b.re a.im + b.im a.re
    let (p3, e3) = V::two_prod(bhr, ahi);
    let (p4, e4) = V::two_prod(bhi, ahr);
    let (t, et) = two_sum_v(p3, p4);
    let cross = bhr.vmul(ali).vadd(blr.vmul(ahi)).vadd(bhi.vmul(alr).vadd(bli.vmul(ahr)));
    let im_tail = et.vadd(e3.vadd(e4)).vadd(cross);
    ((s, re_tail), (t, im_tail))
}

// `dst[i] = round(a * (hi[i] + lo[i]))` for `V::N` points: a compensated complex product of
// double-doubles, rounded once.
#[inline(always)]
unsafe fn round_products_lanes<V: Lanes>(hi: *const Complex, lo: *const Complex, a: DdC, dst: *mut Complex) {
    let ((s, re_tail), (t, im_tail)) = dd_product_parts::<V>(hi, lo, a);
    V::store_complex(dst, s.vadd(re_tail), t.vadd(im_tail));
}

// `(dst_hi, dst_lo)[i] = a * (hi[i] + lo[i])` for `V::N` points, as double-doubles.
#[inline(always)]
unsafe fn dd_products_lanes<V: Lanes>(hi: *const Complex, lo: *const Complex, a: DdC, dst_hi: *mut Complex, dst_lo: *mut Complex) {
    let ((s, re_tail), (t, im_tail)) = dd_product_parts::<V>(hi, lo, a);
    let (re, re_lo) = two_sum_v(s, re_tail);
    let (im, im_lo) = two_sum_v(t, im_tail);
    V::store_complex(dst_hi, re, im);
    V::store_complex(dst_lo, re_lo, im_lo);
}

// `(dst_hi, dst_lo)[i] = a * (hi[i] + lo[i])` for `i < n`, as double-doubles.
#[inline(always)]
unsafe fn dd_products_on<V: Lanes>(n: usize, (hi, lo): (*const Complex, *const Complex), a: DdC, (dh, dl): (*mut Complex, *mut Complex)) {
    let whole = n - n % V::N;
    let mut i = 0;
    while i < whole {
        dd_products_lanes::<V>(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i));
        i += V::N;
    }
    while i < n {
        dd_products_lanes::<f64>(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i));
        i += 1;
    }
}

// Double-double roots `(hi, lo)[..head]` by doubling from `1`: `[s, 2s)` is `[0, s)` times
// `root(s)`, so entry `i` is a product of one oracle root per set bit of `i` (at most 6).
#[inline(always)]
unsafe fn double_roots_on<V: Lanes>(head: usize, (hi, lo): (&mut [Complex; ANCHOR_BLOCK], &mut [Complex; ANCHOR_BLOCK]), root: impl Fn(usize) -> DdC) {
    debug_assert!(head <= ANCHOR_BLOCK);
    (hi[0], lo[0]) = (Complex::ONE, Complex::ZERO);
    let mut s = 1;
    while s < head {
        let (h0, h1) = hi.split_at_mut(s);
        let (l0, l1) = lo.split_at_mut(s);
        dd_products_on::<V>(s.min(head - s), (h0.as_ptr(), l0.as_ptr()), root(s), (h1.as_mut_ptr(), l1.as_mut_ptr()));
        s *= 2;
    }
}

// `dst[64 (64 b + c) + r] = round(anchor(b) * steps[c] * bases[r])`: each block of `64^2` points
// forms its 64 chunk anchors `anchor(b) * steps[c]` as double-doubles, then rounds their products
// with the bases. Every entry is a product of at most 13 oracle roots.
#[inline(always)]
unsafe fn fill_blocks_on<V: Lanes>(bases: &DdRoots, steps: &DdRoots, anchor: impl Fn(usize) -> DdC, dst: &mut [Complex]) {
    let (mut ahi, mut alo) = ([Complex::ZERO; ANCHOR_BLOCK], [Complex::ZERO; ANCHOR_BLOCK]);
    for (b, block) in dst.chunks_mut(ANCHOR_BLOCK * ANCHOR_BLOCK).enumerate() {
        let chunks = block.len().div_ceil(ANCHOR_BLOCK);
        dd_products_on::<V>(chunks, (steps.0.as_ptr(), steps.1.as_ptr()), anchor(b), (ahi.as_mut_ptr(), alo.as_mut_ptr()));
        for (c, chunk) in block.chunks_mut(ANCHOR_BLOCK).enumerate() {
            let a = DdC { re: Dd { hi: ahi[c].re, lo: alo[c].re }, im: Dd { hi: ahi[c].im, lo: alo[c].im } };
            round_products_on::<V>(&bases.0, &bases.1, a, chunk);
        }
    }
}

// 64 double-double roots as `hi` and `lo` parts.
type DdRoots = ([Complex; ANCHOR_BLOCK], [Complex; ANCHOR_BLOCK]);

#[inline(always)]
unsafe fn doubled_roots<V: Lanes>(head: usize, root: impl Fn(usize) -> DdC) -> DdRoots {
    let (mut hi, mut lo) = ([Complex::ZERO; ANCHOR_BLOCK], [Complex::ZERO; ANCHOR_BLOCK]);
    double_roots_on::<V>(head, (&mut hi, &mut lo), root);
    (hi, lo)
}

#[inline(always)]
unsafe fn round_products_on<V: Lanes>(hi: &[Complex], lo: &[Complex], a: DdC, dst: &mut [Complex]) {
    let len = dst.len();
    debug_assert!(hi.len() >= len && lo.len() >= len);
    let whole = len - len % V::N;
    let (hp, lp, dp) = (hi.as_ptr(), lo.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i < whole {
        round_products_lanes::<V>(hp.add(i), lp.add(i), a, dp.add(i));
        i += V::N;
    }
    while i < len {
        round_products_lanes::<f64>(hp.add(i), lp.add(i), a, dp.add(i));
        i += 1;
    }
}

// `dst[j] = w_order^(start + step j)` for an `order` dividing `oracle`'s: `w^(start + step 64^2 b)`
// from the oracle, times `w^(step 64 c)` and `w^(step r)` by doubling (`fill_blocks_on`).
#[inline(always)]
pub(crate) unsafe fn fill_roots_on<V: Lanes>(oracle: &RootOracle, order: usize, start: usize, step: usize, dst: &mut [Complex]) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    let power = |e: u128| oracle.root_of((e % order as u128) as usize, order);
    let (step, block) = (step as u128, ANCHOR_BLOCK as u128);
    let bases = doubled_roots::<V>(len.min(ANCHOR_BLOCK), |s| power(step * s as u128));
    let steps = doubled_roots::<V>(len.div_ceil(ANCHOR_BLOCK).min(ANCHOR_BLOCK), |s| power(step * block * s as u128));
    fill_blocks_on::<V>(&bases, &steps, |b| power(start as u128 + step * block * block * b as u128), dst);
}

by_arch!(fn fill_roots<>(oracle: &RootOracle, order: usize, start: usize, step: usize, dst: &mut [Complex]) => fill_roots_on);

// The head of `n`'s first outer stage table (`w_n^j` for `j < ANCHOR_BLOCK`). Empty for pow2.
pub(crate) fn exact_roots(tw: &impl Tables, n: usize) -> &[Complex] {
    match fft_radix(n) {
        2 => &[],
        radix => &tw.stage(radix, n)[..(n / radix).min(ANCHOR_BLOCK)],
    }
}

// A power-of-two core's split: whether its `log2` is odd (a radix-2 top layer over `core / 2`
// points) and the even-log2 size its radix-4 layers cover.
const fn core_split(core: usize) -> (bool, usize) {
    let odd_log = !core.trailing_zeros().is_multiple_of(2);
    (odd_log, if odd_log { core / 2 } else { core })
}

// Fill outer stage `(radix, len)`: leg `k` (`1..radix`) holds `w_len^(k j)` for `j < len / radix`.
#[inline(always)]
unsafe fn fill_stage_on<V: Lanes>(oracle: &RootOracle, radix: usize, len: usize, dst: &mut [Complex]) {
    let m = len / radix;
    debug_assert!(dst.len() == (radix - 1) * m);
    for (k, leg) in dst.chunks_exact_mut(m).enumerate() {
        fill_roots_on::<V>(oracle, len, 0, k + 1, leg);
    }
}

by_arch!(fn fill_stage<>(oracle: &RootOracle, radix: usize, len: usize, dst: &mut [Complex]) => fill_stage_on);

// Fill radix-4 core layers from `have_size` up to `target_size` (both powers of 4 >= 4): quarter
// `q`'s `w1, w2, w3` hold `w_4q^j, w_4q^2j, w_4q^3j`.
#[inline(always)]
unsafe fn fill_core_even_on<V: Lanes>(oracle: &RootOracle, have_size: usize, target_size: usize, dst: &mut [Complex]) {
    debug_assert!(have_size >= 4 && target_size >= 4 && dst.len() == target_size - 4);
    let mut q = have_size;
    while 4 * q <= target_size {
        let (w1, rest) = dst[q - 4..4 * q - 4].split_at_mut(q);
        let (w2, w3) = rest.split_at_mut(q);
        fill_roots_on::<V>(oracle, 4 * q, 0, 1, w1);
        fill_roots_on::<V>(oracle, 4 * q, 0, 2, w2);
        fill_roots_on::<V>(oracle, 4 * q, 0, 3, w3);
        q *= 4;
    }
}

by_arch!(fn fill_core_even<>(oracle: &RootOracle, have_size: usize, target_size: usize, dst: &mut [Complex]) => fill_core_even_on);

// Fill bit-reversed core roots for `Product` recombination (`m = o * 2^t`, `t >= 1`): slot `s`
// holds `w_core^rev(s)` (`rev` over `log2(core)` bits), shifted down by `h` in the pure power-of-two
// layout (`dst[h + i] = w_core^rev(2h + i)`).
#[inline(always)]
unsafe fn fill_recombine_tw_on<V: Lanes>(oracle: &RootOracle, m: usize, dst: &mut [Complex]) {
    debug_assert!(m >= 2 && m.is_multiple_of(2) && dst.len() == recombine_tw_len(m));
    let bits = m.trailing_zeros();
    let core = 1usize << bits;
    let root = |e: usize| oracle.root_of(turned_bits(e, bits), core);
    let bases = doubled_roots::<V>(core.min(ANCHOR_BLOCK), root);
    let steps = doubled_roots::<V>((core / ANCHOR_BLOCK).clamp(1, ANCHOR_BLOCK), |s| root(ANCHOR_BLOCK * s));
    // `from`, `64^2 b`, `64 c` and `r < 64` occupy disjoint bits, so `rev` of their sum is the sum
    // of their `rev`s.
    let block = ANCHOR_BLOCK * ANCHOR_BLOCK;
    if m != core {
        fill_blocks_on::<V>(&bases, &steps, |b| root(block * b), dst);
        return;
    }
    dst[0] = Complex::ONE;
    let mut h = 1;
    while h < core / 2 {
        fill_blocks_on::<V>(&bases, &steps, |b| root(2 * h + block * b), &mut dst[h..2 * h]);
        h *= 2;
    }
}

by_arch!(fn fill_recombine_tw<>(oracle: &RootOracle, m: usize, dst: &mut [Complex]) => fill_recombine_tw_on);

// Kept for `Spectrum`'s twist tables: `dst[i] = src[i] * anchor`.
#[inline(always)]
pub(crate) unsafe fn scale_complex_on<V: Lanes>(src: &[Complex], dst: &mut [Complex], anchor: Complex) {
    debug_assert!(src.len() == dst.len());
    let len = src.len();
    let whole = len - len % V::N;
    let a = (V::splat(anchor.re), V::splat(anchor.im));
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut i = 0;
    while i < whole {
        let (yr, yi) = cmul(V::load_complex(sp.add(i)), a);
        V::store_complex(dp.add(i), yr, yi);
        i += V::N;
    }
    while i < len {
        *dp.add(i) = *sp.add(i) * anchor;
        i += 1;
    }
}

// -----------------------------------------------------------------------------
// Lent twiddle tables (zero allocation, `no_std` and `std` `*_in` constructors)
// -----------------------------------------------------------------------------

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
    /// zeroed).
    pub fn build(n: usize, buf: &'t mut [Complex]) -> Self {
        if n <= 1 {
            return SliceFftTwiddles { tw: &[], outer: [(0, 0, 0); MAX_STAGES], top_rad2: (0, 0), core_even: (0, 0) };
        }
        Self::build_with(&RootOracle::new(n), n, buf)
    }

    // `build` on an oracle whose order `n` divides.
    pub(crate) fn build_with(oracle: &RootOracle, n: usize, buf: &'t mut [Complex]) -> Self {
        let need = fft_table_points(n);
        assert!(buf.len() >= need, "a transform of {n} points takes {need} table points and was lent {}", buf.len());
        if n <= 1 {
            return SliceFftTwiddles { tw: &[], outer: [(0, 0, 0); MAX_STAGES], top_rad2: (0, 0), core_even: (0, 0) };
        }
        let buf = align_points(&mut buf[..need]);
        // Each sub-table starts on a boundary of its own (`FFT_TABLE_PAD` covers the gaps).
        let next = |at: usize| at.next_multiple_of(ALIGN / 16);
        let (stage_list, core) = stages(n);
        let mut outer = [(0, 0, 0); MAX_STAGES];
        let mut at = 0;
        for (slot, (radix, len)) in outer.iter_mut().zip(stage_list) {
            if radix != 0 {
                let sz = stage_tw_len(radix, len);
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
            fill_roots(oracle, core, 0, 1, &mut buf[at..at + h]);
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
            fill_core_even(oracle, 4, even_size, &mut buf[at..at + even_len]);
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
                return &self.tw[at..at + stage_tw_len(r, l)];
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

// Lent tables for `Product`: complex tables for `m = digits / 2` plus bit-reversed recombine roots.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProductLent<'t> {
    pub(crate) complex: SliceFftTwiddles<'t>,
    pub(crate) recombine: &'t [Complex],
}

impl<'t> ProductLent<'t> {
    pub(crate) fn build(digits: usize, words: &'t mut [u64]) -> Self {
        let need_words = product_table_words(digits).expect("checked at plan time");
        assert!(words.len() >= need_words, "a product's tables take {need_words} words and were lent {}", words.len());
        let m = digits / 2;
        let points = as_complex_mut(align_words(&mut words[..need_words]));
        let (c_buf, r_buf) = points.split_at_mut(fft_table_points(m));
        let oracle = RootOracle::new(m);
        let complex = SliceFftTwiddles::build_with(&oracle, m, c_buf);
        let r_len = recombine_tw_len(m);
        let r_buf = &mut align_points(r_buf)[..r_len];
        fill_recombine_tw(&oracle, m, r_buf);
        ProductLent { complex, recombine: r_buf }
    }
}

// -----------------------------------------------------------------------------
// Process-global cached twiddle tables (`std` feature only)
// -----------------------------------------------------------------------------

#[cfg(all(test, feature = "std"))]
thread_local! {
    pub(crate) static CACHE_FETCHES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(feature = "std")]
const MAX_TWOS: usize = 32;

#[cfg(feature = "std")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedBlock([Complex; 4]);

// A cached table of `len` points starting on a 64-byte boundary.
#[cfg(feature = "std")]
pub(crate) struct AlignedTable {
    blocks: Vec<AlignedBlock>,
    len: usize,
}

#[cfg(feature = "std")]
impl AlignedTable {
    fn filled(len: usize, fill: impl FnOnce(&mut [Complex])) -> Arc<Self> {
        let mut blocks = vec![AlignedBlock([Complex::ZERO; 4]); len.div_ceil(4)];
        // SAFETY: `AlignedBlock` is `#[repr(C, align(64))]` over `[Complex; 4]`, so `blocks` holds
        // `4 * blocks.len() >= len` contiguous points.
        fill(unsafe { core::slice::from_raw_parts_mut(blocks.as_mut_ptr() as *mut Complex, len) });
        Arc::new(AlignedTable { blocks, len })
    }
}

#[cfg(feature = "std")]
impl core::ops::Deref for AlignedTable {
    type Target = [Complex];
    fn deref(&self) -> &[Complex] {
        // SAFETY: as in `filled`.
        unsafe { core::slice::from_raw_parts(self.blocks.as_ptr() as *const Complex, self.len) }
    }
}

#[cfg(feature = "std")]
struct DynFftTables {
    core_even: Option<Arc<Vec<AlignedBlock>>>,
    top_rad2: [Option<Arc<AlignedTable>>; MAX_TWOS / 2],
    stages: [[Option<Arc<AlignedTable>>; MAX_TWOS]; FFT_ODD_PARTS.len() - 1],
    recombine: [[Option<Arc<AlignedTable>>; MAX_TWOS]; 2],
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
            core_even: None,
            top_rad2: [const { None }; MAX_TWOS / 2],
            stages: [const { [const { None }; MAX_TWOS] }; FFT_ODD_PARTS.len() - 1],
            recombine: [const { [const { None }; MAX_TWOS] }; 2],
        }
    }

    fn handles(&self, outer: [(usize, usize); MAX_STAGES], core: usize) -> Option<DynFftTwiddles> {
        let (odd_log, even_size) = core_split(core);
        let core_even = if even_size > 4 {
            Some(Arc::clone(self.core_even.as_ref().filter(|t| t.len() * 4 >= even_size - 4)?))
        } else {
            None
        };
        let top_rad2 = if odd_log {
            Some(Arc::clone(self.top_rad2[(core.trailing_zeros() as usize) / 2].as_ref()?))
        } else {
            None
        };
        let mut found = [const { None }; MAX_STAGES];
        for (slot, (radix, len)) in found.iter_mut().zip(outer) {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                *slot = Some(((radix, len), Arc::clone(self.stages[kind][twos].as_ref()?)));
            }
        }
        Some(DynFftTwiddles { core_even, top_rad2, outer: found })
    }

    // `oracle`'s order is the transform's `n`, which every table order divides.
    fn ensure_fft(&mut self, oracle: &RootOracle, outer: [(usize, usize); MAX_STAGES], core: usize) {
        let (odd_log, even_size) = core_split(core);
        if even_size > 4 {
            let have_size = self.core_even.as_ref().map_or(4, |t| t.len() * 4 + 4);
            if even_size > have_size {
                let mut grown = vec![AlignedBlock([Complex::ZERO; 4]); (even_size - 4) / 4];
                if let Some(old) = &self.core_even {
                    grown[..old.len()].copy_from_slice(old);
                }
                // SAFETY: `AlignedBlock` is `#[repr(C, align(64))]` over `[Complex; 4]`.
                let dst = unsafe { core::slice::from_raw_parts_mut(grown.as_mut_ptr() as *mut Complex, grown.len() * 4) };
                fill_core_even(oracle, have_size, even_size, dst);
                self.core_even = Some(Arc::new(grown));
            }
        }
        if odd_log {
            let slot = (core.trailing_zeros() as usize) / 2;
            self.top_rad2[slot].get_or_insert_with(|| AlignedTable::filled(core / 2, |tbl| fill_roots(oracle, core, 0, 1, tbl)));
        }
        for (radix, len) in outer {
            if radix != 0 {
                let (kind, twos) = stage_slot(len);
                self.stages[kind][twos]
                    .get_or_insert_with(|| AlignedTable::filled(stage_tw_len(radix, len), |tbl| fill_stage(oracle, radix, len, tbl)));
            }
        }
    }
}

#[cfg(feature = "std")]
type OuterTable = Option<((usize, usize), Arc<AlignedTable>)>;

/// Cached twiddle table handles from the process-global cache (`std` feature).
#[cfg(feature = "std")]
#[derive(Clone)]
pub struct DynFftTwiddles {
    core_even: Option<Arc<Vec<AlignedBlock>>>,
    top_rad2: Option<Arc<AlignedTable>>,
    outer: [OuterTable; MAX_STAGES],
}

#[cfg(feature = "std")]
impl FftTwiddles for DynFftTwiddles {}

#[cfg(feature = "std")]
impl Tables for DynFftTwiddles {
    fn stage(&self, radix: usize, len: usize) -> &[Complex] {
        for (key, tw) in self.outer.iter().flatten() {
            if *key == (radix, len) {
                return tw;
            }
        }
        unreachable!("the table has no radix-{radix} stage of {len} points")
    }

    fn top_rad2(&self) -> &[Complex] {
        self.top_rad2.as_deref().map_or(&[], |t| t)
    }

    fn core_even(&self) -> &[Complex] {
        self.core_even.as_deref().map_or(&[], |v| {
            // SAFETY: `AlignedBlock` is `#[repr(C, align(64))]` over `[Complex; 4]`.
            unsafe { core::slice::from_raw_parts(v.as_ptr() as *const Complex, v.len() * 4) }
        })
    }
}

#[cfg(feature = "std")]
static DYN_FFT_CACHE: RwLock<DynFftTables> = RwLock::new(DynFftTables::new());

/// Fetch or build twiddle tables for a complex transform of `n` points from the process cache.
#[cfg(feature = "std")]
pub fn dyn_fft_table(n: usize) -> DynFftTwiddles {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    if n <= 1 {
        return DynFftTwiddles { core_even: None, top_rad2: None, outer: [const { None }; MAX_STAGES] };
    }
    let (outer, core) = stages(n);
    if let Some(tw) = DYN_FFT_CACHE.read().unwrap_or_else(|e| e.into_inner()).handles(outer, core) {
        return tw;
    }
    let oracle = RootOracle::new(n);
    let mut cache = DYN_FFT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    cache.ensure_fft(&oracle, outer, core);
    cache.handles(outer, core).unwrap()
}

#[cfg(feature = "std")]
pub(crate) fn dyn_product_tables(m: usize) -> (DynFftTwiddles, Arc<AlignedTable>) {
    #[cfg(all(test, feature = "std"))]
    CACHE_FETCHES.with(|f| f.set(f.get() + 1));
    let (outer, core) = stages(m);
    let twos = m.trailing_zeros() as usize;
    let kind = usize::from(m != (1usize << twos));
    {
        let cache = DYN_FFT_CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let (Some(tw), Some(rec)) = (cache.handles(outer, core), cache.recombine[kind][twos].as_ref()) {
            return (tw, Arc::clone(rec));
        }
    }
    let oracle = RootOracle::new(m);
    let mut cache = DYN_FFT_CACHE.write().unwrap_or_else(|e| e.into_inner());
    cache.ensure_fft(&oracle, outer, core);
    let rec = Arc::clone(
        cache.recombine[kind][twos].get_or_insert_with(|| AlignedTable::filled(recombine_tw_len(m), |tbl| fill_recombine_tw(&oracle, m, tbl))),
    );
    (cache.handles(outer, core).unwrap(), rec)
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
