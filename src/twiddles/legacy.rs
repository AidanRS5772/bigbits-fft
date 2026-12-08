//! The table generators as they stood before the SIMD rewrite (PERF-H2), kept verbatim (test-only)
//! so `test_generators_match_legacy_bit_for_bit` can hold every new generator to the old bits on
//! every backend this machine runs. `test_generators_at_eight_lanes_match_scalar` runs the generic
//! generators at eight lanes in AVX-512's lane layout (emulated, `Emu8`), and the `refuses` tests hold
//! the safe raw-pointer wrappers to their asserts.

#![allow(clippy::needless_range_loop)]

use core::f64::consts::FRAC_1_SQRT_2;
use core::mem::MaybeUninit;

use super::super::simd::{by_arch, root_dd_on, two_sum_v, Complex, Dd, DdC, Lanes};
use super::super::size::{recombine_tw_len, ORACLE_LEVELS};
use super::super::transform::turned_bits;
use super::{core_split, stages, ANCHOR_BLOCK};

// Base-64 DD digit tables for `w_n^e` (`e < n < 64^6`; error < 2^-90).
struct RootOracle {
    n: usize,
    levels: usize,
    digits: [[MaybeUninit<DdC>; ANCHOR_BLOCK]; ORACLE_LEVELS],
}

// Fill `dst[k] = seed * g^k` (`k < dst.len()`) by binary doubling.
#[inline(always)]
unsafe fn fill_dd_powers_on<V: Lanes>(dst: &mut [MaybeUninit<DdC>], seed: DdC, mut g: DdC) {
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
unsafe fn fill_oracle_digits_on<V: Lanes>(
    n: usize,
    levels: usize,
    digits: &mut [[MaybeUninit<DdC>; ANCHOR_BLOCK]; ORACLE_LEVELS],
) {
    let mut weight = 1usize;
    for row in digits.iter_mut().take(levels) {
        let need = n.div_ceil(weight).min(ANCHOR_BLOCK);
        if need > 1 {
            fill_dd_powers_on::<V>(&mut row[..need], DdC::ONE, root_dd_on::<V>(weight, n));
        } else {
            row[0].write(DdC::ONE);
        }
        weight = weight.saturating_mul(ANCHOR_BLOCK);
    }
}

by_arch!(
    fn fill_oracle_digits<>(n: usize, levels: usize, digits: &mut [[MaybeUninit<DdC>; ANCHOR_BLOCK]; ORACLE_LEVELS]) => fill_oracle_digits_on
);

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
                let rd = row[d].assume_init();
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
unsafe fn dd_product_parts_v<V: Lanes>(bhr: V, bhi: V, blr: V, bli: V, a: DdC) -> ((V, V), (V, V)) {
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
unsafe fn mul_dd_lanes<V: Lanes, const KEEP_LO: bool>(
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
unsafe fn dd_products_on<V: Lanes>(n: usize, (hi, lo): (*const Complex, *const Complex), a: DdC, (dh, dl): (*mut Complex, *mut Complex)) {
    let whole = n - n % V::N;
    let mut i = 0;
    while i < whole {
        mul_dd_lanes::<V, true>(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i));
        i += V::N;
    }
    while i < n {
        mul_dd_lanes::<f64, true>(hi.add(i), lo.add(i), a, dh.add(i), dl.add(i));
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

    #[inline(always)]
    unsafe fn round_products<V: Lanes>(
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
            V::store_complex(dst.add(i), s.vadd(re_tail), t.vadd(im_tail));
            i += V::N;
        }
        while i < len {
            mul_dd_lanes::<f64, false>(bases_hi.add(i), bases_lo.add(i), a, dst.add(i), dst.add(i));
            i += 1;
        }
    }
}

#[inline(always)]
unsafe fn dd_at_ptr(hi: *const Complex, lo: *const Complex, idx: usize) -> DdC {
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
                soa.round_products::<V>(bhp, blp, dd_at_ptr(ch_hi, ch_lo, c), chunk.as_mut_ptr(), chunk.len());
            }
        }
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
        let dp = dst.as_mut_ptr();
        *dp.add(gen) = Complex { re: FRAC_1_SQRT_2, im: -FRAC_1_SQRT_2 };
        let mut j = 1;
        while j < gen {
            let z = *dp.add(gen - j);
            *dp.add(gen + j) = Complex { re: -z.im, im: -z.re };
            j += 1;
        }
    }
}

// Fill outer stage `(radix, len)` using first-quadrant rotation when `4 | len`.
#[inline(always)]
unsafe fn fill_stage_on<V: Lanes>(oracle: &RootOracle, radix: usize, len: usize, dst: &mut [Complex]) {
    let m = len / radix;
    debug_assert!(dst.len() == (radix - 1) * m);
    if !len.is_multiple_of(4) {
        for (k, leg) in dst.chunks_exact_mut(m).enumerate() {
            fill_roots_on::<V>(oracle, len, k + 1, leg);
        }
        return;
    }
    let q = len / 4;
    fill_quadrant_on::<V>(oracle, len, &mut dst[..q]);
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
    if m > q {
        let tail = m - q;
        let mut j = 0;
        while j < tail {
            let z = *dp.add(j);
            *dp.add(q + j) = Complex { re: z.im, im: -z.re };
            j += 1;
        }
    }
}

by_arch!(fn fill_stage<>(oracle: &RootOracle, radix: usize, len: usize, dst: &mut [Complex]) => fill_stage_on);

// Fill top radix-2 layer (`w_{core}^0 .. w_{core}^{core/2 - 1}`) using octant + quadrant symmetry.
#[inline(always)]
unsafe fn fill_top_rad2_on<V: Lanes>(oracle: &RootOracle, core: usize, dst: &mut [Complex]) {
    let h = core / 2;
    debug_assert!(core >= 2 && core.is_power_of_two() && dst.len() == h);
    if h == 1 {
        dst[0] = Complex::ONE;
        return;
    }
    let q = h / 2;
    fill_quadrant_on::<V>(oracle, core, &mut dst[..q]);
    let dp = dst.as_mut_ptr();
    let mut j = 0;
    while j < q {
        let z = *dp.add(j);
        *dp.add(q + j) = Complex { re: z.im, im: -z.re };
        j += 1;
    }
}

by_arch!(fn fill_top_rad2<>(oracle: &RootOracle, core: usize, dst: &mut [Complex]) => fill_top_rad2_on);

// Derive `w2, w3` and subsampled lower radix-4 levels from `q_top` (whose `w1` is populated) down to `have_size`.
fn finish_core_even_down(have_size: usize, q_top: usize, dst: &mut [Complex]) {
    let mut q = q_top;
    loop {
        let (w1, rest) = dst[q - 4..4 * q - 4].split_at_mut(q);
        let (w2, w3) = rest.split_at_mut(q);
        let (h, p1, p2, p3) = (q / 2, w1.as_ptr(), w2.as_mut_ptr(), w3.as_mut_ptr());
        unsafe {
            let mut j = 0;
            while j < h {
                let z = *p1.add(2 * j);
                *p2.add(j) = z;
                *p2.add(h + j) = Complex { re: z.im, im: -z.re };
                j += 1;
            }
            let (s1, s2) = (q.div_ceil(3), (2 * q).div_ceil(3));
            let mut j = 0;
            while j < s1 {
                *p3.add(j) = *p1.add(3 * j);
                j += 1;
            }
            while j < s2 {
                let z = *p1.add(3 * j - q);
                *p3.add(j) = Complex { re: z.im, im: -z.re };
                j += 1;
            }
            while j < q {
                let z = *p1.add(3 * j - 2 * q);
                *p3.add(j) = Complex { re: -z.re, im: -z.im };
                j += 1;
            }
        }
        if q <= have_size {
            break;
        }
        let prev = q / 4;
        let (lo, hi) = dst.split_at_mut(q - 4);
        let w1_hi = &hi[..q];
        for (j, slot) in lo[prev - 4..2 * prev - 4].iter_mut().enumerate() {
            *slot = w1_hi[4 * j];
        }
        q = prev;
    }
}

// Fill radix-4 core layers from `have_size` up to `target_size` (powers of 4 >= 4).
#[inline(always)]
unsafe fn fill_core_even_on<V: Lanes>(oracle: &RootOracle, have_size: usize, target_size: usize, dst: &mut [Complex]) {
    debug_assert!(have_size >= 4 && target_size >= 4 && dst.len() == target_size - 4);
    if target_size <= have_size {
        return;
    }
    let q_top = target_size / 4;
    fill_quadrant_on::<V>(oracle, target_size, &mut dst[q_top - 4..2 * q_top - 4]);
    finish_core_even_down(have_size, q_top, dst);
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
    let write_quad = |out: *mut Complex, z: Complex| {
        *out = z;
        *out.add(1) = Complex { re: -z.re, im: -z.im };
        *out.add(2) = Complex { re: z.im, im: -z.re };
        *out.add(3) = Complex { re: -z.im, im: z.re };
    };
    if groups == 1 {
        write_quad(dp, oracle.root_of_on::<V>(turned_bits(base, bits), core).round());
        return;
    }
    let mut ahi = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut alo = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let mut tmp = [MaybeUninit::<Complex>::uninit(); ANCHOR_BLOCK];
    let (ahp, alp) = (ahi.as_mut_ptr() as *mut Complex, alo.as_mut_ptr() as *mut Complex);
    let tp = tmp.as_mut_ptr() as *mut Complex;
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
            soa.round_products::<V>(bases_hi, bases_lo, a, tp, clen);
            let out = dp.add(4 * (done + c_off));
            let mut k = 0;
            while k < clen {
                write_quad(out.add(4 * k), *tp.add(k));
                k += 1;
            }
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

// --- Old builders, laid out per sub-table ---

pub(super) struct LegacyFft {
    pub(super) stages: Vec<((usize, usize), Vec<Complex>)>,
    pub(super) top_rad2: Vec<Complex>,
    pub(super) core_even: Vec<Complex>,
}

// The old `SliceFftTwiddles::build_with`, one `Vec` per sub-table.
fn legacy_fft_with(oracle: &RootOracle, n: usize) -> LegacyFft {
    let (stage_list, core) = stages(n);
    let mut out = LegacyFft { stages: Vec::new(), top_rad2: Vec::new(), core_even: Vec::new() };
    for (radix, len, leg) in stage_list {
        if radix != 0 {
            let mut tbl = vec![Complex::ZERO; (radix - 1) * leg];
            fill_stage(oracle, radix, len, &mut tbl);
            out.stages.push(((radix, len), tbl));
        }
    }
    let (odd_log, even_size) = core_split(core);
    if odd_log {
        out.top_rad2 = vec![Complex::ZERO; core / 2];
        fill_top_rad2(oracle, core, &mut out.top_rad2);
    }
    let even_len = even_size.saturating_sub(4);
    out.core_even = vec![Complex::ZERO; even_len];
    if even_len > 0 {
        if odd_log {
            let q_top = even_size / 4;
            for (j, slot) in out.core_even[q_top - 4..2 * q_top - 4].iter_mut().enumerate() {
                *slot = out.top_rad2[2 * j];
            }
            finish_core_even_down(4, q_top, &mut out.core_even);
        } else {
            fill_core_even(oracle, 4, even_size, &mut out.core_even);
        }
    }
    out
}

pub(super) fn legacy_fft(n: usize) -> LegacyFft {
    let mut slot = MaybeUninit::<RootOracle>::uninit();
    legacy_fft_with(RootOracle::init(&mut slot, n), n)
}

// The old `ProductLent::build` for `m = digits / 2`: `(complex tables, recombine roots)`.
pub(super) fn legacy_product(m: usize) -> (LegacyFft, Vec<Complex>) {
    let mut slot = MaybeUninit::<RootOracle>::uninit();
    let oracle = RootOracle::init(&mut slot, m);
    let complex = legacy_fft_with(oracle, m);
    let mut rec = vec![Complex::ZERO; recombine_tw_len(m)];
    fill_recombine_tw(oracle, m, &mut rec);
    (complex, rec)
}

// The old cached-path growth: `dst` (`target_size - 4` points) from `have_size` up, `n`'s oracle.
pub(super) fn legacy_core_even(n: usize, have_size: usize, target_size: usize, dst: &mut [Complex]) {
    let mut slot = MaybeUninit::<RootOracle>::uninit();
    fill_core_even(RootOracle::init(&mut slot, n), have_size, target_size, dst);
}

// --- The new generators against the old, bit for bit, on every backend ---

fn bits(s: &[Complex]) -> Vec<(u64, u64)> {
    s.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
}

fn dd_bits(z: DdC) -> [u64; 4] {
    [z.re.hi.to_bits(), z.re.lo.to_bits(), z.im.hi.to_bits(), z.im.lo.to_bits()]
}

fn assert_same(new: &super::SliceFftTwiddles<'_>, old: &LegacyFft, what: &str) {
    use super::Tables;
    for &((radix, len), ref tbl) in &old.stages {
        assert!(bits(new.stage(radix, len)) == bits(tbl), "{what}: radix-{radix} stage of {len} points differs");
    }
    assert!(bits(new.top_rad2()) == bits(&old.top_rad2), "{what}: top radix-2 layer differs");
    assert!(bits(new.core_even()) == bits(&old.core_even), "{what}: even core differs");
}

const CAPS: [usize; 4] = [1, 2, 4, usize::MAX];

#[test]
fn test_generators_match_legacy_bit_for_bit() {
    use super::super::simd::cap_lanes;
    use super::super::size::{fft_table_points, product_table_words, FFT_ODD_PARTS};
    use super::super::tests::test_sizes;
    let release = !cfg!(debug_assertions);
    let mut sizes = test_sizes(if release { 1 << 17 } else { 1 << 12 }, 0);
    sizes.retain(|&n| n >= 2);
    if release {
        sizes.extend([1 << 18, 1 << 19, 45 << 13, 27 << 14, 7 << 16]);
    }
    let mut compared = 0usize;
    for &n in &sizes {
        cap_lanes(1);
        let old = legacy_fft(n);
        let old_product = n.is_multiple_of(2).then(|| legacy_product(n));
        for cap in CAPS {
            cap_lanes(cap);
            let what = format!("n={n} with {cap} lanes");
            let mut buf = vec![Complex::ZERO; fft_table_points(n)];
            assert_same(&super::SliceFftTwiddles::build(n, &mut buf), &old, &what);
            compared += n - 1;
            if let Some((old_c, old_rec)) = &old_product {
                let mut words = vec![0u64; product_table_words(2 * n).unwrap()];
                let lent = super::ProductLent::build(2 * n, &mut words);
                assert_same(&lent.complex, old_c, &format!("product {what}"));
                assert!(bits(lent.recombine) == bits(old_rec), "product {what}: recombine roots differ");
                compared += n - 1 + old_rec.len();
            }
        }
    }
    // The cache grows one even core across sizes, each growth from the requesting size's oracle.
    let mut target = 16;
    while target <= if release { 1 << 16 } else { 1 << 12 } {
        for &odd in &FFT_ODD_PARTS {
            let n = odd * target;
            let mut have = 4;
            while have < target {
                cap_lanes(1);
                let mut old = vec![Complex::ZERO; target - 4];
                legacy_core_even(n, have, target, &mut old);
                for cap in CAPS {
                    cap_lanes(cap);
                    let mut new = vec![Complex::ZERO; target - 4];
                    let mut slot = MaybeUninit::<super::RootOracle>::uninit();
                    super::fill_core_even(super::RootOracle::init(&mut slot, n), have, target, &mut new);
                    assert!(bits(&new) == bits(&old), "core {have} -> {target} for n={n} with {cap} lanes differs");
                    compared += target - 4;
                }
                have *= 4;
            }
        }
        target *= 4;
    }
    // Oracle roots of every digit count, past the sizes above too.
    let wide: [u64; 5] = [3 << 18, 1 << 24, 45 << 24, 7 << 30, (1 << 36) - (1 << 30)];
    for n in wide.into_iter().filter_map(|n| usize::try_from(n).ok()) {
        let mut slot = MaybeUninit::<RootOracle>::uninit();
        let old = RootOracle::init(&mut slot, n);
        for cap in CAPS {
            cap_lanes(cap);
            let mut slot = MaybeUninit::<super::RootOracle>::uninit();
            let new = super::RootOracle::init(&mut slot, n);
            for e in (0..n).step_by(n / 4093 + 1).chain([1, 63, 64, 4095, 4096, n - 1]) {
                // SAFETY: both oracles are for `n`, and `n | n`.
                let (a, b) = unsafe { (new.root_of_on::<f64>(e, n), old.root_of_on::<f64>(e, n)) };
                assert!(dd_bits(a) == dd_bits(b), "w_{n}^{e} differs with {cap} lanes");
            }
        }
    }
    // The unfused AVX2 backend (Dekker products) has no dispatch mode on an FMA machine: call it.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    for n in [96, 4096, 45 << 12, 7 << 20] {
        use super::super::simd::Avx2NoFma;
        cap_lanes(1);
        let mut slot = MaybeUninit::<super::RootOracle>::uninit();
        let scalar = super::RootOracle::init(&mut slot, n);
        let mut digits = MaybeUninit::<[super::DigitRow; ORACLE_LEVELS]>::uninit();
        // SAFETY: AVX2 is enabled at compile time; every digit read below was written.
        unsafe {
            super::fill_oracle_digits_on::<Avx2NoFma>(n, scalar.levels, &mut *digits.as_mut_ptr());
            let (digits, mut weight) = (&*digits.as_ptr(), 1usize);
            for (row, want) in digits.iter().zip(&scalar.digits).take(scalar.levels) {
                for d in 0..n.div_ceil(weight).min(ANCHOR_BLOCK) {
                    assert!(dd_bits(row.get(d)) == dd_bits(want.get(d)), "unfused AVX2 digit {d} of n={n} differs");
                }
                weight *= ANCHOR_BLOCK;
            }
        }
    }
    let modes: Vec<usize> = CAPS.iter().map(|&cap| { cap_lanes(cap); super::super::simd::dispatch_mode() }).collect();
    cap_lanes(usize::MAX);
    println!("new generators vs old: {compared} table entries compared on dispatch modes {modes:?}, all identical");
}

// --- The safe wrappers around raw-pointer generators refuse bad arguments (release too) ---

// A lent slice four entries into a larger buffer: an unchecked write past either end stays inside
// the allocation, so without the asserts these calls return instead of panicking.
fn inner(buf: &mut [Complex], len: usize) -> &mut [Complex] {
    &mut buf[4..4 + len]
}

#[test]
#[should_panic(expected = "even core of 64 points lent 10")]
fn test_finish_core_even_down_refuses_a_short_table() {
    let mut buf = vec![Complex::ZERO; 128];
    super::finish_core_even_down(4, 16, inner(&mut buf, 10));
}

#[test]
#[should_panic(expected = "not powers of four")]
fn test_finish_core_even_down_refuses_a_layer_below_four() {
    let mut buf = vec![Complex::ZERO; 128];
    super::finish_core_even_down(1, 16, inner(&mut buf, 60));
}

#[test]
#[should_panic(expected = "radix-3 stage of 48 points lent 8")]
fn test_stage_legs_refuses_a_short_table() {
    let mut buf = vec![Complex::ZERO; 64];
    super::stage_legs(3, 48, inner(&mut buf, 8));
}

// --- Eight lanes in AVX-512's layout, emulated: the generic generators at `V::N = 8` ---

// `Avx512`'s lane semantics in portable `f64` (no machine here runs AVX-512): `load_complex` /
// `store_complex` are its in-lane unpacks (lane order `[0, 4, 1, 5, 2, 6, 3, 7]`), the reversed pair
// adds its `0x1B` block shuffle, and `FMA` picks a fused `two_prod` (`mul_add`) or Dekker's.
#[derive(Clone, Copy)]
struct Emu8<const FMA: bool>([f64; 8]);

impl<const FMA: bool> Emu8<FMA> {
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Emu8(self.0.map(f))
    }
    fn zip(self, o: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Emu8(core::array::from_fn(|i| f(self.0[i], o.0[i])))
    }
    // `_mm512_unpacklo_pd` / `_mm512_unpackhi_pd`.
    fn unpack(a: Self, b: Self) -> (Self, Self) {
        let lo = core::array::from_fn(|i| if i % 2 == 0 { a.0[i] } else { b.0[i - 1] });
        let hi = core::array::from_fn(|i| if i % 2 == 0 { a.0[i + 1] } else { b.0[i] });
        (Emu8(lo), Emu8(hi))
    }
    // `_mm512_shuffle_f64x2::<0x1B>(x, x)`: the four 128-bit blocks reversed.
    fn blocks_reversed(self) -> Self {
        Emu8(core::array::from_fn(|i| self.0[(3 - i / 2) * 2 + i % 2]))
    }
}

impl<const FMA: bool> Lanes for Emu8<FMA> {
    const N: usize = 8;
    const HAS_FMA: bool = FMA;
    fn splat(x: f64) -> Self {
        Emu8([x; 8])
    }
    unsafe fn load(src: *const f64) -> Self {
        Emu8(core::array::from_fn(|i| *src.add(i)))
    }
    unsafe fn store(self, dst: *mut f64) {
        for (i, x) in self.0.into_iter().enumerate() {
            *dst.add(i) = x;
        }
    }
    unsafe fn load_complex(src: *const Complex) -> (Self, Self) {
        let p = src as *const f64;
        Self::unpack(Self::load(p), Self::load(p.add(8)))
    }
    unsafe fn store_complex(dst: *mut Complex, re: Self, im: Self) {
        let p = dst as *mut f64;
        let (lo, hi) = Self::unpack(re, im);
        lo.store(p);
        hi.store(p.add(8));
    }
    unsafe fn load_complex_rev(src: *const Complex) -> (Self, Self) {
        let p = src as *const f64;
        let (lo, hi) = Self::unpack(Self::load(p.sub(6)), Self::load(p.sub(14)));
        (lo.blocks_reversed(), hi.blocks_reversed())
    }
    unsafe fn store_complex_rev(dst: *mut Complex, re: Self, im: Self) {
        let p = dst as *mut f64;
        let (lo, hi) = Self::unpack(re, im);
        lo.blocks_reversed().store(p.sub(6));
        hi.blocks_reversed().store(p.sub(14));
    }
    fn vadd(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a + b)
    }
    fn vsub(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a - b)
    }
    fn vmul(self, rhs: Self) -> Self {
        self.zip(rhs, |a, b| a * b)
    }
    fn vneg(self) -> Self {
        self.map(|a| -a)
    }
    fn vabs(self) -> Self {
        self.map(f64::abs)
    }
    fn vmax(self, rhs: Self) -> Self {
        self.zip(rhs, f64::max)
    }
    fn vround(self) -> Self {
        self.map(f64::round_ties_even)
    }
    fn fmadd(self, b: Self, c: Self) -> Self {
        match FMA {
            true => Emu8(core::array::from_fn(|i| self.0[i].mul_add(b.0[i], c.0[i]))),
            false => self.vmul(b).vadd(c),
        }
    }
    fn fnmadd(self, b: Self, c: Self) -> Self {
        match FMA {
            true => Emu8(core::array::from_fn(|i| (-self.0[i]).mul_add(b.0[i], c.0[i]))),
            false => c.vsub(self.vmul(b)),
        }
    }
}

// Every generic generator at eight lanes, fused and unfused, against its scalar instantiation (which
// `test_generators_match_legacy_bit_for_bit` holds to the old bits).
fn eight_lanes_match_scalar<const FMA: bool>(sizes: &[usize]) -> usize {
    use super::{fill_core_even_on, fill_oracle_digits_on, fill_recombine_tw_on, fill_stage_on, fill_top_rad2_on};
    let mut compared = 0;
    let fresh = |len: usize| vec![Complex::ZERO; len];
    for &n in sizes {
        let mut slot = MaybeUninit::<super::RootOracle>::uninit();
        let oracle = super::RootOracle::init(&mut slot, n);
        // SAFETY: every generator gets the exact table length it fills, for `n`'s own oracle; every
        // digit read was written.
        unsafe {
            let mut digits = MaybeUninit::<[super::DigitRow; ORACLE_LEVELS]>::uninit();
            fill_oracle_digits_on::<Emu8<FMA>>(n, oracle.levels, &mut *digits.as_mut_ptr());
            let (digits, mut weight) = (&*digits.as_ptr(), 1usize);
            for (row, want) in digits.iter().zip(&oracle.digits).take(oracle.levels) {
                for d in 0..n.div_ceil(weight).min(ANCHOR_BLOCK) {
                    assert!(dd_bits(row.get(d)) == dd_bits(want.get(d)), "8-lane digit {d} of n={n} differs");
                }
                weight *= ANCHOR_BLOCK;
            }
            let (stage_list, core) = stages(n);
            for (radix, len, leg) in stage_list.into_iter().filter(|s| s.0 != 0) {
                let (mut a, mut b) = (fresh((radix - 1) * leg), fresh((radix - 1) * leg));
                fill_stage_on::<Emu8<FMA>>(oracle, radix, len, &mut a);
                fill_stage_on::<f64>(oracle, radix, len, &mut b);
                assert!(bits(&a) == bits(&b), "8-lane radix-{radix} stage of {len} for n={n} differs");
                compared += a.len();
            }
            if core >= 2 {
                let (mut a, mut b) = (fresh(core / 2), fresh(core / 2));
                fill_top_rad2_on::<Emu8<FMA>>(oracle, core, &mut a);
                fill_top_rad2_on::<f64>(oracle, core, &mut b);
                assert!(bits(&a) == bits(&b), "8-lane top radix-2 layer of {core} for n={n} differs");
                compared += a.len();
            }
            let even = 1usize << (core.trailing_zeros() & !1);
            if even >= 16 {
                let (mut a, mut b) = (fresh(even - 4), fresh(even - 4));
                fill_core_even_on::<Emu8<FMA>>(oracle, 4, even, &mut a);
                fill_core_even_on::<f64>(oracle, 4, even, &mut b);
                assert!(bits(&a) == bits(&b), "8-lane even core of {even} for n={n} differs");
                compared += a.len();
            }
            if n.is_multiple_of(2) {
                let len = recombine_tw_len(n);
                let (mut a, mut b) = (fresh(len), fresh(len));
                fill_recombine_tw_on::<Emu8<FMA>>(oracle, n, &mut a);
                fill_recombine_tw_on::<f64>(oracle, n, &mut b);
                assert!(bits(&a) == bits(&b), "8-lane recombine roots for m={n} differ");
                compared += len;
            }
        }
    }
    compared
}

#[test]
fn test_generators_at_eight_lanes_match_scalar() {
    use super::super::tests::test_sizes;
    let release = !cfg!(debug_assertions);
    let mut sizes = test_sizes(if release { 1 << 16 } else { 1 << 11 }, 0);
    sizes.retain(|&n| n >= 2);
    sizes.extend([45 << 12, 7 << 20, 1 << 24].into_iter().filter(|_| release));
    let compared = eight_lanes_match_scalar::<true>(&sizes) + eight_lanes_match_scalar::<false>(&sizes);
    println!("eight emulated lanes vs scalar: {compared} table entries compared, all identical");
}
