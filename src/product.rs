//! Level 1: big-integer multiplication and squaring (`Product`) via balanced 16-bit digits and
//! half-length stages'-order real-FFT packing.

use super::simd::{as_complex_mut, by_arch, cadd, cmul, csqr, unit_root, Complex, Lanes};
use super::size::{
    find_product_digits, product_scratch_words, product_table_words, size_parts, FftError,
    FFT_ODD_PARTS, PRODUCT_SCRATCH_LINE, PRODUCT_TABLE_LINE,
};
use super::transform::{transform, RESIDUE_BLOCKS};
use super::twiddles::{FftBackward, FftForward, FftTwiddles, ProductLent};
use super::Tuning;

// -----------------------------------------------------------------------------
// Balanced 16-bit digit decomposition (SIMD per target + scalar fallback)
// -----------------------------------------------------------------------------

// Each 64-bit limb splits into four signed 16-bit digits in [-2^15, 2^15) with a carry into the
// next limb. Adding `FFT_DIGIT_BIAS` then flipping each digit's sign bit produces `d_i - 2^15`
// with carries propagated across all four lanes at once.
const FFT_DIGIT_BIAS: u64 = 0x8000_8000_8000_8000;

#[inline(always)]
fn balance_limb(x: u64, carry: &mut u64) -> u64 {
    let (y, c1) = x.overflowing_add(FFT_DIGIT_BIAS);
    let (y, c2) = y.overflowing_add(*carry);
    *carry = (c1 | c2) as u64;
    y ^ FFT_DIGIT_BIAS
}

#[inline(always)]
fn balanced_digit(limb: u64, i: usize) -> f64 {
    (limb >> (16 * i)) as u16 as i16 as f64
}

#[inline(always)]
fn bit16_length(limbs: usize, last: u64) -> usize {
    debug_assert!(limbs > 0 && last != 0);
    (limbs - 1) * 4 + (last.ilog2() as usize) / 16 + 1
}

// Keep the highest nonzero digit unsigned (<= 2^16) so balancing never grows the digit length.
#[inline(always)]
fn absorb_top_carry(coefs: &mut [f64], limbs: &[u64], carry: u64) {
    let len16 = bit16_length(limbs.len(), limbs[limbs.len() - 1]);
    let carried = if len16 == 4 * limbs.len() {
        carry != 0
    } else {
        core::mem::take(&mut coefs[len16]) != 0.0
    };
    if carried {
        coefs[len16 - 1] += 65536.0;
    }
}

#[inline(always)]
fn decompose_packed_scalar(buf: &[u64], coefs: &mut [f64]) -> u64 {
    let mut idx = 0;
    let mut carry = 0;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        coefs[idx] = balanced_digit(b, 0);
        coefs[idx + 1] = balanced_digit(b, 1);
        coefs[idx + 2] = balanced_digit(b, 2);
        coefs[idx + 3] = balanced_digit(b, 3);
        idx += 4;
    }
    if idx < coefs.len() {
        coefs[idx..].fill(0.0);
    }
    carry
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decompose_packed_neon(buf: &[u64], coefs: &mut [f64]) -> u64 {
    use core::arch::aarch64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut carry = 0u64;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        let raw = vdup_n_u64(b);
        let i32x4 = vmovl_s16(vreinterpret_s16_u64(raw));
        let f0 = vcvtq_f64_s64(vmovl_s32(vget_low_s32(i32x4)));
        let f1 = vcvtq_f64_s64(vmovl_s32(vget_high_s32(i32x4)));
        vst1q_f64(out.add(idx), f0);
        vst1q_f64(out.add(idx + 2), f1);
        idx += 4;
    }
    if idx < coefs.len() {
        core::ptr::write_bytes(out.add(idx), 0, coefs.len() - idx);
    }
    carry
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn decompose_packed_wasm(buf: &[u64], coefs: &mut [f64]) -> u64 {
    use core::arch::wasm32::*;
    let out = coefs.as_mut_ptr() as *mut v128;
    let mut idx = 0usize;
    let mut carry = 0u64;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        let v = u64x2_splat(b);
        let i32x4 = i32x4_extend_low_i16x8(v);
        let lo = f64x2_convert_low_i32x4(i32x4);
        let hi = f64x2_convert_low_i32x4(u32x4_shuffle::<2, 3, 2, 3>(i32x4, i32x4));
        v128_store(out.add(idx), lo);
        v128_store(out.add(idx + 1), hi);
        idx += 2;
    }
    let written = buf.len() * 4;
    if written < coefs.len() {
        coefs[written..].fill(0.0);
    }
    carry
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompose_packed_avx2(buf: &[u64], coefs: &mut [f64]) -> u64 {
    use core::arch::x86_64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut carry = 0u64;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        let v = _mm_set1_epi64x(b as i64);
        let i32s = _mm_cvtepi16_epi32(v);
        let f = _mm256_cvtepi32_pd(i32s);
        _mm256_storeu_pd(out.add(idx), f);
        idx += 4;
    }
    if idx < coefs.len() {
        core::ptr::write_bytes(out.add(idx), 0, coefs.len() - idx);
    }
    carry
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decompose_packed_avx512(buf: &[u64], coefs: &mut [f64]) -> u64 {
    use core::arch::x86_64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut carry = 0u64;
    let mut i = 0;
    while i + 2 <= buf.len() {
        let b0 = balance_limb(buf[i], &mut carry);
        let b1 = balance_limb(buf[i + 1], &mut carry);
        let v = _mm_set_epi64x(b1 as i64, b0 as i64);
        let i32s = _mm256_cvtepi16_epi32(v);
        let f = _mm512_cvtepi32_pd(i32s);
        _mm512_storeu_pd(out.add(idx), f);
        idx += 8;
        i += 2;
    }
    if i < buf.len() {
        let b = balance_limb(buf[i], &mut carry);
        let v = _mm_set1_epi64x(b as i64);
        let i32s = _mm_cvtepi16_epi32(v);
        let f = _mm256_cvtepi32_pd(i32s);
        _mm256_storeu_pd(out.add(idx), f);
        idx += 4;
    }
    if idx < coefs.len() {
        core::ptr::write_bytes(out.add(idx), 0, coefs.len() - idx);
    }
    carry
}

// Decompose trimmed nonzero `buf` into balanced 16-bit digits packed two per `Complex` in `dst`.
fn decompose_packed(buf: &[u64], dst: &mut [Complex]) {
    debug_assert!(!buf.is_empty() && buf[buf.len() - 1] != 0 && dst.len() * 2 >= buf.len() * 4);
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s.
    let coefs = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f64, dst.len() * 2) };
    let carry = match super::simd::dispatch_mode() {
        #[cfg(target_arch = "x86_64")]
        8 => unsafe { decompose_packed_avx512(buf, coefs) },
        #[cfg(target_arch = "x86_64")]
        4 | 3 => unsafe { decompose_packed_avx2(buf, coefs) },
        #[cfg(target_arch = "aarch64")]
        2 => unsafe { decompose_packed_neon(buf, coefs) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        2 => unsafe { decompose_packed_wasm(buf, coefs) },
        _ => decompose_packed_scalar(buf, coefs),
    };
    absorb_top_carry(coefs, buf, carry);
}

// -----------------------------------------------------------------------------
// Stages'-order real-FFT recombination (zero reordering!)
// -----------------------------------------------------------------------------

// One SIMD step of `mul_recombine`: given `za[k], za[m-k], zb[k], zb[m-k]` and `w = w_m^k`,
// produces `4 * Zc[k]` and `4 * Zc[m-k]`.
#[inline(always)]
fn mul_pair_lanes<V: Lanes>(
    zak: (V, V),
    zam: (V, V),
    zbk: (V, V),
    zbm: (V, V),
    w: (V, V),
) -> ((V, V), (V, V)) {
    // 2 E = zk + conj(zm), 2 O = (zk - conj(zm)) / i
    let ea = (zak.0.vadd(zam.0), zak.1.vsub(zam.1));
    let oa = (zak.1.vadd(zam.1), zam.0.vsub(zak.0));
    let eb = (zbk.0.vadd(zbm.0), zbk.1.vsub(zbm.1));
    let ob = (zbk.1.vadd(zbm.1), zbm.0.vsub(zbk.0));
    // 4 Ec = 4 Ea Eb + w * 4 Oa Ob; 4 Oc = 4 Ea Ob + 4 Oa Eb
    let ee = cmul(ea, eb);
    let oo = cmul(oa, ob);
    let ec = cadd(ee, cmul(oo, w));
    let oc = cadd(cmul(ea, ob), cmul(oa, eb));
    // 4 Zc[k] = 4(Ec + i Oc), 4 Zc[m-k] = 4(conj(Ec) + i conj(Oc))
    ((ec.0.vsub(oc.1), ec.1.vadd(oc.0)), (ec.0.vadd(oc.1), oc.0.vsub(ec.1)))
}

#[inline(always)]
fn sqr_pair_lanes<V: Lanes>(zk: (V, V), zm: (V, V), w: (V, V)) -> ((V, V), (V, V)) {
    let e = (zk.0.vadd(zm.0), zk.1.vsub(zm.1));
    let o = (zk.1.vadd(zm.1), zm.0.vsub(zk.0));
    let ee = csqr(e);
    let oo = csqr(o);
    let ec = cadd(ee, cmul(oo, w));
    let eo = cmul(e, o);
    let oc = cadd(eo, eo);
    ((ec.0.vsub(oc.1), ec.1.vadd(oc.0)), (ec.0.vadd(oc.1), oc.0.vsub(ec.1)))
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn mul_recombine_range<V: Lanes>(
    za: *mut Complex,
    zb: *const Complex,
    tw: *const Complex,
    fwd_off: usize,
    rev_off: usize,
    tw_off: usize,
    len: usize,
    block_tw: Option<Complex>,
) {
    debug_assert!(len.is_multiple_of(V::N));
    let (za_f, za_r) = (za.add(fwd_off), za.add(rev_off));
    let (zb_f, zb_r) = (zb.add(fwd_off), zb.add(rev_off));
    let tw_p = tw.add(tw_off);
    match block_tw {
        None => {
            let mut r = 0;
            while r < len {
                let zak = V::load_complex(za_f.add(r));
                let zam = V::load_complex_rev(za_r.sub(r));
                let zbk = V::load_complex(zb_f.add(r));
                let zbm = V::load_complex_rev(zb_r.sub(r));
                let w = V::load_complex(tw_p.add(r));
                let (lo, hi) = mul_pair_lanes(zak, zam, zbk, zbm, w);
                V::store_complex(za_f.add(r), lo.0, lo.1);
                V::store_complex_rev(za_r.sub(r), hi.0, hi.1);
                r += V::N;
            }
        }
        Some(bt) => {
            let bt = (V::splat(bt.re), V::splat(bt.im));
            let mut r = 0;
            while r < len {
                let zak = V::load_complex(za_f.add(r));
                let zam = V::load_complex_rev(za_r.sub(r));
                let zbk = V::load_complex(zb_f.add(r));
                let zbm = V::load_complex_rev(zb_r.sub(r));
                let w = cmul(V::load_complex(tw_p.add(r)), bt);
                let (lo, hi) = mul_pair_lanes(zak, zam, zbk, zbm, w);
                V::store_complex(za_f.add(r), lo.0, lo.1);
                V::store_complex_rev(za_r.sub(r), hi.0, hi.1);
                r += V::N;
            }
        }
    }
}

#[inline(always)]
unsafe fn sqr_recombine_range<V: Lanes>(
    za: *mut Complex,
    tw: *const Complex,
    fwd_off: usize,
    rev_off: usize,
    tw_off: usize,
    len: usize,
    block_tw: Option<Complex>,
) {
    debug_assert!(len.is_multiple_of(V::N));
    let (za_f, za_r) = (za.add(fwd_off), za.add(rev_off));
    let tw_p = tw.add(tw_off);
    match block_tw {
        None => {
            let mut r = 0;
            while r < len {
                let zk = V::load_complex(za_f.add(r));
                let zm = V::load_complex_rev(za_r.sub(r));
                let w = V::load_complex(tw_p.add(r));
                let (lo, hi) = sqr_pair_lanes(zk, zm, w);
                V::store_complex(za_f.add(r), lo.0, lo.1);
                V::store_complex_rev(za_r.sub(r), hi.0, hi.1);
                r += V::N;
            }
        }
        Some(bt) => {
            let bt = (V::splat(bt.re), V::splat(bt.im));
            let mut r = 0;
            while r < len {
                let zk = V::load_complex(za_f.add(r));
                let zm = V::load_complex_rev(za_r.sub(r));
                let w = cmul(V::load_complex(tw_p.add(r)), bt);
                let (lo, hi) = sqr_pair_lanes(zk, zm, w);
                V::store_complex(za_f.add(r), lo.0, lo.1);
                V::store_complex_rev(za_r.sub(r), hi.0, hi.1);
                r += V::N;
            }
        }
    }
}

// Recombine `za` and `zb` (or `za` with itself when `zb` is `None`) in stages' order, writing
// `4 * Zc` into `za` so inverse length-`m` DIT followed by division by `4 * m` recovers all `2m`
// real convolution coefficients in natural order.
#[inline(always)]
unsafe fn recombine_on<V: Lanes>(za: &mut [Complex], zb: Option<&[Complex]>, rec_tw: &[Complex]) {
    let m = za.len();
    debug_assert!(m >= 2 && m.is_multiple_of(2));
    let (part, twos) = size_parts(m).expect("valid packed complex size");
    let odd = FFT_ODD_PARTS[part];
    let core = 1usize << twos;
    let pure_pow2 = odd == 1;

    // Self-conjugate endpoints in block 0 (residue 0): slot 0 (`k = 0`, w = +1) and slot 1 (`k = m/2`, w = -1).
    match zb {
        Some(zb) => {
            let (a0, b0) = (za[0], zb[0]);
            za[0] = Complex::new(4.0 * (a0.re * b0.re + a0.im * b0.im), 4.0 * (a0.re * b0.im + a0.im * b0.re));
            let (a1, b1) = (za[1], zb[1]);
            za[1] = Complex::new(4.0 * (a1.re * b1.re - a1.im * b1.im), 4.0 * (a1.re * b1.im + a1.im * b1.re));
        }
        None => {
            let a0 = za[0];
            za[0] = Complex::new(4.0 * (a0.re * a0.re + a0.im * a0.im), 8.0 * a0.re * a0.im);
            let a1 = za[1];
            za[1] = Complex::new(4.0 * (a1.re * a1.re - a1.im * a1.im), 8.0 * a1.re * a1.im);
        }
    }

    let (ap, tp) = (za.as_mut_ptr(), rec_tw.as_ptr());
    // Dyadic sub-blocks of block 0: `[2*half .. 4*half)` pairs `2*half + r` with `4*half - 1 - r`.
    let mut half = 1;
    while half < core / 2 {
        let fwd_off = 2 * half;
        let rev_off = 4 * half - 1;
        let tw_off = if pure_pow2 { half } else { 2 * half };
        match zb {
            Some(zb) => {
                let bp = zb.as_ptr();
                if half >= V::N {
                    mul_recombine_range::<V>(ap, bp, tp, fwd_off, rev_off, tw_off, half, None);
                } else {
                    mul_recombine_range::<f64>(ap, bp, tp, fwd_off, rev_off, tw_off, half, None);
                }
            }
            None => {
                if half >= V::N {
                    sqr_recombine_range::<V>(ap, tp, fwd_off, rev_off, tw_off, half, None);
                } else {
                    sqr_recombine_range::<f64>(ap, tp, fwd_off, rev_off, tw_off, half, None);
                }
            }
        }
        half *= 2;
    }

    // Conjugate block pairs `(b, b')` with `r_b + r_{b'} = odd` for mixed-radix sizes (`odd > 1`).
    for r in 1..=(odd - 1) / 2 {
        let b = RESIDUE_BLOCKS[part][r] as usize;
        let b_mirror = RESIDUE_BLOCKS[part][odd - r] as usize;
        let fwd_off = b * core;
        let rev_off = b_mirror * core + core - 1;
        let block_tw = Some(unit_root(r, m));
        match zb {
            Some(zb) => {
                let bp = zb.as_ptr();
                if core >= V::N {
                    mul_recombine_range::<V>(ap, bp, tp, fwd_off, rev_off, 0, core, block_tw);
                } else {
                    mul_recombine_range::<f64>(ap, bp, tp, fwd_off, rev_off, 0, core, block_tw);
                }
            }
            None => {
                if core >= V::N {
                    sqr_recombine_range::<V>(ap, tp, fwd_off, rev_off, 0, core, block_tw);
                } else {
                    sqr_recombine_range::<f64>(ap, tp, fwd_off, rev_off, 0, core, block_tw);
                }
            }
        }
    }
}

by_arch!(fn recombine<>(za: &mut [Complex], zb: Option<&[Complex]>, rec_tw: &[Complex]) => recombine_on);

// -----------------------------------------------------------------------------
// SIMD scale-and-round + signed 16-bit carry accumulation
// -----------------------------------------------------------------------------

#[inline(always)]
unsafe fn scale_and_round_on<V: Lanes>(x: &mut [Complex], scale: usize) -> f64 {
    let coefs = core::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2);
    let len = coefs.len();
    let ptr = coefs.as_mut_ptr();
    let pow2 = scale.is_power_of_two();
    let factor = V::splat(if pow2 { 1.0 / scale as f64 } else { scale as f64 });
    let (mut err0, mut err1) = (V::splat(0.0), V::splat(0.0));
    let step = 2 * V::N;
    let whole = len - len % step;
    let mut i = 0;
    while i < whole {
        let v0 = V::load(ptr.add(i));
        let v1 = V::load(ptr.add(i + V::N));
        let (s0, s1) = if pow2 { (v0.vmul(factor), v1.vmul(factor)) } else { (v0.vdiv(factor), v1.vdiv(factor)) };
        let (r0, r1) = (s0.vround(), s1.vround());
        err0 = err0.vmax(s0.vsub(r0).vabs());
        err1 = err1.vmax(s1.vsub(r1).vabs());
        r0.store(ptr.add(i));
        r1.store(ptr.add(i + V::N));
        i += step;
    }
    let mut max_err = err0.vmax(err1).hmax();
    let scale_f = scale as f64;
    let inv_f = 1.0 / scale_f;
    while i < len {
        let v = *ptr.add(i);
        let s = if pow2 { v * inv_f } else { v / scale_f };
        let r = super::simd::round_ties_even(s);
        let e = super::simd::abs_f64(s - r);
        if e > max_err {
            max_err = e;
        }
        *ptr.add(i) = r;
        i += 1;
    }
    max_err
}

by_arch!(fn scale_and_round<>(x: &mut [Complex], scale: usize) -> f64 => scale_and_round_on);

// Four signed 16-bit digit coefficients -> signed 128-bit limb contribution.
#[inline(always)]
fn limb_value(c: &[f64; 4]) -> i128 {
    let lo = c[0] as i64 as i128 + ((c[1] as i64 as i128) << 16);
    let hi = c[2] as i64 as i128 + ((c[3] as i64 as i128) << 16);
    lo + (hi << 32)
}

// Carry rounded 16-bit coefficients into `out`, returning the signed value owed past `out`.
fn accumulate_signed(x: &[Complex], out: &mut [u64]) -> i128 {
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s.
    let coefs = unsafe { core::slice::from_raw_parts(x.as_ptr() as *const f64, x.len() * 2) };
    let mut chunks = coefs.as_chunks::<4>().0.iter();
    let mut carry = 0i128;
    for limb in out.iter_mut() {
        let total = carry + limb_value(chunks.next().unwrap());
        *limb = total as u64;
        carry = total >> 64;
    }
    if let Some(chunk) = chunks.next() {
        carry += limb_value(chunk);
    }
    carry
}

#[inline(always)]
fn trim(x: &[u64]) -> &[u64] {
    let mut len = x.len();
    while len > 0 && x[len - 1] == 0 {
        len -= 1;
    }
    &x[..len]
}

// Run a `Product` with concrete tables, returning `(top_limb, max_rounding_err)`.
#[allow(clippy::too_many_arguments)]
fn product_core(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &mut [u64],
    digits: usize,
    tw: &impl FftTwiddles,
    rec_tw: &[Complex],
    scratch: &mut [u64],
    tuning: &Tuning,
) -> (u64, f64) {
    let a = trim(a);
    let b = b.map(trim);
    if a.is_empty() || b.is_some_and(|b| b.is_empty()) {
        limbs.fill(0);
        return (0, 0.0);
    }
    let m = digits / 2;
    let pts = as_complex_mut(&mut scratch[..2 * digits]);
    let (za, zb_buf) = pts.split_at_mut(m);
    decompose_packed(a, za);
    transform::<FftForward>(za, tw, tuning);
    let second = match b {
        Some(b) => {
            decompose_packed(b, zb_buf);
            transform::<FftForward>(zb_buf, tw, tuning);
            Some(&*zb_buf)
        }
        None => None,
    };
    recombine(za, second, rec_tw);
    transform::<FftBackward>(za, tw, tuning);
    let err = scale_and_round(za, 4 * m);
    let top = accumulate_signed(za, limbs);
    debug_assert!(top >= 0 && top <= u64::MAX as i128, "product top carry out of u64 range: {top}");
    (top as u64, err)
}

// -----------------------------------------------------------------------------
// Public Level 1 API: `Product<'t>`
// -----------------------------------------------------------------------------

/// A product of two big integers, `a * b`, via balanced 16-bit floating-point FFTs: limbs in,
/// carried product limbs out.
///
/// Mirrors [`bigbits_ntt::Product`]: `out` is at least `a.len() + b.len() - 1` limbs (`out_len`,
/// for the lengths the plan was made for). Given just those, a call returns the top limb; given
/// more, it writes the top limb after them, zeros after it, and returns `0`.
///
/// A plan multiplies operands of every length its transforms hold ([`takes`](Product::takes)).
///
/// ```
/// use bigbits_fft::{Product, Tuning};
///
/// let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, u64::MAX]);
/// let product = Product::new(a.len(), b.len(), &Tuning::default())?;
/// let mut scratch = vec![0u64; product.scratch_len()];
/// let mut out = vec![0u64; product.out_len()];
/// let top = product.mul(&a, &b, &mut out, &mut scratch);
/// assert_eq!((out, top), (vec![0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7], 7));
///
/// // In a longer output buffer, the top limb is written and 0 is returned.
/// let mut whole = vec![0u64; a.len() + b.len() + 1];
/// assert_eq!(product.mul(&a, &b, &mut whole, &mut scratch), 0);
/// assert_eq!(whole, [0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7, 7, 0]);
/// # Ok::<(), bigbits_fft::FftError>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Product<'t> {
    // 16-bit digit count `N = 4 * o * 2^a` (0 when an operand length is 0).
    digits: usize,
    lens: (usize, usize),
    lent: Option<ProductLent<'t>>,
    tuning: Tuning,
}

fn plan_product(len_a: usize, len_b: usize) -> Result<usize, FftError> {
    if len_a == 0 || len_b == 0 {
        return Ok(0);
    }
    let sum = len_a.checked_add(len_b).ok_or(FftError::TooLarge { len: usize::MAX })?;
    let min_digits = sum.checked_mul(4).ok_or(FftError::TooLarge { len: sum })?;
    let digits = find_product_digits(min_digits).ok_or(FftError::TooLarge { len: min_digits })?;
    // Ensure both table and scratch word counts fit in `usize`.
    product_table_words(digits).ok_or(FftError::TooLarge { len: digits })?;
    product_scratch_words(digits).ok_or(FftError::TooLarge { len: digits })?;
    Ok(digits)
}

impl Product<'static> {
    /// Plan a product of operands of `len_a` and `len_b` limbs under `tuning`, on the process's
    /// cached twiddle tables (`std` feature; without `std`, use [`Product::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Self, FftError> {
        Self::made(len_a, len_b, tuning)
    }

    fn made(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Self, FftError> {
        let digits = plan_product(len_a, len_b)?;
        Ok(Product { digits, lens: (len_a, len_b), lent: None, tuning: *tuning })
    }

    /// The `u64` words of tables [`new_in`](Product::new_in) requires for `len_a` and `len_b` limbs.
    pub fn table_len(len_a: usize, len_b: usize, _tuning: &Tuning) -> Result<usize, FftError> {
        let digits = plan_product(len_a, len_b)?;
        Ok(if digits == 0 { 0 } else { product_table_words(digits).unwrap() })
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on [`table_len`](Self::table_len):
    /// `TABLE_SLOPE * N + TABLE_EXTRA` `u64` words hold tables for operands of at most `N` limbs
    /// each (`TABLE_SLOPE * (len_a + len_b) / 2 + TABLE_EXTRA`). Proved at compile time.
    pub const TABLE_SLOPE: usize = 2 * PRODUCT_TABLE_LINE.0;
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = PRODUCT_TABLE_LINE.1;

    /// With [`SCRATCH_EXTRA`](Self::SCRATCH_EXTRA), the linear upper bound on [`scratch_len`](Self::scratch_len):
    /// `SCRATCH_SLOPE * N + SCRATCH_EXTRA` `u64` words hold scratch for operands of at most `N`
    /// limbs each. Proved at compile time.
    pub const SCRATCH_SLOPE: usize = 2 * PRODUCT_SCRATCH_LINE.0;
    /// See [`SCRATCH_SLOPE`](Self::SCRATCH_SLOPE).
    pub const SCRATCH_EXTRA: usize = PRODUCT_SCRATCH_LINE.1;
}

impl<'t> Product<'t> {
    /// Plan a product with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](Product::table_len) `u64` words, which need not be zeroed). Never touches the
    /// process cache and allocates nothing. Panics if `tables` is too short.
    pub fn new_in(len_a: usize, len_b: usize, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, FftError> {
        let mut product: Product<'t> = Product::made(len_a, len_b, tuning)?;
        if product.digits > 0 {
            product.lent = Some(ProductLent::build(product.digits, tables));
        }
        Ok(product)
    }

    /// Whether the plan multiplies operands of `len_a` and `len_b` limbs: empty operands are always
    /// taken, and otherwise any pair whose `len_a + len_b` limbs fit in this plan's transform.
    pub fn takes(&self, len_a: usize, len_b: usize) -> bool {
        len_a == 0 || len_b == 0 || len_a.saturating_add(len_b) <= self.digits / 4
    }

    /// Least limbs `out` may have for the lengths this plan was made for: `len_a + len_b - 1` (0
    /// if either is empty).
    pub fn out_len(&self) -> usize {
        match self.lens {
            (0, _) | (_, 0) => 0,
            (len_a, len_b) => len_a + len_b - 1,
        }
    }

    /// The `u64` words of scratch a call requires.
    pub fn scratch_len(&self) -> usize {
        if self.digits == 0 {
            0
        } else {
            product_scratch_words(self.digits).unwrap()
        }
    }

    /// `out = a * b` for operands the plan [`takes`](Self::takes). `out` is at least
    /// `a.len() + b.len() - 1` limbs and `scratch` at least [`scratch_len`](Self::scratch_len).
    /// Returns the top limb when `out.len() == a.len() + b.len() - 1`; writes it (with trailing
    /// zeros) and returns `0` when `out` is longer.
    pub fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
        self.mul_with_err(a, b, out, scratch).0
    }

    /// `out = a^2` on a plan that [`takes`](Self::takes) `a.len()` twice, using one forward
    /// transform. `out` and return value follow [`mul`](Self::mul).
    pub fn sqr(&self, a: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
        self.sqr_with_err(a, out, scratch).0
    }

    pub(crate) fn mul_with_err(&self, a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> (u64, f64) {
        assert!(
            self.takes(a.len(), b.len()),
            "a product made for {} and {} limbs does not take operands of {} and {}",
            self.lens.0,
            self.lens.1,
            a.len(),
            b.len()
        );
        self.run(a, Some(b), out, scratch)
    }

    pub(crate) fn sqr_with_err(&self, a: &[u64], out: &mut [u64], scratch: &mut [u64]) -> (u64, f64) {
        assert!(
            self.takes(a.len(), a.len()),
            "a product made for {} and {} limbs does not take a square of {}",
            self.lens.0,
            self.lens.1,
            a.len()
        );
        self.run(a, None, out, scratch)
    }

    fn run(&self, a: &[u64], b: Option<&[u64]>, out: &mut [u64], scratch: &mut [u64]) -> (u64, f64) {
        let least = match (a.len(), b.unwrap_or(a).len()) {
            (0, _) | (_, 0) => 0,
            (la, lb) => la + lb - 1,
        };
        assert!(out.len() >= least, "a product of at least {least} limbs was given {} to write", out.len());
        assert!(scratch.len() >= self.scratch_len(), "a product takes {} limbs of scratch and was given {}", self.scratch_len(), scratch.len());
        let (limbs, past) = out.split_at_mut(least);
        let (top, err) = if self.digits > 0 && least > 0 {
            match self.lent {
                Some(lent) => product_core(a, b, limbs, self.digits, &lent.complex, lent.recombine, scratch, &self.tuning),
                #[cfg(feature = "std")]
                None => {
                    let (tw, rec) = super::twiddles::dyn_product_tables(self.digits / 2);
                    product_core(a, b, limbs, self.digits, &tw, &rec, scratch, &self.tuning)
                }
                #[cfg(not(feature = "std"))]
                None => unreachable!("a plan without lent tables in a build without `std`"),
            }
        } else {
            (0, 0.0)
        };
        let returned = match past.split_first_mut() {
            Some((first, rest)) => {
                *first = top;
                rest.fill(0);
                0
            }
            None => top,
        };
        (returned, err)
    }
}

/// Run a `Product` multiply or square and also return the maximum rounding distance `max |x - round(x)|`
/// observed during `scale_and_round` (for `dev` precision probes and tests).
pub fn product_raw(product: &Product<'_>, a: &[u64], b: Option<&[u64]>, out: &mut [u64], scratch: &mut [u64]) -> (u64, f64) {
    match b {
        Some(b) => product.mul_with_err(a, b, out, scratch),
        None => product.sqr_with_err(a, out, scratch),
    }
}
