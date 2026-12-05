//! Level 1: big-integer multiplication and squaring (`Product`) via balanced 16-bit digits and
//! half-length stages'-order real-FFT packing.

use super::simd::{as_complex_mut, by_arch, cadd, cmadd, cmul, csqr, unit_root, Complex, Lanes};
use super::size::{
    find_product_digits, product_table_words, size_parts, FftError, FFT_ODD_PARTS,
    PRODUCT_SCRATCH_LINE, PRODUCT_TABLE_LINE,
};
use super::transform::{transform_with_tables, transform_with_tables_fwd_zp, StageTables, RESIDUE_BLOCKS};
use super::twiddles::{exact_roots, FftBackward, FftForward, FftTwiddles, ProductLent};
use super::Tuning;

// Balanced 16-bit digit decomposition: each u64 limb -> four signed digits in [-2^15, 2^15) + carry.
const FFT_DIGIT_BIAS: u64 = 0x8000_8000_8000_8000;

#[inline(always)]
fn balance_limb(x: u64, carry: &mut bool) -> u64 {
    let (y, c) = x.carrying_add(FFT_DIGIT_BIAS, *carry);
    *carry = c;
    y ^ FFT_DIGIT_BIAS
}

#[inline(always)]
fn decompose_packed_scalar(buf: &[u64], coefs: &mut [f64]) -> bool {
    let mut idx = 0;
    let mut carry = false;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        for k in 0..4 {
            coefs[idx + k] = ((b >> (16 * k)) as u16 as i16) as f64;
        }
        idx += 4;
    }
    carry
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decompose_packed_neon(buf: &[u64], coefs: &mut [f64]) -> bool {
    use core::arch::aarch64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut carry = false;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        let i32x4 = vmovl_s16(vreinterpret_s16_u64(vdup_n_u64(b)));
        vst1q_f64(out.add(idx), vcvtq_f64_s64(vmovl_s32(vget_low_s32(i32x4))));
        vst1q_f64(out.add(idx + 2), vcvtq_f64_s64(vmovl_s32(vget_high_s32(i32x4))));
        idx += 4;
    }
    carry
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn decompose_packed_wasm(buf: &[u64], coefs: &mut [f64]) -> bool {
    use core::arch::wasm32::*;
    let out = coefs.as_mut_ptr() as *mut v128;
    let mut idx = 0usize;
    let mut carry = false;
    for &limb in buf {
        let b = balance_limb(limb, &mut carry);
        let i32x4 = i32x4_extend_low_i16x8(u64x2_splat(b));
        v128_store(out.add(idx), f64x2_convert_low_i32x4(i32x4));
        v128_store(out.add(idx + 1), f64x2_convert_low_i32x4(u32x4_shuffle::<2, 3, 2, 3>(i32x4, i32x4)));
        idx += 2;
    }
    carry
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompose_packed_avx2(buf: &[u64], coefs: &mut [f64]) -> bool {
    use core::arch::x86_64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut carry = 0u8;
    let (chunks, rem) = buf.as_chunks::<4>();
    // Group four `_addcarry_u64`s before XORing bias so x86-64 keeps CF live across `adc`.
    for &[x0, x1, x2, x3] in chunks {
        let (mut y0, mut y1, mut y2, mut y3) = (0u64, 0u64, 0u64, 0u64);
        carry = _addcarry_u64(carry, x0, FFT_DIGIT_BIAS, &mut y0);
        carry = _addcarry_u64(carry, x1, FFT_DIGIT_BIAS, &mut y1);
        carry = _addcarry_u64(carry, x2, FFT_DIGIT_BIAS, &mut y2);
        carry = _addcarry_u64(carry, x3, FFT_DIGIT_BIAS, &mut y3);
        let b0 = (y0 ^ FFT_DIGIT_BIAS) as i64;
        let b1 = (y1 ^ FFT_DIGIT_BIAS) as i64;
        let b2 = (y2 ^ FFT_DIGIT_BIAS) as i64;
        let b3 = (y3 ^ FFT_DIGIT_BIAS) as i64;
        _mm256_storeu_pd(out.add(idx), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b0))));
        _mm256_storeu_pd(out.add(idx + 4), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b1))));
        _mm256_storeu_pd(out.add(idx + 8), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b2))));
        _mm256_storeu_pd(out.add(idx + 12), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b3))));
        idx += 16;
    }
    let mut carry_b = carry != 0;
    for &limb in rem {
        let b = balance_limb(limb, &mut carry_b);
        _mm256_storeu_pd(out.add(idx), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b as i64))));
        idx += 4;
    }
    carry_b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decompose_packed_avx512(buf: &[u64], coefs: &mut [f64]) -> bool {
    use core::arch::x86_64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut carry = 0u8;
    let (chunks, rem) = buf.as_chunks::<2>();
    for &[x0, x1] in chunks {
        let (mut y0, mut y1) = (0u64, 0u64);
        carry = _addcarry_u64(carry, x0, FFT_DIGIT_BIAS, &mut y0);
        carry = _addcarry_u64(carry, x1, FFT_DIGIT_BIAS, &mut y1);
        let v = _mm_set_epi64x((y1 ^ FFT_DIGIT_BIAS) as i64, (y0 ^ FFT_DIGIT_BIAS) as i64);
        _mm512_storeu_pd(out.add(idx), _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(v)));
        idx += 8;
    }
    let mut carry_b = carry != 0;
    if let Some(&limb) = rem.first() {
        let b = balance_limb(limb, &mut carry_b);
        _mm256_storeu_pd(out.add(idx), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b as i64))));
    }
    carry_b
}

fn decompose_packed_to(buf: &[u64], dst: &mut [Complex], zero_to: usize) {
    debug_assert!(!buf.is_empty() && buf[buf.len() - 1] != 0 && dst.len() * 2 >= buf.len() * 4);
    debug_assert!(zero_to >= buf.len() * 2 && zero_to <= dst.len());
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
    coefs[buf.len() * 4..zero_to * 2].fill(0.0);
    // Keep highest nonzero digit unsigned so balancing never grows digit length.
    let len16 = (buf.len() - 1) * 4 + (buf[buf.len() - 1].ilog2() as usize) / 16 + 1;
    let carried = if len16 == 4 * buf.len() { carry } else { core::mem::take(&mut coefs[len16]) != 0.0 };
    if carried {
        coefs[len16 - 1] += 65536.0;
    }
}

// Stages'-order real-FFT recombination: `za[k], za[m-k]` (+ `zb` if `!SQR`) -> `4 * Zc`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_range<V: Lanes, const SQR: bool, const TW: bool>(
    za: *mut Complex,
    zb: *const Complex,
    tw: *const Complex,
    fwd_off: usize,
    rev_off: usize,
    tw_off: usize,
    len: usize,
    block_tw: Complex,
) {
    debug_assert!(len.is_multiple_of(V::N));
    let (za_f, za_r) = (za.add(fwd_off), za.add(rev_off));
    let (zb_f, zb_r) = if SQR { (zb, zb) } else { (zb.add(fwd_off), zb.add(rev_off)) };
    let tw_p = tw.add(tw_off);
    let bt = (V::splat(block_tw.re), V::splat(block_tw.im));
    let mut r = 0;
    while r < len {
        let zak = V::load_complex(za_f.add(r));
        let zam = V::load_complex_rev(za_r.sub(r));
        let mut w = V::load_complex(tw_p.add(r));
        if TW {
            w = cmul(w, bt);
        }
        let ea = (zak.0.vadd(zam.0), zak.1.vsub(zam.1));
        let oa = (zak.1.vadd(zam.1), zam.0.vsub(zak.0));
        let (ec, oc) = if SQR {
            let eo = cmul(ea, oa);
            (cmadd(csqr(ea), csqr(oa), w), cadd(eo, eo))
        } else {
            let zbk = V::load_complex(zb_f.add(r));
            let zbm = V::load_complex_rev(zb_r.sub(r));
            let eb = (zbk.0.vadd(zbm.0), zbk.1.vsub(zbm.1));
            let ob = (zbk.1.vadd(zbm.1), zbm.0.vsub(zbk.0));
            (cmadd(cmul(ea, eb), cmul(oa, ob), w), cmadd(cmul(ea, ob), oa, eb))
        };
        V::store_complex(za_f.add(r), ec.0.vsub(oc.1), ec.1.vadd(oc.0));
        V::store_complex_rev(za_r.sub(r), ec.0.vadd(oc.1), oc.0.vsub(ec.1));
        r += V::N;
    }
}

#[inline(always)]
unsafe fn recombine_on<V: Lanes, const SQR: bool>(za: &mut [Complex], zb: &[Complex], rec_tw: &[Complex], roots: &[Complex]) {
    let m = za.len();
    debug_assert!(m >= 2 && m.is_multiple_of(2));
    let (part, twos) = size_parts(m).expect("valid packed complex size");
    let odd = FFT_ODD_PARTS[part];
    let core = 1usize << twos;
    let pure_pow2 = odd == 1;

    // Self-conjugate endpoints in block 0: slot 0 (`w = +1`) and slot 1 (`w = -1`).
    let (a0, a1) = (za[0], za[1]);
    let (b0, b1) = if SQR { (a0, a1) } else { (zb[0], zb[1]) };
    za[0] = Complex::new(4.0 * (a0.re * b0.re + a0.im * b0.im), 4.0 * (a0.re * b0.im + a0.im * b0.re));
    za[1] = Complex::new(4.0 * (a1.re * b1.re - a1.im * b1.im), 4.0 * (a1.re * b1.im + a1.im * b1.re));

    let (ap, bp, tp) = (za.as_mut_ptr(), zb.as_ptr(), rec_tw.as_ptr());
    let mut half = 1;
    while half < core / 2 {
        let (fwd_off, rev_off, tw_off) = (2 * half, 4 * half - 1, if pure_pow2 { half } else { 2 * half });
        if half >= V::N {
            recombine_range::<V, SQR, false>(ap, bp, tp, fwd_off, rev_off, tw_off, half, Complex::ONE);
        } else {
            recombine_range::<f64, SQR, false>(ap, bp, tp, fwd_off, rev_off, tw_off, half, Complex::ONE);
        }
        half *= 2;
    }

    for r in 1..=(odd - 1) / 2 {
        let fwd_off = RESIDUE_BLOCKS[part][r] as usize * core;
        let rev_off = RESIDUE_BLOCKS[part][odd - r] as usize * core + core - 1;
        let bt = roots.get(r).copied().unwrap_or_else(|| unit_root(r, m));
        if core >= V::N {
            recombine_range::<V, SQR, true>(ap, bp, tp, fwd_off, rev_off, 0, core, bt);
        } else {
            recombine_range::<f64, SQR, true>(ap, bp, tp, fwd_off, rev_off, 0, core, bt);
        }
    }
}

// `roots`: `unit_root(j, m)` for its `j` (`exact_roots`), so block twiddles are read, not computed.
by_arch!(fn recombine<const SQR: bool>(za: &mut [Complex], zb: &[Complex], rec_tw: &[Complex], roots: &[Complex]) => recombine_on);

// IEEE-754 round-to-nearest-even to `i64` for `|x| < 2^51` via adding `3 * 2^51`.
const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0;
const ROUND_MAGIC_BITS: i64 = 0x4338_0000_0000_0000_u64 as i64;

#[inline(always)]
fn magic_round_i64(x: f64) -> i64 {
    ((x + ROUND_MAGIC).to_bits() as i64).wrapping_sub(ROUND_MAGIC_BITS)
}

// Diagnostic `ERR == true` path (`dev::product_raw`): exact scale-and-round + carry, tracking max rounding error.
fn scale_and_round_accumulate(x: &[Complex], scale: usize, out: &mut [u64]) -> (u64, f64) {
    let pow2 = scale.is_power_of_two();
    let (scale_f, inv_f) = (scale as f64, 1.0 / scale as f64);
    let mut max_err = 0.0f64;
    let mut round = |v: f64| -> i64 {
        let s = if pow2 { v * inv_f } else { v / scale_f };
        let r = super::simd::round_ties_even(s);
        let e = super::simd::abs_f64(s - r);
        if e > max_err {
            max_err = e;
        }
        magic_round_i64(r)
    };
    let pairs = x.as_chunks::<2>().0;
    assert!(pairs.len() >= out.len());
    let (mut carry, mut top) = (0i64, None);
    for (idx, &[c0, c1]) in pairs.iter().enumerate() {
        let value = limb_value([round(c0.re), round(c0.im), round(c1.re), round(c1.im)]);
        if idx < out.len() {
            out[idx] = carry_limb(value, &mut carry);
        } else if idx == out.len() {
            top = Some(top_limb(carry, value));
        }
    }
    (top.unwrap_or_else(|| last_carry(carry)), max_err)
}

// Split a limb's value `d0 + d1 2^16 + d2 2^32 + d3 2^48` (each `|d_k| < 2^50`) into an exact
// `(lo: u64, hi: i64)` using pure `i64` arithmetic so the carry chain is one `add/adc` per limb.
#[inline(always)]
fn limb_value(d: [i64; 4]) -> (u64, i64) {
    let a = d[0] + ((d[1] & 0xFFFF) << 16);
    let b = d[2] + (d[1] >> 16) + ((d[3] & 0xFFFF) << 16);
    let b2 = b + (a >> 32);
    let lo = (a as u64 & 0xFFFF_FFFF) | ((b2 as u64) << 32);
    let hi = (d[3] >> 16) + (b2 >> 32);
    (lo, hi)
}

#[inline(always)]
fn carry_limb((lo, hi): (u64, i64), carry: &mut i64) -> u64 {
    let prev = *carry;
    let (out, cf) = lo.carrying_add(prev as u64, false);
    *carry = (hi as u64).carrying_add((prev >> 63) as u64, cf).0 as i64;
    out
}

// The limb above `out` when the transform holds one: what is carried into it plus its own value.
#[inline(always)]
fn top_limb(carry: i64, (lo, hi): (u64, i64)) -> u64 {
    let (out, cf) = lo.carrying_add(carry as u64, false);
    let rem = (hi as u64).carrying_add((carry >> 63) as u64, cf).0 as i64;
    debug_assert_eq!(rem, 0, "product top carry overflow: {rem}");
    out
}

// The limb above `out` when the transform holds none: the final carry.
#[inline(always)]
fn last_carry(carry: i64) -> u64 {
    debug_assert!(carry >= 0, "negative product top carry: {carry}");
    carry as u64
}

#[inline(always)]
unsafe fn scaled_digits(p: *const f64, inv: f64) -> [i64; 4] {
    [
        magic_round_i64(*p * inv),
        magic_round_i64(*p.add(1) * inv),
        magic_round_i64(*p.add(2) * inv),
        magic_round_i64(*p.add(3) * inv),
    ]
}

// Single-pass SIMD scale by `1 / scale`, IEEE-754 magic-bias round, and exact carry into `out`.
#[inline(always)]
unsafe fn scale_and_accumulate_on<V: Lanes>(x: &[Complex], scale: usize, out: &mut [u64]) -> u64 {
    let inv_s = 1.0 / scale as f64;
    let coefs = x.as_ptr() as *const f64;
    let total_limbs = x.len() / 2;
    let n_out = out.len();
    debug_assert!(total_limbs >= n_out);
    let mut carry = 0i64;

    let whole4 = n_out & !3;
    let done = if whole4 > 0 && V::scale_and_accumulate_4(coefs, out.as_mut_ptr(), whole4, inv_s, &mut carry) {
        whole4
    } else {
        let (inv, magic) = (V::splat(inv_s), V::splat(ROUND_MAGIC));
        // `step` limbs a step: their `4 * step` coefficients are whole vectors.
        let step = (V::N / 4).max(1);
        let whole = n_out - n_out % step;
        let mut tmp = [0.0f64; super::simd::MAX_LANES];
        for (s, chunk) in out[..whole].chunks_exact_mut(step).enumerate() {
            let from = coefs.add(4 * step * s);
            let mut i = 0;
            while i < 4 * step {
                V::load(from.add(i)).fmadd(inv, magic).store(tmp.as_mut_ptr().add(i));
                i += V::N;
            }
            for (k, limb) in chunk.iter_mut().enumerate() {
                let digit = |j: usize| (tmp[4 * k + j].to_bits() as i64).wrapping_sub(ROUND_MAGIC_BITS);
                *limb = carry_limb(limb_value([digit(0), digit(1), digit(2), digit(3)]), &mut carry);
            }
        }
        whole
    };
    for (idx, limb) in out.iter_mut().enumerate().skip(done) {
        *limb = carry_limb(limb_value(scaled_digits(coefs.add(4 * idx), inv_s)), &mut carry);
    }
    if n_out < total_limbs {
        top_limb(carry, limb_value(scaled_digits(coefs.add(4 * n_out), inv_s)))
    } else {
        last_carry(carry)
    }
}

by_arch!(fn scale_and_accumulate<>(x: &[Complex], scale: usize, out: &mut [u64]) -> u64 => scale_and_accumulate_on);

#[inline(always)]
fn trim(mut x: &[u64]) -> &[u64] {
    while let Some((&0, rest)) = x.split_last() {
        x = rest;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn product_core<const ERR: bool>(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &mut [u64],
    digits: usize,
    tw: &impl FftTwiddles,
    rec_tw: &[Complex],
    scratch: &mut [u64],
    tuning: &Tuning,
) -> (u64, f64) {
    let (a, b) = (trim(a), b.map(trim));
    if a.is_empty() || b.is_some_and(|b| b.is_empty()) {
        limbs.fill(0);
        return (0, 0.0);
    }
    let m = digits / 2;
    let (za, zb_buf) = as_complex_mut(&mut scratch[..2 * digits]).split_at_mut(m);
    if m.is_power_of_two() {
        let (top, core) = (tw.top_rad2(), tw.core_even());
        let can_zp = m >= 64 || (m >= 16 && !m.trailing_zeros().is_multiple_of(2));
        let zp_a = can_zp && 2 * a.len() <= m / 2;
        decompose_packed_to(a, za, if zp_a { m / 2 } else { m });
        super::transform::core_2::<FftForward>(za, top, core, tuning, zp_a);
        match b {
            Some(b) => {
                let zp_b = can_zp && 2 * b.len() <= m / 2;
                decompose_packed_to(b, zb_buf, if zp_b { m / 2 } else { m });
                super::transform::core_2::<FftForward>(zb_buf, top, core, tuning, zp_b);
                recombine::<false>(za, zb_buf, rec_tw, &[]);
            }
            None => recombine::<true>(za, &[], rec_tw, &[]),
        }
        super::transform::core_2::<FftBackward>(za, top, core, tuning, false);
    } else {
        let tables = StageTables::of(m, tw);
        let cutoff = tables.zp_cutoff();
        let zp_a = 2 * a.len() <= cutoff;
        decompose_packed_to(a, za, if zp_a { cutoff } else { m });
        transform_with_tables_fwd_zp(za, &tables, tuning, zp_a);
        let roots = exact_roots(tw, m);
        match b {
            Some(b) => {
                let zp_b = 2 * b.len() <= cutoff;
                decompose_packed_to(b, zb_buf, if zp_b { cutoff } else { m });
                transform_with_tables_fwd_zp(zb_buf, &tables, tuning, zp_b);
                recombine::<false>(za, zb_buf, rec_tw, roots);
            }
            None => recombine::<true>(za, &[], rec_tw, roots),
        }
        transform_with_tables::<FftBackward>(za, &tables, tuning);
    }
    if ERR {
        scale_and_round_accumulate(za, 4 * m, limbs)
    } else {
        (scale_and_accumulate(za, 4 * m, limbs), 0.0)
    }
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
    product_table_words(digits).ok_or(FftError::TooLarge { len: digits })?;
    digits.checked_mul(2).ok_or(FftError::TooLarge { len: digits })?;
    Ok(digits)
}

impl Product<'static> {
    /// Plan a product of operands of `len_a` and `len_b` limbs under `tuning`, on the process's
    /// cached twiddle tables (`std` feature; without `std`, use [`Product::new_in`]).
    #[cfg(feature = "std")]
    pub fn new(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Self, FftError> {
        Ok(Product { digits: plan_product(len_a, len_b)?, lens: (len_a, len_b), lent: None, tuning: *tuning })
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
        let digits = plan_product(len_a, len_b)?;
        let lent = (digits > 0).then(|| ProductLent::build(digits, tables));
        Ok(Product { digits, lens: (len_a, len_b), lent, tuning: *tuning })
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
        2 * self.digits
    }

    /// `out = a * b` for operands the plan [`takes`](Self::takes). `out` is at least
    /// `a.len() + b.len() - 1` limbs and `scratch` at least [`scratch_len`](Self::scratch_len).
    /// Returns the top limb when `out.len() == a.len() + b.len() - 1`; writes it (with trailing
    /// zeros) and returns `0` when `out` is longer.
    pub fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
        self.run::<false>(a, Some(b), out, scratch).0
    }

    /// `out = a^2` on a plan that [`takes`](Self::takes) `a.len()` twice, using one forward
    /// transform. `out` and return value follow [`mul`](Self::mul).
    pub fn sqr(&self, a: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
        self.run::<false>(a, None, out, scratch).0
    }

    fn run<const ERR: bool>(&self, a: &[u64], b: Option<&[u64]>, out: &mut [u64], scratch: &mut [u64]) -> (u64, f64) {
        match b {
            Some(b) => assert!(
                self.takes(a.len(), b.len()),
                "a product made for {} and {} limbs does not take operands of {} and {}",
                self.lens.0, self.lens.1, a.len(), b.len()
            ),
            None => assert!(
                self.takes(a.len(), a.len()),
                "a product made for {} and {} limbs does not take a square of {}",
                self.lens.0, self.lens.1, a.len()
            ),
        }
        let least = match (a.len(), b.unwrap_or(a).len()) {
            (0, _) | (_, 0) => 0,
            (la, lb) => la + lb - 1,
        };
        assert!(out.len() >= least, "a product of at least {least} limbs was given {} to write", out.len());
        assert!(scratch.len() >= self.scratch_len(), "a product takes {} limbs of scratch and was given {}", self.scratch_len(), scratch.len());
        let (limbs, past) = out.split_at_mut(least);
        let (top, err) = if self.digits > 0 && least > 0 {
            match self.lent {
                Some(lent) => product_core::<ERR>(a, b, limbs, self.digits, &lent.complex, lent.recombine, scratch, &self.tuning),
                #[cfg(feature = "std")]
                None => {
                    let (tw, rec) = super::twiddles::dyn_product_tables(self.digits / 2);
                    product_core::<ERR>(a, b, limbs, self.digits, &tw, &rec, scratch, &self.tuning)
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
    product.run::<true>(a, b, out, scratch)
}
