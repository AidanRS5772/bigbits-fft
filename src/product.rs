//! Level 1: big-integer multiplication and squaring (`Product`) via balanced 16-bit digits and
//! half-length stages'-order real-FFT packing.

use super::par::{self, SendMutPtr, SendPtr, MAX_WORKERS, PAR_SLAB_ALIGN};
use super::simd::{
    abs_f64, as_complex_mut, by_arch, cadd, cmadd, cmul, csqr, magic_unbias_i64, max_nan, round_ties_even,
    Complex, Lanes, ALIGN, ROUND_MAGIC, SCALE_DIST, SCALE_GUARD, SCALE_PLAIN,
};
#[cfg(feature = "std")]
use super::size::find_product_digits;
use super::size::{
    place_data, product_scratch_words, product_table_words, size_parts, FftError, FFT_ODD_PARTS,
    PRODUCT_SCRATCH_LINE, PRODUCT_TABLE_LINE,
};
use super::spectrum::{RunTwists, TwistCursor};
use super::transform::{
    core_2_par, pow2_zp_cutoff, transform_with_tables, transform_with_tables_par, StageTables, RESIDUE_BLOCKS,
};
use super::twiddles::{exact_roots, table_anchor, FftBackward, FftForward, FftTwiddles, ProductLent};
use super::bound::{
    candidate_within, error_bound, has_product_size, norm_product, norm_within, operand_bound, product_plan,
    product_reach, ProductTier, EXACT_NORM_LIMIT, MAX_CHECKED_SQUARE_LIMBS, MAX_SQUARE_LIMBS,
    MAX_VERIFIABLE_SQUARE_LIMBS,
};
#[cfg(feature = "std")]
use super::bound::{chunk_fits_size, chunk_par_capacity, may_chunk, product_costs, search_chunk_plan_par};
#[cfg(all(test, feature = "std"))]
use super::bound::{chunk_scratch_words, find_product_plan_for};
use super::verify::{verify_product, Verification};
use super::Tuning;

// Safe scaled-coefficient ceiling for `ROUND_MAGIC` and `limb_value` / SIMD carry (`|s_k| < 2^50`).
const MAX_SAFE_COEF: f64 = (1u64 << 50) as f64;

// Balanced 16-bit digit decomposition: each u64 limb -> four signed digits in [-2^15, 2^15) + carry.
const FFT_DIGIT_BIAS: u64 = 0x8000_8000_8000_8000;

#[inline(always)]
fn balance_limb(x: u64, carry: &mut bool) -> u64 {
    let (y, c) = x.carrying_add(FFT_DIGIT_BIAS, *carry);
    *carry = c;
    y ^ FFT_DIGIT_BIAS
}

#[inline(always)]
fn decompose_packed_scalar(buf: &[u64], coefs: &mut [f64], carry: &mut bool) {
    let mut c = *carry;
    for (&limb, out) in buf.iter().zip(coefs.as_chunks_mut::<4>().0) {
        let b = balance_limb(limb, &mut c);
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = ((b >> (16 * k)) as u16 as i16) as f64;
        }
    }
    *carry = c;
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn decompose_packed_neon(buf: &[u64], coefs: &mut [f64], carry: &mut bool) {
    use core::arch::aarch64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut c = *carry;
    for &limb in buf {
        let b = balance_limb(limb, &mut c);
        let i32x4 = vmovl_s16(vreinterpret_s16_u64(vdup_n_u64(b)));
        vst1q_f64(out.add(idx), vcvtq_f64_s64(vmovl_s32(vget_low_s32(i32x4))));
        vst1q_f64(out.add(idx + 2), vcvtq_f64_s64(vmovl_s32(vget_high_s32(i32x4))));
        idx += 4;
    }
    *carry = c;
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn decompose_packed_wasm(buf: &[u64], coefs: &mut [f64], carry: &mut bool) {
    use core::arch::wasm32::*;
    let out = coefs.as_mut_ptr() as *mut v128;
    let mut idx = 0usize;
    let mut c = *carry;
    for &limb in buf {
        let b = balance_limb(limb, &mut c);
        let i32x4 = i32x4_extend_low_i16x8(u64x2_splat(b));
        v128_store(out.add(idx), f64x2_convert_low_i32x4(i32x4));
        v128_store(out.add(idx + 1), f64x2_convert_low_i32x4(u32x4_shuffle::<2, 3, 2, 3>(i32x4, i32x4)));
        idx += 2;
    }
    *carry = c;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompose_packed_avx2(buf: &[u64], coefs: &mut [f64], carry: &mut bool) {
    use core::arch::x86_64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut c = u8::from(*carry);
    let (chunks, rem) = buf.as_chunks::<4>();
    // Group four `_addcarry_u64`s before XORing bias so x86-64 keeps CF live across `adc`.
    for &[x0, x1, x2, x3] in chunks {
        let (mut y0, mut y1, mut y2, mut y3) = (0u64, 0u64, 0u64, 0u64);
        c = _addcarry_u64(c, x0, FFT_DIGIT_BIAS, &mut y0);
        c = _addcarry_u64(c, x1, FFT_DIGIT_BIAS, &mut y1);
        c = _addcarry_u64(c, x2, FFT_DIGIT_BIAS, &mut y2);
        c = _addcarry_u64(c, x3, FFT_DIGIT_BIAS, &mut y3);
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
    let mut carry_b = c != 0;
    for &limb in rem {
        let b = balance_limb(limb, &mut carry_b);
        _mm256_storeu_pd(out.add(idx), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b as i64))));
        idx += 4;
    }
    *carry = carry_b;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn decompose_packed_avx512(buf: &[u64], coefs: &mut [f64], carry: &mut bool) {
    use core::arch::x86_64::*;
    let out = coefs.as_mut_ptr();
    let mut idx = 0usize;
    let mut c = u8::from(*carry);
    let (chunks, rem) = buf.as_chunks::<4>();
    // Group four `_addcarry_u64`s before XORing bias so x86-64 keeps CF live across `adc`.
    for &[x0, x1, x2, x3] in chunks {
        let (mut y0, mut y1, mut y2, mut y3) = (0u64, 0u64, 0u64, 0u64);
        c = _addcarry_u64(c, x0, FFT_DIGIT_BIAS, &mut y0);
        c = _addcarry_u64(c, x1, FFT_DIGIT_BIAS, &mut y1);
        c = _addcarry_u64(c, x2, FFT_DIGIT_BIAS, &mut y2);
        c = _addcarry_u64(c, x3, FFT_DIGIT_BIAS, &mut y3);
        let v0 = _mm_set_epi64x((y1 ^ FFT_DIGIT_BIAS) as i64, (y0 ^ FFT_DIGIT_BIAS) as i64);
        let v1 = _mm_set_epi64x((y3 ^ FFT_DIGIT_BIAS) as i64, (y2 ^ FFT_DIGIT_BIAS) as i64);
        _mm512_storeu_pd(out.add(idx), _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(v0)));
        _mm512_storeu_pd(out.add(idx + 8), _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(v1)));
        idx += 16;
    }
    let (rem2, rem1) = rem.as_chunks::<2>();
    for &[x0, x1] in rem2 {
        let (mut y0, mut y1) = (0u64, 0u64);
        c = _addcarry_u64(c, x0, FFT_DIGIT_BIAS, &mut y0);
        c = _addcarry_u64(c, x1, FFT_DIGIT_BIAS, &mut y1);
        let v = _mm_set_epi64x((y1 ^ FFT_DIGIT_BIAS) as i64, (y0 ^ FFT_DIGIT_BIAS) as i64);
        _mm512_storeu_pd(out.add(idx), _mm512_cvtepi32_pd(_mm256_cvtepi16_epi32(v)));
        idx += 8;
    }
    let mut carry_b = c != 0;
    if let Some(&limb) = rem1.first() {
        let b = balance_limb(limb, &mut carry_b);
        _mm256_storeu_pd(out.add(idx), _mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_cvtsi64_si128(b as i64))));
    }
    *carry = carry_b;
}

#[inline(always)]
fn decompose_packed_slice(buf: &[u64], coefs: &mut [f64], carry: &mut bool) {
    match super::simd::dispatch_mode() {
        #[cfg(target_arch = "x86_64")]
        8 => unsafe { decompose_packed_avx512(buf, coefs, carry) },
        #[cfg(target_arch = "x86_64")]
        4 | 3 => unsafe { decompose_packed_avx2(buf, coefs, carry) },
        #[cfg(target_arch = "aarch64")]
        2 => unsafe { decompose_packed_neon(buf, coefs, carry) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        2 => unsafe { decompose_packed_wasm(buf, coefs, carry) },
        _ => decompose_packed_scalar(buf, coefs, carry),
    }
}

// The balanced 16-bit digits of a trimmed, nonempty `buf`: through its highest nonzero digit, which
// `decompose_packed` keeps unsigned so balancing never grows the digit count.
#[inline(always)]
pub(crate) fn digit_len(buf: &[u64]) -> usize {
    (buf.len() - 1) * 4 + (buf[buf.len() - 1].ilog2() as usize) / 16 + 1
}

// Decompose `buf` into balanced 16-bit `f64` digits in `dst`. When `NORM`, computes exact `||a||_2^2`
// in L1-hot 512-limb chunks (deferring zero-fill); otherwise zero-fills up to `zero_to` points.
pub(crate) fn decompose_packed<const NORM: bool>(buf: &[u64], dst: &mut [Complex], zero_to: usize) -> u128 {
    const CHUNK_LIMBS: usize = 512;
    debug_assert!(!buf.is_empty() && buf[buf.len() - 1] != 0 && dst.len() * 2 >= buf.len() * 4);
    debug_assert!(NORM || (zero_to >= buf.len() * 2 && zero_to <= dst.len()));
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s.
    let coefs = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f64, dst.len() * 2) };
    let (mut carry, mut total) = (false, 0u128);
    if NORM {
        for (chunk, out) in buf.chunks(CHUNK_LIMBS).zip(coefs[..buf.len() * 4].chunks_mut(CHUNK_LIMBS * 4)) {
            decompose_packed_slice(chunk, out, &mut carry);
            total += digit_norm_sq_lanes(out);
        }
    } else {
        decompose_packed_slice(buf, coefs, &mut carry);
        coefs[buf.len() * 4..zero_to * 2].fill(0.0);
    }
    // Keep highest nonzero digit unsigned so balancing never grows digit length.
    let len16 = digit_len(buf);
    let carried = if len16 == 4 * buf.len() {
        carry
    } else {
        let hi = core::mem::take(&mut coefs[len16]);
        if hi != 0.0 {
            if NORM {
                let h = hi as i64;
                total -= (h * h) as u128;
            }
            true
        } else {
            false
        }
    };
    if carried {
        if NORM {
            let old = coefs[len16 - 1] as i64;
            let new = old + 65536;
            total = total - (old * old) as u128 + (new * new) as u128;
        }
        coefs[len16 - 1] += 65536.0;
    }
    #[cfg(debug_assertions)]
    if NORM {
        debug_assert_eq!(total, digit_norm_sq(dst, buf.len()));
    }
    total
}

pub(crate) fn zero_complex_par(dst: &mut [Complex], tuning: &Tuning, budget: usize) {
    if dst.is_empty() {
        return;
    }
    let workers = par::linear_workers(dst.len(), budget, tuning);
    par::for_each_slab_mut(dst, PAR_SLAB_ALIGN, workers, |_, slice| {
        slice.fill(Complex::ZERO);
    });
}

// Parallel balanced 16-bit decomposition (and optional exact `u128` norm sum), bit-identical to
// `decompose_packed`. Uses O(1)-expected carry lookback per chunk seam (`BAL_PROP` propagate check,
// O(N) total worst case even on adversarial all-`0x7FFF_7FFF_7FFF_7FFF` inputs).
pub(crate) fn decompose_packed_par<const NORM: bool>(
    buf: &[u64],
    dst: &mut [Complex],
    zero_to: usize,
    tuning: &Tuning,
    budget: usize,
) -> u128 {
    if budget <= 1 {
        return decompose_packed::<NORM>(buf, dst, zero_to);
    }
    const CHUNK_LIMBS: usize = 512;
    const BAL_PROP: u64 = u64::MAX - FFT_DIGIT_BIAS; // 0x7FFF_7FFF_7FFF_7FFF
    debug_assert!(!buf.is_empty() && buf[buf.len() - 1] != 0 && dst.len() * 2 >= buf.len() * 4);
    debug_assert!(NORM || (zero_to >= buf.len() * 2 && zero_to <= dst.len()));
    let workers = par::linear_workers(2 * buf.len(), budget, tuning);
    if workers <= 1 || buf.len() < 32 {
        if NORM {
            return decompose_packed::<true>(buf, dst, zero_to);
        }
        let r = decompose_packed::<false>(buf, dst, 2 * buf.len());
        zero_complex_par(&mut dst[2 * buf.len()..zero_to], tuning, budget);
        return r;
    }
    let groups = buf.len() / 4;
    let w = par::steal_tasks(groups, workers, 128);
    let mut starts = [0usize; MAX_WORKERS + 1];
    for (i, slot) in starts[..w].iter_mut().enumerate() {
        *slot = ((groups as u128 * i as u128) / w as u128) as usize * 4;
    }
    starts[w] = buf.len();
    let mut carry_in = [false; MAX_WORKERS];
    for i in 1..w {
        let mut j = starts[i];
        let lo = starts[i - 1];
        let mut resolved = false;
        while j > lo {
            j -= 1;
            let v = buf[j];
            if v != BAL_PROP {
                carry_in[i] = v > BAL_PROP;
                resolved = true;
                break;
            }
        }
        if !resolved {
            carry_in[i] = carry_in[i - 1];
        }
    }
    let coefs_ptr = SendMutPtr(dst.as_mut_ptr() as *mut f64);
    let (mut total, carry) = par::reduce_range(
        w,
        w,
        |lo, hi| {
            let mut local_norm = 0u128;
            let mut last_c = false;
            for wi in lo..hi {
                let (s, e) = (starts[wi], starts[wi + 1]);
                let mut c = carry_in[wi];
                // SAFETY: `[4*s..4*e)` partitions `[0..4*buf.len())` disjointly across workers.
                let out = unsafe { core::slice::from_raw_parts_mut(coefs_ptr.get().add(4 * s), 4 * (e - s)) };
                if NORM {
                    for (chunk, sub_out) in buf[s..e].chunks(CHUNK_LIMBS).zip(out.chunks_mut(CHUNK_LIMBS * 4)) {
                        decompose_packed_slice(chunk, sub_out, &mut c);
                        local_norm += digit_norm_sq_lanes(sub_out);
                    }
                } else {
                    decompose_packed_slice(&buf[s..e], out, &mut c);
                }
                last_c = c;
            }
            (local_norm, last_c)
        },
        |l, r| (l.0 + r.0, r.1),
    );
    if !NORM {
        zero_complex_par(&mut dst[2 * buf.len()..zero_to], tuning, budget);
    }
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s.
    let coefs = unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f64, dst.len() * 2) };
    let len16 = digit_len(buf);
    let carried = if len16 == 4 * buf.len() {
        carry
    } else {
        let hi = core::mem::take(&mut coefs[len16]);
        if hi != 0.0 {
            if NORM {
                let h = hi as i64;
                total -= (h * h) as u128;
            }
            true
        } else {
            false
        }
    };
    if carried {
        if NORM {
            let old = coefs[len16 - 1] as i64;
            let new = old + 65536;
            total = total - (old * old) as u128 + (new * new) as u128;
        }
        coefs[len16 - 1] += 65536.0;
    }
    #[cfg(debug_assertions)]
    if NORM {
        debug_assert_eq!(total, digit_norm_sq(dst, buf.len()));
    }
    total
}

// One mirror pair of the stages'-order real-FFT recombination: `za[k], za[m-k]` (and `zb`'s, unless
// `SQR`) with root `w` -> the product's even and odd halves `(ec, oc)` at `k`, `4 Ec_k` and `4 Oc_k`.
// Every recombination kernel runs this op graph (`MU` in `bound.rs` audits it).
#[inline(always)]
#[allow(clippy::type_complexity)]
fn recombine_halves<V: Lanes, const SQR: bool>(
    (zak, zam): ((V, V), (V, V)),
    (zbk, zbm): ((V, V), (V, V)),
    w: (V, V),
) -> ((V, V), (V, V)) {
    let ea = (zak.0.vadd(zam.0), zak.1.vsub(zam.1));
    let oa = (zak.1.vadd(zam.1), zam.0.vsub(zak.0));
    if !SQR {
        let eb = (zbk.0.vadd(zbm.0), zbk.1.vsub(zbm.1));
        let ob = (zbk.1.vadd(zbm.1), zbm.0.vsub(zbk.0));
        (cmadd(cmul(ea, eb), cmul(oa, ob), w), cmadd(cmul(ea, ob), oa, eb))
    } else {
        let eo = cmul(ea, oa);
        (cmadd(csqr(ea), csqr(oa), w), cadd(eo, eo))
    }
}

// The halves back to `4 Zc` at `k` (`ec + i oc`) and at `m - k` (`conj(ec) + i conj(oc)`).
#[inline(always)]
#[allow(clippy::type_complexity)]
fn mirror_pair<V: Lanes>((ec, oc): ((V, V), (V, V))) -> ((V, V), (V, V)) {
    ((ec.0.vsub(oc.1), ec.1.vadd(oc.0)), (ec.0.vadd(oc.1), oc.0.vsub(ec.1)))
}

// A shifted term's halves (`limb::Spectrum`, shifts of `d = 2 e + ODD` digits and a scale `s = ±2^rho`):
// one digit (`ODD`) maps the halves `(E, O)` at `k` to `(w O, E)`, `w = w_m^k` the pair's root, wrap
// included; `e` digits more twist both by `tau_k = w_m^(e k)` (`TWIST`: `tau`, `s` folded in, one
// `cmul` each), or else `s` scales them (`SCALED`, exact). The mirror slot `m - k` follows by
// `mirror_pair`'s conjugates.
#[inline(always)]
#[allow(clippy::type_complexity)]
pub(crate) fn shift_halves<V: Lanes, const ODD: bool, const SCALED: bool, const TWIST: bool>(
    (ec, oc): ((V, V), (V, V)),
    w: (V, V),
    tau: (V, V),
    s: V,
) -> ((V, V), (V, V)) {
    let (ec, oc) = if ODD { (cmul(oc, w), ec) } else { (ec, oc) };
    if TWIST {
        (cmul(ec, tau), cmul(oc, tau))
    } else if SCALED {
        ((ec.0.vmul(s), ec.1.vmul(s)), (oc.0.vmul(s), oc.1.vmul(s)))
    } else {
        (ec, oc)
    }
}

// A shifted term's self-conjugate endpoints (`recombine_to`'s slots 0 and 1, `w = +1` and `-1`),
// their real halves `(Ec, Oc)` as `(re, im)`: one digit (`ODD`) maps slot 0's to `(Oc, Ec)` and slot
// 1's to `(-Oc, Ec)`; a twist or scale (`SCALE`) multiplies them by `s` and `s1 = (-1)^e s`, powers of
// two. Every op is exact (`bound.rs`, "Limb spectra").
#[inline(always)]
#[allow(clippy::type_complexity)]
pub(crate) fn shift_endpoints<V: Lanes, const ODD: bool, const SCALE: bool>(
    (e0, e1): ((V, V), (V, V)),
    (s, s1): (V, V),
) -> ((V, V), (V, V)) {
    let (e0, e1) = if ODD { ((e0.1, e0.0), (e1.1.vneg(), e1.0)) } else { (e0, e1) };
    if SCALE {
        ((e0.0.vmul(s), e0.1.vmul(s)), (e1.0.vmul(s1), e1.1.vmul(s1)))
    } else {
        (e0, e1)
    }
}

// Stages'-order real-FFT recombination: `za[k], za[m-k]` (+ `zb` if `!SQR`) -> `4 Zc` in `dst`,
// stored (`!ACC`; `dst` may be `za`, in place) or added to `dst` by `cadd` (`ACC`: one rounding a
// component, `bound::LIMB_K_ACC`); shifted as `shift_halves` (`tau_f` the twists from `fwd_off` on, `s`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_range<
    V: Lanes,
    const SQR: bool,
    const TW: bool,
    const ACC: bool,
    const ODD: bool,
    const SCALED: bool,
    const TWIST: bool,
>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    tw: *const Complex,
    fwd_off: usize,
    rev_off: usize,
    tw_off: usize,
    len: usize,
    block_tw: Complex,
    tau_f: *const Complex,
    s: f64,
) {
    debug_assert!(len.is_multiple_of(V::N));
    if !ACC && !ODD && !SCALED && !TWIST && V::recombine_fast::<SQR, TW>(dst, za, zb, tw, (fwd_off, rev_off, tw_off), len, block_tw) {
        return;
    }
    let (za_f, za_r) = (za.add(fwd_off), za.add(rev_off));
    let (zb_f, zb_r) = if SQR { (zb, zb) } else { (zb.add(fwd_off), zb.add(rev_off)) };
    let (dst_f, dst_r) = (dst.add(fwd_off), dst.add(rev_off));
    let tw_p = tw.add(tw_off);
    let bt = (V::splat(block_tw.re), V::splat(block_tw.im));
    let sv = V::splat(s);
    let mut r = 0;
    while r < len {
        let za_pair = (V::load_complex(za_f.add(r)), V::load_complex_rev(za_r.sub(r)));
        let mut w = V::load_complex(tw_p.add(r));
        if TW {
            w = cmul(w, bt);
        }
        let zb_pair = if SQR { za_pair } else { (V::load_complex(zb_f.add(r)), V::load_complex_rev(zb_r.sub(r))) };
        let halves = recombine_halves::<V, SQR>(za_pair, zb_pair, w);
        let (at_k, at_mk) = if ODD || SCALED || TWIST {
            let t = if TWIST { V::load_complex(tau_f.add(r)) } else { bt };
            mirror_pair(shift_halves::<V, ODD, SCALED, TWIST>(halves, w, t, sv))
        } else {
            mirror_pair(halves)
        };
        if ACC {
            let (acc_k, acc_mk) = (V::load_complex(dst_f.add(r)), V::load_complex_rev(dst_r.sub(r)));
            let (sum_k, sum_mk) = (cadd(acc_k, at_k), cadd(acc_mk, at_mk));
            V::store_complex(dst_f.add(r), sum_k.0, sum_k.1);
            V::store_complex_rev(dst_r.sub(r), sum_mk.0, sum_mk.1);
        } else {
            V::store_complex(dst_f.add(r), at_k.0, at_k.1);
            V::store_complex_rev(dst_r.sub(r), at_mk.0, at_mk.1);
        }
        r += V::N;
    }
}

// One range of mirror pairs of `recombine_to`: whole, or (`TWIST`) a run of `tau`'s twists at a time.
// A range lies within one run or is whole runs: block 0's `[2 h, 3 h)` (all powers of two) and the
// residue blocks (whole cores, `run <= core`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_runs<V: Lanes, const SQR: bool, const TW: bool, const ACC: bool, const ODD: bool, const SCALED: bool, const TWIST: bool>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    tp: *const Complex,
    (fwd_off, rev_off, tw_off, len): (usize, usize, usize, usize),
    block_tw: Complex,
    tau: &mut Option<&mut RunTwists>,
    s: f64,
) {
    if !TWIST {
        if len >= V::N {
            recombine_range::<V, SQR, TW, ACC, ODD, SCALED, false>(dst, za, zb, tp, fwd_off, rev_off, tw_off, len, block_tw, core::ptr::null(), s);
        } else {
            recombine_range::<f64, SQR, TW, ACC, ODD, SCALED, false>(dst, za, zb, tp, fwd_off, rev_off, tw_off, len, block_tw, core::ptr::null(), s);
        }
        return;
    }
    let twists = tau.as_deref_mut().expect("a twisted recombination without its twists");
    let piece = len.min(twists.run());
    let mut c = 0;
    while c < len {
        let p = fwd_off + c;
        assert!(p % twists.run() + piece <= twists.run(), "a range across twist runs");
        let t = twists.at::<V>(p);
        if piece >= V::N {
            recombine_range::<V, SQR, TW, ACC, ODD, SCALED, true>(dst, za, zb, tp, p, rev_off - c, tw_off + c, piece, block_tw, t, s);
        } else {
            recombine_range::<f64, SQR, TW, ACC, ODD, SCALED, true>(dst, za, zb, tp, p, rev_off - c, tw_off + c, piece, block_tw, t, s);
        }
        c += piece;
    }
}

// The whole recombination of `m` points of `za` (and `zb`) into `dst`, which may be `za`; shifted as
// `shift_halves` (`TWIST`: `tau`'s twists), where `s1 = (-1)^e s` is the twist at slot 1 (`k = m / 2`),
// exactly.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_to<V: Lanes, const SQR: bool, const ACC: bool, const ODD: bool, const SCALED: bool, const TWIST: bool>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    m: usize,
    rec_tw: &[Complex],
    roots: &[Complex],
    mut tau: Option<&mut RunTwists>,
    (s, s1): (f64, f64),
) {
    debug_assert!(m >= 2 && m.is_multiple_of(2));
    let (part, twos) = size_parts(m).expect("valid packed complex size");
    let odd = FFT_ODD_PARTS[part];
    let core = 1usize << twos;
    let pure_pow2 = odd == 1;
    debug_assert!(roots.len() > (odd - 1) / 2, "recombination of {m} points lent {} block roots", roots.len());

    // Self-conjugate endpoints in block 0: slot 0 (`w = +1`) and slot 1 (`w = -1`). Their halves are
    // real, `(Ec, Oc)` as `(re, im)`: a digit's shift maps slot 0's to `(Oc, Ec)` and slot 1's to
    // `(-Oc, Ec)`, and the twist there is `1` and `(-1)^e`, all exact (`shift_endpoints`).
    let (a0, a1) = (*za, *za.add(1));
    let (b0, b1) = if SQR { (a0, a1) } else { (*zb, *zb.add(1)) };
    let mut e0 = Complex::new(4.0 * (a0.re * b0.re + a0.im * b0.im), 4.0 * (a0.re * b0.im + a0.im * b0.re));
    let mut e1 = Complex::new(4.0 * (a1.re * b1.re - a1.im * b1.im), 4.0 * (a1.re * b1.im + a1.im * b1.re));
    if ODD || SCALED || TWIST {
        let halves = ((e0.re, e0.im), (e1.re, e1.im));
        let (f0, f1) = if SCALED || TWIST {
            shift_endpoints::<f64, ODD, true>(halves, (s, s1))
        } else {
            shift_endpoints::<f64, ODD, false>(halves, (s, s1))
        };
        (e0, e1) = (Complex::new(f0.0, f0.1), Complex::new(f1.0, f1.1));
    }
    if ACC {
        let (d0, d1) = ((*dst).re, (*dst).im);
        let (d2, d3) = ((*dst.add(1)).re, (*dst.add(1)).im);
        let ((s0, s1), (s2, s3)) = (cadd((d0, d1), (e0.re, e0.im)), cadd((d2, d3), (e1.re, e1.im)));
        *dst = Complex::new(s0, s1);
        *dst.add(1) = Complex::new(s2, s3);
    } else {
        *dst = e0;
        *dst.add(1) = e1;
    }

    let tp = rec_tw.as_ptr();
    let mut half = 1;
    while half < core / 2 {
        let (fwd_off, rev_off, tw_off) = (2 * half, 4 * half - 1, if pure_pow2 { half } else { 2 * half });
        recombine_runs::<V, SQR, false, ACC, ODD, SCALED, TWIST>(dst, za, zb, tp, (fwd_off, rev_off, tw_off, half), Complex::ONE, &mut tau, s);
        half *= 2;
    }

    for r in 1..=(odd - 1) / 2 {
        let fwd_off = RESIDUE_BLOCKS[part][r] as usize * core;
        let rev_off = RESIDUE_BLOCKS[part][odd - r] as usize * core + core - 1;
        let bt = roots[r];
        recombine_runs::<V, SQR, true, ACC, ODD, SCALED, TWIST>(dst, za, zb, tp, (fwd_off, rev_off, 0, core), bt, &mut tau, s);
    }
}

#[inline(always)]
unsafe fn recombine_on<V: Lanes, const SQR: bool>(za: &mut [Complex], zb: &[Complex], rec_tw: &[Complex], roots: &[Complex]) {
    debug_assert!(SQR || zb.len() >= za.len());
    let (m, p) = (za.len(), za.as_mut_ptr());
    recombine_to::<V, SQR, false, false, false, false>(p, p, zb.as_ptr(), m, rec_tw, roots, None, (1.0, 1.0));
}

// Out of place into `acc`: stores the recombination when `FRESH`, else adds it to `acc`.
#[inline(always)]
unsafe fn recombine_acc_on<V: Lanes, const SQR: bool, const FRESH: bool>(
    acc: &mut [Complex],
    za: &[Complex],
    zb: &[Complex],
    rec_tw: &[Complex],
    roots: &[Complex],
) {
    recombine_shift_on::<V, SQR, FRESH, false, false, false>(acc, za, zb, rec_tw, roots, None, (1.0, 1.0));
}

// `recombine_acc_on` of a shifted term (`shift_halves`): `tau` the twists of every forward position
// (`TWIST`, built for this `m` and backend), `(s, s1)` the scale and the exact twist at slot 1.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_shift_on<V: Lanes, const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool, const TWIST: bool>(
    acc: &mut [Complex],
    za: &[Complex],
    zb: &[Complex],
    rec_tw: &[Complex],
    roots: &[Complex],
    tau: Option<&mut RunTwists>,
    scales: (f64, f64),
) {
    let m = acc.len();
    assert!(za.len() == m && (SQR || zb.len() == m), "a recombination into {m} points was given {} and {}", za.len(), zb.len());
    assert!(!TWIST || tau.is_some(), "a twisted recombination into {m} points without its twists");
    let dst = acc.as_mut_ptr();
    if FRESH {
        recombine_to::<V, SQR, false, ODD, SCALED, TWIST>(dst, za.as_ptr(), zb.as_ptr(), m, rec_tw, roots, tau, scales);
    } else {
        recombine_to::<V, SQR, true, ODD, SCALED, TWIST>(dst, za.as_ptr(), zb.as_ptr(), m, rec_tw, roots, tau, scales);
    }
}

// `roots`: `w_m^r` for every `r <= (odd - 1) / 2` (`exact_roots`), so block twiddles are read, not computed.
by_arch!(pub(crate) fn recombine<const SQR: bool>(za: &mut [Complex], zb: &[Complex], rec_tw: &[Complex], roots: &[Complex]) => recombine_on);
by_arch!(pub(crate) fn recombine_acc<const SQR: bool, const FRESH: bool>(acc: &mut [Complex], za: &[Complex], zb: &[Complex], rec_tw: &[Complex], roots: &[Complex]) => recombine_acc_on);
by_arch!(
    pub(crate) fn recombine_shift<const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool, const TWIST: bool>(
        acc: &mut [Complex],
        za: &[Complex],
        zb: &[Complex],
        rec_tw: &[Complex],
        roots: &[Complex],
        tau: Option<&mut RunTwists>,
        scales: (f64, f64),
    ) => recombine_shift_on
);

// --- Parallel stages'-order recombination ---

const RECOMBINE_HEAD_MAX: usize = 256;
const MAX_REC_SLICES: usize = 48;

#[derive(Clone, Copy)]
struct RecSlice {
    fwd_off: usize,
    rev_off: usize,
    tw_off: usize,
    len: usize,
    block_tw: Complex,
    odd_block: bool,
}

impl RecSlice {
    const EMPTY: Self = RecSlice { fwd_off: 0, rev_off: 0, tw_off: 0, len: 0, block_tw: Complex::ONE, odd_block: false };
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_runs_cursor<
    V: Lanes,
    const SQR: bool,
    const TW: bool,
    const ACC: bool,
    const ODD: bool,
    const SCALED: bool,
    const TWIST: bool,
>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    tp: *const Complex,
    (fwd_off, rev_off, tw_off, len): (usize, usize, usize, usize),
    block_tw: Complex,
    tau: Option<&RunTwists>,
    cursor: Option<&mut TwistCursor>,
    s: f64,
) {
    if !TWIST {
        if len >= V::N {
            recombine_range::<V, SQR, TW, ACC, ODD, SCALED, false>(dst, za, zb, tp, fwd_off, rev_off, tw_off, len, block_tw, core::ptr::null(), s);
        } else {
            recombine_range::<f64, SQR, TW, ACC, ODD, SCALED, false>(dst, za, zb, tp, fwd_off, rev_off, tw_off, len, block_tw, core::ptr::null(), s);
        }
        return;
    }
    let twists = tau.expect("a twisted recombination without its twists");
    let cursor = cursor.expect("a twisted recombination without its cursor");
    let run = twists.run();
    let mut c = 0;
    while c < len {
        let p = fwd_off + c;
        let piece = (len - c).min(run - (p % run));
        let t = twists.at_with::<V>(cursor, p);
        if piece >= V::N && piece.is_multiple_of(V::N) {
            recombine_range::<V, SQR, TW, ACC, ODD, SCALED, true>(dst, za, zb, tp, p, rev_off - c, tw_off + c, piece, block_tw, t, s);
        } else {
            recombine_range::<f64, SQR, TW, ACC, ODD, SCALED, true>(dst, za, zb, tp, p, rev_off - c, tw_off + c, piece, block_tw, t, s);
        }
        c += piece;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_head_body<
    V: Lanes,
    const SQR: bool,
    const FRESH: bool,
    const ODD: bool,
    const SCALED: bool,
    const TWIST: bool,
>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    rec_tw: *const Complex,
    pure_pow2: bool,
    head_limit: usize,
    tau: Option<&RunTwists>,
    mut cursor: Option<&mut TwistCursor>,
    (s, s1): (f64, f64),
) {
    let (a0, a1) = (*za, *za.add(1));
    let (b0, b1) = if SQR { (a0, a1) } else { (*zb, *zb.add(1)) };
    let mut e0 = Complex::new(4.0 * (a0.re * b0.re + a0.im * b0.im), 4.0 * (a0.re * b0.im + a0.im * b0.re));
    let mut e1 = Complex::new(4.0 * (a1.re * b1.re - a1.im * b1.im), 4.0 * (a1.re * b1.im + a1.im * b1.re));
    if ODD || SCALED || TWIST {
        let halves = ((e0.re, e0.im), (e1.re, e1.im));
        let (f0, f1) = if SCALED || TWIST {
            shift_endpoints::<f64, ODD, true>(halves, (s, s1))
        } else {
            shift_endpoints::<f64, ODD, false>(halves, (s, s1))
        };
        (e0, e1) = (Complex::new(f0.0, f0.1), Complex::new(f1.0, f1.1));
    }
    if !FRESH {
        let (d0, d1) = ((*dst).re, (*dst).im);
        let (d2, d3) = ((*dst.add(1)).re, (*dst.add(1)).im);
        let ((s0, s1), (s2, s3)) = (cadd((d0, d1), (e0.re, e0.im)), cadd((d2, d3), (e1.re, e1.im)));
        *dst = Complex::new(s0, s1);
        *dst.add(1) = Complex::new(s2, s3);
    } else {
        *dst = e0;
        *dst.add(1) = e1;
    }
    let mut half = 1;
    while half < head_limit {
        let (fwd_off, rev_off, tw_off) = (2 * half, 4 * half - 1, if pure_pow2 { half } else { 2 * half });
        if FRESH {
            recombine_runs_cursor::<V, SQR, false, false, ODD, SCALED, TWIST>(
                dst, za, zb, rec_tw, (fwd_off, rev_off, tw_off, half), Complex::ONE, tau, cursor.as_deref_mut(), s,
            );
        } else {
            recombine_runs_cursor::<V, SQR, false, true, ODD, SCALED, TWIST>(
                dst, za, zb, rec_tw, (fwd_off, rev_off, tw_off, half), Complex::ONE, tau, cursor.as_deref_mut(), s,
            );
        }
        half *= 2;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_head_plain_on<V: Lanes, const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    rec_tw: *const Complex,
    pure_pow2: bool,
    head_limit: usize,
    scales: (f64, f64),
) {
    recombine_head_body::<V, SQR, FRESH, ODD, SCALED, false>(dst, za, zb, rec_tw, pure_pow2, head_limit, None, None, scales);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_head_twist_on<V: Lanes, const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    rec_tw: *const Complex,
    pure_pow2: bool,
    head_limit: usize,
    tau: &RunTwists,
    scales: (f64, f64),
) {
    let mut cursor = TwistCursor::new();
    recombine_head_body::<V, SQR, FRESH, ODD, SCALED, true>(dst, za, zb, rec_tw, pure_pow2, head_limit, Some(tau), Some(&mut cursor), scales);
}

by_arch!(
    fn recombine_head_plain<const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
        dst: *mut Complex,
        za: *const Complex,
        zb: *const Complex,
        rec_tw: *const Complex,
        pure_pow2: bool,
        head_limit: usize,
        scales: (f64, f64),
    ) => recombine_head_plain_on
);

by_arch!(
    fn recombine_head_twist<const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
        dst: *mut Complex,
        za: *const Complex,
        zb: *const Complex,
        rec_tw: *const Complex,
        pure_pow2: bool,
        head_limit: usize,
        tau: &RunTwists,
        scales: (f64, f64),
    ) => recombine_head_twist_on
);

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_slices_body<
    V: Lanes,
    const SQR: bool,
    const FRESH: bool,
    const ODD: bool,
    const SCALED: bool,
    const TWIST: bool,
>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    rec_tw: *const Complex,
    slices: &[RecSlice],
    tau: Option<&RunTwists>,
    mut cursor: Option<&mut TwistCursor>,
    s: f64,
) {
    for &sl in slices {
        let args = (sl.fwd_off, sl.rev_off, sl.tw_off, sl.len);
        match (sl.odd_block, FRESH) {
            (false, true) => recombine_runs_cursor::<V, SQR, false, false, ODD, SCALED, TWIST>(
                dst, za, zb, rec_tw, args, sl.block_tw, tau, cursor.as_deref_mut(), s,
            ),
            (false, false) => recombine_runs_cursor::<V, SQR, false, true, ODD, SCALED, TWIST>(
                dst, za, zb, rec_tw, args, sl.block_tw, tau, cursor.as_deref_mut(), s,
            ),
            (true, true) => recombine_runs_cursor::<V, SQR, true, false, ODD, SCALED, TWIST>(
                dst, za, zb, rec_tw, args, sl.block_tw, tau, cursor.as_deref_mut(), s,
            ),
            (true, false) => recombine_runs_cursor::<V, SQR, true, true, ODD, SCALED, TWIST>(
                dst, za, zb, rec_tw, args, sl.block_tw, tau, cursor.as_deref_mut(), s,
            ),
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_slices_plain_on<V: Lanes, const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    rec_tw: *const Complex,
    slices: &[RecSlice],
    s: f64,
) {
    recombine_slices_body::<V, SQR, FRESH, ODD, SCALED, false>(dst, za, zb, rec_tw, slices, None, None, s);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn recombine_slices_twist_on<V: Lanes, const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    rec_tw: *const Complex,
    slices: &[RecSlice],
    tau: &RunTwists,
    s: f64,
) {
    let mut cursor = TwistCursor::new();
    recombine_slices_body::<V, SQR, FRESH, ODD, SCALED, true>(dst, za, zb, rec_tw, slices, Some(tau), Some(&mut cursor), s);
}

by_arch!(
    fn recombine_slices_plain<const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
        dst: *mut Complex,
        za: *const Complex,
        zb: *const Complex,
        rec_tw: *const Complex,
        slices: &[RecSlice],
        s: f64,
    ) => recombine_slices_plain_on
);

by_arch!(
    fn recombine_slices_twist<const SQR: bool, const FRESH: bool, const ODD: bool, const SCALED: bool>(
        dst: *mut Complex,
        za: *const Complex,
        zb: *const Complex,
        rec_tw: *const Complex,
        slices: &[RecSlice],
        tau: &RunTwists,
        s: f64,
    ) => recombine_slices_twist_on
);

#[allow(clippy::too_many_arguments)]
unsafe fn recombine_to_par<
    const SQR: bool,
    const FRESH: bool,
    const ODD: bool,
    const SCALED: bool,
    const TWIST: bool,
>(
    dst: *mut Complex,
    za: *const Complex,
    zb: *const Complex,
    m: usize,
    rec_tw: &[Complex],
    roots: &[Complex],
    tau: Option<&RunTwists>,
    scales: (f64, f64),
    workers: usize,
) {
    debug_assert!(m >= 2 && m.is_multiple_of(2));
    let (part, twos) = size_parts(m).expect("valid packed complex size");
    let odd = FFT_ODD_PARTS[part];
    let core = 1usize << twos;
    let pure_pow2 = odd == 1;
    let head_limit = (core / 2).min(RECOMBINE_HEAD_MAX);

    let mut ranges = [RecSlice::EMPTY; MAX_REC_SLICES];
    let mut n_ranges = 0usize;
    let mut total_slabs = 0usize;
    let mut half = head_limit;
    while half < core / 2 {
        let (fwd_off, rev_off, tw_off) = (2 * half, 4 * half - 1, if pure_pow2 { half } else { 2 * half });
        ranges[n_ranges] = RecSlice { fwd_off, rev_off, tw_off, len: half, block_tw: Complex::ONE, odd_block: false };
        n_ranges += 1;
        total_slabs += half / PAR_SLAB_ALIGN;
        half *= 2;
    }
    for r in 1..=(odd - 1) / 2 {
        let fwd_off = RESIDUE_BLOCKS[part][r] as usize * core;
        let rev_off = RESIDUE_BLOCKS[part][odd - r] as usize * core + core - 1;
        ranges[n_ranges] = RecSlice { fwd_off, rev_off, tw_off: 0, len: core, block_tw: roots[r], odd_block: true };
        n_ranges += 1;
        total_slabs += core / PAR_SLAB_ALIGN;
    }

    // Endpoints `0, 1` and small block-0 halves (`half < 256`) run inline on caller thread.
    let tp = rec_tw.as_ptr();
    if TWIST {
        recombine_head_twist::<SQR, FRESH, ODD, SCALED>(
            dst, za, zb, tp, pure_pow2, head_limit, tau.expect("a twisted recombination without its twists"), scales,
        );
    } else {
        recombine_head_plain::<SQR, FRESH, ODD, SCALED>(dst, za, zb, tp, pure_pow2, head_limit, scales);
    }
    if total_slabs == 0 {
        return;
    }

    let ranges = &ranges[..n_ranges];
    let (dst_p, za_p, zb_p, tw_p) = (SendMutPtr(dst), SendPtr(za), SendPtr(zb), SendPtr(tp));
    let s = scales.0;
    par::for_each_range_grain(total_slabs, workers, 32, |_, lo, hi| {
        let mut local = [RecSlice::EMPTY; MAX_REC_SLICES];
        let mut n_local = 0usize;
        let mut base = 0usize;
        for &rg in ranges {
            let slabs = rg.len / PAR_SLAB_ALIGN;
            let end = base + slabs;
            if end > lo && base < hi {
                let s_lo = lo.saturating_sub(base) * PAR_SLAB_ALIGN;
                let s_hi = (hi.min(end) - base) * PAR_SLAB_ALIGN;
                local[n_local] = RecSlice {
                    fwd_off: rg.fwd_off + s_lo,
                    rev_off: rg.rev_off - s_lo,
                    tw_off: rg.tw_off + s_lo,
                    len: s_hi - s_lo,
                    block_tw: rg.block_tw,
                    odd_block: rg.odd_block,
                };
                n_local += 1;
            }
            base = end;
            if base >= hi {
                break;
            }
        }
        if TWIST {
            recombine_slices_twist::<SQR, FRESH, ODD, SCALED>(
                dst_p.get(),
                za_p.get(),
                zb_p.get(),
                tw_p.get(),
                &local[..n_local],
                tau.expect("a twisted recombination without its twists"),
                s,
            );
        } else {
            recombine_slices_plain::<SQR, FRESH, ODD, SCALED>(
                dst_p.get(),
                za_p.get(),
                zb_p.get(),
                tw_p.get(),
                &local[..n_local],
                s,
            );
        }
    });
}

#[inline(always)]
fn recombine_par_workers(m: usize, tuning: &Tuning, budget: usize) -> usize {
    let workers = par::linear_workers(m, budget, tuning);
    if workers <= 1 {
        return 1;
    }
    let Some((_, twos)) = size_parts(m) else { return 1 };
    let core = 1usize << twos;
    // Require `core >= PAR_SLAB_ALIGN` so every odd block and large block-0 half is slab-aligned.
    if core < PAR_SLAB_ALIGN || (core <= 2 * RECOMBINE_HEAD_MAX && core == m) {
        return 1;
    }
    workers
}

pub(crate) fn recombine_par<const SQR: bool>(
    za: &mut [Complex],
    zb: &[Complex],
    rec_tw: &[Complex],
    roots: &[Complex],
    tuning: &Tuning,
    budget: usize,
) {
    let m = za.len();
    let workers = recombine_par_workers(m, tuning, budget);
    if workers <= 1 {
        return recombine::<SQR>(za, zb, rec_tw, roots);
    }
    debug_assert!(SQR || zb.len() >= m);
    let p = za.as_mut_ptr();
    // SAFETY: disjoint `(fwd, rev)` mirror slabs across workers; `dst == za` is disjoint per pair.
    unsafe { recombine_to_par::<SQR, true, false, false, false>(p, p, zb.as_ptr(), m, rec_tw, roots, None, (1.0, 1.0), workers) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recombine_acc_par<const SQR: bool, const FRESH: bool>(
    acc: &mut [Complex],
    za: &[Complex],
    zb: &[Complex],
    rec_tw: &[Complex],
    roots: &[Complex],
    tuning: &Tuning,
    budget: usize,
) {
    let m = acc.len();
    let workers = recombine_par_workers(m, tuning, budget);
    if workers <= 1 {
        return recombine_acc::<SQR, FRESH>(acc, za, zb, rec_tw, roots);
    }
    assert!(za.len() == m && (SQR || zb.len() == m), "a recombination into {m} points was given {} and {}", za.len(), zb.len());
    // SAFETY: disjoint `(fwd, rev)` mirror slabs across workers.
    unsafe {
        recombine_to_par::<SQR, FRESH, false, false, false>(
            acc.as_mut_ptr(),
            za.as_ptr(),
            zb.as_ptr(),
            m,
            rec_tw,
            roots,
            None,
            (1.0, 1.0),
            workers,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recombine_shift_par<
    const SQR: bool,
    const FRESH: bool,
    const ODD: bool,
    const SCALED: bool,
    const TWIST: bool,
>(
    acc: &mut [Complex],
    za: &[Complex],
    zb: &[Complex],
    rec_tw: &[Complex],
    roots: &[Complex],
    tau: Option<&mut RunTwists>,
    scales: (f64, f64),
    tuning: &Tuning,
    budget: usize,
) {
    let m = acc.len();
    let workers = recombine_par_workers(m, tuning, budget);
    if workers <= 1 {
        return recombine_shift::<SQR, FRESH, ODD, SCALED, TWIST>(acc, za, zb, rec_tw, roots, tau, scales);
    }
    assert!(za.len() == m && (SQR || zb.len() == m), "a recombination into {m} points was given {} and {}", za.len(), zb.len());
    assert!(!TWIST || tau.is_some(), "a twisted recombination into {m} points without its twists");
    // SAFETY: disjoint `(fwd, rev)` mirror slabs across workers; `tau` is shared read-only via `at_with`.
    unsafe {
        recombine_to_par::<SQR, FRESH, ODD, SCALED, TWIST>(
            acc.as_mut_ptr(),
            za.as_ptr(),
            zb.as_ptr(),
            m,
            rec_tw,
            roots,
            tau.as_deref(),
            scales,
            workers,
        );
    }
}

// Diagnostic `ERR == true` path (`dev::product_raw`): exact scale-and-round + carry, tracking max rounding error.
// `proven`: the lengths are guaranteed a priori, so the carries are an exact product's. This path checks
// nothing, so past the guarantee a wrongly rounded coefficient may leave any carry; `max_err` shows it.
fn scale_and_round_accumulate(x: &[Complex], scale: usize, out: &mut [u64], proven: bool) -> (u64, f64) {
    let pow2 = scale.is_power_of_two();
    let (scale_f, inv_f) = (scale as f64, 1.0 / scale as f64);
    let mut max_err = 0.0f64;
    let mut round = |v: f64| -> i64 {
        let s = if pow2 { v * inv_f } else { v / scale_f };
        let r = round_ties_even(s);
        max_err = max_err.max(abs_f64(s - r));
        magic_unbias_i64(r + ROUND_MAGIC)
    };
    let pairs = x.as_chunks::<2>().0;
    assert!(pairs.len() >= out.len());
    let (mut carry, mut top) = (0i64, None);
    for (idx, &[c0, c1]) in pairs.iter().enumerate() {
        let value = limb_value([round(c0.re), round(c0.im), round(c1.re), round(c1.im)]);
        if idx < out.len() {
            out[idx] = carry_limb(value, &mut carry);
        } else if idx == out.len() {
            let w = carry_limb(value, &mut carry);
            debug_assert!(!proven || carry == 0, "product top carry overflow: {carry}");
            top = Some(w);
        }
    }
    let top = top.unwrap_or_else(|| {
        debug_assert!(!proven || carry >= 0, "negative product top carry: {carry}");
        carry as u64
    });
    (top, max_err)
}

// Split `d0 + d1 2^16 + d2 2^32 + d3 2^48` (`|d_k| < 2^50`) into `(lo: u64, hi: i64)` for 1-adc carry.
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
pub(crate) fn carry_limb((lo, hi): (u64, i64), carry: &mut i64) -> u64 {
    let prev = *carry;
    let (out, cf) = lo.carrying_add(prev as u64, false);
    *carry = (hi as u64).carrying_add((prev >> 63) as u64, cf).0 as i64;
    out
}

// One limb's four digits at `coefs[4 idx..]`, scaled by `inv_s` and rounded (`SCALE_DIST`: raises
// `metric` to `max |s - n|`; `SCALE_GUARD`: raises `metric` to `max |raw|`, NaN-propagating).
#[inline(always)]
unsafe fn scaled_limb<const MODE: u8>(coefs: *const f64, idx: usize, inv_s: f64, metric: &mut f64) -> (u64, i64) {
    let p = coefs.add(4 * idx);
    let d = [0, 1, 2, 3].map(|j| {
        let raw = *p.add(j);
        let s = raw * inv_s;
        let n = magic_unbias_i64(s + ROUND_MAGIC);
        if MODE == SCALE_DIST {
            *metric = max_nan(*metric, abs_f64(s - n as f64));
        } else if MODE == SCALE_GUARD {
            *metric = max_nan(*metric, abs_f64(raw));
        }
        n
    });
    limb_value(d)
}

// Single-pass SIMD scale by `inv_s`, magic-bias round, and carry of the `out.len()` limbs at `coefs`
// into `out`, continuing `carry` (`MODE`: `SCALE_PLAIN`, `SCALE_DIST`, or `SCALE_GUARD`).
#[inline(always)]
unsafe fn scale_limbs<V: Lanes, const MODE: u8>(coefs: *const f64, inv_s: f64, out: &mut [u64], carry: &mut i64, metric: &mut f64) {
    let n_out = out.len();
    let whole4 = n_out & !3;
    let done = if whole4 > 0 && V::scale_and_accumulate_4::<MODE>(coefs, out.as_mut_ptr(), whole4, inv_s, carry, metric) {
        whole4
    } else {
        let (inv, magic) = (V::splat(inv_s), V::splat(ROUND_MAGIC));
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
            if MODE == SCALE_DIST {
                for (j, &t) in tmp[..4 * step].iter().enumerate() {
                    let n = magic_unbias_i64(t);
                    *metric = max_nan(*metric, abs_f64(*from.add(j) * inv_s - n as f64));
                }
            } else if MODE == SCALE_GUARD {
                for j in 0..4 * step {
                    *metric = max_nan(*metric, abs_f64(*from.add(j)));
                }
            }
            for (k, limb) in chunk.iter_mut().enumerate() {
                let d = [0, 1, 2, 3].map(|j| magic_unbias_i64(tmp[4 * k + j]));
                *limb = carry_limb(limb_value(d), carry);
            }
        }
        whole
    };
    for (idx, limb) in out.iter_mut().enumerate().skip(done) {
        *limb = carry_limb(scaled_limb::<MODE>(coefs, idx, inv_s, metric), carry);
    }
}

by_arch!(fn scale_limbs_arch<const MODE: u8>(coefs: *const f64, inv_s: f64, out: &mut [u64], carry: &mut i64, metric: &mut f64) => scale_limbs);

// Two-pass parallel `scale_limbs`: Pass 1 scales 8-limb-aligned (64-byte) chunks from `carry = 0`
// via `scale_limbs_arch`; Pass 2 ripples the `W - 1` chunk seam carries serially with early exit
// and merges `metric` via `max_nan`. Bit-identical to serial `scale_limbs` on all inputs.
fn scale_limbs_par<const MODE: u8>(
    coefs: *const f64,
    inv_s: f64,
    out: &mut [u64],
    metric: &mut f64,
    workers: usize,
) -> i64 {
    let n_out = out.len();
    if workers <= 1 || n_out < 16 {
        let mut carry = 0i64;
        scale_limbs_arch::<MODE>(coefs, inv_s, out, &mut carry, metric);
        return carry;
    }
    let groups = n_out / 8;
    let mut results = [(0i64, 0.0f64, 0usize, 0usize); MAX_WORKERS];
    let coefs_p = SendPtr(coefs);
    let out_p = SendMutPtr(out.as_mut_ptr());
    let res_p = SendMutPtr(results.as_mut_ptr());
    let used = par::for_each_range_grain(groups, workers, 64, |wi, lo, hi| {
        let start = lo * 8;
        let end = if hi == groups { n_out } else { hi * 8 };
        let mut c = 0i64;
        let mut m = 0.0f64;
        // SAFETY: `[start..end)` partitions `0..n_out` disjointly across `wi in 0..used`.
        unsafe {
            let chunk = core::slice::from_raw_parts_mut(out_p.get().add(start), end - start);
            scale_limbs_arch::<MODE>(coefs_p.get().add(4 * start), inv_s, chunk, &mut c, &mut m);
            *res_p.get().add(wi) = (c, m, start, end);
        }
    });
    let (mut carry, m0, _, _) = results[0];
    *metric = max_nan(*metric, m0);
    for (idx, &(mut chunk_carry, chunk_metric, start, end)) in results[1..used].iter().enumerate() {
        debug_assert_eq!(start, results[idx].3);
        *metric = max_nan(*metric, chunk_metric);
        let chunk = &mut out[start..end];
        if carry > 0 {
            let (v, mut c) = chunk[0].overflowing_add(carry as u64);
            chunk[0] = v;
            for limb in &mut chunk[1..] {
                if !c {
                    break;
                }
                (*limb, c) = limb.overflowing_add(1);
            }
            if c {
                chunk_carry = chunk_carry.wrapping_add(1);
            }
        } else if carry < 0 {
            let (v, mut b) = chunk[0].overflowing_sub(carry.unsigned_abs());
            chunk[0] = v;
            for limb in &mut chunk[1..] {
                if !b {
                    break;
                }
                (*limb, b) = limb.overflowing_sub(1);
            }
            if b {
                chunk_carry = chunk_carry.wrapping_sub(1);
            }
        }
        carry = chunk_carry;
    }
    carry
}

fn scale_and_accumulate_par<const MODE: u8>(
    x: &[Complex],
    scale: usize,
    out: &mut [u64],
    metric: &mut f64,
    tuning: &Tuning,
    budget: usize,
) -> (u64, i64) {
    let n_out = out.len();
    let workers = par::linear_workers(3 * n_out, budget, tuning);
    if workers <= 1 || n_out < 16 {
        return scale_and_accumulate::<MODE>(x, scale, out, metric);
    }
    let inv_s = 1.0 / scale as f64;
    let coefs = x.as_ptr() as *const f64;
    let total_limbs = x.len() / 2;
    debug_assert!(total_limbs >= n_out);
    let mut carry = scale_limbs_par::<MODE>(coefs, inv_s, out, metric, workers);
    if n_out < total_limbs {
        // SAFETY: `n_out < total_limbs == x.len() / 2`, so `coefs[4 * n_out .. 4 * n_out + 4]` is in bounds.
        let w = carry_limb(unsafe { scaled_limb::<MODE>(coefs, n_out, inv_s, metric) }, &mut carry);
        if MODE == SCALE_PLAIN {
            debug_assert_eq!(carry, 0, "product top carry overflow: {carry}");
        }
        (w, carry)
    } else {
        if MODE == SCALE_PLAIN {
            debug_assert!(carry >= 0, "negative product top carry: {carry}");
        }
        (carry as u64, if carry < 0 { carry } else { 0 })
    }
}

pub(crate) fn scale_and_carry_par<const CHECK: bool>(
    x: &[Complex],
    scale: usize,
    out: &mut [u64],
    dist: &mut f64,
    tuning: &Tuning,
    budget: usize,
) -> i64 {
    assert!(x.len() >= 2 * out.len(), "a band of {} limbs from {} points", out.len(), x.len());
    let n_out = out.len();
    let workers = par::linear_workers(3 * n_out, budget, tuning);
    if workers <= 1 || n_out < 16 {
        return scale_and_carry::<CHECK>(x, scale, out, dist);
    }
    let inv_s = 1.0 / scale as f64;
    let coefs = x.as_ptr() as *const f64;
    if CHECK {
        scale_limbs_par::<SCALE_DIST>(coefs, inv_s, out, dist, workers)
    } else {
        scale_limbs_par::<SCALE_PLAIN>(coefs, inv_s, out, dist, workers)
    }
}

// `Product`'s scale: the limbs into `out`, then its top limb and remaining top carry (`MODE`:
// `SCALE_PLAIN`, `SCALE_DIST`, or `SCALE_GUARD`).
#[inline(always)]
unsafe fn scale_and_accumulate_on<V: Lanes, const MODE: u8>(
    x: &[Complex],
    scale: usize,
    out: &mut [u64],
    metric: &mut f64,
) -> (u64, i64) {
    let inv_s = 1.0 / scale as f64;
    let coefs = x.as_ptr() as *const f64;
    let total_limbs = x.len() / 2;
    let n_out = out.len();
    debug_assert!(total_limbs >= n_out);
    let mut carry = 0i64;
    scale_limbs::<V, MODE>(coefs, inv_s, out, &mut carry, metric);
    // An exact product leaves no carry past its top limb, and none below 0. Only a proven product
    // (`SCALE_PLAIN`) is held to that: `SCALE_DIST` and `SCALE_GUARD` return the remaining carry
    // for their caller to reject instead of panicking.
    if n_out < total_limbs {
        let w = carry_limb(scaled_limb::<MODE>(coefs, n_out, inv_s, metric), &mut carry);
        if MODE == SCALE_PLAIN {
            debug_assert_eq!(carry, 0, "product top carry overflow: {carry}");
        }
        (w, carry)
    } else {
        if MODE == SCALE_PLAIN {
            debug_assert!(carry >= 0, "negative product top carry: {carry}");
        }
        (carry as u64, if carry < 0 { carry } else { 0 })
    }
}

by_arch!(fn scale_and_accumulate<const MODE: u8>(x: &[Complex], scale: usize, out: &mut [u64], metric: &mut f64) -> (u64, i64) => scale_and_accumulate_on);

// A carried band (`limb::SpectrumPlan::invert_carried`): the `out.len()` limbs of `x` (at least
// `2 out.len()` points) scaled by `1 / scale` and carried into `out`; returns the signed carry out of
// the last, `floor(V / B^len)` (`CHECK`: raises `dist` as `scale_limbs`).
#[inline(always)]
unsafe fn scale_and_carry_on<V: Lanes, const CHECK: bool>(x: &[Complex], scale: usize, out: &mut [u64], dist: &mut f64) -> i64 {
    assert!(x.len() >= 2 * out.len(), "a band of {} limbs from {} points", out.len(), x.len());
    let mut carry = 0i64;
    if CHECK {
        scale_limbs::<V, SCALE_DIST>(x.as_ptr() as *const f64, 1.0 / scale as f64, out, &mut carry, dist);
    } else {
        scale_limbs::<V, SCALE_PLAIN>(x.as_ptr() as *const f64, 1.0 / scale as f64, out, &mut carry, dist);
    }
    carry
}

by_arch!(pub(crate) fn scale_and_carry<const CHECK: bool>(x: &[Complex], scale: usize, out: &mut [u64], dist: &mut f64) -> i64 => scale_and_carry_on);

// The value of limb `idx` of `x` (its four digits scaled by `1 / scale` and rounded, `CHECK`: raising
// `dist` as `scale_limbs`), exactly: `|value| < 2^99` while every coefficient is under `2^50`.
pub(crate) fn scaled_value<const CHECK: bool>(x: &[Complex], idx: usize, scale: usize, dist: &mut f64) -> i128 {
    assert!(2 * idx + 2 <= x.len(), "limb {idx} of {} points", x.len());
    // SAFETY: the limb's four digits are the points `2 idx` and `2 idx + 1` of `x`.
    let (lo, hi) = unsafe {
        if CHECK {
            scaled_limb::<SCALE_DIST>(x.as_ptr() as *const f64, idx, 1.0 / scale as f64, dist)
        } else {
            scaled_limb::<SCALE_PLAIN>(x.as_ptr() as *const f64, idx, 1.0 / scale as f64, dist)
        }
    };
    lo as i128 + ((hi as i128) << 64)
}

// The exact sum of squares of `x`'s balanced digits (integers of magnitude at most `2^16`): f64
// sums over blocks of `2^20` digits, where every partial sum is an integer below `2^53` and so
// exact, added in `u128`.
#[inline(always)]
unsafe fn digit_norm_sq_on<V: Lanes>(x: &[f64]) -> u128 {
    let mut total = 0u128;
    let step4 = 4 * V::N;
    for block in x.chunks(1 << 20) {
        let len = block.len();
        let whole4 = len - len % step4;
        let whole = len - len % V::N;
        let p = block.as_ptr();
        let (mut s0, mut s1) = (V::splat(0.0), V::splat(0.0));
        let (mut s2, mut s3) = (V::splat(0.0), V::splat(0.0));
        let mut i = 0;
        while i < whole4 {
            let (a, b) = (V::load(p.add(i)), V::load(p.add(i + V::N)));
            let (c, d) = (V::load(p.add(i + 2 * V::N)), V::load(p.add(i + 3 * V::N)));
            s0 = a.fmadd(a, s0);
            s1 = b.fmadd(b, s1);
            s2 = c.fmadd(c, s2);
            s3 = d.fmadd(d, s3);
            i += step4;
        }
        while i < whole {
            let a = V::load(p.add(i));
            s0 = a.fmadd(a, s0);
            i += V::N;
        }
        let mut lanes = [0.0f64; super::simd::MAX_LANES];
        s0.vadd(s1).vadd(s2.vadd(s3)).store(lanes.as_mut_ptr());
        let sum = lanes[..V::N].iter().sum::<f64>() + block[whole..].iter().map(|v| v * v).sum::<f64>();
        total += sum as u128;
    }
    total
}

by_arch!(fn digit_norm_sq_lanes<>(x: &[f64]) -> u128 => digit_norm_sq_on);

// `||a||_2^2` of an operand of `limbs` limbs decomposed into `z` (its `4 limbs` balanced digits).
#[cfg(any(test, debug_assertions))]
pub(crate) fn digit_norm_sq(z: &[Complex], limbs: usize) -> u128 {
    // SAFETY: `Complex` is `#[repr(C)]` of two `f64`s, and `z` holds at least `2 limbs` points.
    digit_norm_sq_lanes(unsafe { core::slice::from_raw_parts(z.as_ptr() as *const f64, 4 * limbs) })
}

#[inline(always)]
pub(crate) fn trim(mut x: &[u64]) -> &[u64] {
    while let Some((&0, rest)) = x.split_last() {
        x = rest;
    }
    x
}

// Top limb (+ max rounding distance when `ERR`), or `FftError` if certification fails.
// After the trim and an all-zero operand, a cached plan's chunked `mul` runs first: every chunk is
// exact a priori, so it faces no per-call check (`bound.rs`, "Chunked lopsided products"). Only a
// whole product then meets the early norm check (`Unproven` before any transform under `Exact`, or
// proceeding to FFT + range guard + probabilistic prime verification under `Verification::Bits*`).
// So twiddle tables are resolved, and cached ones fetched or built, only for transforms that run.
#[allow(clippy::too_many_arguments)]
fn product_core<const ERR: bool>(
    a: &[u64],
    b: Option<&[u64]>,
    limbs: &mut [u64],
    digits: usize,
    k_sq: u128,
    lent: Option<ProductLent<'_>>,
    chunks: Chunks,
    verification: Verification,
    custom_rng: Option<&mut dyn FnMut() -> u64>,
    scratch: &mut [u64],
    tuning: &Tuning,
) -> Result<(u64, f64), FftError> {
    let orig_lens = (a.len(), b.map_or(a.len(), <[u64]>::len));
    let (a, b) = (trim(a), b.map(trim));
    if a.is_empty() || b.is_some_and(|b| b.is_empty()) {
        limbs.fill(0);
        return Ok((0, 0.0));
    }
    let budget = par::effective_threads(tuning);
    // A cached plan may multiply a lopsided pair in guaranteed chunks (`bound.rs`, "Chunked lopsided
    // products"): exact a priori, so it runs before, and instead of, any per-call check.
    #[cfg(feature = "std")]
    if let (false, None, Some(b)) = (ERR, &lent, b) {
        let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
        let chosen = match chunks {
            Chunks::Whole => None,
            Chunks::Model => chunking(short.len(), long.len(), digits, tuning, budget),
            Chunks::Fixed(chunk_digits, c) => chunk_fits_size(short.len(), c, chunk_digits, digits).then_some((chunk_digits, c)),
        };
        if let Some(chunks) = chosen {
            return Ok((product_chunked(short, long, limbs, chunks, digits, scratch, tuning), 0.0));
        }
    }
    #[cfg(not(feature = "std"))]
    let _ = chunks;
    let m = digits / 2;
    // `Product::run` placed `scratch` on a 64-byte boundary (`place_scratch`), so the points start on a line too.
    debug_assert_eq!(scratch.as_ptr() as usize % ALIGN, 0, "product scratch not on a 64-byte boundary");
    let want_enter = custom_rng.is_none()
        && budget >= 2
        && ((b.is_some() && par::may_pair(m, budget, tuning))
            || par::fft_workers_for(m, budget, tuning, true) >= 2
            || par::linear_workers(3 * limbs.len(), budget, tuning) >= 2);
    let mut run_body = |custom_rng: Option<&mut dyn FnMut() -> u64>| -> Result<(u64, f64), FftError> {
        let (za, zb_buf) = as_complex_mut(&mut scratch[..2 * digits]).split_at_mut(m);
        let guaranteed = norm_within(norm_product(a.len(), b.unwrap_or(a).len()), k_sq, EXACT_NORM_LIMIT);
        // Past the guarantee: both operands decomposed (unpadded) with their exact digit norms.
        let check = if !ERR && !guaranteed {
            let (norm_a, norm_b) = match b {
                Some(b)
                    if par::may_pair(m, budget, tuning)
                        && par::linear_workers(2 * (a.len() + b.len()), budget, tuning) >= 2 =>
                {
                    let (ta, tb) = (budget / 2, budget - budget / 2);
                    par::join(
                        true,
                        || decompose_packed_par::<true>(a, za, 0, tuning, ta),
                        || decompose_packed_par::<true>(b, zb_buf, 0, tuning, tb),
                    )
                }
                Some(b) => {
                    let na = decompose_packed_par::<true>(a, za, 0, tuning, budget);
                    let nb = decompose_packed_par::<true>(b, zb_buf, 0, tuning, budget);
                    (na, nb)
                }
                None => {
                    let na = decompose_packed_par::<true>(a, za, 0, tuning, budget);
                    (na, na)
                }
            };
            let bound = operand_bound(m, norm_a, norm_b);
            if bound >= 1.0 {
                if verification == Verification::Exact {
                    return Err(FftError::Unproven { len_a: orig_lens.0, len_b: orig_lens.1 });
                }
                CheckPlan::Probabilistic
            } else {
                CheckPlan::Formal(bound)
            }
        } else {
            CheckPlan::None
        };
        let ops = Operands { a, b, orig_lens, check, guaranteed, verification };
        match lent {
            Some(lent) => product_transform::<ERR>(ops, limbs, za, zb_buf, &lent.complex, lent.recombine, custom_rng, tuning),
            #[cfg(feature = "std")]
            None => {
                let (tw, rec) = super::twiddles::dyn_product_tables(m);
                product_transform::<ERR>(ops, limbs, za, zb_buf, &tw, rec, custom_rng, tuning)
            }
            #[cfg(not(feature = "std"))]
            None => unreachable!("a plan without lent tables in a build without `std`"),
        }
    };
    if want_enter {
        par::enter(true, || run_body(None))
    } else {
        run_body(custom_rng)
    }
}

// The chunks `product_core` multiplies `short <= long` trimmed limbs in on a cached plan of `digits`:
// `(chunk_digits, c)`, or `None` for the whole product (`bound::may_chunk` and `search_chunk_plan_par`;
// in tests, `chunk_mode`).
#[cfg(feature = "std")]
#[inline(always)]
fn chunking(short: usize, long: usize, digits: usize, tuning: &Tuning, budget: usize) -> Option<(usize, usize)> {
    #[cfg(test)]
    match CHUNK_MODE.with(|m| m.get()) {
        ChunkMode::Model => {}
        ChunkMode::Whole => return None,
        ChunkMode::Limbs(c) => {
            let c = c.clamp(1, long);
            let (chunk_digits, k_sq) = find_product_plan_for(short + c, norm_product(short, c))?;
            let fits = chunk_scratch_words(chunk_digits, short) <= 2 * digits;
            let chunked = fits && norm_within(norm_product(short, c), k_sq, EXACT_NORM_LIMIT);
            return chunked.then_some((chunk_digits, c));
        }
    }
    let costs = product_costs();
    if !may_chunk(short, long, costs) {
        return None;
    }
    // A search takes 15-130 ns on the M1 (under load; `bound::search_chunk_plan`), a few percent of
    // the smallest products it may chunk, so each thread keeps its last answer: a caller repeating a
    // shape searches once.
    let pool = if budget <= 1 { 1 } else { par::pool_threads() };
    let key = ChunkKey {
        short,
        long,
        digits,
        budget,
        pool,
        par_pair_from: tuning.par_pair_from,
        par_chunk_from: tuning.par_chunk_from,
        par_fft_from: tuning.par_fft_from,
        par_fft_grain: tuning.par_fft_grain,
    };
    LAST_CHUNKING.with(|last| match last.get() {
        (seen, found) if seen == key => found,
        _ => {
            let found = search_chunk_plan_par(short, long, digits, costs, tuning, budget);
            last.set((key, found));
            found
        }
    })
}

// The last shape and threading parameters `chunking` searched on this thread, and its answer
// (tests that force another cost table clear it via `forget_chunking`).
#[cfg(feature = "std")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct ChunkKey {
    short: usize,
    long: usize,
    digits: usize,
    budget: usize,
    pool: usize,
    par_pair_from: Option<usize>,
    par_chunk_from: Option<usize>,
    par_fft_from: Option<usize>,
    par_fft_grain: usize,
}

#[cfg(feature = "std")]
impl ChunkKey {
    const EMPTY: Self = ChunkKey {
        short: 0,
        long: 0,
        digits: 0,
        budget: 0,
        pool: 0,
        par_pair_from: None,
        par_chunk_from: None,
        par_fft_from: None,
        par_fft_grain: 0,
    };
}

#[cfg(feature = "std")]
type ChunkMemo = (ChunkKey, Option<(usize, usize)>);

#[cfg(feature = "std")]
std::thread_local! {
    static LAST_CHUNKING: core::cell::Cell<ChunkMemo> = const { core::cell::Cell::new((ChunkKey::EMPTY, None)) };
}

// Test-only choice of `chunking` on this thread, like `pairs_mode`.
#[cfg(all(test, feature = "std"))]
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum ChunkMode {
    // As in production: the cost model.
    Model,
    // Never chunked.
    Whole,
    // Chunks of this many limbs (at least 1, at most the long operand) on the least size holding
    // them, wherever that guarantees them and fits the scratch; else the whole product.
    Limbs(usize),
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static CHUNK_MODE: core::cell::Cell<ChunkMode> = const { core::cell::Cell::new(ChunkMode::Model) };
    // The chunked products run on this thread.
    pub(crate) static CHUNKED_RUNS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn chunk_mode(mode: ChunkMode) {
    CHUNK_MODE.with(|m| m.set(mode));
}

// Test-only: forget this thread's last `chunking` answer (its cost table changed).
#[cfg(all(test, feature = "std"))]
pub(crate) fn forget_chunking() {
    LAST_CHUNKING.with(|last| last.set((ChunkKey::EMPTY, None)));
}

#[cfg(feature = "std")]
#[inline(always)]
fn save_split(limbs_i: &[u64], tail_i: &[u64], local_at: usize, overlap: usize, save: &mut [u64]) {
    if overlap == 0 {
        return;
    }
    let band_len = limbs_i.len();
    let lo_start = local_at.min(band_len);
    let lo_end = (local_at + overlap).min(band_len);
    let lo_n = lo_end - lo_start;
    save[..lo_n].copy_from_slice(&limbs_i[lo_start..lo_end]);
    let hi_n = overlap - lo_n;
    if hi_n > 0 {
        let hi_start = local_at.saturating_sub(band_len);
        save[lo_n..overlap].copy_from_slice(&tail_i[hi_start..hi_start + hi_n]);
    }
}

#[cfg(feature = "std")]
#[inline(always)]
fn add_overlap_split(dst_lo: &mut [u64], dst_hi: &mut [u64], saved: &[u64]) -> u64 {
    let n_lo = dst_lo.len().min(saved.len());
    let (s_lo, s_hi) = saved.split_at(n_lo);
    let mut carry = false;
    for (d, &v) in dst_lo[..n_lo].iter_mut().zip(s_lo) {
        (*d, carry) = d.carrying_add(v, carry);
    }
    for d in &mut dst_lo[n_lo..] {
        if !carry {
            break;
        }
        (*d, carry) = d.overflowing_add(1);
    }
    for (d, &v) in dst_hi[..s_hi.len()].iter_mut().zip(s_hi) {
        (*d, carry) = d.carrying_add(v, carry);
    }
    for d in &mut dst_hi[s_hi.len()..] {
        if !carry {
            break;
        }
        (*d, carry) = d.overflowing_add(1);
    }
    u64::from(carry)
}

// `limbs = short * long` (`short <= long`, both trimmed and nonempty) in chunks of `c` limbs of
// `long` on cached tables of `chunk_digits` (`chunking`); returns the top limb as `product_core`
// does. Each chunk runs `product_transform`'s ops on the pair `(chunk, short)`, which `chunking`
// guarantees on that size (the short forward is reused, bit for bit), so every chunk's limbs are
// exact and the overlap-add exact (`bound.rs`, "Chunked lopsided products"). `scratch`, placed for
// the plan's own size (`Product::place_scratch`), holds the short operand's spectrum, the chunk's
// (from a 64-byte boundary) and the overlap saved from `limbs` (`chunk_scratch_words`, within the
// `2 digits` words the placement leaves). When multithreading is active and multiple worker slots
// fit in `scratch` (`chunk_par_capacity`), chunks partition into `W` contiguous bands with
// back-to-back `zc_i` spectra preserving `DATA_SKEW` mod 4096 and per-band `tail_i[..s]` stitched
// serially across the `W - 1` seams — zero heap allocations and bit-identical output.
#[cfg(feature = "std")]
fn product_chunked(
    short: &[u64],
    long: &[u64],
    limbs: &mut [u64],
    (chunk_digits, c): (usize, usize),
    digits: usize,
    scratch: &mut [u64],
    tuning: &Tuning,
) -> u64 {
    #[cfg(test)]
    CHUNKED_RUNS.with(|r| r.set(r.get() + 1));
    let (s, mc) = (short.len(), chunk_digits / 2);
    let total = s + long.len();
    debug_assert!(c >= 1 && 4 * (s + c) <= chunk_digits && limbs.len() + 1 >= total);
    let budget = par::effective_threads(tuning);
    let z_stride = chunk_digits.next_multiple_of(8);
    let s_stride = s.next_multiple_of(8);
    let (zs_words, rest) = scratch.split_at_mut(z_stride);
    let zs = as_complex_mut(&mut zs_words[..chunk_digits]);
    debug_assert_eq!(zs.as_ptr() as usize % ALIGN, 0, "the short spectrum not on a 64-byte boundary");
    let (tw, rec) = super::twiddles::dyn_product_tables(mc);
    let packed = Packed::new(mc, &tw);
    let roots = exact_roots(&tw, mc);
    let n_out = limbs.len();
    let num_chunks = long.len().div_ceil(c);
    let w_fit = chunk_par_capacity(chunk_digits, s, digits);
    let want_par = par::may_chunk_par(num_chunks, mc, digits / 2, w_fit, budget, tuning);
    if !want_par {
        forward_packed_par(&packed, short, zs, false, tuning, budget);
        let zs: &[Complex] = zs;
        let (zc, rest) = rest.split_at_mut(chunk_digits);
        let save = &mut rest[..s];
        let zc = as_complex_mut(zc);
        debug_assert_eq!(zc.as_ptr() as usize % ALIGN, 0, "a chunk's spectrum not on a 64-byte boundary");
        let mut top = 0;
        let mut at = 0;
        while at < long.len() {
            let len = c.min(long.len() - at);
            let (end, overlap) = (at + s + len, if at == 0 { 0 } else { s });
            save[..overlap].copy_from_slice(&limbs[at..at + overlap]);
            let dst = &mut limbs[at..end.min(n_out)];
            let chunk = trim(&long[at..at + len]);
            let next = if chunk.is_empty() {
                dst.fill(0);
                0
            } else {
                forward_packed_par(&packed, chunk, zc, false, tuning, budget);
                recombine_par::<false>(zc, zs, rec, &roots, tuning, budget);
                packed.backward_par(zc, tuning, budget);
                scale_and_accumulate_par::<SCALE_PLAIN>(zc, 4 * mc, dst, &mut 0.0, tuning, budget).0
            };
            let carry = add_overlap(dst, &save[..overlap]);
            if end > n_out {
                top = next + carry;
            } else {
                debug_assert!(next == 0 && carry == 0, "a chunk's product past its limbs");
            }
            at += len;
        }
        limbs[total.min(n_out)..].fill(0);
        return top;
    }

    let w = budget.min(num_chunks).min(w_fit).clamp(2, MAX_WORKERS);
    let inner_budget = (budget / w).max(1);
    let mut band_k = [0usize; MAX_WORKERS + 1];
    let mut band_at = [0usize; MAX_WORKERS + 1];
    let mut max_band_chunks = 0usize;
    for i in 0..=w {
        band_k[i] = (num_chunks * i) / w;
        band_at[i] = (band_k[i] * c).min(long.len());
        if i > 0 {
            max_band_chunks = max_band_chunks.max(band_k[i] - band_k[i - 1]);
        }
    }
    let (zc_all, aux_all) = rest.split_at_mut(w * z_stride);
    let aux_slice = &mut aux_all[..w * 2 * s_stride];
    let (limbs_p, zc_p, aux_p) = (SendMutPtr(limbs.as_mut_ptr()), SendMutPtr(zc_all.as_mut_ptr()), SendMutPtr(aux_slice.as_mut_ptr()));
    let inv_s = 1.0 / (4 * mc) as f64;
    // Enter the rayon pool once for both `forward(short)` and the parallel chunk bands. When
    // `num_chunks` leaves wave-quantization slack (`!num_chunks.is_multiple_of(w)`) and `mc >= 2048`,
    // Wave 0 overlaps `forward(short)` on worker 0 with pre-transforming the first chunk of each
    // longest band into its own `zc_i`, hiding `forward(short)` behind the wave imbalance. When
    // `num_chunks` divides evenly across `w` and `mc >= 4096`, `forward(short)` parallelizes
    // internally across the already-warm pool using a lower in-pool threshold.
    let overlap_short = !num_chunks.is_multiple_of(w) && mc >= 2048;
    let in_pool_grain = if par::pool_threads() > 8 { 2048 } else { 1024 };
    let make_short_tuning = |inner: usize| {
        let mut t = *tuning;
        if inner >= 2 && tuning.par_fft_from.is_some() && mc >= 4096 {
            t.par_fft_from = Some(4096);
            t.par_fft_grain = in_pool_grain.min(tuning.par_fft_grain);
        }
        t
    };
    let mut top = par::enter(true, || {
        if overlap_short {
            let mut long_bands = [0usize; MAX_WORKERS];
            let mut n_long = 0usize;
            for b_idx in 0..w {
                if band_k[b_idx + 1] - band_k[b_idx] == max_band_chunks {
                    long_bands[n_long] = b_idx;
                    n_long += 1;
                }
            }
            debug_assert!(n_long > 0 && n_long < w);
            let tasks = 1 + n_long;
            let short_inner = (budget / tasks).max(1);
            let short_tuning = make_short_tuning(short_inner);
            let zs_p = SendMutPtr(zs.as_mut_ptr());
            par::for_each_range(tasks, tasks, |_, lo, hi| {
                for t_idx in lo..hi {
                    if t_idx == 0 {
                        // SAFETY: task 0 is the sole writer of `zs[..mc]` during Wave 0.
                        let zs_mut = unsafe { core::slice::from_raw_parts_mut(zs_p.get(), mc) };
                        forward_packed_par(&packed, short, zs_mut, false, &short_tuning, short_inner);
                    } else {
                        let b_idx = long_bands[t_idx - 1];
                        let at = band_k[b_idx] * c;
                        let len = c.min(long.len() - at);
                        let chunk = trim(&long[at..at + len]);
                        if !chunk.is_empty() {
                            // SAFETY: each `b_idx` is distinct across `t_idx in 1..=n_long`, owning `zc_i`.
                            let zc_i = unsafe {
                                as_complex_mut(core::slice::from_raw_parts_mut(zc_p.get().add(b_idx * z_stride), chunk_digits))
                            };
                            forward_packed_par(&packed, chunk, zc_i, false, &short_tuning, short_inner);
                        }
                    }
                }
            });
        } else {
            let short_tuning = make_short_tuning(budget);
            forward_packed_par(&packed, short, zs, false, &short_tuning, budget);
        }
        let zs: &[Complex] = zs;
        let transform_chunk = |chunk: &[u64], zc_i: &mut [Complex], pretransformed: bool| {
            if !pretransformed {
                forward_packed_par(&packed, chunk, zc_i, false, tuning, inner_budget);
            }
            recombine_par::<false>(zc_i, zs, rec, &roots, tuning, inner_budget);
            packed.backward_par(zc_i, tuning, inner_budget);
        };
        par::reduce_range(
            w,
            w,
            |lo, hi| {
                let mut band_top = 0u64;
                for b_idx in lo..hi {
                    // SAFETY: each `b_idx in 0..w` owns disjoint `zc_i`, `save_i`, `tail_i`, and `limbs_i`.
                    let (zc_i, save_i, tail_i) = unsafe {
                        let zc_w = core::slice::from_raw_parts_mut(zc_p.get().add(b_idx * z_stride), chunk_digits);
                        let save_w = core::slice::from_raw_parts_mut(aux_p.get().add(2 * b_idx * s_stride), s);
                        let tail_w = core::slice::from_raw_parts_mut(aux_p.get().add((2 * b_idx + 1) * s_stride), s);
                        (as_complex_mut(zc_w), save_w, tail_w)
                    };
                    debug_assert_eq!(zc_i.as_ptr() as usize % ALIGN, 0, "a worker chunk's spectrum not on a 64-byte boundary");
                    let (k_start, k_end) = (band_k[b_idx], band_k[b_idx + 1]);
                    let pretransformed_first = overlap_short && (k_end - k_start == max_band_chunks);
                    let base_at = band_at[b_idx];
                    if b_idx + 1 < w {
                        let band_len = band_at[b_idx + 1] - base_at;
                        // SAFETY: `[base_at..band_at[b_idx + 1])` is disjoint across bands `0..w`.
                        let limbs_i = unsafe { core::slice::from_raw_parts_mut(limbs_p.get().add(base_at), band_len) };
                        for k in k_start..k_end {
                            let at = k * c;
                            let local_at = at - base_at;
                            let len = c.min(long.len() - at);
                            let overlap = if k == k_start { 0 } else { s };
                            let local_end = local_at + s + len;
                            let chunk = trim(&long[at..at + len]);
                            let pre = pretransformed_first && k == k_start;
                            if local_end <= band_len {
                                save_i[..overlap].copy_from_slice(&limbs_i[local_at..local_at + overlap]);
                                let dst = &mut limbs_i[local_at..local_end];
                                let next = if chunk.is_empty() {
                                    dst.fill(0);
                                    0
                                } else {
                                    transform_chunk(chunk, zc_i, pre);
                                    scale_and_accumulate_par::<SCALE_PLAIN>(zc_i, 4 * mc, dst, &mut 0.0, tuning, inner_budget).0
                                };
                                let carry = add_overlap(dst, &save_i[..overlap]);
                                debug_assert!(next == 0 && carry == 0, "a band chunk's product past its limbs");
                            } else {
                                save_split(limbs_i, tail_i, local_at, overlap, save_i);
                                let dst_lo = &mut limbs_i[local_at.min(band_len)..band_len];
                                let dst_hi = &mut tail_i[local_at.saturating_sub(band_len)..local_end - band_len];
                                if chunk.is_empty() {
                                    dst_lo.fill(0);
                                    dst_hi.fill(0);
                                } else {
                                    transform_chunk(chunk, zc_i, pre);
                                    let coefs = zc_i.as_ptr() as *const f64;
                                    let mut carry = 0i64;
                                    let mut dummy = 0.0;
                                    scale_limbs_arch::<SCALE_PLAIN>(coefs, inv_s, dst_lo, &mut carry, &mut dummy);
                                    // SAFETY: `dst_lo.len() + dst_hi.len() == s + len <= mc / 2`, so `coefs + 4 * dst_lo.len()` is in bounds.
                                    scale_limbs_arch::<SCALE_PLAIN>(
                                        unsafe { coefs.add(4 * dst_lo.len()) },
                                        inv_s,
                                        dst_hi,
                                        &mut carry,
                                        &mut dummy,
                                    );
                                    debug_assert_eq!(carry, 0, "band straddling chunk carry overflow: {carry}");
                                }
                                let carry = add_overlap_split(dst_lo, dst_hi, &save_i[..overlap]);
                                debug_assert_eq!(carry, 0, "band straddling chunk overlap carry: {carry}");
                            }
                        }
                    } else {
                        // Final band `w - 1`: owns `[base_at..n_out]` and computes `top`.
                        // SAFETY: `[base_at..n_out)` is disjoint from all earlier bands `[0..base_at)`.
                        let limbs_last = unsafe { core::slice::from_raw_parts_mut(limbs_p.get().add(base_at), n_out - base_at) };
                        let last_len = limbs_last.len();
                        for k in k_start..k_end {
                            let at = k * c;
                            let local_at = at - base_at;
                            let len = c.min(long.len() - at);
                            let (local_end, overlap) = (local_at + s + len, if k == k_start { 0 } else { s });
                            save_i[..overlap].copy_from_slice(&limbs_last[local_at..local_at + overlap]);
                            let dst = &mut limbs_last[local_at..local_end.min(last_len)];
                            let chunk = trim(&long[at..at + len]);
                            let next = if chunk.is_empty() {
                                dst.fill(0);
                                0
                            } else {
                                transform_chunk(chunk, zc_i, pretransformed_first && k == k_start);
                                scale_and_accumulate_par::<SCALE_PLAIN>(zc_i, 4 * mc, dst, &mut 0.0, tuning, inner_budget).0
                            };
                            let carry = add_overlap(dst, &save_i[..overlap]);
                            if local_end > last_len {
                                band_top = next + carry;
                            } else {
                                debug_assert!(next == 0 && carry == 0, "final band chunk's product past its limbs");
                            }
                        }
                        limbs_last[(total - base_at).min(last_len)..].fill(0);
                    }
                }
                band_top
            },
            |_, r| r,
        )
    });
    // Serial seam stitch across the `w - 1` band boundaries.
    for i in 0..w - 1 {
        let tail_i = &aux_slice[(2 * i + 1) * s_stride..(2 * i + 1) * s_stride + s];
        top += add_overlap(&mut limbs[band_at[i + 1]..], tail_i);
    }
    top
}

// `dst += saved` (`saved` at most `dst`'s length), returning the carry out of `dst`'s top.
#[cfg(feature = "std")]
#[inline(always)]
fn add_overlap(dst: &mut [u64], saved: &[u64]) -> u64 {
    let (low, high) = dst.split_at_mut(saved.len());
    let mut carry = false;
    for (d, &v) in low.iter_mut().zip(saved) {
        (*d, carry) = d.carrying_add(v, carry);
    }
    for d in high {
        if !carry {
            break;
        }
        (*d, carry) = d.overflowing_add(1);
    }
    u64::from(carry)
}

// What `product_core` learned about the operands before the transforms.
#[derive(Clone, Copy)]
enum CheckPlan {
    // Guaranteed a priori, or `ERR` diagnostic path (operands not decomposed yet).
    None,
    // Past guarantee; operands decomposed (unpadded); formal bound `B < 1.0`.
    Formal(f64),
    // Past guarantee; operands decomposed (unpadded); formal bound `B >= 1.0`, probabilistic
    // verification enabled (`verification != Verification::Exact`).
    Probabilistic,
}

// Trimmed non-empty operands and what `product_core` learned of them before any transform.
struct Operands<'a> {
    a: &'a [u64],
    b: Option<&'a [u64]>,
    orig_lens: (usize, usize),
    check: CheckPlan,
    // The lengths are guaranteed a priori.
    guaranteed: bool,
    verification: Verification,
}

// Test-only fault-injection hook: corrupts one candidate limb (`idx == limbs.len()` targets `top`)
// immediately before probabilistic verification to exercise rejection and `out[least..]` safety.
#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static FAULT_XOR: core::cell::Cell<Option<(usize, u64)>> = const { core::cell::Cell::new(None) };
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn inject_fault(fault: Option<(usize, u64)>) {
    FAULT_XOR.with(|f| f.set(fault));
}

#[cfg(all(test, feature = "std"))]
fn apply_fault(limbs: &mut [u64], mut top: u64) -> u64 {
    if let Some((idx, mask)) = FAULT_XOR.with(|f| f.get()) {
        if idx < limbs.len() {
            limbs[idx] ^= mask;
        } else if idx == limbs.len() {
            top ^= mask;
        }
    }
    top
}

// A packed transform of `m` points on tables `tw`: its stage tables (unless `m` is a power of two)
// and zero-padding cutoff, shared by the forwards and the backward that run over it.
pub(crate) struct Packed<'a, T: FftTwiddles> {
    tw: &'a T,
    tables: Option<StageTables<'a>>,
    cutoff: usize,
}

impl<'a, T: FftTwiddles> Packed<'a, T> {
    #[inline(always)]
    pub(crate) fn new(m: usize, tw: &'a T) -> Self {
        let tables = (!m.is_power_of_two()).then(|| StageTables::of(m, tw));
        let cutoff = tables.as_ref().map_or_else(|| pow2_zp_cutoff(m), StageTables::zp_cutoff);
        Packed { tw, tables, cutoff }
    }

    // The backward transform of `z` (stages' order in, natural order out, unscaled), in place.
    #[inline(always)]
    pub(crate) fn backward(&self, z: &mut [Complex], tuning: &Tuning) {
        match &self.tables {
            None => super::transform::core_2::<FftBackward>(z, self.tw.top_rad2(), self.tw.core_even(), tuning, false),
            Some(tables) => transform_with_tables::<FftBackward>(z, tables, tuning, false),
        }
    }

    // Parallel-capable backward transform under thread `budget`.
    #[inline(always)]
    pub(crate) fn backward_par(&self, z: &mut [Complex], tuning: &Tuning, budget: usize) {
        if budget <= 1 {
            return self.backward(z, tuning);
        }
        match &self.tables {
            None => core_2_par::<FftBackward>(z, self.tw.top_rad2(), self.tw.core_even(), tuning, false, budget),
            Some(tables) => transform_with_tables_par::<FftBackward>(z, tables, tuning, false, budget),
        }
    }
}

// The forward half of a product, for one trimmed nonempty operand `x`: its balanced digits in `z`
// (decomposed here, or already, unpadded, when `decomposed`), zero-filled as far as the transform
// reads, and transformed in place into stages' order.
#[inline(always)]
pub(crate) fn forward_packed<T: FftTwiddles>(p: &Packed<'_, T>, x: &[u64], z: &mut [Complex], decomposed: bool, tuning: &Tuning) {
    let zp = 2 * x.len() <= p.cutoff;
    let fill = if zp { p.cutoff } else { z.len() };
    if decomposed {
        z[2 * x.len()..fill].fill(Complex::ZERO);
    } else {
        decompose_packed::<false>(x, z, fill);
    }
    match &p.tables {
        None => super::transform::core_2::<FftForward>(z, p.tw.top_rad2(), p.tw.core_even(), tuning, zp),
        Some(tables) => transform_with_tables::<FftForward>(z, tables, tuning, zp),
    }
}

// Parallel-capable `forward_packed` under thread `budget`.
#[inline(always)]
pub(crate) fn forward_packed_par<T: FftTwiddles>(
    p: &Packed<'_, T>,
    x: &[u64],
    z: &mut [Complex],
    decomposed: bool,
    tuning: &Tuning,
    budget: usize,
) {
    if budget <= 1 {
        return forward_packed(p, x, z, decomposed, tuning);
    }
    let zp = 2 * x.len() <= p.cutoff;
    let fill = if zp { p.cutoff } else { z.len() };
    if decomposed {
        zero_complex_par(&mut z[2 * x.len()..fill], tuning, budget);
    } else {
        decompose_packed_par::<false>(x, z, fill, tuning, budget);
    }
    match &p.tables {
        None => core_2_par::<FftForward>(z, p.tw.top_rad2(), p.tw.core_even(), tuning, zp, budget),
        Some(tables) => transform_with_tables_par::<FftForward>(z, tables, tuning, zp, budget),
    }
}

// The transforms, recombination, scale and optional probabilistic verification of a product.
#[allow(clippy::too_many_arguments)]
fn product_transform<const ERR: bool>(
    Operands { a, b, orig_lens, check, guaranteed, verification }: Operands<'_>,
    limbs: &mut [u64],
    za: &mut [Complex],
    zb_buf: &mut [Complex],
    tw: &impl FftTwiddles,
    rec_tw: &[Complex],
    custom_rng: Option<&mut dyn FnMut() -> u64>,
    tuning: &Tuning,
) -> Result<(u64, f64), FftError> {
    let m = za.len();
    let budget = par::effective_threads(tuning);
    // When only 2-way forward pairing (`may_pair`) is active below `par_fft_from`, cap linear
    // passes to the 2 threads already warmed by the pair instead of waking extra sleeping workers.
    let linear_budget = if par::fft_workers_for(m, budget, tuning, true) >= 2 { budget } else { budget.min(2) };
    let packed = Packed::new(m, tw);
    let decomposed = !matches!(check, CheckPlan::None);
    let roots = exact_roots(tw, m);
    match b {
        Some(b) => {
            if par::may_pair(m, budget, tuning) {
                let (ta, tb) = (budget / 2, budget - budget / 2);
                par::join(
                    true,
                    || forward_packed_par(&packed, a, za, decomposed, tuning, ta),
                    || forward_packed_par(&packed, b, zb_buf, decomposed, tuning, tb),
                );
            } else {
                forward_packed_par(&packed, a, za, decomposed, tuning, budget);
                forward_packed_par(&packed, b, zb_buf, decomposed, tuning, budget);
            }
            recombine_par::<false>(za, zb_buf, rec_tw, &roots, tuning, linear_budget);
        }
        None => {
            forward_packed_par(&packed, a, za, decomposed, tuning, budget);
            recombine_par::<true>(za, &[], rec_tw, &roots, tuning, linear_budget);
        }
    }
    packed.backward_par(za, tuning, budget);
    let scale = 4 * m;
    if ERR {
        return Ok(scale_and_round_accumulate(za, scale, limbs, guaranteed));
    }
    match check {
        CheckPlan::None => {
            let (top, _) = scale_and_accumulate_par::<SCALE_PLAIN>(za, scale, limbs, &mut 0.0, tuning, linear_budget);
            Ok((top, 0.0))
        }
        CheckPlan::Formal(bound) if bound < 0.5 => {
            let (top, _) = scale_and_accumulate_par::<SCALE_PLAIN>(za, scale, limbs, &mut 0.0, tuning, linear_budget);
            Ok((top, 0.0))
        }
        CheckPlan::Formal(bound) => {
            let mut dist = 0.0;
            let (top, top_carry) = scale_and_accumulate_par::<SCALE_DIST>(za, scale, limbs, &mut dist, tuning, linear_budget);
            if bound + dist < 1.0 {
                return Ok((top, 0.0));
            }
            if verification == Verification::Exact {
                return Err(FftError::Unproven { len_a: orig_lens.0, len_b: orig_lens.1 });
            }
            if !dist.is_finite() || top_carry != 0 {
                return Err(FftError::VerificationFailed { len_a: orig_lens.0, len_b: orig_lens.1 });
            }
            #[cfg(all(test, feature = "std"))]
            let top = apply_fault(limbs, top);
            if verify_product(a, b, limbs, top, orig_lens, verification, custom_rng, tuning) {
                Ok((top, 0.0))
            } else {
                Err(FftError::VerificationFailed { len_a: orig_lens.0, len_b: orig_lens.1 })
            }
        }
        CheckPlan::Probabilistic => {
            let mut max_raw = 0.0;
            let (top, top_carry) = scale_and_accumulate_par::<SCALE_GUARD>(za, scale, limbs, &mut max_raw, tuning, linear_budget);
            let scaled_max = max_raw * (1.0 / scale as f64);
            if !scaled_max.is_finite() || scaled_max >= MAX_SAFE_COEF || top_carry != 0 {
                return Err(FftError::VerificationFailed { len_a: orig_lens.0, len_b: orig_lens.1 });
            }
            #[cfg(all(test, feature = "std"))]
            let top = apply_fault(limbs, top);
            if verify_product(a, b, limbs, top, orig_lens, verification, custom_rng, tuning) {
                Ok((top, 0.0))
            } else {
                Err(FftError::VerificationFailed { len_a: orig_lens.0, len_b: orig_lens.1 })
            }
        }
    }
}

// --- Public Level 1 API: `Product<'t>` ---

/// A product of two big integers, `a * b`, via balanced 16-bit floating-point FFTs: limbs in,
/// carried product limbs out.
///
/// Mirrors `bigbits_ntt::Product`, except that [`mul`](Product::mul) and [`sqr`](Product::sqr)
/// return a `Result`: `out` is at least `a.len() + b.len() - 1` limbs (`out_len`, for the lengths
/// the plan was made for). Given just those, a call returns the top limb; given more, it writes
/// the top limb after them, zeros after it, and returns `0`.
///
/// A plan multiplies operands of every length its transforms hold ([`takes`](Product::takes)).
///
/// Every product returned under the default [`Verification::Exact`] policy is proven exact by a
/// bound on the floating-point error that holds on every backend and under every [`Tuning`] (the
/// bound scales with `sqrt(len_a len_b)`):
/// - **Guaranteed.** Up to 4096-limb squares, and lopsided products much further, the bound
///   covers every operand, and a call always returns `Ok`.
/// - **Checked.** Further, up to 15,809-limb squares (where the worst-case bound reaches 2), each
///   call proves its own product exact from its operands' actual digit sizes and the result's
///   rounding. Random operands always pass. Operands with unusually large balanced digits (long
///   runs of `0x7FFF..` or `0x8000..` 16-bit digits) can fail formal checking, returning
///   [`FftError::Unproven`] under [`Verification::Exact`] or falling back to probabilistic
///   verification when opted in via [`with_verification`](Product::with_verification).
/// - **Verifiable.** Further still, up to 262,143-limb squares (`min(len_a, len_b) <= 262,143`,
///   where every scaled coefficient stays safely below the `2^50` carry ceiling), the formal
///   per-call proof still runs first and certifies sparse/small-digit operands; otherwise
///   [`Verification::Exact`] returns [`FftError::Unproven`] before any transform, while an opt-in
///   probabilistic [`Verification`] tier runs the FFT with a `2^50` coefficient-range guard and
///   verifies the complete carried candidate with fresh random 63-bit primes, returning
///   [`FftError::VerificationFailed`] on any mismatch so the caller can retry with an NTT.
/// - **Refused.** Past that, the plan itself is refused with [`FftError::Imprecise`] (or
///   [`FftError::TooLarge`], far out, once no transform within the crate's linear buffer bounds
///   holds the limbs at all).
///
/// The tiers are known from lengths alone, before planning and in `const` context:
/// [`is_guaranteed`](Product::is_guaranteed), [`is_checked`](Product::is_checked),
/// [`is_verifiable`](Product::is_verifiable), [`MAX_SQUARE_LIMBS`](Product::MAX_SQUARE_LIMBS),
/// [`MAX_CHECKED_SQUARE_LIMBS`](Product::MAX_CHECKED_SQUARE_LIMBS) and
/// [`MAX_VERIFIABLE_SQUARE_LIMBS`](Product::MAX_VERIFIABLE_SQUARE_LIMBS). A plan tells which of
/// the pairs it [`takes`](Product::takes) it [`guarantees`](Product::guarantees), and its
/// [`transform_len`](Product::transform_len), to price it.
///
/// ```
/// use bigbits_fft::{Product, Tuning};
///
/// let (a, b) = ([3, u64::MAX, 7], [u64::MAX, 2, 5, u64::MAX]);
/// let product = Product::new(a.len(), b.len(), &Tuning::default())?;
/// let mut scratch = vec![0u64; product.scratch_len()];
/// let mut out = vec![0u64; product.out_len()];
/// let top = product.mul(&a, &b, &mut out, &mut scratch)?;
/// assert_eq!((out, top), (vec![0xffff_ffff_ffff_fffd, 9, 4, 0x10, 0x2c, 0xffff_ffff_ffff_fff7], 7));
///
/// // In a longer output buffer, the top limb is written and 0 is returned.
/// let mut whole = vec![0u64; a.len() + b.len() + 1];
/// assert_eq!(product.mul(&a, &b, &mut whole, &mut scratch)?, 0);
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
    // `error_k(digits / 2)^2` (0 for an empty plan).
    k_sq: u128,
    chunks: Chunks,
    verification: Verification,
}

// Whether a plan's `mul` may run a lopsided pair in chunks (`bound.rs`, "Chunked lopsided products").
#[derive(Clone, Copy, Debug, PartialEq)]
enum Chunks {
    // Never: lent plans (`new_in`), and forced ones (`product_forced`) without chunks.
    Whole,
    // As the backend's cost model picks per call: cached plans (`Product::new`).
    #[cfg(feature = "std")]
    Model,
    // `(chunk_digits, c)` wherever those chunks are guaranteed for the call's pair and fit the
    // plan's scratch, else whole: `product_forced` given chunks.
    #[cfg(feature = "std")]
    Fixed(usize, usize),
}

// `(digits, k_sq)` for `len_a` by `len_b` limbs. `find_product_plan_with` and `has_product_size`
// take only sizes whose packed transform the crate plans and whose tables and scratch fit within
// `PRODUCT_*_LINE` and `isize::MAX` bytes, so a pair is `TooLarge` (in its `len_a + len_b - 1`
// product limbs) when no such transform holds `len_a + len_b` limbs at all, and `Imprecise` when
// one does but the `2^50` arithmetic ceiling refuses the pair.
fn plan_product(len_a: usize, len_b: usize) -> Result<(usize, u128), FftError> {
    if let Some(found) = product_plan(len_a, len_b) {
        return Ok(found);
    }
    let too_large = || FftError::TooLarge { coefficients: (len_a - 1).saturating_add(len_b) };
    let limbs = len_a.checked_add(len_b).ok_or_else(too_large)?;
    if !has_product_size(limbs) {
        return Err(too_large());
    }
    Err(FftError::Imprecise { len_a, len_b })
}

impl Product<'static> {
    /// Plan a product of operands of `len_a` and `len_b` limbs under `tuning`, on the process's
    /// cached twiddle tables (`std` feature; without `std`, use [`Product::new_in`]).
    ///
    /// Defaults to [`Verification::Exact`]; call [`with_verification`](Self::with_verification)
    /// to opt into probabilistic residue verification when the formal proof cannot certify a call.
    #[cfg(feature = "std")]
    pub fn new(len_a: usize, len_b: usize, tuning: &Tuning) -> Result<Self, FftError> {
        let (digits, k_sq) = plan_product(len_a, len_b)?;
        Ok(Product {
            digits,
            lens: (len_a, len_b),
            lent: None,
            tuning: *tuning,
            k_sq,
            chunks: Chunks::Model,
            verification: Verification::Exact,
        })
    }

    /// The `u64` words of tables [`new_in`](Product::new_in) requires for `len_a` and `len_b` limbs.
    pub fn table_len(len_a: usize, len_b: usize, _tuning: &Tuning) -> Result<usize, FftError> {
        Ok(product_table_words(plan_product(len_a, len_b)?.0).unwrap())
    }

    /// With [`TABLE_EXTRA`](Self::TABLE_EXTRA), the linear upper bound on [`table_len`](Self::table_len):
    /// `TABLE_SLOPE * N + TABLE_EXTRA` `u64` words hold tables for operands of at most `N` limbs
    /// each (`TABLE_SLOPE * (len_a + len_b) / 2 + TABLE_EXTRA`). Proved at compile time.
    pub const TABLE_SLOPE: usize = 2 * PRODUCT_TABLE_LINE.0;
    /// See [`TABLE_SLOPE`](Self::TABLE_SLOPE).
    pub const TABLE_EXTRA: usize = PRODUCT_TABLE_LINE.1;

    /// With [`SCRATCH_EXTRA`](Self::SCRATCH_EXTRA), the linear upper bound on [`scratch_len`](Self::scratch_len):
    /// `SCRATCH_SLOPE * N + SCRATCH_EXTRA` `u64` words hold scratch for operands of at most `N`
    /// limbs each. The extra is mostly room to start the digits half a 4 KiB page from the tables
    /// (see [`scratch_len`](Self::scratch_len)). Proved at compile time.
    pub const SCRATCH_SLOPE: usize = 2 * PRODUCT_SCRATCH_LINE.0;
    /// See [`SCRATCH_SLOPE`](Self::SCRATCH_SLOPE).
    pub const SCRATCH_EXTRA: usize = PRODUCT_SCRATCH_LINE.1;

    /// The longest guaranteed square: [`is_guaranteed(n, n)`](Self::is_guaranteed) holds for every
    /// `n` up to 4096 limbs and for no longer `n`. Lopsided products are guaranteed much further
    /// (`1000 x 15,000`, `64 x 160,000`).
    pub const MAX_SQUARE_LIMBS: usize = MAX_SQUARE_LIMBS;
    /// The longest square in the formal checked tier: [`is_checked(n, n)`](Self::is_checked) holds
    /// for `n` from 4097 through 15,809 limbs (where the worst-case error bound reaches 2).
    pub const MAX_CHECKED_SQUARE_LIMBS: usize = MAX_CHECKED_SQUARE_LIMBS;
    /// The longest square planned at all: every square through 262,143 limbs stays safely below
    /// the `2^50` coefficient-magnitude carry ceiling (`is_guaranteed`, `is_checked`, or
    /// [`is_verifiable`](Self::is_verifiable)); longer squares are refused with
    /// [`FftError::Imprecise`] (or [`FftError::TooLarge`] past the transform/buffer ceilings).
    pub const MAX_VERIFIABLE_SQUARE_LIMBS: usize = MAX_VERIFIABLE_SQUARE_LIMBS;

    /// Whether the plan for operands of `len_a` and `len_b` limbs (`Product::new`,
    /// [`new_in`](Product::new_in)) guarantees every product of those lengths exact, so that its
    /// [`mul`](Product::mul) and [`sqr`](Product::sqr) on them always return `Ok`. True when either
    /// length is 0. Decided by the plan's own search, from the lengths alone, in `const` context too.
    ///
    /// ```
    /// use bigbits_fft::Product;
    ///
    /// const _: () = assert!(Product::is_guaranteed(Product::MAX_SQUARE_LIMBS, Product::MAX_SQUARE_LIMBS));
    /// assert!(Product::is_guaranteed(1000, 15_000) && !Product::is_checked(1000, 15_000));
    /// assert!(Product::is_checked(8192, 8192) && !Product::is_guaranteed(8192, 8192));
    /// assert!(Product::is_verifiable(65_536, 65_536) && !Product::is_checked(65_536, 65_536));
    /// assert!(!Product::is_verifiable(300_000, 300_000));
    /// ```
    pub const fn is_guaranteed(len_a: usize, len_b: usize) -> bool {
        matches!(product_reach(len_a, len_b), Some(ProductTier::Guaranteed))
    }

    /// Whether the plan for operands of `len_a` and `len_b` limbs lies in the formal checked tier:
    /// past the a-priori guarantee (`worst-case bound in [0.5, 2)`), where each call attempts the
    /// formal rounding proof (and falls back to probabilistic [`Verification`] if opted in, or
    /// returns [`FftError::Unproven`] under [`Verification::Exact`]).
    pub const fn is_checked(len_a: usize, len_b: usize) -> bool {
        matches!(product_reach(len_a, len_b), Some(ProductTier::Checked))
    }

    /// Whether the plan for operands of `len_a` and `len_b` limbs exists past the formal checked
    /// tier (within the safe `2^50` coefficient-magnitude ceiling): sparse/small-digit operands may
    /// still pass the formal proof, while general operands require opting into a probabilistic
    /// [`Verification`] tier via [`with_verification`](Self::with_verification) (and return
    /// [`FftError::Unproven`] under [`Verification::Exact`]).
    ///
    /// Mutually exclusive with [`is_guaranteed`](Self::is_guaranteed) and
    /// [`is_checked`](Self::is_checked); a plan exists (`Product::new`, `new_in`, `table_len`
    /// return `Ok`) if and only if one of the three holds.
    pub const fn is_verifiable(len_a: usize, len_b: usize) -> bool {
        matches!(product_reach(len_a, len_b), Some(ProductTier::Verifiable))
    }
}

impl<'t> Product<'t> {
    /// Plan a product with twiddle tables built in caller-lent `tables` (at least
    /// [`table_len`](Product::table_len) `u64` words, which need not be zeroed). Never touches the
    /// process cache and allocates nothing.
    ///
    /// Defaults to [`Verification::Exact`]; call [`with_verification`](Self::with_verification)
    /// to opt into probabilistic residue verification.
    ///
    /// A lent plan always runs the whole product: past the guaranteed range its
    /// [`mul`](Product::mul) may return [`FftError::Unproven`] on operands for which a cached plan
    /// (`Product::new`) of the same lengths returns `Ok`, by multiplying them in guaranteed chunks.
    ///
    /// # Panics
    ///
    /// If the lengths plan and `tables` is shorter than their [`table_len`](Product::table_len).
    pub fn new_in(len_a: usize, len_b: usize, tables: &'t mut [u64], tuning: &Tuning) -> Result<Self, FftError> {
        let (digits, k_sq) = plan_product(len_a, len_b)?;
        let lent = (digits > 0).then(|| ProductLent::build(digits, tables));
        Ok(Product {
            digits,
            lens: (len_a, len_b),
            lent,
            tuning: *tuning,
            k_sq,
            chunks: Chunks::Whole,
            verification: Verification::Exact,
        })
    }

    /// This plan with its [`Verification`] policy set. Because `Product` is `Copy`, a single plan
    /// can be used with different policies at zero cost.
    #[must_use]
    #[inline]
    pub const fn with_verification(mut self, verification: Verification) -> Self {
        self.verification = verification;
        self
    }

    /// The plan's active [`Verification`] policy (defaults to [`Verification::Exact`]).
    #[inline]
    pub const fn verification(&self) -> Verification {
        self.verification
    }

    /// Whether the plan multiplies operands of `len_a` and `len_b` limbs. Empty operands are always
    /// taken. Otherwise a pair is taken when its `len_a + len_b` limbs fit in this plan's transform
    /// and its worst-case coefficients stay within the safe `2^50` carry limit (`min(len_a, len_b)
    /// <= 262,143` and error headroom `< 2^30`). Covers the plan's own lengths and every shorter
    /// pair, including squares of the shorter length.
    pub fn takes(&self, len_a: usize, len_b: usize) -> bool {
        len_a == 0
            || len_b == 0
            || (len_a.saturating_add(len_b) <= self.digits / 4
                && candidate_within(len_a, len_b, self.k_sq))
    }

    /// Least limbs `out` may have for the lengths this plan was made for: `len_a + len_b - 1` (0
    /// if either is empty).
    pub fn out_len(&self) -> usize {
        match self.lens {
            (0, _) | (_, 0) => 0,
            (len_a, len_b) => len_a + len_b - 1,
        }
    }

    /// Whether this plan guarantees every product of operands of `len_a` and `len_b` limbs exact, so
    /// that such a [`mul`](Self::mul) or [`sqr`](Self::sqr) always returns `Ok`. A plan guarantees
    /// the lengths it was made for exactly when [`is_guaranteed`](Product::is_guaranteed) does; a
    /// shorter pair, on a transform longer than its own plan's, may only be checked.
    /// [`takes`](Self::takes) also accepts pairs a call has to check: a plan made for `1000 x 15,000`
    /// guarantees that product but takes squares up to 8192 limbs, and guarantees only those up to
    /// about 4000. False for pairs the plan does not take.
    pub fn guarantees(&self, len_a: usize, len_b: usize) -> bool {
        self.takes(len_a, len_b)
            && (len_a == 0 || len_b == 0 || norm_within(norm_product(len_a, len_b), self.k_sq, EXACT_NORM_LIMIT))
    }

    /// The length, in complex points, of the plan's transforms (0 for a plan with an empty operand).
    /// A limb is four balanced 16-bit digits, and each point packs two of them into a half-length
    /// real FFT: the transform holds `2 * transform_len()` digits, the `4 (len_a + len_b)` digits of
    /// every pair the plan [`takes`](Self::takes). It is `o * 2^k` with `o` among 1, 3, 5, 7, 9, 15,
    /// 21, 25, 27, 45 and `k >= 1`; a [`mul`](Self::mul) runs at most two forward transforms of this
    /// length and one backward, a [`sqr`](Self::sqr) one of each. A cached plan (`Product::new`) may
    /// instead run a lopsided `mul` in chunks of the longer operand on smaller transforms, where
    /// that is faster on the target (the shorter operand's forward once, then a forward and a
    /// backward per chunk). It need not be the least size that holds the
    /// plan's lengths: the plan may take a larger one of the same tier, within
    /// [`TABLE_SLOPE`](Product::TABLE_SLOPE) and [`SCRATCH_SLOPE`](Product::SCRATCH_SLOPE), where
    /// one is faster on the target, so it may [`take`](Self::takes) longer pairs too.
    pub const fn transform_len(&self) -> usize {
        self.digits / 2
    }

    // The 16-bit digit count (twice the packed complex length).
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn digits(&self) -> usize {
        self.digits
    }

    /// The `u64` words of scratch a call requires: both operands' digits (`4 * transform_len()`
    /// words), and room to start them on a 64-byte boundary wherever `scratch` starts: up to 7
    /// words, or on transforms of 1024 points and more ([`transform_len`](Self::transform_len)),
    /// up to 511, to start them half a 4 KiB page from the plan's tables. Two buffers at the
    /// same offset in a page make some x86-64 cores stall each twiddle load on an unrelated store
    /// (4K aliasing); on those transforms the start is chosen on every call from where `scratch`
    /// and the tables are, so any placement of `scratch` runs alike. The results never depend on
    /// where it starts.
    pub fn scratch_len(&self) -> usize {
        product_scratch_words(self.digits).expect("checked at plan time")
    }

    // Where a call starts the operands' digits in `scratch` (`size::place_data`).
    #[inline(always)]
    pub(crate) fn place_scratch<'s>(&self, scratch: &'s mut [u64]) -> &'s mut [u64] {
        place_data(scratch, self.digits / 2, table_anchor(self.lent.as_ref().map(|lent| &lent.complex)))
    }

    // The address of the `core_even` table this plan's transforms read: lent, or fetched from the cache.
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn core_even_at(&self) -> usize {
        use super::twiddles::Tables;
        match &self.lent {
            Some(lent) => lent.complex.core_even().as_ptr() as usize,
            None => super::twiddles::dyn_product_tables(self.digits / 2).0.core_even().as_ptr() as usize,
        }
    }

    /// `out = a * b` for operands the plan [`takes`](Self::takes). `out` is at least
    /// `a.len() + b.len() - 1` limbs and `scratch` at least [`scratch_len`](Self::scratch_len).
    /// Returns the top limb when `out.len() == a.len() + b.len() - 1`; writes it (with trailing
    /// zeros) and returns `0` when `out` is longer.
    ///
    /// On a cached plan (`Product::new`), a lopsided pair may run in chunks of the longer operand on
    /// smaller transforms where the target's measured costs show that to be faster: each chunk is
    /// guaranteed exact a priori, so such a call returns `Ok` even past the plan's guaranteed range,
    /// and the product is the same. A lent plan ([`new_in`](Product::new_in)), or a target whose
    /// chunk costs are not measured, runs the whole product, so its result past that range may be `Unproven`
    /// where a chunked call's is `Ok`.
    ///
    /// # Errors
    ///
    /// Within the plan's guaranteed range ([`guarantees`](Self::guarantees)) this is always `Ok`.
    /// Past it, the call first attempts the formal rounding proof:
    /// - Under [`Verification::Exact`] (the default), failure returns [`FftError::Unproven`] with
    ///   the operands' lengths (untouched `out` when rejected from norms before the transforms;
    ///   first `a.len() + b.len() - 1` limbs unspecified when rejected from rounding distance).
    /// - Under a probabilistic [`Verification`] tier, failure runs the FFT (if not already run)
    ///   with a `2^50` coefficient-range and top-carry guard and checks the complete carried
    ///   candidate modulo fresh random 63-bit primes. Any guard or residue mismatch returns
    ///   [`FftError::VerificationFailed`] so the caller can retry with an NTT (first
    ///   `a.len() + b.len() - 1` limbs unspecified; limbs past them untouched).
    ///
    /// # Panics
    ///
    /// Unless the plan [`takes`](Self::takes)`(a.len(), b.len())`, `out` has at least
    /// `a.len() + b.len() - 1` limbs (0 when either is empty) and `scratch` at least
    /// [`scratch_len`](Self::scratch_len) words.
    pub fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> Result<u64, FftError> {
        self.run::<false>(a, Some(b), out, scratch, None).map(|(top, _)| top)
    }

    /// `out = a^2` on a plan that [`takes`](Self::takes) `a.len()` twice, using one forward
    /// transform. `out`, the return value, its errors and its panics follow [`mul`](Self::mul)
    /// with `b = a`.
    pub fn sqr(&self, a: &[u64], out: &mut [u64], scratch: &mut [u64]) -> Result<u64, FftError> {
        self.run::<false>(a, None, out, scratch, None).map(|(top, _)| top)
    }

    /// Like [`mul`](Self::mul), using caller-provided uniform `u64` randomness `next_u64` to
    /// sample verification primes whenever probabilistic [`Verification`] runs (for `#![no_std]`
    /// callers with a hardware RNG, or deterministic testing). Never called when the formal proof
    /// succeeds or under [`Verification::Exact`].
    pub fn mul_with_rng(
        &self,
        a: &[u64],
        b: &[u64],
        out: &mut [u64],
        scratch: &mut [u64],
        mut next_u64: impl FnMut() -> u64,
    ) -> Result<u64, FftError> {
        self.run::<false>(a, Some(b), out, scratch, Some(&mut next_u64)).map(|(top, _)| top)
    }

    /// Like [`sqr`](Self::sqr), using caller-provided uniform `u64` randomness `next_u64` when
    /// probabilistic [`Verification`] runs.
    pub fn sqr_with_rng(
        &self,
        a: &[u64],
        out: &mut [u64],
        scratch: &mut [u64],
        mut next_u64: impl FnMut() -> u64,
    ) -> Result<u64, FftError> {
        self.run::<false>(a, None, out, scratch, Some(&mut next_u64)).map(|(top, _)| top)
    }

    fn run<const ERR: bool>(
        &self,
        a: &[u64],
        b: Option<&[u64]>,
        out: &mut [u64],
        scratch: &mut [u64],
        custom_rng: Option<&mut dyn FnMut() -> u64>,
    ) -> Result<(u64, f64), FftError> {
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
        let scratch = self.place_scratch(scratch);
        let (limbs, past) = out.split_at_mut(least);
        let (top, err) = if self.digits > 0 && least > 0 {
            product_core::<ERR>(
                a,
                b,
                limbs,
                self.digits,
                self.k_sq,
                self.lent,
                self.chunks,
                self.verification,
                custom_rng,
                scratch,
                &self.tuning,
            )?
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
        Ok((returned, err))
    }
}

/// The a-priori bound on `max |x - c|` before rounding for operands of `len_a` and `len_b` limbs
/// on `product`'s transform (worst case over every operand of those lengths), rounded up.
pub fn product_error_bound(product: &Product<'_>, len_a: usize, len_b: usize) -> f64 {
    if product.digits == 0 {
        return 0.0;
    }
    let p = norm_product(len_a, len_b);
    let root = p.isqrt();
    let root = if root * root < p { root + 1 } else { root };
    error_bound(product.digits / 2, root as f64 * (1u64 << 30) as f64 * (1.0 + 1e-15))
}

/// A plan for `len_a` by `len_b` limbs on `digits` 16-bit digits (`transform_len() == digits / 2`)
/// instead of the size `Product::new` chooses, for cost sweeps and plan A/Bs. `digits` must be a
/// product size (`find_product_digits(digits) == Some(digits)`) holding `len_a + len_b` limbs, and
/// the pair within its verifiable `2^50` range, else `Imprecise`. Its `K` is the size's own, so
/// its calls guarantee, check, or verify exactly as `Product::new`'s plans on that size do.
///
/// With `chunks: None` every call runs the whole product on `digits` (never the cost model's
/// chunks, so a timing measures that size). With `Some((chunk_digits, c))` a `mul` runs in chunks
/// of `c` limbs of the longer operand on `chunk_digits` wherever those are guaranteed for its pair
/// and fit the plan's scratch, as a cached plan's chunked call does, else whole; the pair
/// `(len_a, len_b)` itself must be chunked so, else `Imprecise`.
#[cfg(feature = "std")]
pub fn product_forced(
    len_a: usize,
    len_b: usize,
    digits: usize,
    chunks: Option<(usize, usize)>,
    tuning: &Tuning,
) -> Result<Product<'static>, FftError> {
    if len_a == 0 || len_b == 0 {
        return Product::new(len_a, len_b, tuning).map(|p| Product { chunks: Chunks::Whole, ..p });
    }
    let holds = len_a.checked_add(len_b).and_then(|limbs| limbs.checked_mul(4)).is_some_and(|need| need <= digits);
    if !holds || find_product_digits(digits) != Some(digits) {
        return Err(FftError::Imprecise { len_a, len_b });
    }
    let k = super::bound::error_k(digits / 2) as u128;
    if !candidate_within(len_a, len_b, k * k) {
        return Err(FftError::Imprecise { len_a, len_b });
    }
    let chunks = match chunks {
        None => Chunks::Whole,
        Some((chunk_digits, c)) if chunk_fits_size(len_a.min(len_b), c, chunk_digits, digits) => Chunks::Fixed(chunk_digits, c),
        Some(_) => return Err(FftError::Imprecise { len_a, len_b }),
    };
    Ok(Product {
        digits,
        lens: (len_a, len_b),
        lent: None,
        tuning: *tuning,
        k_sq: k * k,
        chunks,
        verification: Verification::Exact,
    })
}

/// Run a `Product` multiply or square and also return the maximum rounding distance `max |x - round(x)|`
/// observed during `scale_and_round` (for `dev` precision probes and tests).
pub fn product_raw(product: &Product<'_>, a: &[u64], b: Option<&[u64]>, out: &mut [u64], scratch: &mut [u64]) -> (u64, f64) {
    product.run::<true>(a, b, out, scratch, None).expect("`ERR` runs never check")
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::twiddles::CACHE_FETCHES;

    // COR-H2 / INT2-5: in the checked range the scale runs before `bound + dist < 1` is tested, so a
    // coefficient that rounds to the wrong integer may leave a carry no exact product has. The
    // checked scale must report it through `dist` (and the caller return `Unproven`), never panic.
    #[test]
    fn test_checked_scale_tolerates_a_wrong_top_carry() {
        const SCALE: usize = 16;
        // Every limb count through the 4-limb SIMD path, its tail and the scalar loop, both with a
        // top limb past `out` (its carry must be 0) and without (the final carry must be >= 0).
        for n_out in 1..=9 {
            for extra in [0, 1] {
                let total = n_out + extra;
                let mut x = vec![Complex::ZERO; 2 * total];
                // The top digit is -0.6: it rounds to -1, 0.4 away, so the carry ends negative.
                x[2 * total - 1].im = -0.6 * SCALE as f64;
                let mut out = vec![u64::MAX; n_out];
                let mut dist = 0.0;
                let (_, carry) = scale_and_accumulate::<SCALE_DIST>(&x, SCALE, &mut out, &mut dist);
                assert!((dist - 0.4).abs() < 1e-12, "{n_out}+{extra}: dist {dist}");
                assert!(carry < 0, "{n_out}+{extra}: expected negative top carry, got {carry}");
                let mut max_raw = 0.0;
                let (_, guard_carry) = scale_and_accumulate::<SCALE_GUARD>(&x, SCALE, &mut out, &mut max_raw);
                assert!((max_raw - 0.6 * SCALE as f64).abs() < 1e-12, "{n_out}+{extra}: max_raw {max_raw}");
                assert!(guard_carry < 0, "{n_out}+{extra}: expected negative guard carry, got {guard_carry}");
                // The diagnostic path proves nothing either, and must not panic on it.
                let (_, err) = scale_and_round_accumulate(&x, SCALE, &mut out, false);
                assert!((err - 0.4).abs() < 1e-12, "{n_out}+{extra}: err {err}");
            }
        }
    }

    // PERF-M3: every block root recombination reads is an outer stage table entry up to an exact
    // sign or conjugation, not a per-call `root_dd_on`, and so within `beta` of `w_m^r`. At `m = 90`
    // the first stage's first leg holds 18 of the 23 roots `r <= 22`; the rest are further legs.
    #[test]
    fn test_block_roots_are_table_entries() {
        use crate::bound::BETA;
        use crate::simd::root_dd;
        use crate::twiddles::{block_root_slot, BLOCK_ROOTS};
        let beta = BETA as f64 / 65_536.0 * f64::EPSILON / 2.0;
        for &odd in &FFT_ODD_PARTS[1..] {
            for twos in 1..=24 {
                let m = odd << twos;
                for r in 1..=(odd - 1) / 2 {
                    assert!(block_root_slot(m, r).is_some(), "w_{m}^{r} is in no stage table");
                }
                if twos > 3 {
                    continue;
                }
                let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
                let lent = ProductLent::build(2 * m, &mut words);
                let roots = exact_roots(&lent.complex, m);
                for (r, &w) in roots.iter().enumerate() {
                    if r > (odd - 1) / 2 {
                        assert_eq!(w, Complex::ONE, "padding root {r} of {m}");
                        continue;
                    }
                    let want = root_dd(r, m);
                    let err = ((w.re - want.re.hi) - want.re.lo).hypot((w.im - want.im.hi) - want.im.lo);
                    assert!(err <= beta, "w_{m}^{r}: error {err:e} past beta {beta:e}");
                }
                assert_eq!(roots.len(), BLOCK_ROOTS);
            }
        }
    }

    // INT-H6.3: a cached plan fetches its tables only when a transform runs: not for an all-zero
    // operand, nor for a checked call its operands' norms already reject.
    #[test]
    fn test_products_without_a_transform_fetch_no_tables() {
        let t = Tuning::default();
        let n = 10_000;
        let prod = Product::new(n, n, &t).unwrap();
        let (mut out, mut scratch) = (vec![u64::MAX; 2 * n], vec![0u64; prod.scratch_len()]);
        let zeros = vec![0u64; n];
        let fetches = |f: &mut dyn FnMut()| {
            CACHE_FETCHES.with(|c| c.set(0));
            f();
            CACHE_FETCHES.with(|c| c.get())
        };
        assert_eq!(fetches(&mut || assert_eq!(prod.mul(&zeros, &zeros, &mut out, &mut scratch), Ok(0))), 0);
        assert!(out.iter().all(|&w| w == 0));
        assert_eq!(fetches(&mut || assert_eq!(prod.sqr(&zeros[..7], &mut out, &mut scratch), Ok(0))), 0);
        let worst = vec![0x7FFF_7FFF_7FFF_7FFFu64; n];
        let unproven = Err(FftError::Unproven { len_a: n, len_b: n });
        assert_eq!(fetches(&mut || assert_eq!(prod.sqr(&worst, &mut out, &mut scratch), unproven)), 0);
        assert_eq!(fetches(&mut || assert_eq!(prod.mul(&worst, &worst, &mut out, &mut scratch), unproven)), 0);
        // A transform that runs does fetch, once.
        let x: Vec<u64> = (1..=n as u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        assert_eq!(fetches(&mut || assert!(prod.sqr(&x, &mut out, &mut scratch).is_ok())), 1);
    }

    // INT2-3 / API-H1: the tier queries and planning share one predicate (`bound::product_plan`), so
    // they agree even on the largest plans, whose buffers bind a 32-bit target's size ceilings (this
    // runs under wasm32 too: `test-wasm-simd`). The lengths straddle the longest planned lopsided
    // products (near `1 x 48.3M`, 3.76 GB of scratch, and `64 x 2.1M`).
    #[test]
    fn test_tier_queries_match_planning_at_the_largest_plans() {
        let t = Tuning::default();
        let longest = |la: usize| {
            let (mut lo, mut hi) = (1usize, usize::MAX / 4);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if Product::table_len(la, mid, &t).is_ok() { lo = mid } else { hi = mid }
            }
            lo
        };
        let mut pairs = vec![(1, 48_000_000), (1, 48_286_889), (1, 48_286_890), (64, 2_000_000), (64, 3_000_000)];
        for la in [1, 2, 64, 1000] {
            let edge = longest(la);
            pairs.extend((edge.saturating_sub(3)..=edge + 3).map(|lb| (la, lb)));
        }
        for (la, lb) in pairs {
            let (g, c, v) = (Product::is_guaranteed(la, lb), Product::is_checked(la, lb), Product::is_verifiable(la, lb));
            let planned = Product::new(la, lb, &t);
            assert_eq!(planned.is_ok(), g || c || v, "{la} x {lb}");
            assert_eq!(Product::table_len(la, lb, &t).is_ok(), g || c || v, "{la} x {lb}");
            if let Ok(plan) = planned {
                assert!(plan.takes(la, lb) && plan.guarantees(la, lb) == g, "{la} x {lb}");
                assert!(plan.scratch_len() > plan.transform_len(), "{la} x {lb}");
            }
        }
    }
}
