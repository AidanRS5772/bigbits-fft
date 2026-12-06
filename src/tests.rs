//! Comprehensive unit tests for `bigbits-fft` (runs under `std`).

use crate::dev::{
    dyn_fft_table, fft, fft_convolution, fft_lanes, fft_natural_order, fft_sqr_convolution,
    fft_transform_order, find_fft_size, find_product_digits, product_raw, FftBackward, FftForward,
    FftSpectrum, SliceFftTwiddles, FFT_ODD_PARTS,
};
use crate::simd::{cap_lanes, round_ties_even, sin_cos_turn, unit_root, Complex};
use crate::twiddles::CACHE_FETCHES;
use crate::{Convolution, FftError, Product, Shape, Sign, SpectrumPlan, Tuning};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

pub(crate) fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen()).collect()
}

fn complex_vec(len: usize, seed: u64) -> Vec<Complex> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len)
        .map(|_| Complex::new(rng.gen_range(-10.0..10.0), rng.gen_range(-10.0..10.0)))
        .collect()
}

fn max_diff(a: &[Complex], b: &[Complex]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| ((x.re - y.re).powi(2) + (x.im - y.im).powi(2)).sqrt())
        .fold(0.0f64, f64::max)
}

fn max_norm(a: &[Complex]) -> f64 {
    a.iter().map(|x| x.norm_sqr().sqrt()).fold(0.0f64, f64::max).max(1.0)
}

pub(crate) fn schoolbook(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = x as u128 * y as u128 + out[i + j] as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

// (2^(64 l) - 1) * (2^(64 m) - 1) in l + m limbs, for l >= m >= 1.
fn ones_product(l: usize, m: usize) -> Vec<u64> {
    let mut want = vec![u64::MAX; l + m];
    want[0] = 1;
    want[1..m].fill(0);
    want[l] = u64::MAX - 1;
    want
}

fn naive_dft(x: &[Complex]) -> Vec<Complex> {
    let n = x.len();
    let mut out = vec![Complex::ZERO; n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sum = Complex::ZERO;
        for (j, &xj) in x.iter().enumerate() {
            sum += xj * unit_root((j * k) % n, n);
        }
        *slot = sum;
    }
    out
}

fn naive_conv(a: &[Complex], b: &[Complex], cyclic: Option<usize>) -> Vec<Complex> {
    let len = cyclic.unwrap_or((a.len() + b.len()).saturating_sub(1));
    let mut out = vec![Complex::ZERO; len];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let k = cyclic.map_or(i + j, |n| (i + j) % n);
            out[k] += x * y;
        }
    }
    out
}

fn all_test_sizes(max: usize) -> Vec<usize> {
    let mut sizes = Vec::new();
    for &odd in &FFT_ODD_PARTS {
        let mut s = odd;
        while s <= max {
            sizes.push(s);
            match s.checked_mul(2) {
                Some(next) => s = next,
                None => break,
            }
        }
    }
    sizes.sort_unstable();
    sizes
}

#[test]
fn test_sin_cos_turn_accuracy() {
    // Exactness at multiples of pi/2.
    for n in [4usize, 8, 12, 20, 28, 36, 64, 1024] {
        assert_eq!(sin_cos_turn(0, n), (0.0, 1.0));
        assert_eq!(sin_cos_turn(n / 4, n), (1.0, 0.0));
        assert_eq!(sin_cos_turn(n / 2, n), (0.0, -1.0));
        assert_eq!(sin_cos_turn(3 * n / 4, n), (-1.0, 0.0));
    }
    // Against std::f64::sin_cos across many sizes and angles:
    // 1) exact octant-reduced angle matches std to <= 2 ULPs;
    // 2) unreduced 2*pi*k/n differs by at most ~2e-15 (dominated by std's 2*pi rounding near 2*pi).
    let mut worst_reduced = 0.0f64;
    let mut worst_unreduced = 0.0f64;
    for n in [1usize, 2, 3, 5, 7, 9, 12, 16, 20, 28, 36, 97, 256, 1000, 65536, 1 << 20] {
        let step = (n / 128).max(1);
        for k in (0..n).step_by(step) {
            let (s, c) = sin_cos_turn(k, n);
            let angle = 2.0 * core::f64::consts::PI * (k as f64) / (n as f64);
            let (ws, wc) = angle.sin_cos();
            let err_unreduced = (s - ws).abs().max((c - wc).abs());
            worst_unreduced = worst_unreduced.max(err_unreduced);

            let t = 8u128 * (k % n) as u128;
            let oct = (t / n as u128) as u32;
            let rem = (t % n as u128) as u64;
            let r = if oct & 1 == 1 { n as u64 - rem } else { rem };
            let (rs, rc) = ((r as f64 / n as f64) * core::f64::consts::FRAC_PI_4).sin_cos();
            let (es, ec) = match oct {
                0 => (rs, rc),
                1 => (rc, rs),
                2 => (rc, -rs),
                3 => (rs, -rc),
                4 => (-rs, -rc),
                5 => (-rc, -rs),
                6 => (-rc, rs),
                _ => (-rs, rc),
            };
            let err_reduced = (s - es).abs().max((c - ec).abs());
            worst_reduced = worst_reduced.max(err_reduced);
        }
    }
    assert!(worst_reduced < 5e-16, "worst reduced sin_cos_turn error: {worst_reduced}");
    assert!(worst_unreduced < 2e-15, "worst unreduced sin_cos_turn error: {worst_unreduced}");
}

#[test]
fn test_round_ties_even_matches_std() {
    let cases: &[f64] = &[
        0.0,
        -0.0,
        0.25,
        -0.25,
        0.5,
        -0.5,
        0.5000000000000001,
        -0.5000000000000001,
        0.49999999999999994,
        -0.49999999999999994,
        1.5,
        -1.5,
        2.5,
        -2.5,
        3.5,
        -3.5,
        4.5,
        -4.5,
        1e-308,
        -1e-308,
        f64::from_bits(1),
        f64::from_bits((1u64 << 63) | 1),
        ((1u64 << 52) - 1) as f64 + 0.5,
        -(((1u64 << 52) - 1) as f64 + 0.5),
        ((1u64 << 51) - 1) as f64 + 0.5,
        (1u64 << 51) as f64 + 0.5,
        (1u64 << 52) as f64,
        -((1u64 << 52) as f64),
        (1u64 << 53) as f64,
        1e30,
        -1e30,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for &x in cases {
        assert_eq!(round_ties_even(x).to_bits(), x.round_ties_even().to_bits(), "mismatch at {x:?}");
    }
    assert!(round_ties_even(f64::NAN).is_nan());

    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..10_000 {
        let x: f64 = rng.gen_range(-1e15..1e15);
        assert_eq!(round_ties_even(x).to_bits(), x.round_ties_even().to_bits(), "random mismatch at {x:?}");
    }
}

#[test]
fn test_shuffle_tables() {
    use crate::simd::{join_lanes_512, split_lanes_512, AVX512_ORDER};

    let mut inp = [0usize; 16];
    for l in 0..8 {
        inp[l] = AVX512_ORDER[l];
        inp[8 + l] = 8 + AVX512_ORDER[l];
    }
    for h in [1usize, 2] {
        let sp = split_lanes_512(h);
        let jn = join_lanes_512(h);
        let mut first = [0usize; 8];
        let mut second = [0usize; 8];
        for lane in 0..8 {
            first[lane] = inp[sp[0][lane] as usize];
            second[lane] = inp[sp[1][lane] as usize];
            assert_eq!(second[lane], first[lane] + h, "h={h}, lane={lane}");
            assert!(first[lane] % (2 * h) < h, "h={h}, lane={lane}");
        }
        let mut combined = [0usize; 16];
        combined[..8].copy_from_slice(&first);
        combined[8..].copy_from_slice(&second);
        let mut restored = [0usize; 16];
        for lane in 0..8 {
            restored[lane] = combined[jn[0][lane] as usize];
            restored[8 + lane] = combined[jn[1][lane] as usize];
        }
        assert_eq!(restored, inp, "AVX-512 split/join roundtrip failed for h={h}");
    }
}

#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[test]
fn test_the_cpu_is_asked_as_std_asks() {
    use crate::simd::cpu;
    let found = cpu::found();
    let std_avx2 = std::is_x86_feature_detected!("avx2");
    let std_fma = std::is_x86_feature_detected!("fma");
    let std_avx512 = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    assert_eq!(found & cpu::AVX2 != 0, std_avx2, "AVX2 mismatch against std");
    assert_eq!(found & cpu::AVX2_FMA != 0, std_avx2 && std_fma, "AVX2+FMA mismatch against std");
    assert_eq!(found & cpu::AVX512F != 0, std_avx512, "AVX-512F mismatch against std");
}

#[test]
fn test_dense_dft_matches_naive() {
    let tunings = [Tuning::default(), Tuning::default().with_leaf_log(4)];
    for n in all_test_sizes(576) {
        let x = complex_vec(n, 100 + n as u64);
        let want = naive_dft(&x);
        let tw = dyn_fft_table(n);
        for tuning in tunings {
            let mut got = x.clone();
            fft::<FftForward>(&mut got, &tw, &tuning);
            // Check FftSpectrum indexing without reordering.
            {
                let spec = FftSpectrum::new(&got);
                let indexed: Vec<Complex> = (0..n).map(|k| spec[k]).collect();
                let rel = max_diff(&indexed, &want) / max_norm(&want);
                assert!(rel < 1e-12, "FftSpectrum mismatch at n={n}, tuning={tuning:?}: rel={rel}");
            }
            // Check natural reordering matches naive DFT, and transform reordering restores stages' order.
            let stages = got.clone();
            fft_natural_order(&mut got, &tuning);
            let rel = max_diff(&got, &want) / max_norm(&want);
            assert!(rel < 1e-12, "fft_natural_order mismatch at n={n}, tuning={tuning:?}: rel={rel}");
            fft_transform_order(&mut got, &tuning);
            assert_eq!(got, stages, "reorder roundtrip mismatch at n={n}");

            // Inverse restores input.
            fft::<FftBackward>(&mut got, &tw, &tuning);
            let rel = max_diff(&got, &x) / max_norm(&x);
            assert!(rel < 1e-12, "inverse roundtrip mismatch at n={n}, tuning={tuning:?}: rel={rel}");
        }
    }
}

#[test]
fn test_large_roundtrip_and_depth_first() {
    // Sizes exercising depth-first blocking, prefetching, and all odd parts.
    let sizes = [
        4096, 8192, 16384, 65536,
        3 * 2048, 5 * 2048, 7 * 2048, 9 * 2048,
        5 * 4096, 7 * 4096, 9 * 4096,
        15 * 2048, 21 * 1024, 25 * 1024, 27 * 1024, 45 * 1024,
    ];
    let tunings = [
        Tuning::default(),
        Tuning::default().with_leaf_log(6).with_prefetch_from(Some(1024)).with_prefetch_ahead(32),
    ];
    for n in sizes {
        let x = complex_vec(n, 700 + n as u64);
        let tw = dyn_fft_table(n);
        for tuning in tunings {
            let mut buf = x.clone();
            fft::<FftForward>(&mut buf, &tw, &tuning);
            fft::<FftBackward>(&mut buf, &tw, &tuning);
            let rel = max_diff(&buf, &x) / max_norm(&x);
            assert!(rel < 1e-12, "large roundtrip failed at n={n}, tuning={tuning:?}: rel={rel}");
        }
    }
}

#[test]
fn test_vector_lanes_agree_with_scalar() {
    let native_lanes = fft_lanes();
    let t = Tuning::default().with_leaf_log(6);

    // Complex FFT forward + backward across all odd parts and small/large powers of 2.
    for n in all_test_sizes(1536) {
        let x = complex_vec(n, 2000 + n as u64);
        let tw = dyn_fft_table(n);

        cap_lanes(1);
        let mut scalar_fwd = x.clone();
        fft::<FftForward>(&mut scalar_fwd, &tw, &t);
        let mut scalar_bwd = scalar_fwd.clone();
        fft::<FftBackward>(&mut scalar_bwd, &tw, &t);

        cap_lanes(usize::MAX);
        let mut simd_fwd = x.clone();
        fft::<FftForward>(&mut simd_fwd, &tw, &t);
        let mut simd_bwd = simd_fwd.clone();
        fft::<FftBackward>(&mut simd_bwd, &tw, &t);

        let rel_f = max_diff(&simd_fwd, &scalar_fwd) / max_norm(&scalar_fwd);
        let rel_b = max_diff(&simd_bwd, &scalar_bwd) / max_norm(&scalar_bwd);
        assert!(rel_f < 1e-12, "SIMD ({native_lanes} lanes) vs scalar forward mismatch at n={n}: {rel_f}");
        assert!(rel_b < 1e-12, "SIMD ({native_lanes} lanes) vs scalar backward mismatch at n={n}: {rel_b}");
    }

    // Product mul & sqr: integer limbs must match bit-for-bit!
    for &(la, lb) in &[(1, 1), (3, 5), (17, 19), (64, 64), (100, 150), (333, 277), (700, 512)] {
        let (a, b) = (limbs(la, 300 + la as u64), limbs(lb, 400 + lb as u64));
        let prod = Product::new(la, lb, &t).unwrap();
        let sq = Product::new(la, la, &t).unwrap();
        let mut scratch = vec![0u64; prod.scratch_len().max(sq.scratch_len())];

        cap_lanes(1);
        let (mut s_out, mut s_sq) = (vec![0u64; la + lb], vec![0u64; 2 * la]);
        prod.mul(&a, &b, &mut s_out, &mut scratch).unwrap();
        sq.sqr(&a, &mut s_sq, &mut scratch).unwrap();

        cap_lanes(usize::MAX);
        let (mut v_out, mut v_sq) = (vec![0u64; la + lb], vec![0u64; 2 * la]);
        prod.mul(&a, &b, &mut v_out, &mut scratch).unwrap();
        sq.sqr(&a, &mut v_sq, &mut scratch).unwrap();

        assert_eq!(v_out, s_out, "Product mul SIMD vs scalar mismatch at {la}x{lb}");
        assert_eq!(v_sq, s_sq, "Product sqr SIMD vs scalar mismatch at {la}");
    }
    cap_lanes(usize::MAX);
}

#[test]
fn test_products_match_schoolbook() {
    let t = Tuning::default();
    let shapes = [
        (1, 1),
        (1, 7),
        (2, 3),
        (4, 4),
        (7, 9),
        (15, 16),
        (31, 33),
        (64, 64),
        (100, 37),
        (256, 256),
        (333, 300),
        (512, 700),
        (1024, 1024),
        (1500, 900),
    ];
    for (la, lb) in shapes {
        let (a, b) = (limbs(la, 11 + la as u64), limbs(lb, 29 + lb as u64));
        let want = schoolbook(&a, &b);
        let prod = Product::new(la, lb, &t).unwrap();
        assert_eq!(prod.out_len(), la + lb - 1);
        assert!(prod.takes(la, lb));
        let mut scratch = vec![0xDEAD_BEEF; prod.scratch_len()];

        // Exact out_len: returns top limb.
        let mut least = vec![0xCAFE_BABE; prod.out_len()];
        let top = prod.mul(&a, &b, &mut least, &mut scratch).unwrap();
        assert_eq!(least, want[..la + lb - 1], "least limbs {la}x{lb}");
        assert_eq!(top, want[la + lb - 1], "top limb {la}x{lb}");

        // Longer out: writes top limb + zeros, returns 0.
        let mut whole = vec![u64::MAX; la + lb + 3];
        assert_eq!(prod.mul(&a, &b, &mut whole, &mut scratch).unwrap(), 0);
        assert_eq!(&whole[..la + lb], &want[..], "whole limbs {la}x{lb}");
        assert_eq!(&whole[la + lb..], &[0, 0, 0]);

        // All-ones worst case (unsigned max).
        let (ones_a, ones_b) = (vec![u64::MAX; la], vec![u64::MAX; lb]);
        prod.mul(&ones_a, &ones_b, &mut whole[..la + lb], &mut scratch).unwrap();
        assert_eq!(&whole[..la + lb], &ones_product(la.max(lb), la.min(lb))[..], "all-ones {la}x{lb}");

        // Balanced worst case: 0x7FFF_7FFF... and 0x8000_8000...
        let worst_a = vec![0x7FFF_7FFF_7FFF_7FFF; la];
        let worst_b = vec![0x8000_8000_8000_8000; lb];
        prod.mul(&worst_a, &worst_b, &mut whole[..la + lb], &mut scratch).unwrap();
        assert_eq!(&whole[..la + lb], &schoolbook(&worst_a, &worst_b)[..], "balanced worst {la}x{lb}");

        // Shorter operands and square on the same plan (`takes`).
        let (sa, sb) = (la.max(1) - la / 3, lb.max(1) - lb / 4);
        assert!(prod.takes(sa, sb));
        let mut short_out = vec![0u64; sa + sb];
        prod.mul(&a[..sa], &b[..sb], &mut short_out, &mut scratch).unwrap();
        assert_eq!(short_out, schoolbook(&a[..sa], &b[..sb]));

        let s = sa.min(sb);
        assert!(prod.takes(s, s));
        let mut sq_out = vec![0u64; 2 * s];
        prod.sqr(&a[..s], &mut sq_out, &mut scratch).unwrap();
        assert_eq!(sq_out, schoolbook(&a[..s], &a[..s]));
    }

    // Trailing zero limbs and empty operands.
    let mut a_tz = limbs(50, 99);
    a_tz.extend_from_slice(&[0, 0, 0, 0]);
    let mut b_tz = limbs(30, 101);
    b_tz.extend_from_slice(&[0, 0]);
    let prod = Product::new(a_tz.len(), b_tz.len(), &t).unwrap();
    let mut scratch = vec![0u64; prod.scratch_len()];
    let mut out = vec![u64::MAX; a_tz.len() + b_tz.len()];
    prod.mul(&a_tz, &b_tz, &mut out, &mut scratch).unwrap();
    assert_eq!(out, schoolbook(&a_tz, &b_tz));

    // All-zero operand.
    let zeros = vec![0u64; 40];
    let mut zout = vec![u64::MAX; zeros.len() + b_tz.len()];
    assert_eq!(prod.mul(&zeros, &b_tz, &mut zout, &mut scratch).unwrap(), 0);
    assert!(zout.iter().all(|&x| x == 0));

    // Empty plan.
    let empty = Product::new(0, 10, &t).unwrap();
    assert_eq!((empty.out_len(), empty.scratch_len()), (0, 0));
    assert!(empty.takes(0, 10) && empty.takes(10, 0) && !empty.takes(1, 1));
    let mut eout = [u64::MAX; 4];
    assert_eq!(empty.mul(&[], &[1, 2, 3], &mut eout, &mut []).unwrap(), 0);
    assert_eq!(eout, [0; 4]);
}

#[test]
fn test_large_products_in_release() {
    if cfg!(debug_assertions) {
        return;
    }
    let t = Tuning::default();
    // The largest square each odd part's transforms provably keep exact (`bound.rs`), 3823 limbs
    // the one where the norm bound, not the length, is the limit.
    for n in [4096usize, 3072, 2560, 3584, 2304, 3823, 2688, 3200, 3456, 2880] {
        let prod = Product::new(n, n, &t).unwrap();
        let mut scratch = vec![0u64; prod.scratch_len()];
        let mut out = vec![0u64; 2 * n];

        let ones = vec![u64::MAX; n];
        let (ret, err) = product_raw(&prod, &ones, None, &mut out, &mut scratch);
        assert_eq!(ret, 0);
        assert_eq!(out, ones_product(n, n), "all-ones square failed at n={n} (err={err})");
        assert!(err < 0.25, "high rounding error on all-ones square at n={n}: {err}");

        let (a, b) = (limbs(n, 7000 + n as u64), limbs(n, 8000 + n as u64));
        let (_, err_mul) = product_raw(&prod, &a, Some(&b), &mut out, &mut scratch);
        assert!(err_mul < 0.05, "random product rounding error too high at n={n}: {err_mul}");
        // Verify random product mod 2^64 - 1 (quick exact checksum).
        let mod_m = |xs: &[u64]| -> u64 {
            let mut acc = 0u128;
            for &x in xs {
                acc += x as u128;
            }
            while acc >= u64::MAX as u128 {
                acc = (acc & u64::MAX as u128) + (acc >> 64);
            }
            acc as u64
        };
        let ra = mod_m(&a) as u128;
        let rb = mod_m(&b) as u128;
        let expected_rem = ((ra * rb) % (u64::MAX as u128)) as u64;
        assert_eq!(mod_m(&out) % u64::MAX, expected_rem, "checksum mismatch at n={n}");
    }
}

#[test]
fn test_convolutions_match_naive() {
    let t = Tuning::default();
    for (la, lb) in [(1, 1), (1, 5), (4, 7), (16, 12), (45, 33), (120, 95), (256, 200)] {
        let (x, y) = (complex_vec(la, 500 + la as u64), complex_vec(lb, 600 + lb as u64));
        // Linear
        let lin = Convolution::new(Shape::Linear { a: la, b: lb }, &t).unwrap();
        assert_eq!(lin.len(), la + lb - 1);
        assert!(!lin.is_empty());
        let mut out = vec![Complex::ZERO; lin.len()];
        let mut scratch = vec![Complex::ZERO; lin.scratch_len()];
        lin.mul(&x, &y, &mut out, &mut scratch);
        let want = naive_conv(&x, &y, None);
        assert!(max_diff(&out, &want) / max_norm(&want) < 1e-12, "linear mul {la}x{lb}");

        // Shorter sequence on linear plan
        let s = la.min(lb);
        assert!(lin.takes(s, s));
        lin.sqr(&x[..s], &mut out, &mut scratch);
        let mut want_sq = naive_conv(&x[..s], &x[..s], None);
        want_sq.resize(lin.len(), Complex::ZERO);
        assert!(max_diff(&out, &want_sq) / max_norm(&want_sq) < 1e-12, "linear sqr {s} on {la}x{lb}");

        // Cyclic at least valid size >= max(la, lb)
        let n = Convolution::cyclic_len(la.max(lb)).unwrap();
        let cyc = Convolution::new(Shape::Cyclic { n }, &t).unwrap();
        assert_eq!(cyc.shape(), Shape::Cyclic { n });
        let mut cout = vec![Complex::ZERO; n];
        let mut cscratch = vec![Complex::ZERO; cyc.scratch_len()];
        cyc.mul(&x, &y, &mut cout, &mut cscratch);
        let cwant = naive_conv(&x, &y, Some(n));
        assert!(max_diff(&cout, &cwant) / max_norm(&cwant) < 1e-12, "cyclic mul n={n}");

        cyc.sqr(&x, &mut cout, &mut cscratch);
        let cwant_sq = naive_conv(&x, &x, Some(n));
        assert!(max_diff(&cout, &cwant_sq) / max_norm(&cwant_sq) < 1e-12, "cyclic sqr n={n}");
    }

    // Empty linear shape & error refusals.
    let empty = Convolution::new(Shape::Linear { a: 0, b: 5 }, &t).unwrap();
    assert!(empty.is_empty() && empty.scratch_len() == 0);
    empty.mul(&[], &complex_vec(5, 1), &mut [], &mut []);

    for bad in [0usize, 11, 13, 33, 35, 49, 63, 75, 81] {
        assert_eq!(Convolution::new(Shape::Cyclic { n: bad }, &t).unwrap_err(), FftError::NotASize { n: bad });
    }
    assert!(matches!(Convolution::new(Shape::Linear { a: usize::MAX, b: usize::MAX }, &t), Err(FftError::TooLarge { .. })));

    // Low-level dev::fft_convolution & dev::fft_sqr_convolution.
    for n in [4usize, 12, 20, 28, 36, 64] {
        let (a, b) = (complex_vec(n, 77 + n as u64), complex_vec(n, 88 + n as u64));
        let tw = dyn_fft_table(n);
        let (mut res, mut scr) = (vec![Complex::ZERO; n], vec![Complex::ZERO; n]);
        fft_convolution(&a, &b, &mut res, &tw, &mut scr, &t);
        let want = naive_conv(&a, &b, Some(n));
        assert!(max_diff(&res, &want) / max_norm(&want) < 1e-12);
        fft_sqr_convolution(&a, &mut res, &tw, &t);
        let want_sq = naive_conv(&a, &a, Some(n));
        assert!(max_diff(&res, &want_sq) / max_norm(&want_sq) < 1e-12);
    }
}

#[test]
fn test_spectra_match_naive() {
    let tunings = [Tuning::default(), Tuning::default().with_twist_run(16), Tuning::default().with_twist_run(1024)];
    for &min_len in &[1usize, 3, 5, 7, 9, 12, 20, 28, 36, 64, 150, 320] {
        let la = (min_len / 3).max(1);
        let lb = (min_len / 4).max(1);
        let x = complex_vec(la, 900 + min_len as u64);
        let y = complex_vec(lb, 950 + min_len as u64);
        let shift = min_len.saturating_sub(2 * lb).min(min_len / 3);

        for t in tunings {
            let plan = SpectrumPlan::new(Shape::Span { len: min_len }, &t).unwrap();
            assert_eq!(plan.shape(), Shape::Span { len: min_len });
            let w = plan.spectrum_len();
            let mut store = vec![Complex::ZERO; 4 * w];
            let mut parts = store.chunks_exact_mut(w);
            let (xs, ys, acc, prod_s) = (
                parts.next().unwrap(),
                parts.next().unwrap(),
                parts.next().unwrap(),
                parts.next().unwrap(),
            );
            let sx = plan.forward(&x, xs);
            let sy = plan.forward(&y, ys);

            // sum = x * y - 2.5 * shift(y^2, shift) + 0.5 * shift(x * y, 1 if fits)
            let mut sum = plan.zeroed(acc);
            sum.mul_add(&sx, &sy);
            sum.sqr_add_shifted(&sy, shift, 2.5, Sign::Minus);
            let s2 = usize::from(la + lb <= min_len);
            if s2 > 0 {
                sum.mul_add_shifted(&sx, &sy, s2, 0.5, Sign::Plus);
            }
            let bnd = sum.error_bound();
            let mut out = vec![Complex::ZERO; min_len];
            plan.invert(sum, &mut out);

            let mut want = vec![Complex::ZERO; min_len];
            for (k, c) in naive_conv(&x, &y, None).into_iter().enumerate() {
                want[k] += c;
            }
            for (k, c) in naive_conv(&y, &y, None).into_iter().enumerate() {
                want[k + shift] -= c.scale(2.5);
            }
            if s2 > 0 {
                for (k, c) in naive_conv(&x, &y, None).into_iter().enumerate() {
                    want[k + s2] += c.scale(0.5);
                }
            }
            assert!(
                max_diff(&out, &want) <= bnd + 1e-10 * max_norm(&want) && max_diff(&out, &want) / max_norm(&want) < 1e-11,
                "spectrum batch mismatch at min_len={min_len}, t={t:?}"
            );

            // mul_assign + invert_band (middle-product wrap test).
            let mut p = plan.forward(&x, prod_s);
            p.mul_assign(&sy);
            let from = (min_len / 3).min(min_len.saturating_sub(1));
            let band_len = min_len - from;
            let mut band = vec![Complex::ZERO; band_len];
            plan.invert_band(p, from, &mut band);
            let mut want_xy = naive_conv(&x, &y, None);
            want_xy.resize(min_len, Complex::ZERO);
            assert!(
                max_diff(&band, &want_xy[from..from + band_len]) / max_norm(&want_xy) < 1e-11,
                "invert_band mismatch at min_len={min_len}"
            );

            // square
            let mut sq_store = vec![Complex::ZERO; w];
            let mut sq = plan.forward(&y, &mut sq_store);
            sq.square();
            let mut sq_out = vec![Complex::ZERO; min_len];
            plan.invert(sq, &mut sq_out);
            let mut want_sq = naive_conv(&y, &y, None);
            want_sq.resize(min_len, Complex::ZERO);
            assert!(max_diff(&sq_out, &want_sq) / max_norm(&want_sq) < 1e-11, "spectrum square at min_len={min_len}");
        }
    }

    // Middle-product wrapping band test: long[2s-1] * short[s] on plan of 2s+1 points, reading [s-2..2s].
    let s = 40;
    let long = complex_vec(2 * s - 1, 1111);
    let short = complex_vec(s, 2222);
    let plan = SpectrumPlan::new(Shape::Span { len: 2 * s + 1 }, &Tuning::default()).unwrap();
    let w = plan.spectrum_len();
    let (mut a, mut b) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let mut p = plan.forward(&long, &mut a);
    p.mul_assign(&plan.forward(&short, &mut b));
    let from = s - 2;
    let len = s + 2;
    let mut band = vec![Complex::ZERO; len];
    plan.invert_band(p, from, &mut band);
    let full = naive_conv(&long, &short, None);
    assert!(max_diff(&band, &full[from..from + len]) / max_norm(&full) < 1e-11);
}

#[test]
fn test_lent_tables_leave_cache_alone() {
    let t = Tuning::default();
    let (a, b) = (limbs(120, 1), limbs(90, 2));
    let (cx, cy) = (complex_vec(90, 3), complex_vec(70, 4));

    // Warm/check cached plans DO touch cache.
    CACHE_FETCHES.with(|f| f.set(0));
    let p_cached = Product::new(a.len(), b.len(), &t).unwrap();
    let mut p_out_c = vec![0u64; a.len() + b.len()];
    let mut p_scr = vec![0u64; p_cached.scratch_len()];
    p_cached.mul(&a, &b, &mut p_out_c, &mut p_scr).unwrap();
    let c_cached = Convolution::new(Shape::Linear { a: cx.len(), b: cy.len() }, &t).unwrap();
    let mut c_out_c = vec![Complex::ZERO; c_cached.len()];
    let mut c_scr = vec![Complex::ZERO; c_cached.scratch_len()];
    c_cached.mul(&cx, &cy, &mut c_out_c, &mut c_scr);
    let s_cached = SpectrumPlan::new(Shape::Span { len: cx.len() + cy.len() }, &t).unwrap();
    let mut s_store = vec![Complex::ZERO; 2 * s_cached.spectrum_len()];
    let (s0, s1) = s_store.split_at_mut(s_cached.spectrum_len());
    let mut sp = s_cached.forward(&cx, s0);
    sp.mul_assign(&s_cached.forward(&cy, s1));
    let mut s_out_c = vec![Complex::ZERO; s_cached.len()];
    s_cached.invert(sp, &mut s_out_c);
    assert!(CACHE_FETCHES.with(|f| f.get()) >= 4);

    // Lent plans must leave CACHE_FETCHES at 0 and agree bit-for-bit!
    CACHE_FETCHES.with(|f| f.set(0));
    let mut p_tw = vec![0xAAAA_AAAA_AAAA_AAAA; Product::table_len(a.len(), b.len(), &t).unwrap()];
    let p_lent = Product::new_in(a.len(), b.len(), &mut p_tw, &t).unwrap();
    let mut p_out_l = vec![0u64; a.len() + b.len()];
    p_lent.mul(&a, &b, &mut p_out_l, &mut p_scr).unwrap();

    let shape = Shape::Linear { a: cx.len(), b: cy.len() };
    let mut c_tw = vec![Complex::new(f64::NAN, f64::NAN); Convolution::table_len(shape).unwrap()];
    let c_lent = Convolution::new_in(shape, &mut c_tw, &t).unwrap();
    let mut c_out_l = vec![Complex::ZERO; c_lent.len()];
    c_lent.mul(&cx, &cy, &mut c_out_l, &mut c_scr);

    let s_shape = Shape::Span { len: cx.len() + cy.len() };
    let mut s_tw = vec![Complex::new(f64::NAN, f64::NAN); SpectrumPlan::table_len(s_shape).unwrap()];
    let s_lent = SpectrumPlan::new_in(s_shape, &mut s_tw, &t).unwrap();
    let (s0, s1) = s_store.split_at_mut(s_lent.spectrum_len());
    let mut sp = s_lent.forward(&cx, s0);
    sp.mul_assign(&s_lent.forward(&cy, s1));
    let mut s_out_l = vec![Complex::ZERO; s_lent.len()];
    s_lent.invert(sp, &mut s_out_l);

    assert_eq!(CACHE_FETCHES.with(|f| f.get()), 0, "lent plans touched the global cache");
    assert_eq!(p_out_l, p_out_c);
    assert_eq!(c_out_l, c_out_c);
    assert_eq!(s_out_l, s_out_c);

    // Also verify SliceFftTwiddles matches DynFftTwiddles across all sizes.
    for n in all_test_sizes(256) {
        let mut buf = vec![Complex::ZERO; crate::size::fft_table_points(n)];
        let lent = SliceFftTwiddles::build(n, &mut buf);
        let cached = dyn_fft_table(n);
        let x = complex_vec(n, 1234 + n as u64);
        let (mut a, mut b) = (x.clone(), x);
        fft::<FftForward>(&mut a, &lent, &t);
        fft::<FftForward>(&mut b, &cached, &t);
        assert_eq!(a, b, "lent vs cached forward mismatch at n={n}");
    }
}

// Every sub-table of `tw` (for `n` points) starts on a 64-byte boundary.
fn assert_tables_aligned(tw: &impl crate::twiddles::Tables, n: usize, what: &str) {
    let (outer, _) = crate::twiddles::stages(n);
    let stages = outer.into_iter().filter(|&(radix, _)| radix != 0).map(|(radix, len)| tw.stage(radix, len));
    for table in [tw.top_rad2(), tw.core_even()].into_iter().chain(stages) {
        assert!(table.is_empty() || (table.as_ptr() as usize).is_multiple_of(64), "{what} tables of {n} points off a 64-byte boundary");
    }
}

// The index of a 64-byte boundary in `v`, from which offsets reach every start a caller can lend.
fn boundary<T>(v: &[T]) -> usize {
    (v.as_ptr() as usize).wrapping_neg() % 64 / core::mem::size_of::<T>()
}

#[test]
fn test_buffers_align_wherever_they_start() {
    use crate::simd::as_complex_mut;
    use crate::twiddles::{dyn_product_tables, ProductLent};
    let t = Tuning::default();

    // Tables, lent from every start (and at 8 bytes off 16, through `u64` words) and cached.
    for n in all_test_sizes(1 << 12).into_iter().chain([3 << 13, 45 << 10, 1 << 16]) {
        let need = crate::size::fft_table_points(n);
        let mut words = vec![0u64; 2 * need + 16];
        let at = boundary(&words);
        for off in 0..8 {
            let buf = &mut as_complex_mut(&mut words[at + off..])[..need];
            let lent = SliceFftTwiddles::build(n, buf);
            if off % 2 == 0 {
                assert_tables_aligned(&lent, n, "lent");
            }
        }
        assert_tables_aligned(&dyn_fft_table(n), n, "cached");
    }
    for (la, lb) in [(1, 1), (5, 7), (120, 90), (300, 301), (1000, 7), (2048, 2048)] {
        let digits = Product::new(la, lb, &t).unwrap().digits();
        let need = Product::table_len(la, lb, &t).unwrap();
        let mut words = vec![0u64; need + 16];
        let at = boundary(&words);
        for off in 0..8 {
            let lent = ProductLent::build(digits, &mut words[at + off..at + off + need]);
            assert_tables_aligned(&lent.complex, digits / 2, "lent product");
            assert_eq!(lent.recombine.as_ptr() as usize % 64, 0, "lent recombine roots off a 64-byte boundary");
        }
        let (tw, rec) = dyn_product_tables(digits / 2);
        assert_tables_aligned(&tw, digits / 2, "cached product");
        assert_eq!(rec.as_ptr() as usize % 64, 0, "cached recombine roots off a 64-byte boundary");
    }

    // Every start of exactly `*_len` buffers computes the same bits.
    let (a, b) = (limbs(300, 1), limbs(301, 2));
    let want = schoolbook(&a, &b);
    let need = (Product::table_len(a.len(), b.len(), &t).unwrap(), Product::new(a.len(), b.len(), &t).unwrap().scratch_len());
    let (mut tables, mut scratch) = (vec![0u64; need.0 + 16], vec![0u64; need.1 + 16]);
    let (ta, sa) = (boundary(&tables), boundary(&scratch));
    for t_off in 0..8 {
        let p = Product::new_in(a.len(), b.len(), &mut tables[ta + t_off..ta + t_off + need.0], &t).unwrap();
        for s_off in 0..8 {
            let mut out = vec![0u64; a.len() + b.len()];
            p.mul(&a, &b, &mut out, &mut scratch[sa + s_off..sa + s_off + need.1]).unwrap();
            assert_eq!(out, want, "a product with tables at +{t_off} and scratch at +{s_off} words");
        }
    }

    let (cx, cy) = (complex_vec(90, 3), complex_vec(70, 4));
    for shape in [Shape::Linear { a: cx.len(), b: cy.len() }, Shape::Cyclic { n: 96 }] {
        let cached = Convolution::new(shape, &t).unwrap();
        let mut want = vec![Complex::ZERO; cached.len()];
        cached.mul(&cx, &cy, &mut want, &mut vec![Complex::ZERO; cached.scratch_len()]);
        let need = (Convolution::table_len(shape).unwrap(), cached.scratch_len());
        let (mut tables, mut scratch) = (vec![Complex::ZERO; need.0 + 8], vec![Complex::ZERO; need.1 + 8]);
        let (ta, sa) = (boundary(&tables), boundary(&scratch));
        for t_off in 0..4 {
            let c = Convolution::new_in(shape, &mut tables[ta + t_off..ta + t_off + need.0], &t).unwrap();
            for s_off in 0..4 {
                let mut out = vec![Complex::ZERO; c.len()];
                c.mul(&cx, &cy, &mut out, &mut scratch[sa + s_off..sa + s_off + need.1]);
                assert_eq!(out, want, "a convolution of {shape:?} with tables at +{t_off} and scratch at +{s_off} points");
            }
        }
    }

    let plan = SpectrumPlan::new(Shape::Span { len: cx.len() + cy.len() }, &t).unwrap();
    let w = plan.spectrum_len();
    let mut want = vec![Complex::ZERO; plan.len()];
    let (mut s0, mut s1) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let mut sp = plan.forward(&cx, &mut s0);
    sp.mul_assign(&plan.forward(&cy, &mut s1));
    plan.invert(sp, &mut want);
    let mut store = vec![Complex::ZERO; 2 * w + 8];
    let at = boundary(&store);
    for off in 0..4 {
        let (s0, s1) = store[at + off..at + off + 2 * w].split_at_mut(w);
        let mut sp = plan.forward(&cx, s0);
        sp.mul_assign(&plan.forward(&cy, s1));
        let mut out = vec![Complex::ZERO; plan.len()];
        plan.invert(sp, &mut out);
        assert_eq!(out, want, "spectra at +{off} points");
    }
}

#[test]
fn test_plans_are_within_their_linear_bounds() {
    let t = Tuning::default();
    assert_eq!(Product::TABLE_SLOPE % 2, 0);
    assert_eq!(Product::SCRATCH_SLOPE % 2, 0);
    assert_eq!(Convolution::TABLE_SLOPE % 2, 0);
    assert_eq!(Convolution::SCRATCH_SLOPE % 2, 0);
    assert_eq!(SpectrumPlan::TABLE_SLOPE % 2, 0);
    assert_eq!(SpectrumPlan::SPECTRUM_SLOPE % 2, 0);

    let mut points = vec![0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    for s in all_test_sizes(1 << 16) {
        points.push(s.saturating_sub(1));
        points.push(s);
        points.push(s + 1);
    }
    for &l in &points {
        // Product with a + b == l (split roughly in half when l >= 2).
        if l >= 2 {
            let (a, b) = (l / 2, l - l / 2);
            match Product::new(a, b, &t) {
                Ok(p) => {
                    let tw = Product::table_len(a, b, &t).unwrap();
                    assert!(tw <= Product::TABLE_SLOPE * l / 2 + Product::TABLE_EXTRA, "Product table bound at l={l}");
                    assert!(p.scratch_len() <= Product::SCRATCH_SLOPE * l / 2 + Product::SCRATCH_EXTRA, "Product scratch bound at l={l}");
                }
                Err(e) => {
                    assert_eq!(e, FftError::Imprecise { len_a: a, len_b: b });
                    assert_eq!(Product::table_len(a, b, &t), Err(e));
                }
            }
            assert!(find_product_digits(4 * l).unwrap() >= 4 * l);
        }
        // Linear Convolution with a + b == l.
        let (a, b) = (l / 2, l - l / 2);
        let shape = Shape::Linear { a, b };
        let c = Convolution::new(shape, &t).unwrap();
        let ctw = Convolution::table_len(shape).unwrap();
        assert!(ctw <= Convolution::TABLE_SLOPE * l / 2 + Convolution::TABLE_EXTRA, "Convolution table bound at l={l}");
        assert!(c.scratch_len() <= Convolution::SCRATCH_SLOPE * l / 2 + Convolution::SCRATCH_EXTRA, "Convolution scratch bound at l={l}");

        // SpectrumPlan with Span { len: l }.
        let s_shape = Shape::Span { len: l };
        let sp = SpectrumPlan::new(s_shape, &t).unwrap();
        let stw = SpectrumPlan::table_len(s_shape).unwrap();
        assert!(stw <= SpectrumPlan::TABLE_SLOPE * l / 2 + SpectrumPlan::TABLE_EXTRA, "Spectrum table bound at l={l}");
        assert!(sp.spectrum_len() <= SpectrumPlan::SPECTRUM_SLOPE * l / 2 + SpectrumPlan::SPECTRUM_EXTRA, "Spectrum bound at l={l}");
        assert!(find_fft_size(l).unwrap() >= l.max(1));
    }
}

#[test]
fn test_any_tuning_gives_the_same_results() {
    // Public API of Tuning: preset, Default, NAMES, with_named, named, Debug.
    let base = Tuning::preset(1);
    assert_eq!(base, Tuning::default());
    assert_eq!(format!("{base:?}"), "Tuning::preset(1)");
    for &name in Tuning::NAMES {
        assert!(base.named(name).is_some(), "missing named field {name}");
    }
    assert!(base.with_named("nonexistent", Some(1)).is_none());
    assert!(base.with_named("leaf_log", None).is_none());
    assert_eq!(base.with_named("prefetch_from", None).unwrap().prefetch_from(), None);
    assert_eq!(format!("{:?}", base.with_leaf_log(12)), "Tuning::preset(1).with_leaf_log(12)");

    // Every tuning must produce identical limbs and closely matching spectra/convolutions.
    let (a, b) = (limbs(400, 12), limbs(350, 13));
    let (cx, cy) = (complex_vec(200, 14), complex_vec(180, 15));
    let want_prod = schoolbook(&a, &b);
    let want_conv = naive_conv(&cx, &cy, None);

    let rounds: usize = std::env::var("FFT_FUZZ").ok().and_then(|s| s.parse().ok()).unwrap_or(32);
    let mut rng = StdRng::seed_from_u64(0xF00D_CAFE);

    for r in 0..rounds {
        let mut t = base;
        for &name in Tuning::ALL_NAMES {
            let val = match r {
                0 => Some(0),
                1 => Some(usize::MAX),
                _ if rng.gen_bool(0.3) => None,
                _ => Some(rng.gen_range(0..=1 << 20)),
            };
            if let Some(updated) = t.with_any_named(name, val) {
                t = updated;
            }
        }
        let prod = Product::new(a.len(), b.len(), &t).unwrap();
        let mut out = vec![0u64; a.len() + b.len()];
        let mut scr = vec![0u64; prod.scratch_len()];
        prod.mul(&a, &b, &mut out, &mut scr).unwrap();
        assert_eq!(out, want_prod, "Product mismatch under {t:?}");

        let conv = Convolution::new(Shape::Linear { a: cx.len(), b: cy.len() }, &t).unwrap();
        let mut cout = vec![Complex::ZERO; conv.len()];
        let mut cscr = vec![Complex::ZERO; conv.scratch_len()];
        conv.mul(&cx, &cy, &mut cout, &mut cscr);
        assert!(max_diff(&cout, &want_conv) / max_norm(&want_conv) < 1e-11, "Convolution mismatch under {t:?}");

        let sp = SpectrumPlan::new(Shape::Span { len: cx.len() + cy.len() }, &t).unwrap();
        let w = sp.spectrum_len();
        let mut store = vec![Complex::ZERO; 3 * w];
        let (s0, rest) = store.split_at_mut(w);
        let (s1, s2) = rest.split_at_mut(w);
        let (fx, fy) = (sp.forward(&cx, s0), sp.forward(&cy, s1));
        let mut sum = sp.zeroed(s2);
        sum.mul_add_shifted(&fx, &fy, 1, 1.0, Sign::Plus);
        let mut sout = vec![Complex::ZERO; sp.len()];
        sp.invert(sum, &mut sout);
        assert!(max_diff(&sout[1..], &want_conv) / max_norm(&want_conv) < 1e-11, "Spectrum mismatch under {t:?}");
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "does not take")]
fn test_product_panics_on_too_long_operands() {
    let t = Tuning::default();
    let p = Product::new(4, 4, &t).unwrap();
    let mut out = vec![0u64; 100];
    let mut scr = vec![0u64; p.scratch_len()];
    p.mul(&[1; 50], &[1; 50], &mut out, &mut scr).unwrap();
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "what wraps")]
fn test_spectrum_panics_on_wrapped_band() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 8 }, &t).unwrap();
    let w = plan.spectrum_len();
    let (mut a, mut b) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let mut s = plan.forward(&[Complex::ONE; 6], &mut a);
    s.mul_assign(&plan.forward(&[Complex::ONE; 6], &mut b));
    assert!(s.will_wrap(2));
    let mut out = [Complex::ZERO; 4];
    // reach = 11, len = 8, from = 2 => 2 + 8 = 10 < 11 -> wraps!
    plan.invert_band(s, 2, &mut out);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[should_panic(expected = "Shape::Cyclic")]
fn test_spectrum_conj_panics_on_linear_plan() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 8 }, &t).unwrap();
    let mut buf = vec![Complex::ZERO; plan.spectrum_len()];
    let mut s = plan.forward(&[Complex::ONE, Complex::new(2.0, 1.0)], &mut buf);
    s.conj();
}

#[test]
fn test_spectrum_expanded_operations_and_edge_cases() {
    let t = Tuning::default();

    // 1. Empty Span / Linear plan edge cases (zero table_len, zero spectrum_len, empty invert_exact).
    for empty_shape in [Shape::Span { len: 0 }, Shape::Linear { a: 0, b: 5 }] {
        let p = SpectrumPlan::new(empty_shape, &t).unwrap();
        assert!(p.is_empty() && p.spectrum_len() == 0);
        assert_eq!(SpectrumPlan::table_len(empty_shape).unwrap(), 0);
        assert!(p.takes(0) && !p.takes(1));
        let mut s = p.forward(&[], &mut []);
        s.scale(2.0);
        s.neg();
        s.shift(3);
        s.square();
        assert!(s.is_zero() && s.error_bound() == 0.0);
        p.invert_exact(s, &mut []).unwrap();
    }

    // 2. Cyclic plan refusal on non-size, cyclic_len, wraparound without panic, conj & correlation.
    assert_eq!(SpectrumPlan::new(Shape::Cyclic { n: 11 }, &t).unwrap_err(), FftError::NotASize { n: 11 });
    let n = SpectrumPlan::cyclic_len(11).unwrap();
    assert_eq!(n, 12);
    let cyc = SpectrumPlan::new(Shape::Cyclic { n }, &t).unwrap();
    let w = cyc.spectrum_len();
    let (mut b0, mut b1, mut b2) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let x = [Complex::new(1.0, 2.0), Complex::new(-3.0, 1.0), Complex::new(4.0, -2.0), Complex::new(0.0, 5.0)];
    let y = [Complex::new(2.0, -1.0), Complex::new(3.0, 4.0), Complex::new(-1.0, 2.0)];
    let sx = cyc.forward(&x, &mut b0);
    let sy = cyc.forward(&y, &mut b1);
    let mut s = cyc.zeroed(&mut b2);
    s.copy_from(&sx);
    s.mul_conj_assign(&sy);
    assert!(!s.will_wrap(0));
    let mut got = vec![Complex::ZERO; n];
    cyc.invert_exact(s, &mut got).unwrap();
    let mut want = vec![Complex::ZERO; n];
    for (i, &xi) in x.iter().enumerate() {
        for (j, &yj) in y.iter().enumerate() {
            want[(i + n - j) % n] += xi * yj.conj();
        }
    }
    assert_eq!(got, want);

    // conj alone: F^{-1}(conj(F(x)))[k] = conj(x[-k mod n])
    let mut sc = cyc.forward(&x, &mut b2);
    sc.conj();
    cyc.invert_exact(sc, &mut got).unwrap();
    for (k, &got_k) in got.iter().enumerate() {
        let src_idx = (n - k) % n;
        let expected = if src_idx < x.len() { x[src_idx].conj() } else { Complex::ZERO };
        assert_eq!(got_k, expected);
    }

    // 3. Linear ops: add_assign, sub_assign, add_shifted, neg, scale, scale_complex, shift,
    //    mul_sub, sqr_add, sqr_sub, clear, copy_from, forward_real, forward_i64, forward_into.
    let plan = SpectrumPlan::new(Shape::Span { len: 16 }, &t).unwrap();
    let pw = plan.spectrum_len();
    let (mut a_buf, mut b_buf, mut c_buf, mut d_buf) = (
        vec![Complex::ZERO; pw],
        vec![Complex::ZERO; pw],
        vec![Complex::ZERO; pw],
        vec![Complex::ZERO; pw],
    );
    let ai = [1i64, -2, 3, 4];
    let bi = [5i64, 0, -1, 2];
    let af: Vec<f64> = ai.iter().map(|&v| v as f64).collect();
    let mut sa = plan.forward_real(&af, &mut a_buf);
    let sb = plan.forward_i64(&bi, &mut b_buf);
    // Test reload via forward_i64_into & forward_into
    plan.forward_i64_into(&ai, &mut sa);

    // Build: (2 * shift(a, 1) - b) + (a^2 - b^2) - a*b
    let mut acc = plan.zeroed(&mut c_buf);
    acc.copy_from(&sa);
    acc.shift(1);
    acc.scale(2.0);
    acc.sub_assign(&sb);
    acc.sqr_add(&sa);
    acc.sqr_sub(&sb);
    acc.mul_sub(&sa, &sb);
    // Double check neg + add_assign cancels to 0!
    let mut mirror = plan.zeroed(&mut d_buf);
    mirror.copy_from(&acc);
    mirror.neg();
    mirror.add_assign(&acc);
    let mut z_out = [99i64; 16];
    plan.invert_i64(mirror, &mut z_out).unwrap();
    assert_eq!(z_out, [0i64; 16]);

    let mut out_i64 = [0i64; 16];
    plan.invert_i64(acc, &mut out_i64).unwrap();
    let mut want_i64 = [0i64; 16];
    for (i, &v) in ai.iter().enumerate() { want_i64[i + 1] += 2 * v; }
    for (i, &v) in bi.iter().enumerate() { want_i64[i] -= v; }
    for (i, &u) in ai.iter().enumerate() {
        for (j, &v) in ai.iter().enumerate() { want_i64[i + j] += u * v; }
    }
    for (i, &u) in bi.iter().enumerate() {
        for (j, &v) in bi.iter().enumerate() { want_i64[i + j] -= u * v; }
    }
    for (i, &u) in ai.iter().enumerate() {
        for (j, &v) in bi.iter().enumerate() { want_i64[i + j] -= u * v; }
    }
    assert_eq!(out_i64, want_i64);

    // scale_complex with Gaussian integer scalar (2 + 3i)
    let mut gc = plan.forward_i64(&ai, &mut c_buf);
    gc.scale_complex(Complex::new(2.0, 3.0));
    assert!(gc.is_exact_int() && !gc.is_exact_real());
    let mut g_out = [Complex::ZERO; 16];
    plan.invert_exact(gc, &mut g_out).unwrap();
    for (i, &v) in ai.iter().enumerate() {
        assert_eq!(g_out[i], Complex::new((2 * v) as f64, (3 * v) as f64));
    }

    // Repeated square() saturates `reach` without overflowing usize!
    let mut rep = cyc.forward_i64(&[1, 1], &mut b2);
    for _ in 0..70 {
        rep.square();
    }
    assert_eq!(rep.reach(), usize::MAX);
}
