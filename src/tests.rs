//! Comprehensive unit tests for `bigbits-fft` (runs under `std`).

use crate::dev::{
    dyn_fft_table, fft, fft_convolution, fft_lanes, fft_natural_order, fft_sqr_convolution,
    fft_transform_order, find_fft_size, find_product_digits, product_raw, FftBackward, FftForward,
    FftSpectrum, SliceFftTwiddles, FFT_ODD_PARTS,
};
use crate::simd::{cap_lanes, max_nan, root_dd, round_ties_even, round_ties_even_soft, Complex};
use crate::twiddles::{Tables, CACHE_FETCHES};
use crate::{Convolution, FftError, Product, Shape, Sign, SpectrumPlan, Tuning};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen()).collect()
}

fn complex_vec(len: usize, seed: u64) -> Vec<Complex> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..len).map(|_| Complex::new(rng.gen_range(-10.0..10.0), rng.gen_range(-10.0..10.0))).collect()
}

fn max_diff(a: &[Complex], b: &[Complex]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x.re - y.re).hypot(x.im - y.im)).fold(0.0f64, f64::max)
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

// `(2^(64 l) - 1) * (2^(64 m) - 1)` in `l + m` limbs (`l >= m >= 1`).
fn ones_product(l: usize, m: usize) -> Vec<u64> {
    let mut want = vec![u64::MAX; l + m];
    want[0] = 1;
    want[1..m].fill(0);
    want[l] = u64::MAX - 1;
    want
}

pub(crate) fn conv_by<T: Copy, O: Copy>(
    a: &[T],
    b: &[T],
    cyclic: Option<usize>,
    zero: O,
    mut madd: impl FnMut(&mut O, T, T),
) -> Vec<O> {
    let len = cyclic.unwrap_or((a.len() + b.len()).saturating_sub(1));
    let mut out = vec![zero; len];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            madd(&mut out[cyclic.map_or(i + j, |n| (i + j) % n)], x, y);
        }
    }
    out
}

fn naive_conv(a: &[Complex], b: &[Complex], cyclic: Option<usize>) -> Vec<Complex> {
    conv_by(a, b, cyclic, Complex::ZERO, |acc, x, y| *acc += x * y)
}

pub(crate) fn test_sizes(max: usize, min_twos: u32) -> Vec<usize> {
    let mut sizes: Vec<usize> = FFT_ODD_PARTS
        .iter()
        .flat_map(|&o| (min_twos..=o.leading_zeros()).map(move |t| o << t).take_while(move |&m| m <= max))
        .collect();
    sizes.sort_unstable();
    sizes
}

#[test]
fn test_round_ties_even_matches_std() {
    for round_ties_even in [round_ties_even, round_ties_even_soft] {
        round_ties_even_matches_std(round_ties_even);
    }
}

fn round_ties_even_matches_std(round_ties_even: fn(f64) -> f64) {
    let cases: &[f64] = &[
        0.0,
        0.25,
        0.5,
        0.5000000000000001,
        0.49999999999999994,
        1.5,
        2.5,
        3.5,
        4.5,
        1e-308,
        f64::from_bits(1),
        ((1u64 << 52) - 1) as f64 + 0.5,
        ((1u64 << 51) - 1) as f64 + 0.5,
        (1u64 << 51) as f64 + 0.5,
        (1u64 << 52) as f64,
        (1u64 << 53) as f64,
        1e30,
        f64::INFINITY,
    ];
    for &c in cases {
        for x in [c, -c] {
            assert_eq!(round_ties_even(x).to_bits(), x.round_ties_even().to_bits(), "mismatch at {x:?}");
        }
    }
    assert!(round_ties_even(f64::NAN).is_nan());

    let mut rng = StdRng::seed_from_u64(42);
    for _ in 0..10_000 {
        let x: f64 = rng.gen_range(-1e15..1e15);
        assert_eq!(round_ties_even(x).to_bits(), x.round_ties_even().to_bits(), "random mismatch at {x:?}");
    }
    // Random bit patterns (every exponent, subnormals and both signs), and halfway points by exponent.
    for _ in 0..100_000 {
        let x = f64::from_bits(rng.gen());
        if !x.is_nan() {
            assert_eq!(round_ties_even(x).to_bits(), x.round_ties_even().to_bits(), "bits mismatch at {x:?}");
        }
    }
    for e in 0..54 {
        let half = (1u64 << e) as f64 - 0.5;
        for x in [half, half + 1.0, -half, -half - 1.0] {
            assert_eq!(round_ties_even(x).to_bits(), x.round_ties_even().to_bits(), "halfway mismatch at {x:?}");
        }
    }
}

#[test]
fn test_max_nan_propagates_nan() {
    assert!(max_nan(f64::NAN, 1.0).is_nan());
    assert!(max_nan(1.0, f64::NAN).is_nan());
    assert!(max_nan(f64::NAN, f64::NAN).is_nan());
    assert!(max_nan(f64::NAN, f64::INFINITY).is_nan());
    assert!(max_nan(f64::NEG_INFINITY, f64::NAN).is_nan());
    for (a, b) in [(1.0, 2.0), (2.0, 1.0), (-3.0, -0.5), (0.0, f64::INFINITY), (f64::NEG_INFINITY, -1e300), (5.0, 5.0)] {
        assert_eq!(max_nan(a, b), a.max(b), "max_nan({a}, {b})");
    }
}

#[test]
fn test_shuffle_tables() {
    use crate::simd::{lanes_512, AVX512_ORDER};

    let mut inp = [0usize; 16];
    for l in 0..8 {
        inp[l] = AVX512_ORDER[l];
        inp[8 + l] = 8 + AVX512_ORDER[l];
    }
    for h in [1usize, 2] {
        let sp = lanes_512(h, false);
        let jn = lanes_512(h, true);
        let (mut first, mut second) = ([0usize; 8], [0usize; 8]);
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
    let std_avx2 = std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("avx2");
    let std_fma = std::is_x86_feature_detected!("fma");
    let std_avx512 = std_avx2
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    assert_eq!(found & cpu::AVX2 != 0, std_avx2, "AVX2 mismatch against std");
    assert_eq!(found & cpu::AVX2_FMA != 0, std_avx2 && std_fma, "AVX2+FMA mismatch against std");
    assert_eq!(found & cpu::AVX512F != 0, std_avx512, "AVX-512 mismatch against std");
}

// COR-L1: YMM code needs CPUID's AVX bit, and the AVX-512 kernels (which also run AVX2 code) need AVX2.
#[test]
fn test_cpu_decode_requires_avx_before_avx2_and_avx2_before_avx512() {
    use crate::simd::cpu::*;
    let one = XSAVE | OSXSAVE | AVX | FMA | F16C;
    let seven = AVX2_BIT | AVX512_BITS;
    let xcr0 = XCR0_YMM | XCR0_ZMM | 1;
    let all = AVX2 | AVX2_FMA | AVX512F;
    assert_eq!(decode(7, one, seven, xcr0), all);
    assert_eq!(decode(0x20, one, seven, xcr0), all);
    assert_eq!(decode(6, one, seven, xcr0), 0, "no leaf 7");
    assert_eq!(decode(7, one & !XSAVE, seven, xcr0), 0, "no XSAVE");
    assert_eq!(decode(7, one & !OSXSAVE, seven, xcr0), 0, "no OSXSAVE");
    assert_eq!(decode(7, one, seven, 0x3), 0, "OS saves no YMM state");
    assert_eq!(decode(7, one, seven, XCR0_YMM | 1), AVX2 | AVX2_FMA, "OS saves no ZMM state");
    assert_eq!(decode(7, one & !AVX, seven, xcr0), 0, "AVX2 and AVX-512 without AVX");
    assert_eq!(decode(7, one, AVX512_BITS, xcr0), 0, "AVX-512 without AVX2");
    assert_eq!(decode(7, one & !FMA, seven, xcr0), AVX2, "no FMA");
    assert_eq!(decode(7, one & !F16C, seven, xcr0), AVX2 | AVX2_FMA, "no F16C");
    assert_eq!(decode(7, one, AVX2_BIT, xcr0), AVX2 | AVX2_FMA, "no AVX-512F");
    assert_eq!(decode(7, one, AVX2_BIT | AVX512F_BIT | AVX512VL_BIT, xcr0), AVX2 | AVX2_FMA, "no AVX-512DQ");
    assert_eq!(decode(7, one, AVX2_BIT | AVX512F_BIT | AVX512DQ_BIT, xcr0), AVX2 | AVX2_FMA, "no AVX-512VL");
}

// COR-L3 / PERF2-L4: each lane cap selects the backend it names wherever the CPU (or build) has it, so
// the per-backend tests reach AVX2 unfused, AVX2+FMA and AVX-512F, not just scalar and native.
#[test]
fn test_lane_caps_select_every_backend() {
    use crate::simd::dispatch_mode;
    let mode_at = |cap| {
        cap_lanes(cap);
        dispatch_mode()
    };
    assert_eq!(mode_at(1), 1, "scalar");
    #[cfg(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        assert_eq!(mode_at(2), 2, "2-lane SIMD");
        assert_eq!(mode_at(usize::MAX), 2, "native");
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    assert_eq!(mode_at(usize::MAX), 1, "native");
    #[cfg(target_arch = "x86_64")]
    {
        let fixed = cfg!(all(target_feature = "avx2", target_feature = "fma"));
        let avx2 = fixed || (std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("avx2"));
        let fma = fixed || (avx2 && std::is_x86_feature_detected!("fma"));
        let avx512 = cfg!(target_feature = "avx512f")
            || (fma
                && std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("f16c"));
        assert_eq!(mode_at(2), 1, "x86-64 has no 2-lane backend");
        if avx2 {
            assert_eq!(mode_at(3), 3, "AVX2 unfused");
        }
        if fma {
            assert_eq!(mode_at(4), 4, "AVX2+FMA");
        }
        if avx512 {
            assert_eq!(mode_at(8), 8, "AVX-512F");
        }
        let widest = if cfg!(target_feature = "avx512f") || (!fixed && avx512) {
            8
        } else if fma {
            4
        } else if avx2 {
            3
        } else {
            1
        };
        assert_eq!(mode_at(usize::MAX), widest, "uncapped");
        let production = widest;
        assert_eq!(crate::simd::routed(widest), production, "production");
        assert_eq!(mode_at(production), production, "production backend under its own cap");
    }
    // `backends()` (what the per-backend tests loop over) lists each distinct backend once, the
    // uncapped one last.
    let listed: Vec<usize> = crate::simd::backends().iter().map(|&(cap, _)| mode_at(cap)).collect();
    let mut want: Vec<usize> = [1, 2, 3, 4, 8].into_iter().filter(|&mode| mode_at(mode) == mode).collect();
    let native = mode_at(usize::MAX);
    want.retain(|&mode| mode != native);
    want.push(native);
    assert_eq!(listed, want, "backends()");
    cap_lanes(usize::MAX);
}

// PERF2-L4 / COR-L3: tests that loop over a fixed caps list (`[1, 2, 4, usize::MAX]`, `[1, usize::MAX]`)
// meant lane counts with `usize::MAX` as the widest backend. Routing AVX-512F CPUs to AVX2+FMA in
// production must not change what those caps select, or such lists silently stop running AVX-512.
#[test]
fn test_fixed_cap_lists_keep_their_backends() {
    use crate::simd::{capped, routed};
    // The lane-count caps as they were before PERF2-L4 (3 = AVX2 unfused has 4 lanes).
    let before = |widest: usize, cap: usize| {
        let lanes = if widest == 3 { 4 } else { widest };
        if lanes <= cap {
            widest
        } else if lanes == 8 && cap >= 4 {
            4
        } else {
            1
        }
    };
    for widest in [1, 2, 3, 4, 8] {
        for cap in [1, 2, 4, usize::MAX] {
            cap_lanes(cap);
            assert_eq!(capped(widest), before(widest, cap), "cap {cap} with widest backend {widest}");
        }
    }
    cap_lanes(usize::MAX);
    for mode in [1, 2, 3, 4] {
        assert_eq!(routed(mode), mode);
    }
    assert_eq!(routed(8), 8);
}

// Exactly `r * r >= y` for positive finite `r` and `y`, in integers.
fn square_at_least(r: f64, y: f64) -> bool {
    fn parts(x: f64) -> (u128, i32) {
        let bits = x.to_bits();
        let (exp, frac) = ((bits >> 52) as i32, (bits & ((1u64 << 52) - 1)) as u128);
        if exp == 0 {
            (frac, -1074)
        } else {
            (frac | (1u128 << 52), exp - 1075)
        }
    }
    let ((mr, er), (my, ey)) = (parts(r), parts(y));
    let (a, ea, b, eb) = (mr * mr, 2 * er, my, ey);
    let (ta, tb) = (127 - a.leading_zeros() as i32 + ea, 127 - b.leading_zeros() as i32 + eb);
    if ta != tb {
        return ta > tb;
    }
    if ea >= eb {
        a << (ea - eb) >= b
    } else {
        a >= b << (eb - ea)
    }
}

// The `f64`s `up_sqrt` is held to: every binade edge, subnormals, `f64::MAX`, exact squares and their
// neighbours, rounded squares and their neighbours, and random bit patterns.
fn up_sqrt_samples() -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(0x5157);
    let mut xs = vec![f64::MAX, f64::MIN_POSITIVE, f64::EPSILON, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 1e300, 1e-300];
    let pow2 = |k: i32| if k >= -1022 { f64::from_bits(((k + 1023) as u64) << 52) } else { f64::from_bits(1u64 << (k + 1074)) };
    let neighbours = |xs: &mut Vec<f64>, x: f64| {
        if x == 0.0 {
            return;
        }
        for x in [f64::from_bits(x.to_bits() - 1), x, f64::from_bits(x.to_bits() + 1)] {
            if x > 0.0 && x.is_finite() {
                xs.push(x);
            }
        }
    };
    for k in -1074..=1023 {
        neighbours(&mut xs, pow2(k));
    }
    for bits in 1..=64u64 {
        xs.push(f64::from_bits(bits));
        xs.push(f64::from_bits((1u64 << 52) - bits));
    }
    let count = if cfg!(debug_assertions) { 4_000 } else { 60_000 };
    for _ in 0..count {
        // An exact square: a 26-bit significand at any exponent whose square is a normal `f64`.
        let r = (rng.gen_range(1u64..1 << 26) as f64) * pow2(rng.gen_range(-480..=485));
        neighbours(&mut xs, r * r);
        // A rounded square and its neighbours.
        let r = f64::from_bits(rng.gen_range(f64::MIN_POSITIVE.to_bits()..f64::MAX.sqrt().to_bits()));
        neighbours(&mut xs, r * r);
        // Any positive finite `f64`, subnormal or normal.
        xs.push(f64::from_bits(rng.gen_range(1..f64::INFINITY.to_bits())));
        xs.push(f64::from_bits(rng.gen_range(1..1u64 << 52)));
    }
    xs
}

// API-M8: `up_sqrt` is `sqrt` rounded upward, the least `f64` whose square reaches its argument, so `std`
// and `no_std` builds agree to the bit (exact squares come out exact).
#[test]
fn test_up_sqrt_is_the_least_upper_root() {
    use crate::simd::up_sqrt;
    for x in up_sqrt_samples() {
        let r = up_sqrt(x);
        assert!(r.is_finite() && r > 0.0, "up_sqrt({x:e}) = {r:e}");
        assert!(square_at_least(r, x), "up_sqrt({x:e}) = {r:e} is below sqrt");
        let below = f64::from_bits(r.to_bits() - 1);
        assert!(!square_at_least(below, x), "up_sqrt({x:e}) = {r:e} is not the least upper root");
    }
    for (x, want) in [(0.0, 0.0), (-0.0, 0.0), (4.0, 2.0), (0.25, 0.5), (f64::MIN_POSITIVE, f64::from_bits((1023 - 511) << 52))] {
        assert_eq!(up_sqrt(x).to_bits(), f64::to_bits(want), "up_sqrt({x:e})");
    }
    for x in [-1.0, -f64::MIN_POSITIVE, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(up_sqrt(x), f64::INFINITY, "up_sqrt({x:e})");
    }
}

// API-M8 / PERF-M8.1: the hardware path (`std`'s `sqrt`, or the `core::arch` instruction in `no_std`)
// and the Newton fallback (`wasm32` without `simd128`) return the same bits.
#[test]
fn test_up_sqrt_paths_agree() {
    use crate::simd::{up_root_newton, up_root_rounded, up_sqrt, up_sqrt_with};
    for x in up_sqrt_samples() {
        let (rounded, newton) = (up_sqrt_with(x, up_root_rounded), up_sqrt_with(x, up_root_newton));
        assert_eq!(rounded.to_bits(), newton.to_bits(), "up_sqrt({x:e}): hardware {rounded:e}, Newton {newton:e}");
        assert_eq!(up_sqrt(x).to_bits(), rounded.to_bits(), "up_sqrt({x:e})");
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128")))]
        assert_eq!(crate::simd::sqrt_instruction(x).to_bits(), x.sqrt().to_bits(), "core::arch sqrt({x:e})");
    }
}

#[test]
fn test_dense_dft_matches_naive() {
    let tunings = [Tuning::default(), Tuning::default().with_leaf_log(4)];
    for n in test_sizes(576, 0) {
        let x = complex_vec(n, 100 + n as u64);
        let want: Vec<Complex> = (0..n)
            .map(|k| x.iter().enumerate().fold(Complex::ZERO, |s, (j, &xj)| s + xj * root_dd((j * k) % n, n).round()))
            .collect();
        let tw = dyn_fft_table(n);
        for tuning in tunings {
            let mut got = x.clone();
            fft::<FftForward>(&mut got, &tw, &tuning);
            let spec = FftSpectrum::new(&got);
            let indexed: Vec<Complex> = (0..n).map(|k| spec[k]).collect();
            let rel = max_diff(&indexed, &want) / max_norm(&want);
            assert!(rel < 1e-12, "FftSpectrum mismatch at n={n}, tuning={tuning:?}: rel={rel}");

            let stages = got.clone();
            fft_natural_order(&mut got, &tuning);
            let rel = max_diff(&got, &want) / max_norm(&want);
            assert!(rel < 1e-12, "fft_natural_order mismatch at n={n}, tuning={tuning:?}: rel={rel}");
            fft_transform_order(&mut got, &tuning);
            assert_eq!(got, stages, "reorder roundtrip mismatch at n={n}");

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
    let t = Tuning::default().with_leaf_log(6);
    // Every backend this CPU runs (AVX2 unfused, AVX2+FMA and AVX-512F included), against scalar.
    let backends = crate::simd::backends();

    for n in test_sizes(1536, 0) {
        let x = complex_vec(n, 2000 + n as u64);
        let tw = dyn_fft_table(n);
        let run = |cap| {
            cap_lanes(cap);
            let mut fwd = x.clone();
            fft::<FftForward>(&mut fwd, &tw, &t);
            let mut bwd = fwd.clone();
            fft::<FftBackward>(&mut bwd, &tw, &t);
            (fwd, bwd)
        };
        let (scalar_fwd, scalar_bwd) = run(1);
        for &(cap, name) in &backends {
            let (simd_fwd, simd_bwd) = run(cap);
            let lanes = fft_lanes();
            let rel_f = max_diff(&simd_fwd, &scalar_fwd) / max_norm(&scalar_fwd);
            let rel_b = max_diff(&simd_bwd, &scalar_bwd) / max_norm(&scalar_bwd);
            assert!(rel_f < 1e-12, "{name} ({lanes} lanes) vs scalar forward mismatch at n={n}: {rel_f}");
            assert!(rel_b < 1e-12, "{name} ({lanes} lanes) vs scalar backward mismatch at n={n}: {rel_b}");
        }
    }

    for &(la, lb) in &[(1, 1), (3, 5), (17, 19), (64, 64), (100, 150), (333, 277), (700, 512)] {
        let (a, b) = (limbs(la, 300 + la as u64), limbs(lb, 400 + lb as u64));
        let prod = Product::new(la, lb, &t).unwrap();
        let sq = Product::new(la, la, &t).unwrap();
        let mut scratch = vec![0u64; prod.scratch_len().max(sq.scratch_len())];
        let mut run = |cap| {
            cap_lanes(cap);
            let (mut out, mut sq_out) = (vec![0u64; la + lb], vec![0u64; 2 * la]);
            prod.mul(&a, &b, &mut out, &mut scratch).unwrap();
            sq.sqr(&a, &mut sq_out, &mut scratch).unwrap();
            (out, sq_out)
        };
        let (s_out, s_sq) = run(1);
        for &(cap, name) in &backends {
            let (v_out, v_sq) = run(cap);
            assert_eq!(v_out, s_out, "Product mul {name} vs scalar mismatch at {la}x{lb}");
            assert_eq!(v_sq, s_sq, "Product sqr {name} vs scalar mismatch at {la}");
        }
    }
    cap_lanes(usize::MAX);
}

#[test]
fn test_products_match_schoolbook() {
    let t = Tuning::default();
    let shapes = [
        (1, 1), (1, 7), (2, 3), (4, 4), (7, 9), (15, 16), (31, 33),
        (64, 64), (100, 37), (256, 256), (333, 300), (512, 700), (1024, 1024), (1500, 900),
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

// A linear (or span) plan given shorter sequences writes exact `+0.0` past `x + y - 1`, whether the
// result passes through scratch (`len < n`) or is transformed in `out` (`len == n`).
#[test]
fn test_linear_convolution_tail_is_exact_zero() {
    let t = Tuning::default();
    let garbage = Complex::new(f64::NAN, -7.5);
    let shapes = [
        Shape::Linear { a: 40, b: 40 },
        Shape::Linear { a: 32, b: 33 }, // len == n == 64
        Shape::Linear { a: 24, b: 25 }, // len == n == 48
        Shape::Span { len: 79 },
        Shape::Span { len: 96 }, // len == n
    ];
    for shape in shapes {
        let conv = Convolution::new(shape, &t).unwrap();
        for (lx, ly) in [(3usize, 3usize), (1, 1), (5, 2), (1, 9)] {
            let (x, y) = (complex_vec(lx, 31 + lx as u64), complex_vec(ly, 41 + ly as u64));
            let mut scratch = vec![garbage; conv.scratch_len()];
            let mut out = vec![garbage; conv.len()];
            conv.mul(&x, &y, &mut out, &mut scratch);
            let want = naive_conv(&x, &y, None);
            let k = want.len();
            assert!(out[..k].iter().all(|z| z.re.is_finite() && z.im.is_finite()), "{shape:?} {lx}x{ly}");
            assert!(max_diff(&out[..k], &want) / max_norm(&want) < 1e-12, "{shape:?} {lx}x{ly}");
            for (i, z) in out.iter().enumerate().skip(k) {
                assert!(z.re.to_bits() == 0 && z.im.to_bits() == 0, "{shape:?} mul {lx}x{ly}: out[{i}] = {z:?}");
            }

            let mut out = vec![garbage; conv.len()];
            conv.sqr(&x, &mut out, &mut scratch);
            let want = naive_conv(&x, &x, None);
            let k = want.len();
            assert!(max_diff(&out[..k], &want) / max_norm(&want) < 1e-12, "{shape:?} sqr {lx}");
            for (i, z) in out.iter().enumerate().skip(k) {
                assert!(z.re.to_bits() == 0 && z.im.to_bits() == 0, "{shape:?} sqr {lx}: out[{i}] = {z:?}");
            }
        }
    }
}

// Convolutions at every transform size up to 1440 with operand lengths around the forward
// zero-padding cutoff (where the top pass stops reading the buffer), with `out`, `scratch` and the
// low-level `res` pre-filled with NaN so a pass that read an unwritten point would show.
#[test]
fn test_convolutions_zero_padded_forward() {
    use crate::transform::{pow2_zp_cutoff, StageTables};
    let t = Tuning::default();
    let garbage = Complex::new(f64::NAN, f64::NAN);
    let finite = |v: &[Complex]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
    for n in test_sizes(1440, 0) {
        let tw = dyn_fft_table(n);
        let cutoff = if n.is_power_of_two() { pow2_zp_cutoff(n) } else { StageTables::of(n, &tw).zp_cutoff() };
        let mut lens: Vec<usize> = [1, 2, cutoff.saturating_sub(1), cutoff, cutoff + 1, n - 1, n]
            .into_iter()
            .filter(|&l| (1..=n).contains(&l))
            .collect();
        lens.sort_unstable();
        lens.dedup();

        let cyc = Convolution::new(Shape::Cyclic { n }, &t).unwrap();
        for (i, &lx) in lens.iter().enumerate() {
            let ly = lens[(i + 2) % lens.len()];
            let (x, y) = (complex_vec(lx, 7 * n as u64 + lx as u64), complex_vec(ly, 11 * n as u64 + ly as u64));
            let mut scratch = vec![garbage; cyc.scratch_len()];
            let mut out = vec![garbage; n];
            cyc.mul(&x, &y, &mut out, &mut scratch);
            let want = naive_conv(&x, &y, Some(n));
            assert!(finite(&out) && max_diff(&out, &want) / max_norm(&want) < 1e-12, "cyclic n={n} {lx}x{ly}");
            cyc.sqr(&x, &mut out, &mut scratch);
            let want = naive_conv(&x, &x, Some(n));
            assert!(finite(&out) && max_diff(&out, &want) / max_norm(&want) < 1e-12, "cyclic sqr n={n} {lx}");

            let mut res = vec![garbage; n];
            let mut scr = vec![garbage; n];
            fft_convolution(&x, &y, &mut res, &tw, &mut scr, &t);
            let want = naive_conv(&x, &y, Some(n));
            assert!(finite(&res) && max_diff(&res, &want) / max_norm(&want) < 1e-12, "dev n={n} {lx}x{ly}");
            let mut res = vec![garbage; n];
            fft_sqr_convolution(&x, &mut res, &tw, &t);
            let want = naive_conv(&x, &x, Some(n));
            assert!(finite(&res) && max_diff(&res, &want) / max_norm(&want) < 1e-12, "dev sqr n={n} {lx}");

            // A linear plan of transform size `n` holding `x * y` (its operand lengths straddle the
            // cutoff), and the span alias of the same length.
            let len = lx + ly - 1;
            if find_fft_size(len) == Some(n) {
                for shape in [Shape::Linear { a: lx, b: ly }, Shape::Span { len }] {
                    let lin = Convolution::new(shape, &t).unwrap();
                    let mut scratch = vec![garbage; lin.scratch_len()];
                    let mut out = vec![garbage; len];
                    lin.mul(&x, &y, &mut out, &mut scratch);
                    let want = naive_conv(&x, &y, None);
                    assert!(finite(&out) && max_diff(&out, &want) / max_norm(&want) < 1e-12, "{shape:?} n={n}");
                    if lx == ly {
                        lin.sqr(&x, &mut out, &mut scratch);
                        let want = naive_conv(&x, &x, None);
                        assert!(finite(&out) && max_diff(&out, &want) / max_norm(&want) < 1e-12, "{shape:?} sqr n={n}");
                    }
                }
            }
        }
        // The largest linear pair a plan of this size holds, split at the cutoff when it can be.
        if n >= 2 {
            let a = cutoff.clamp(1, n - 1);
            let b = n + 1 - a;
            if find_fft_size(n) == Some(n) {
                let lin = Convolution::new(Shape::Linear { a, b }, &t).unwrap();
                let (x, y) = (complex_vec(a, 13 + n as u64), complex_vec(b, 17 + n as u64));
                let mut scratch = vec![garbage; lin.scratch_len()];
                let mut out = vec![garbage; n];
                lin.mul(&x, &y, &mut out, &mut scratch);
                let want = naive_conv(&x, &y, None);
                assert!(finite(&out) && max_diff(&out, &want) / max_norm(&want) < 1e-12, "linear {a}x{b} n={n}");
            }
        }
    }
}

#[test]
fn test_spectra_match_naive() {
    let tunings = [Tuning::default(), Tuning::default().with_twist_run(16), Tuning::default().with_twist_run(1024)];
    for &min_len in &[1usize, 3, 5, 7, 9, 12, 20, 28, 36, 64, 150, 320] {
        let (la, lb) = ((min_len / 3).max(1), (min_len / 4).max(1));
        let (x, y) = (complex_vec(la, 900 + min_len as u64), complex_vec(lb, 950 + min_len as u64));
        let shift = min_len.saturating_sub(2 * lb).min(min_len / 3);
        let s2 = usize::from(la + lb <= min_len);
        let mut want_xy = naive_conv(&x, &y, None);
        let mut want_sq = naive_conv(&y, &y, None);
        let mut want = vec![Complex::ZERO; min_len];
        for (k, &c) in want_xy.iter().enumerate() {
            want[k] += c;
            if s2 > 0 {
                want[k + s2] += c.scale(0.5);
            }
        }
        for (k, &c) in want_sq.iter().enumerate() {
            want[k + shift] -= c.scale(2.5);
        }
        want_xy.resize(min_len, Complex::ZERO);
        want_sq.resize(min_len, Complex::ZERO);

        for t in tunings {
            let plan = SpectrumPlan::new(Shape::Span { len: min_len }, &t).unwrap();
            assert_eq!(plan.shape(), Shape::Span { len: min_len });
            let w = plan.spectrum_len();
            let mut store = vec![Complex::ZERO; 4 * w];
            let mut parts = store.chunks_exact_mut(w);
            let (xs, ys, acc, prod_s) = (parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap(), parts.next().unwrap());
            let (sx, sy) = (plan.forward(&x, xs), plan.forward(&y, ys));

            let mut sum = plan.zeroed(acc);
            sum.mul_add(&sx, &sy);
            sum.sqr_add_shifted(&sy, shift, 2.5, Sign::Minus);
            if s2 > 0 {
                sum.mul_add_shifted(&sx, &sy, s2, 0.5, Sign::Plus);
            }
            let bnd = sum.error_bound();
            let mut out = vec![Complex::ZERO; min_len];
            plan.invert(sum, &mut out);
            assert!(
                max_diff(&out, &want) <= bnd + 1e-10 * max_norm(&want) && max_diff(&out, &want) / max_norm(&want) < 1e-11,
                "spectrum batch mismatch at min_len={min_len}, t={t:?}"
            );

            let mut p = plan.forward(&x, prod_s);
            p.mul_assign(&sy);
            let from = (min_len / 3).min(min_len.saturating_sub(1));
            let mut band = vec![Complex::ZERO; min_len - from];
            plan.invert_band(p, from, &mut band);
            assert!(max_diff(&band, &want_xy[from..]) / max_norm(&want_xy) < 1e-11, "invert_band mismatch at min_len={min_len}");

            let mut sq_store = vec![Complex::ZERO; w];
            let mut sq = plan.forward(&y, &mut sq_store);
            sq.square();
            let mut sq_out = vec![Complex::ZERO; min_len];
            plan.invert(sq, &mut sq_out);
            assert!(max_diff(&sq_out, &want_sq) / max_norm(&want_sq) < 1e-11, "spectrum square at min_len={min_len}");
        }
    }

    // Middle-product wrapping band: `long[2s-1] * short[s]` on plan of `2s+1`, reading `[s-2..2s]`.
    let s = 40;
    let (long, short) = (complex_vec(2 * s - 1, 1111), complex_vec(s, 2222));
    let plan = SpectrumPlan::new(Shape::Span { len: 2 * s + 1 }, &Tuning::default()).unwrap();
    let w = plan.spectrum_len();
    let (mut a, mut b) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let mut p = plan.forward(&long, &mut a);
    p.mul_assign(&plan.forward(&short, &mut b));
    let (from, len) = (s - 2, s + 2);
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
    let (c_shape, s_shape) = (Shape::Linear { a: cx.len(), b: cy.len() }, Shape::Span { len: cx.len() + cy.len() });
    let run_spec = |plan: &SpectrumPlan<'_>| {
        let mut store = vec![Complex::ZERO; 2 * plan.spectrum_len()];
        let (s0, s1) = store.split_at_mut(plan.spectrum_len());
        let mut sp = plan.forward(&cx, s0);
        sp.mul_assign(&plan.forward(&cy, s1));
        let mut out = vec![Complex::ZERO; plan.len()];
        plan.invert(sp, &mut out);
        out
    };

    CACHE_FETCHES.with(|f| f.set(0));
    let p_cached = Product::new(a.len(), b.len(), &t).unwrap();
    let (mut p_out_c, mut p_scr) = (vec![0u64; a.len() + b.len()], vec![0u64; p_cached.scratch_len()]);
    p_cached.mul(&a, &b, &mut p_out_c, &mut p_scr).unwrap();
    let c_cached = Convolution::new(c_shape, &t).unwrap();
    let (mut c_out_c, mut c_scr) = (vec![Complex::ZERO; c_cached.len()], vec![Complex::ZERO; c_cached.scratch_len()]);
    c_cached.mul(&cx, &cy, &mut c_out_c, &mut c_scr);
    let s_out_c = run_spec(&SpectrumPlan::new(s_shape, &t).unwrap());
    assert!(CACHE_FETCHES.with(|f| f.get()) >= 4);

    CACHE_FETCHES.with(|f| f.set(0));
    let mut p_tw = vec![0xAAAA_AAAA_AAAA_AAAA; Product::table_len(a.len(), b.len(), &t).unwrap()];
    let p_lent = Product::new_in(a.len(), b.len(), &mut p_tw, &t).unwrap();
    let mut p_out_l = vec![0u64; a.len() + b.len()];
    p_lent.mul(&a, &b, &mut p_out_l, &mut p_scr).unwrap();

    let mut c_tw = vec![Complex::new(f64::NAN, f64::NAN); Convolution::table_len(c_shape).unwrap()];
    let c_lent = Convolution::new_in(c_shape, &mut c_tw, &t).unwrap();
    let mut c_out_l = vec![Complex::ZERO; c_lent.len()];
    c_lent.mul(&cx, &cy, &mut c_out_l, &mut c_scr);

    let mut s_tw = vec![Complex::new(f64::NAN, f64::NAN); SpectrumPlan::table_len(s_shape).unwrap()];
    let s_out_l = run_spec(&SpectrumPlan::new_in(s_shape, &mut s_tw, &t).unwrap());

    assert_eq!(CACHE_FETCHES.with(|f| f.get()), 0, "lent plans touched the global cache");
    assert_eq!(p_out_l, p_out_c);
    assert_eq!(c_out_l, c_out_c);
    assert_eq!(s_out_l, s_out_c);

    for n in test_sizes(256, 0) {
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

// Every entry of `lent` against `cached`, bit for bit: each mismatch is pushed to `diffs` as
// "`what` n=`n` `table`[`index`]: lent `bits` cached `bits`". Returns how many entries it compared.
fn diff_tables(lent: &impl Tables, cached: &impl Tables, n: usize, what: &str, diffs: &mut Vec<String>) -> usize {
    let mut compared = 0;
    let mut diff = |table: &str, lent: &[Complex], cached: &[Complex]| {
        compared += lent.len();
        if cached.len() < lent.len() {
            diffs.push(format!("{what} n={n} {table}: lent {} points, cached {}", lent.len(), cached.len()));
            return;
        }
        for (i, (l, c)) in lent.iter().zip(cached).enumerate() {
            let (l, c) = ((l.re.to_bits(), l.im.to_bits()), (c.re.to_bits(), c.im.to_bits()));
            if l != c {
                diffs.push(format!("{what} n={n} {table}[{i}]: lent {l:016x?} cached {c:016x?}"));
            }
        }
    };
    let (outer, _) = crate::twiddles::stages(n);
    for (radix, len, _) in outer.into_iter().filter(|&(radix, _, _)| radix != 0) {
        diff(&format!("stage({radix}, {len})"), lent.stage(radix, len), cached.stage(radix, len));
    }
    diff("top_rad2", lent.top_rad2(), cached.top_rad2());
    // The cache keeps one growing `core_even` for every size; a size reads its own prefix of it.
    diff("core_even", lent.core_even(), cached.core_even());
    compared
}

// `(mismatches, entries compared)` over the sweep, in this order against the process cache.
fn table_sweep_diffs() -> (Vec<String>, usize) {
    use crate::twiddles::{dyn_product_tables, ProductLent};
    let (mut diffs, mut compared) = (Vec::new(), 0);
    let fft_tables = |n: usize, diffs: &mut Vec<String>| {
        let cached = dyn_fft_table(n);
        let mut buf = vec![Complex::new(f64::NAN, f64::NAN); crate::size::fft_table_points(n)];
        diff_tables(&SliceFftTwiddles::build(n, &mut buf), &cached, n, "fft", diffs)
    };
    // Small sizes first, then sizes that grow the cache's `core_even` past them (even and odd
    // `log2` cores, odd parts whose stages small sizes already cached), then the small ones again
    // against the grown prefix.
    let small = test_sizes(1 << 12, 0);
    let large: &[usize] = if cfg!(debug_assertions) {
        &[1 << 14, 3 << 14, 1 << 15, 45 << 11, 1 << 16, 27 << 13, 1 << 17]
    } else {
        &[1 << 14, 3 << 14, 1 << 15, 45 << 11, 1 << 16, 27 << 13, 1 << 17, 7 << 16, 1 << 19, 1 << 20, 5 << 18, 1 << 21]
    };
    for &n in small.iter().chain(large).chain(&small) {
        compared += fft_tables(n, &mut diffs);
    }
    // `Product`'s cached tables (`Product::new`) against `ProductLent` (`Product::new_in`), the same
    // order: half-length transforms `m = 2 * o * 2^a`.
    let product_m: Vec<usize> = test_sizes(1 << 12, 1).into_iter().chain([1 << 15, 3 << 14, 45 << 11, 1 << 17]).collect();
    for &m in product_m.iter().chain(&test_sizes(1 << 12, 1)) {
        let (cached, recombine) = dyn_product_tables(m);
        let mut words = vec![0u64; crate::size::product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        compared += diff_tables(&lent.complex, &cached, m, "product", &mut diffs) + lent.recombine.len();
        for (i, (l, c)) in lent.recombine.iter().zip(recombine.iter()).enumerate() {
            let (l, c) = ((l.re.to_bits(), l.im.to_bits()), (c.re.to_bits(), c.im.to_bits()));
            if l != c {
                diffs.push(format!("product m={m} recombine[{i}]: lent {l:016x?} cached {c:016x?}"));
            }
        }
        if lent.recombine.len() != recombine.len() {
            diffs.push(format!("product m={m} recombine: lent {} points, cached {}", lent.recombine.len(), recombine.len()));
        }
    }
    (diffs, compared)
}

// The process cache shares tables between sizes: one `core_even` grown by whichever sizes come
// first, each built by its own size's root oracle, and stage/`top_rad2`/recombine tables built by
// the first size that needs them. Lent tables are built for one size alone (and an odd-`log2`
// core's `core_even` from its `top_rad2`). Both must hold the same bits. The sweep runs in a fresh
// process, so its order (small, large, small again) is the cache's; where no process can be
// spawned (WASI) it runs here on whatever the cache holds.
#[test]
fn test_cached_tables_match_lent_bit_for_bit() {
    const CHILD: &str = "BIGBITS_FFT_FRESH_CACHE";
    const NAME: &str = "tests::test_cached_tables_match_lent_bit_for_bit";
    if std::env::var_os(CHILD).is_none() {
        let spawned = std::env::current_exe().and_then(|exe| {
            let args = ["--exact", NAME, "--include-ignored", "--test-threads=1", "--nocapture"];
            std::process::Command::new(exe).args(args).env(CHILD, "1").output()
        });
        if let Ok(out) = spawned {
            let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && log.contains("1 passed"), "fresh-cache sweep failed:\n{log}");
            return;
        }
    }
    let (diffs, compared) = table_sweep_diffs();
    println!("cached vs lent tables: {compared} entries compared, {} differ", diffs.len());
    assert!(compared > 1 << 17, "the sweep compared only {compared} entries");
    let shown = diffs.iter().take(40).cloned().collect::<Vec<_>>().join("\n");
    assert!(diffs.is_empty(), "{} cached entries differ from lent tables:\n{shown}", diffs.len());
}

fn assert_tables_aligned(tw: &impl crate::twiddles::Tables, n: usize, what: &str) {
    let (outer, _) = crate::twiddles::stages(n);
    let stages = outer.into_iter().filter(|&(radix, _, _)| radix != 0).map(|(radix, len, _)| tw.stage(radix, len));
    for table in [tw.top_rad2(), tw.core_even()].into_iter().chain(stages) {
        assert!(table.is_empty() || (table.as_ptr() as usize).is_multiple_of(64), "{what} tables of {n} points off a 64-byte boundary");
    }
}

pub(crate) fn boundary<T>(v: &[T]) -> usize {
    (v.as_ptr() as usize).wrapping_neg() % 64 / core::mem::size_of::<T>()
}

#[test]
fn test_buffers_align_wherever_they_start() {
    use crate::simd::as_complex_mut;
    use crate::twiddles::{dyn_product_tables, ProductLent};
    let t = Tuning::default();

    for n in test_sizes(1 << 12, 0).into_iter().chain([3 << 13, 45 << 10, 1 << 16]) {
        let need = crate::size::fft_table_points(n);
        let mut words = vec![0u64; 2 * need + 16];
        let at = boundary(&words);
        for off in 0..8 {
            let lent = SliceFftTwiddles::build(n, &mut as_complex_mut(&mut words[at + off..])[..need]);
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
    let run_sp = |store: &mut [Complex]| {
        let (s0, s1) = store.split_at_mut(w);
        let mut sp = plan.forward(&cx, s0);
        sp.mul_assign(&plan.forward(&cy, s1));
        let mut out = vec![Complex::ZERO; plan.len()];
        plan.invert(sp, &mut out);
        out
    };
    let want = run_sp(&mut vec![Complex::ZERO; 2 * w]);
    let mut store = vec![Complex::ZERO; 2 * w + 8];
    let at = boundary(&store);
    for off in 0..4 {
        assert_eq!(run_sp(&mut store[at + off..at + off + 2 * w]), want, "spectra at +{off} points");
    }
}

// Where `place_data` must have started a data buffer of an `n`-point transform (`what`): on tables
// whose `core_even` is at `table`, lent from byte `buf` with `room` bytes left past `start` for
// `need` bytes of data in elements of `elem` bytes. From `SKEW_FROM` points it starts `DATA_SKEW`
// bytes past the table's first 64-byte boundary mod 4 KiB; below, on the buffer's first 64-byte
// boundary. Both on a 64-byte boundary, but for a `Complex` view at an odd word, which stops 8
// bytes short of it (as `align_slice` does), and both within the buffer's length.
#[allow(clippy::too_many_arguments)]
fn assert_placed(what: &str, n: usize, table: usize, buf: usize, start: usize, room: usize, need: usize, elem: usize) {
    use crate::simd::{DATA_SKEW, PAGE_BYTES};
    let short = if elem == 16 && buf % 16 == 8 { 8 } else { 0 };
    assert!(start >= buf && start - buf < PAGE_BYTES, "{what}: skips {} bytes", start.wrapping_sub(buf));
    assert!(room >= need, "{what}: {room} bytes past the start, {need} needed");
    assert_eq!((start + short) % 64, 0, "{what}: starts at {start:#x}");
    if n >= crate::size::SKEW_FROM {
        let want = (table.next_multiple_of(64) + DATA_SKEW) % PAGE_BYTES;
        assert_eq!((start + short) % PAGE_BYTES, want, "{what}: starts at {start:#x}, tables at {table:#x}");
    } else {
        assert!(start + short - buf < 64, "{what}: skips {} bytes below the skew's sizes", start - buf);
    }
}

// PERF2-H1: every data buffer (`Product`'s digits, a spectrum, `Convolution`'s scratch) of
// `SKEW_FROM` points or more starts `DATA_SKEW` bytes past the `core_even` table its transforms
// read mod 4 KiB, lent or cached, wherever the caller's tables and buffer start (every 64-byte
// boundary of a page, and starts between them, odd words included), on a 64-byte boundary and
// within the length its plan asks for; smaller ones start on their first 64-byte boundary. And no
// placement changes a result by a bit (`runs`).
#[test]
fn test_data_buffers_skew_from_their_tables() {
    use crate::simd::{as_complex_mut, PAGE_BYTES};
    let t = Tuning::default();
    let offsets: Vec<usize> = (0..PAGE_BYTES).step_by(64).chain([8, 16, 24, 32, 40, 48, 56, PAGE_BYTES - 8]).collect();
    // `words` words starting `off` bytes past a page boundary in `backing`.
    fn at(backing: &mut [u64], off: usize, words: usize) -> &mut [u64] {
        let page = (backing.as_ptr() as usize).wrapping_neg() % PAGE_BYTES / 8;
        &mut backing[page + off / 8..page + off / 8 + words]
    }
    let bits = |v: &[Complex]| v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect::<Vec<_>>();
    // The placements a call runs at: co-aligned, and either buffer at a page boundary against the
    // other at every 256 bytes or between 64-byte boundaries.
    let probe = |off: usize| off.is_multiple_of(256) || !off.is_multiple_of(64);
    let runs = |t_off: usize, d_off: usize| (t_off == d_off || t_off == 0 || d_off == 0) && probe(t_off) && probe(d_off);
    let mut tables = vec![0u64; (1 << 16) + 2 * PAGE_BYTES];
    let mut data = vec![0u64; (1 << 16) + 2 * PAGE_BYTES];

    // `Product`: the operands' digits in `u64` scratch.
    for (la, lb) in [(100, 100), (300, 301), (600, 1100)] {
        let (a, b) = (limbs(la, 1), limbs(lb, 2));
        let cached = Product::new(la, lb, &t).unwrap();
        let (mut want_mul, mut want_sqr) = (vec![0u64; la + lb], vec![0u64; 2 * la]);
        let mut scratch = vec![0u64; cached.scratch_len()];
        cached.mul(&a, &b, &mut want_mul, &mut scratch).unwrap();
        cached.sqr(&a, &mut want_sqr, &mut scratch).unwrap();
        assert_eq!(want_mul, schoolbook(&a, &b));
        let (m, need) = (cached.transform_len(), (Product::table_len(la, lb, &t).unwrap(), cached.scratch_len()));
        let what = format!("cached {la} x {lb}");
        let placed = cached.place_scratch(&mut scratch).as_ptr() as usize;
        assert_placed(&what, m, cached.core_even_at(), scratch.as_ptr() as usize, placed, need.1 * 8 - (placed - scratch.as_ptr() as usize), 32 * m, 8);
        for &t_off in &offsets {
            let p = Product::new_in(la, lb, at(&mut tables, t_off, need.0), &t).unwrap();
            for &d_off in &offsets {
                let buf = at(&mut data, d_off, need.1);
                let start = buf.as_ptr() as usize;
                let placed = p.place_scratch(buf);
                let what = format!("lent {la} x {lb}, tables at +{t_off}, scratch at +{d_off}");
                assert_placed(&what, m, p.core_even_at(), start, placed.as_ptr() as usize, placed.len() * 8, 32 * m, 8);
                if runs(t_off, d_off) {
                    let mut out = vec![0u64; la + lb];
                    p.mul(&a, &b, &mut out, at(&mut data, d_off, need.1)).unwrap();
                    assert_eq!(out, want_mul, "{what}");
                    let mut out = vec![0u64; 2 * la];
                    p.sqr(&a, &mut out, at(&mut data, d_off, need.1)).unwrap();
                    assert_eq!(out, want_sqr, "{what}");
                }
            }
        }
    }

    // `SpectrumPlan`: one spectrum per `Complex` storage.
    let (cx, cy) = (complex_vec(2048, 3), complex_vec(2048, 4));
    for shape in [Shape::Span { len: 600 }, Shape::Span { len: 1500 }, Shape::Cyclic { n: 4096 }] {
        let cached = SpectrumPlan::new(shape, &t).unwrap();
        let n = match shape {
            Shape::Cyclic { n } => n,
            _ => find_fft_size(cached.len()).unwrap(),
        };
        let w = cached.spectrum_len();
        let (x, y) = (&cx[..cached.len().min(cx.len()) / 2], &cy[..cached.len().min(cy.len()) / 2]);
        let run = |plan: &SpectrumPlan<'_>, sx: &mut [Complex], sy: &mut [Complex]| {
            let mut s = plan.forward(x, sx);
            s.mul_assign(&plan.forward(y, sy));
            let mut out = vec![Complex::ZERO; plan.len()];
            plan.invert(s, &mut out);
            bits(&out)
        };
        let want = run(&cached, &mut vec![Complex::ZERO; w], &mut vec![Complex::ZERO; w]);
        let mut store = vec![Complex::ZERO; w];
        let placed = cached.place(&mut store).as_ptr() as usize;
        let start = store.as_ptr() as usize;
        assert_placed(&format!("cached {shape:?}"), n, cached.core_even_at(), start, placed, (w - (placed - start) / 16) * 16, 16 * n, 16);
        let need = SpectrumPlan::table_len(shape).unwrap();
        for &t_off in &offsets {
            let p = SpectrumPlan::new_in(shape, as_complex_mut(at(&mut tables, t_off, 2 * need + 1)), &t).unwrap();
            for &d_off in &offsets {
                let buf = &mut as_complex_mut(at(&mut data, d_off, 2 * w + 1))[..w];
                let start = buf.as_ptr() as usize;
                let placed = p.place(buf);
                let what = format!("lent {shape:?}, tables at +{t_off}, storage at +{d_off}");
                assert_placed(&what, n, p.core_even_at(), start, placed.as_ptr() as usize, placed.len() * 16, 16 * n, 16);
                if runs(t_off, d_off) {
                    // Both spectra of the call at the offset, one past the other.
                    let pair = as_complex_mut(at(&mut data, d_off, 4 * w + 1));
                    let (sx, sy) = pair[..2 * w].split_at_mut(w);
                    assert_eq!(run(&p, sx, sy), want, "{what}");
                }
            }
        }
    }

    // `Convolution`: both operands' transforms in `Complex` scratch.
    for shape in [Shape::Linear { a: 200, b: 200 }, Shape::Linear { a: 700, b: 900 }, Shape::Cyclic { n: 2048 }] {
        let cached = Convolution::new(shape, &t).unwrap();
        let w = cached.scratch_len();
        let n = find_fft_size(cached.len()).unwrap();
        let (x, y) = match shape {
            Shape::Linear { a, b } => (&cx[..a], &cy[..b]),
            _ => (&cx[..], &cy[..]),
        };
        let run = |c: &Convolution<'_>, scratch: &mut [Complex]| {
            let mut out = vec![Complex::ZERO; c.len()];
            c.mul(x, y, &mut out, scratch);
            bits(&out)
        };
        let mut scratch = vec![Complex::ZERO; w];
        let want = run(&cached, &mut scratch);
        let start = scratch.as_ptr() as usize;
        let placed = cached.place_scratch(&mut scratch).as_ptr() as usize;
        assert_placed(&format!("cached {shape:?}"), n, cached.core_even_at(), start, placed, (w - (placed - start) / 16) * 16, 32 * n, 16);
        let need = Convolution::table_len(shape).unwrap();
        for &t_off in &offsets {
            let c = Convolution::new_in(shape, as_complex_mut(at(&mut tables, t_off, 2 * need + 1)), &t).unwrap();
            for &d_off in &offsets {
                let buf = &mut as_complex_mut(at(&mut data, d_off, 2 * w + 1))[..w];
                let start = buf.as_ptr() as usize;
                let placed = c.place_scratch(buf);
                let what = format!("lent {shape:?}, tables at +{t_off}, scratch at +{d_off}");
                assert_placed(&what, n, c.core_even_at(), start, placed.as_ptr() as usize, placed.len() * 16, 32 * n, 16);
                if runs(t_off, d_off) {
                    assert_eq!(run(&c, &mut as_complex_mut(at(&mut data, d_off, 2 * w + 1))[..w]), want, "{what}");
                }
            }
        }
    }
}

// Every cached table starts half a 4 KiB page past a page boundary (so it never shares its address
// bits mod 4096 with a page-aligned data buffer: Intel 4K aliasing), and handles are plain `Copy`
// views of `'static` tables.
#[test]
fn test_cached_tables_start_off_page() {
    use crate::twiddles::{dyn_product_tables, DynFftTwiddles};
    fn copy<T: Copy>(t: T) -> (T, T) {
        (t, t)
    }
    let starts = |tw: &DynFftTwiddles, n: usize| {
        let (outer, _) = crate::twiddles::stages(n);
        let stages = outer.into_iter().filter(|&(radix, _, _)| radix != 0).map(|(radix, len, _)| tw.stage(radix, len));
        [tw.top_rad2(), tw.core_even()].into_iter().chain(stages).filter(|t| !t.is_empty()).map(|t| t.as_ptr() as usize).collect::<Vec<_>>()
    };
    let mut seen = 0;
    for n in test_sizes(1 << 12, 0).into_iter().chain([3 << 13, 45 << 10, 1 << 16]) {
        let (tw, again) = copy(dyn_fft_table(n));
        assert_eq!(starts(&tw, n), starts(&again, n));
        for at in starts(&tw, n) {
            assert_eq!(at % 4096, 2048, "a cached table of the {n}-point transform starts at {at:#x}");
            seen += 1;
        }
    }
    for m in test_sizes(1 << 11, 1) {
        let ((tw, rec), _) = copy(dyn_product_tables(m));
        assert_eq!(rec.as_ptr() as usize % 4096, 2048, "cached recombine roots of m={m}");
        for at in starts(&tw, m) {
            assert_eq!(at % 4096, 2048, "a cached product table of m={m} starts at {at:#x}");
        }
    }
    assert!(seen > 100, "only {seen} cached tables checked");
}

#[test]
fn test_plans_are_within_their_linear_bounds() {
    let t = Tuning::default();
    for slope in [
        Product::TABLE_SLOPE,
        Product::SCRATCH_SLOPE,
        Convolution::TABLE_SLOPE,
        Convolution::SCRATCH_SLOPE,
        SpectrumPlan::TABLE_SLOPE,
        SpectrumPlan::SPECTRUM_SLOPE,
    ] {
        assert_eq!(slope % 2, 0);
    }
    // The published values. `Product`'s scratch extra is the room to start its digits half a page
    // from its tables (`SKEW_WORDS`); the complex lines' slopes absorb that room (the skew starts at
    // `SKEW_FROM` points), and their slopes are the least even ones the const proofs accept.
    assert_eq!((Product::TABLE_SLOPE, Product::TABLE_EXTRA, Product::SCRATCH_SLOPE, Product::SCRATCH_EXTRA), (14, 49, 20, 511));
    assert_eq!((Convolution::TABLE_SLOPE, Convolution::TABLE_EXTRA, Convolution::SCRATCH_SLOPE, Convolution::SCRATCH_EXTRA), (4, 18, 6, 3));
    assert_eq!((SpectrumPlan::TABLE_SLOPE, SpectrumPlan::TABLE_EXTRA, SpectrumPlan::SPECTRUM_SLOPE, SpectrumPlan::SPECTRUM_EXTRA), (4, 18, 4, 4));

    let mut points: Vec<usize> = (0..=16).collect();
    for s in test_sizes(1 << 16, 0) {
        points.extend([s.saturating_sub(1), s, s + 1]);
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

// `tests/size_limits.rs`'s 32-bit section, here so the gate's `--lib` WebAssembly step runs it:
// no buffer a plan asks for may pass `isize::MAX` bytes (`2^27 - 1` complex points).
#[cfg(target_pointer_width = "32")]
#[test]
fn test_plans_past_isize_max_bytes_are_too_large() {
    let t = Tuning::default();
    let largest = 15usize << 22;
    for n in [1usize << 26, 1 << 27, 1 << 31] {
        let shape = Shape::Cyclic { n };
        let want = Err(FftError::TooLarge { coefficients: n });
        assert_eq!(Convolution::new(shape, &t).map(|_| ()), want, "Convolution {n}");
        assert_eq!(SpectrumPlan::new(shape, &t).map(|_| ()), want, "SpectrumPlan {n}");
        assert_eq!(Convolution::new_in(shape, &mut [], &t).map(|_| ()), want, "Convolution {n} lent");
        assert_eq!(SpectrumPlan::table_len(shape), want.map(|()| 0), "SpectrumPlan {n} tables");
    }
    let past = Shape::Span { len: largest + 1 };
    assert_eq!(SpectrumPlan::new_in(past, &mut [], &t).map(|_| ()), Err(FftError::TooLarge { coefficients: largest + 1 }));
    assert_eq!(Convolution::cyclic_len(largest + 1), Err(FftError::TooLarge { coefficients: largest + 1 }));
    assert_eq!(Convolution::cyclic_len(largest - 1), Ok(largest));
    assert!(Convolution::table_len(Shape::Cyclic { n: largest }).is_ok());
    for (len_a, len_b) in [(2usize, 33_554_430usize), (1, 48_286_889), (1, largest / 2)] {
        let want = Err(FftError::TooLarge { coefficients: len_a + len_b - 1 });
        assert_eq!(Product::new(len_a, len_b, &t).map(|_| ()), want, "Product {len_a} x {len_b}");
        assert_eq!(Product::new_in(len_a, len_b, &mut [], &t).map(|_| ()), want, "Product {len_a} x {len_b} lent");
        assert_eq!(Product::table_len(len_a, len_b, &t).map(|_| ()), want, "Product {len_a} x {len_b} tables");
    }
    assert!(Product::table_len(1, largest / 2 - 1, &t).is_ok());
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
    assert_eq!(
        Tuning::NAMES,
        ["line", "par_pair_from", "par_fft_from", "par_fft_grain", "par_chunk_from", "par_linear_from"]
    );
    assert!(base.with_named("line", None).is_none());
    assert_eq!(base.with_named("line", Some(256)).unwrap().line(), 256);
    // The crate-only knobs are not reachable by name from outside.
    for name in ["threads", "leaf_log", "prefetch_from", "prefetch_ahead", "twist_run", "tile_ahead", "tile_ask_from"] {
        assert!(base.with_named(name, Some(1)).is_none() && base.named(name).is_none(), "{name} is public");
    }
    assert_eq!(base.with_any_named("prefetch_from", None).unwrap().prefetch_from, None);
    assert_eq!(format!("{:?}", base.with_line(256)), "Tuning::preset(1).with_line(256)");
    assert_eq!(format!("{:?}", base.with_leaf_log(8)), "Tuning::preset(1) leaf_log=8");
    let p4 = Tuning::preset(4);
    assert_eq!(format!("{p4:?}"), "Tuning::preset(4)");
    assert_eq!(format!("{:?}", p4.with_par_fft_from(Some(16384))), "Tuning::preset(4).with_par_fft_from(Some(16384))");
    assert_eq!(Tuning::preset(0), Tuning::preset(1));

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

// PERF-M8: every SIMD `Lanes::scale_and_accumulate_4` (NEON on AArch64; simd128 on wasm32; AVX2 with
// and without FMA on x86-64 when the CPU has it) against an `i128` oracle: limbs, carry and `CHECK`
// distance, over digits up to `|d| < 2^50` (the bound's limit), signed fractions, and exact ties (to
// even). The power-of-two scale keeps every `fl(c / scale)` exact; the others (`1 / scale` inexact,
// as for every transform length with an odd part) and arbitrary fractions take each digit from the
// generic loop's own rounding, `V::fmadd(c, inv_s, ROUND_MAGIC)` (fused where `V` fuses), and the
// distance from `fl(c inv_s)`, as the generic loop does; the coefficients start at even and odd points.
#[test]
fn test_simd_scale_and_accumulate_matches_i128() {
    use crate::simd::{magic_unbias_i64, Lanes, MAX_LANES, ROUND_MAGIC, SCALE_DIST, SCALE_GUARD, SCALE_PLAIN};
    fn check<V: Lanes>(name: &str) {
        let mut rng = StdRng::seed_from_u64(77);
        // The generic loop's digit of `c`: `fmadd(c, inv_s, magic)`, unbiased.
        let digit = |c: f64, inv_s: f64| {
            let mut t = [0.0f64; MAX_LANES];
            // SAFETY: `t` holds `MAX_LANES >= V::N` values.
            unsafe { V::splat(c).fmadd(V::splat(inv_s), V::splat(ROUND_MAGIC)).store(t.as_mut_ptr()) };
            magic_unbias_i64(t[0])
        };
        for scale in [64.0, 3.0, 48.0, 96.0, 640.0, 45.0 * 512.0, 1536.0, 20480.0] {
            let inv_s = 1.0 / scale;
            for case in 0..400 {
                let limbs = 4 * (1 + case % 6);
                let top = match case % 4 {
                    0 => 1i64 << 50,
                    1 => 1 << 17,
                    2 => 1 << 33,
                    _ => 2,
                };
                // Start at point 0 or 1 of the buffer: the loads need no alignment.
                let at = 2 * (case / 4 % 2);
                let mut buf = vec![0.0f64; at + 4 * limbs];
                let coefs = &mut buf[at..];
                let mut digits = vec![0i64; 4 * limbs];
                let mut want_dist = 0.0f64;
                let mut want_max_raw = 0.0f64;
                for (c, d) in coefs.iter_mut().zip(&mut digits) {
                    let n = rng.gen_range(1 - top..top);
                    // A fraction in (-1/2, 1/2), or an exact tie, which rounds to even; with an
                    // inexact scale, any fraction in (-1, 1) too.
                    let frac = match rng.gen_range(0..10) {
                        0 => 0.5,
                        1 => -0.5,
                        2 => 0.0,
                        3 | 4 if scale != 64.0 => rng.gen_range(-1.0..1.0),
                        _ => rng.gen_range(-31i32..=31) as f64 / 64.0,
                    };
                    let s = n as f64 + frac;
                    if s.abs() >= (1u64 << 50) as f64 {
                        continue;
                    }
                    *c = s * scale;
                    *d = digit(*c, inv_s);
                    if scale == 64.0 {
                        assert_eq!(*d, round_ties_even(s) as i64, "{name}: generic digit of {s}");
                    }
                    want_dist = want_dist.max((*c * inv_s - *d as f64).abs());
                    want_max_raw = want_max_raw.max(c.abs());
                }
                let carry = rng.gen_range(-(1i64 << 40)..(1i64 << 40));
                let mut want_carry = carry as i128;
                let want: Vec<u64> = digits
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|d| {
                        let v = d.iter().rev().fold(0i128, |acc, &x| (acc << 16) + x as i128) + want_carry;
                        want_carry = v >> 64;
                        v as u64
                    })
                    .collect();
                for mode in [SCALE_PLAIN, SCALE_DIST, SCALE_GUARD] {
                    let mut out = vec![0u64; limbs];
                    let (mut c, mut metric) = (carry, 0.0f64);
                    // SAFETY: `coefs` holds `4 * limbs` values and `out` `limbs`.
                    let ran = unsafe {
                        match mode {
                            SCALE_PLAIN => V::scale_and_accumulate_4::<SCALE_PLAIN>(coefs.as_ptr(), out.as_mut_ptr(), limbs, inv_s, &mut c, &mut metric),
                            SCALE_DIST => V::scale_and_accumulate_4::<SCALE_DIST>(coefs.as_ptr(), out.as_mut_ptr(), limbs, inv_s, &mut c, &mut metric),
                            _ => V::scale_and_accumulate_4::<SCALE_GUARD>(coefs.as_ptr(), out.as_mut_ptr(), limbs, inv_s, &mut c, &mut metric),
                        }
                    };
                    assert!(ran, "{name} has no kernel");
                    assert_eq!(out, want, "{name} limbs, scale {scale}, case {case}, mode {mode}");
                    assert_eq!(c as i128, want_carry, "{name} carry, scale {scale}, case {case}, mode {mode}");
                    if mode == SCALE_DIST {
                        assert_eq!(metric, want_dist, "{name} distance, scale {scale}, case {case}");
                    } else if mode == SCALE_GUARD {
                        assert_eq!(metric, want_max_raw, "{name} max_raw, scale {scale}, case {case}");
                    }
                }
            }
        }
        // `SCALE_GUARD` propagates NaN from every single coefficient slot in a 4-limb (16-coef) block
        // and, for 8-lane backends, an 8-limb (32-coef) and 12-limb (48-coef) block.
        for block_limbs in [4usize, 8, 12] {
            for bad in 0..4 * block_limbs {
                let mut coefs = vec![1.0f64; 4 * block_limbs];
                coefs[bad] = f64::NAN;
                let mut out = vec![0u64; block_limbs];
                let (mut c, mut metric) = (0i64, 0.0f64);
                let ran = unsafe {
                    V::scale_and_accumulate_4::<SCALE_GUARD>(coefs.as_ptr(), out.as_mut_ptr(), block_limbs, 1.0 / 64.0, &mut c, &mut metric)
                };
                assert!(ran && metric.is_nan(), "{name}: SCALE_GUARD dropped NaN at lane {bad} of {block_limbs} limbs");
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    check::<crate::simd::Neon>("NEON");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    check::<crate::simd::Wasm>("simd128");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        check::<crate::simd::Avx2NoFma>("AVX2 unfused");
        if std::arch::is_x86_feature_detected!("fma") {
            check::<crate::simd::Avx2>("AVX2+FMA");
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        #[target_feature(enable = "avx512f")]
        unsafe fn check_avx512() {
            check::<crate::simd::Avx512>("AVX-512F");
        }
        // SAFETY: guarded by `is_x86_feature_detected!("avx512f")`.
        unsafe { check_avx512() };
        if std::arch::is_x86_feature_detected!("avx512dq") && std::arch::is_x86_feature_detected!("avx512vl") {
            #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
            unsafe fn check_avx512_dq() {
                check::<crate::simd::Avx512Dq>("AVX-512F+DQ+VL");
            }
            // SAFETY: guarded by `is_x86_feature_detected!` for avx512f+dq+vl.
            unsafe { check_avx512_dq() };
        }
    }
}

// PERF-H2: every SIMD `Lanes::store_quads` writes, bit for bit, the scalar quadrants
// `[z, -z, -i z, +i z]` of the points `store_complex` would write, signed zeros and subnormals
// included, and nothing outside its `4 N` slots.
#[test]
fn test_simd_store_quads_match_scalar() {
    use crate::simd::Lanes;
    fn check<V: Lanes>(name: &str) {
        for seed in 0..64 {
            let src = awkward_vec(V::N, 900 + seed);
            let mut want = vec![Complex::ZERO; 4 * V::N + 2];
            let mut got = vec![Complex { re: f64::NAN, im: 7.0 }; 4 * V::N + 2];
            want[0] = got[0];
            want[4 * V::N + 1] = got[4 * V::N + 1];
            for (j, z) in src.iter().enumerate() {
                // SAFETY: `want` holds `4 N + 2` points.
                unsafe { f64::store_quads(want.as_mut_ptr().add(1 + 4 * j), z.re, z.im) };
            }
            // SAFETY: `src` holds `N` points and `got` `4 N + 2`.
            unsafe {
                let (re, im) = V::load_complex(src.as_ptr());
                V::store_quads(got.as_mut_ptr().add(1), re, im);
            }
            assert!(same_bits(&got[1..4 * V::N + 1], &want[1..4 * V::N + 1]), "{name} quadrants, seed {seed}");
            assert!(
                got[0].re.is_nan() && got[0].im == 7.0 && got[4 * V::N + 1].re.is_nan() && got[4 * V::N + 1].im == 7.0,
                "{name} wrote outside"
            );
        }
        let z = Complex { re: 0.25, im: -3.0 };
        let mut quad = [Complex::ZERO; 4];
        // SAFETY: `quad` holds 4 points.
        unsafe { f64::store_quads(quad.as_mut_ptr(), z.re, z.im) };
        assert!(same_bits(&quad, &[z, -z, Complex { re: z.im, im: -z.re }, Complex { re: -z.im, im: z.re }]), "{name} scalar form");
    }
    check::<f64>("scalar");
    #[cfg(target_arch = "aarch64")]
    check::<crate::simd::Neon>("NEON");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    check::<crate::simd::Wasm>("simd128");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        check::<crate::simd::Avx2NoFma>("AVX2 unfused");
        if std::arch::is_x86_feature_detected!("fma") {
            check::<crate::simd::Avx2>("AVX2+FMA");
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        #[target_feature(enable = "avx512f")]
        unsafe fn check_avx512() {
            check::<crate::simd::Avx512>("AVX-512F");
        }
        // SAFETY: guarded by `is_x86_feature_detected!("avx512f")`.
        unsafe { check_avx512() };
        if std::arch::is_x86_feature_detected!("avx512dq") && std::arch::is_x86_feature_detected!("avx512vl") {
            #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
            unsafe fn check_avx512_dq() {
                check::<crate::simd::Avx512Dq>("AVX-512F+DQ+VL");
            }
            // SAFETY: guarded by `is_x86_feature_detected!` for avx512f+dq+vl.
            unsafe { check_avx512_dq() };
        }
    }
}

fn same_bits(a: &[Complex], b: &[Complex]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
}

// Values that stress rounding: magnitudes over many binades, signed zeros and subnormals.
fn awkward_vec(len: usize, seed: u64) -> Vec<Complex> {
    let mut rng = StdRng::seed_from_u64(seed);
    let part = |rng: &mut StdRng| match rng.gen_range(0..16) {
        0 => 0.0,
        1 => -0.0,
        2 => f64::from_bits(rng.gen_range(1..1u64 << 52)) * if rng.gen() { 1.0 } else { -1.0 },
        _ => rng.gen_range(-1.0..1.0) * 2f64.powi(rng.gen_range(-60..60)),
    };
    (0..len).map(|_| Complex::new(part(&mut rng), part(&mut rng))).collect()
}

#[test]
fn test_quad_fast_kernels_match_generic_bit_for_bit() {
    use crate::transform::quad_kernel;
    // Each backend's `quad_fast` against the portable `quad_generic` on the same backend, both
    // directions, `ZP`, in place and into a buffer: every output bit (NEON's FCMLA kernel rounds
    // as `cmul` does), except on AVX2+FMA, whose `avx2_cmul_aos` rounds the other product of each
    // fused pair (`bound.rs` audits it) and is held to rounding error.
    let agree = |name: &str, fast: &[Complex], generic: &[Complex]| {
        if matches!(name, "AVX2+FMA" | "AVX-512F") {
            max_diff(fast, generic) / max_norm(generic) < 1e-14
        } else {
            same_bits(fast, generic)
        }
    };
    for &(cap, name) in &crate::simd::backends() {
        cap_lanes(cap);
        let lanes = crate::simd::fft_lanes();
        for (case, len) in [4usize, 8, 16, 64, 256].into_iter().enumerate() {
            if len < lanes {
                continue;
            }
            let rows = awkward_vec(4 * len, 9100 + case as u64);
            let tw = awkward_vec(3 * len, 9200 + case as u64);
            for in_place in [false, true] {
                for zp in [false, true] {
                    let mut rows = rows.clone();
                    if zp {
                        // Rows 2 and 3 are unread under `ZP`: NaN makes any read show.
                        rows[2 * len..].fill(Complex::new(f64::NAN, f64::NAN));
                    }
                    let fwd = |fast| quad_kernel::<FftForward>(&rows, &tw, len, zp, in_place, fast);
                    let (fast, generic) = (fwd(true), fwd(false));
                    let finite = |v: &[Complex]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
                    assert!(finite(&fast) && finite(&generic), "{name} forward read a ZP row, len {len}, in place {in_place}");
                    assert!(agree(name, &fast, &generic), "{name} forward, len {len}, zp {zp}, in place {in_place}");
                    if !zp {
                        let bwd = |fast| quad_kernel::<FftBackward>(&rows, &tw, len, false, in_place, fast);
                        assert!(agree(name, &bwd(true), &bwd(false)), "{name} backward, len {len}, in place {in_place}");
                    }
                }
            }
        }
    }
    cap_lanes(usize::MAX);
}

#[test]
fn test_pass_16_matches_pass_4_bit_for_bit() {
    use crate::transform::{core_2, force_sweep_16, pow2_zp_cutoff, transform_with_tables, StageTables};
    // Fused radix-16 sweeps (`pass_16`) against the separate radix-4 passes, on every backend: the
    // same bits forward (plain and zero-padded) and backward. Small leaves put several level pairs
    // (and an odd level, a `top_pass_8` half, an odd-part core) above the leaf at small sizes.
    let mut sizes = vec![1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 3 << 8, 5 << 9, 7 << 8, 9 << 8, 15 << 8];
    sizes.extend([21 << 8, 25 << 8, 27 << 8, 45 << 8, 1 << 16, 3 << 14]);
    if !cfg!(debug_assertions) {
        sizes.extend([1 << 17, 1 << 18, 3 << 16, 45 << 12]);
    }
    let tunings = [Tuning::default().with_leaf_log(4), Tuning::default().with_leaf_log(6), Tuning::default()];
    for &(cap, name) in &crate::simd::backends() {
        cap_lanes(cap);
        for &n in &sizes {
            let tw = dyn_fft_table(n);
            let tables = StageTables::of(n, &tw);
            let x = awkward_vec(n, 9300 + n as u64);
            let zp_len = if n.is_power_of_two() { pow2_zp_cutoff(n) } else { tables.zp_cutoff() };
            // A zero-padded forward transform never reads past `zp_len`, and production callers
            // leave stale scratch there: NaN makes any read show in the outputs.
            let mut x_zp = awkward_vec(n, 9400 + n as u64);
            x_zp[zp_len..].fill(Complex::new(f64::NAN, f64::NAN));
            for t in &tunings {
                if t.leaf_log != 4 && n < 1 << 16 {
                    continue;
                }
                let run = |sweep: bool, input: &[Complex], zp: bool| {
                    force_sweep_16(Some(sweep));
                    let mut fwd = input.to_vec();
                    if n.is_power_of_two() {
                        core_2::<FftForward>(&mut fwd, tw.top_rad2(), tw.core_even(), t, zp);
                    } else {
                        transform_with_tables::<FftForward>(&mut fwd, &tables, t, zp);
                    }
                    let mut bwd = fwd.clone();
                    if n.is_power_of_two() {
                        core_2::<FftBackward>(&mut bwd, tw.top_rad2(), tw.core_even(), t, false);
                    } else {
                        transform_with_tables::<FftBackward>(&mut bwd, &tables, t, false);
                    }
                    (fwd, bwd)
                };
                for (input, zp) in [(&x, false), (&x_zp, zp_len > 0)] {
                    let (fused_f, fused_b) = run(true, input, zp);
                    let (plain_f, plain_b) = run(false, input, zp);
                    let at = format!("{name}, n {n}, leaf_log {}, zp {zp}", t.leaf_log);
                    let finite = |v: &[Complex]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
                    assert!(finite(&fused_f) && finite(&plain_f), "a zero-padded pass read the padding: {at}");
                    assert!(same_bits(&fused_f, &plain_f), "forward differs: {at}");
                    assert!(same_bits(&fused_b, &plain_b), "backward differs: {at}");
                }
            }
        }
    }
    force_sweep_16(None);
    cap_lanes(usize::MAX);
}

#[test]
fn test_neon_aos_kernels_match_generic_bit_for_bit() {
    use crate::transform::{core_2, pairs_mode, pow2_zp_cutoff, transform_with_tables, PairsMode, StageTables};
    // NEON's one-complex-per-register kernels (`single_layer_fast`, `top_pass_8_fast`,
    // `pass_odd_fast` for radix 3, 5 and 7, `pass_9_fast`) against the generic SoA loops they
    // replace, through whole transforms: every output bit, forward (plain and zero-padded, with NaN
    // past the cutoff so a read of the padding shows) and backward. Small leaves and every fusable
    // radix-9 pair put each kernel at small sizes; odd inner legs leave a scalar tail. simd128's
    // `leaf_16_fast` is held the same way (under WASI). On other backends both runs take the same
    // path.
    #[cfg(target_arch = "aarch64")]
    let force = crate::simd::force_neon_generic;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let force = crate::simd::force_wasm_generic;
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let force = |_: bool| {};
    let mut sizes: Vec<usize> = (2..=13).map(|log| 1usize << log).collect();
    for odd in [3usize, 5, 7, 9, 15, 21, 25, 27, 45] {
        for core in [1usize, 2, 4, 8, 16, 32, 64, 128, 512] {
            sizes.push(odd * core);
        }
    }
    sizes.extend([9 << 10, 27 << 10, 7 << 11, 5 << 12]);
    if !cfg!(debug_assertions) {
        sizes.extend([1 << 15, 1 << 17, 1 << 19, 3 << 14, 9 << 13, 45 << 12, 25 << 10]);
    }
    let tunings = [Tuning::default().with_leaf_log(4), Tuning::default()];
    for &(cap, name) in &crate::simd::backends() {
        cap_lanes(cap);
        for &n in &sizes {
            let tw = dyn_fft_table(n);
            let tables = (!n.is_power_of_two()).then(|| StageTables::of(n, &tw));
            let zp_len = match &tables {
                None => pow2_zp_cutoff(n),
                Some(t) => t.zp_cutoff(),
            };
            let x = awkward_vec(n, 9500 + n as u64);
            let mut x_zp = awkward_vec(n, 9600 + n as u64);
            x_zp[zp_len..].fill(Complex::new(f64::NAN, f64::NAN));
            for t in &tunings {
                for mode in [PairsMode::Tuned, PairsMode::Always] {
                    let run = |generic: bool, input: &[Complex], zp: bool| {
                        force(generic);
                        pairs_mode(mode);
                        let mut fwd = input.to_vec();
                        let mut bwd = input.to_vec();
                        match &tables {
                            None => {
                                core_2::<FftForward>(&mut fwd, tw.top_rad2(), tw.core_even(), t, zp);
                                core_2::<FftBackward>(&mut bwd, tw.top_rad2(), tw.core_even(), t, false);
                            }
                            Some(tables) => {
                                transform_with_tables::<FftForward>(&mut fwd, tables, t, zp);
                                transform_with_tables::<FftBackward>(&mut bwd, tables, t, false);
                            }
                        }
                        force(false);
                        pairs_mode(PairsMode::Tuned);
                        (fwd, bwd)
                    };
                    // (A zero cutoff: no zero-padded forward at this size.)
                    let cases: &[(&[Complex], bool)] = if zp_len > 0 { &[(&x, false), (&x_zp, true)] } else { &[(&x, false)] };
                    for &(input, zp) in cases {
                        let (fast_f, fast_b) = run(false, input, zp);
                        let (gen_f, gen_b) = run(true, input, zp);
                        let at = format!("{name}, n {n}, leaf_log {}, {mode:?}, zp {zp}", t.leaf_log);
                        let finite = |v: &[Complex]| v.iter().all(|z| z.re.is_finite() && z.im.is_finite());
                        assert!(finite(&fast_f) && finite(&gen_f), "a zero-padded pass read the padding: {at}");
                        assert!(same_bits(&fast_f, &gen_f), "forward differs: {at}");
                        if !zp {
                            assert!(same_bits(&fast_b, &gen_b), "backward differs: {at}");
                        }
                    }
                }
            }
        }
    }
    cap_lanes(usize::MAX);
}

// simd128's `leaf_16_fast` against the generic `double_layer(q = 4)` + `narrow_radix4` on leaf inputs
// of signed zeros, small integers and infinities, where a skipped multiply by an exact `1` twiddle
// would show: every output bit (signed zeros included; NaN only where the generic one has NaN, whose
// sign wasm leaves open). On other backends both runs take the same path.
#[test]
fn test_wasm_leaf_16_keeps_signed_zeros() {
    use crate::transform::core_2;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let force = crate::simd::force_wasm_generic;
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    let force = |_: bool| {};
    let same = |a: &[Complex], b: &[Complex]| {
        let eq = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        a.iter().zip(b).all(|(x, y)| eq(x.re, y.re) && eq(x.im, y.im))
    };
    let mut rng = StdRng::seed_from_u64(9650);
    let t = Tuning::default();
    for n in [16usize, 64, 256] {
        let tw = dyn_fft_table(n);
        for case in 0..200 {
            let part = |rng: &mut StdRng| match rng.gen_range(0..if case < 150 { 6 } else { 7 }) {
                0 | 1 => 0.0,
                2 | 3 => -0.0,
                4 => 1.0,
                5 => -1.0,
                _ => f64::INFINITY,
            };
            let x: Vec<Complex> = (0..n).map(|_| Complex::new(part(&mut rng), part(&mut rng))).collect();
            for &(cap, name) in &crate::simd::backends() {
                cap_lanes(cap);
                let run = |generic: bool| {
                    force(generic);
                    let (mut fwd, mut bwd) = (x.clone(), x.clone());
                    core_2::<FftForward>(&mut fwd, tw.top_rad2(), tw.core_even(), &t, false);
                    core_2::<FftBackward>(&mut bwd, tw.top_rad2(), tw.core_even(), &t, false);
                    force(false);
                    (fwd, bwd)
                };
                let ((fast_f, fast_b), (gen_f, gen_b)) = (run(false), run(true));
                assert!(same(&fast_f, &gen_f), "{name}: forward n {n}, case {case}");
                assert!(same(&fast_b, &gen_b), "{name}: backward n {n}, case {case}");
            }
        }
    }
    cap_lanes(usize::MAX);
}

// simd128's `leaf_16_fast` multiplies by compile-time roots in place of `double_layer(q = 4)`'s
// `core_even` rows: they must be the same bits (signed zeros too) in every table, lent or cached, for
// any even core it is cut from.
#[test]
fn test_wasm_leaf16_roots_match_table() {
    use crate::simd::WASM_LEAF16_ROOTS;
    let bits = |z: &Complex| (z.re.to_bits(), z.im.to_bits());
    for log in (4..=16).step_by(2) {
        let n = 1usize << log;
        let mut buf = vec![Complex::ZERO; crate::size::fft_table_points(n)];
        let lent = SliceFftTwiddles::build(n, &mut buf);
        let cached = dyn_fft_table(n);
        for (table, kind) in [(lent.core_even(), "lent"), (cached.core_even(), "cached")] {
            for (t, root) in WASM_LEAF16_ROOTS.iter().enumerate() {
                assert_eq!(bits(&table[t]), bits(root), "{kind} table of {n} points, row {}, column {}", t / 4 + 1, t % 4);
            }
        }
    }
}

#[test]
fn test_neon_recombine_matches_generic_bit_for_bit() {
    use crate::product::{recombine, recombine_acc};
    use crate::size::product_table_words;
    use crate::twiddles::{exact_roots, ProductLent};
    // NEON's one-complex-per-register `recombine_fast` against the generic loop, in place and out of
    // place (a fresh `recombine_acc`), product and square: every output bit, on awkward values
    // (signed zeros, subnormals, wide exponents) at every packed size up to `2^12` (`2^9` in debug).
    #[cfg(target_arch = "aarch64")]
    let force = crate::simd::force_neon_generic;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let force = crate::simd::force_wasm_generic;
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let force = |_: bool| {};
    for m in test_sizes(if cfg!(debug_assertions) { 1 << 9 } else { 1 << 12 }, 1) {
        let mut words = vec![0u64; product_table_words(2 * m).unwrap()];
        let lent = ProductLent::build(2 * m, &mut words);
        let roots = exact_roots(&lent.complex, m);
        let (za, zb) = (awkward_vec(m, 9700 + m as u64), awkward_vec(m, 9800 + m as u64));
        for &(cap, name) in &crate::simd::backends() {
            cap_lanes(cap);
            for sqr in [false, true] {
                let run = |generic: bool| {
                    force(generic);
                    let (mut in_place, mut fresh) = (za.clone(), vec![Complex::ZERO; m]);
                    if sqr {
                        recombine::<true>(&mut in_place, &[], lent.recombine, &roots);
                        recombine_acc::<true, true>(&mut fresh, &za, &[], lent.recombine, &roots);
                    } else {
                        recombine::<false>(&mut in_place, &zb, lent.recombine, &roots);
                        recombine_acc::<false, true>(&mut fresh, &za, &zb, lent.recombine, &roots);
                    }
                    force(false);
                    (in_place, fresh)
                };
                let ((fast, fast_out), (generic, generic_out)) = (run(false), run(true));
                assert!(same_bits(&fast, &generic), "{name}: m {m}, sqr {sqr}: in place differs");
                assert!(same_bits(&fast_out, &generic_out), "{name}: m {m}, sqr {sqr}: out of place differs");
            }
        }
        cap_lanes(usize::MAX);
    }
}

#[test]
fn test_neon_pointwise_matches_generic_bit_for_bit() {
    // NEON's one-complex-per-register pointwise product (`cmul_scale_fast`) against the generic
    // loop, through whole cyclic convolutions (odd lengths leave a scalar tail): every output bit.
    #[cfg(target_arch = "aarch64")]
    let force = crate::simd::force_neon_generic;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let force = crate::simd::force_wasm_generic;
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "wasm32", target_feature = "simd128"))))]
    let force = |_: bool| {};
    let t = Tuning::default();
    for n in [2usize, 3, 4, 5, 6, 9, 12, 15, 16, 20, 45, 64, 96, 1024, 1536] {
        let (a, b) = (awkward_vec(n, 9900 + n as u64), awkward_vec(n, 9950 + n as u64));
        let tw = dyn_fft_table(n);
        for &(cap, name) in &crate::simd::backends() {
            cap_lanes(cap);
            let run = |generic: bool| {
                force(generic);
                let (mut res, mut scr) = (vec![Complex::ZERO; n], vec![Complex::ZERO; n]);
                fft_convolution(&a, &b, &mut res, &tw, &mut scr, &t);
                force(false);
                res
            };
            assert!(same_bits(&run(false), &run(true)), "{name}: n {n}");
        }
        cap_lanes(usize::MAX);
    }
}

// --- Chunked lopsided products (PERF2-M2) ---

use crate::product::{chunk_mode, ChunkMode, CHUNKED_RUNS};

fn chunked_runs() -> usize {
    CHUNKED_RUNS.with(|r| r.get())
}

// `p.mul(a, b)` into `out_len` limbs (prefilled with a marker) under `mode`: `(out, top, chunked)`.
fn mul_in_mode(p: &Product<'_>, a: &[u64], b: &[u64], out_len: usize, mode: ChunkMode) -> (Vec<u64>, u64, bool) {
    let (mut out, mut scratch) = (vec![0x5a5a_5a5a_5a5a_5a5a; out_len], vec![0u64; p.scratch_len()]);
    let before = chunked_runs();
    chunk_mode(mode);
    let top = p.mul(a, b, &mut out, &mut scratch);
    chunk_mode(ChunkMode::Model);
    (out, top.unwrap_or_else(|e| panic!("{} x {} under {mode:?}: {e:?}", a.len(), b.len())), chunked_runs() > before)
}

// The schoolbook product in the `out_len` limbs a call writes and the top limb it returns.
fn want_in(a: &[u64], b: &[u64], out_len: usize) -> (Vec<u64>, u64) {
    let mut full = schoolbook(a, b);
    let least = a.len() + b.len() - 1;
    full.resize(out_len.max(least + 1), 0);
    if out_len == least {
        let top = full[least];
        full.truncate(least);
        (full, top)
    } else {
        full.truncate(out_len);
        (full, 0)
    }
}

// PERF2-M2: lopsided products a cached plan runs in chunks of the long operand are exact, equal to
// the schoolbook product and bit for bit to the whole transform, in both operand orders, with the
// chunk length the cost model picks and forced ones (the hook runs them on every target, whatever
// the cost table holds). `2048 x 16,384` is only checked whole; its 4096-limb chunks are guaranteed.
#[test]
fn test_chunked_lopsided_products_are_exact() {
    let t = Tuning::default();
    let shapes = [
        (64, 512, vec![192, 100]),
        (100, 800, vec![412, 300]),
        (100, 10_000, vec![924, 4000]),
        (256, 16_384, vec![768, 3840]),
        (1000, 8000, vec![4120, 2000]),
        (1000, 15_000, vec![3096, 7000]),
        (2048, 16_384, vec![4096]),
    ];
    assert!(!Product::is_guaranteed(2048, 16_384) && Product::is_checked(2048, 16_384));
    assert!(Product::is_guaranteed(2048, 4096));
    for (i, (la, lb, cs)) in shapes.into_iter().enumerate() {
        let (a, b) = (limbs(la, 9100 + i as u64), limbs(lb, 9200 + i as u64));
        let p = Product::new(la, lb, &t).unwrap();
        for out_len in [la + lb - 1, la + lb + 2] {
            let want = want_in(&a, &b, out_len);
            let (whole, top, chunked) = mul_in_mode(&p, &a, &b, out_len, ChunkMode::Whole);
            assert!(!chunked && (&whole, top) == (&want.0, want.1), "{la} x {lb} whole");
            let mut modes = vec![ChunkMode::Model];
            modes.extend(cs.iter().map(|&c| ChunkMode::Limbs(c)));
            for mode in modes {
                for (x, y) in [(&a, &b), (&b, &a)] {
                    let (got, top, chunked) = mul_in_mode(&p, x, y, out_len, mode);
                    assert!(chunked || mode == ChunkMode::Model, "{la} x {lb} {mode:?} ran whole");
                    assert_eq!((&got, top), (&want.0, want.1), "{la} x {lb} {mode:?} into {out_len}");
                }
            }
        }
    }
}

// PERF2-H1 with PERF2-M2: a chunked product works in the scratch its cached plan placed
// (`place_scratch`): wherever the caller's scratch of exactly `scratch_len` words starts in a page
// (64-byte boundaries and odd words), the short spectrum starts there, on a 64-byte boundary and,
// from 1024 plan points, `DATA_SKEW` past the cached tables (which the chunk's share), and the
// chunk's spectrum starts a whole number of pages past it wherever the chunk's power-of-two part
// has 256 points or more; the chunk layout fits the placed words (`product_chunked` asserts both
// spectra's alignment) and every product is exact.
#[test]
fn test_chunked_products_skew_with_their_plans() {
    use crate::bound::{chunk_scratch_words, find_product_plan_for, norm_product};
    use crate::simd::{DATA_SKEW, PAGE_BYTES};
    let t = Tuning::default();
    let offsets: Vec<usize> = (0..PAGE_BYTES).step_by(256).chain([8, 24, 56, 1032, PAGE_BYTES - 8]).collect();
    let mut backing = vec![0u64; 2 * PAGE_BYTES];
    let mut seen_skewed_chunk = false;
    for (i, (la, lb, c)) in [(100, 800, 300), (100, 10_000, 924), (256, 16_384, 3840), (1000, 15_000, 3096)].into_iter().enumerate() {
        let (a, b) = (limbs(la, 9300 + i as u64), limbs(lb, 9400 + i as u64));
        let p = Product::new(la, lb, &t).unwrap();
        let (m, need) = (p.transform_len(), p.scratch_len());
        let chunk_digits = find_product_plan_for(la + c, norm_product(la, c)).unwrap().0;
        let want = want_in(&a, &b, la + lb - 1);
        backing.resize(need + 2 * PAGE_BYTES, 0);
        for &off in &offsets {
            let page = (backing.as_ptr() as usize).wrapping_neg() % PAGE_BYTES / 8;
            let scratch = &mut backing[page + off / 8..page + off / 8 + need];
            let start = scratch.as_ptr() as usize;
            let placed = p.place_scratch(scratch);
            let (zs, room) = (placed.as_ptr() as usize, placed.len());
            let what = format!("{la} x {lb} in chunks of {c} on {chunk_digits} digits, scratch at +{off}");
            assert!(chunk_scratch_words(chunk_digits, la) <= room && 2 * 2 * m <= room, "{what}: {room} words placed");
            if m >= crate::size::SKEW_FROM {
                assert_eq!(zs % PAGE_BYTES, (crate::twiddles::TABLE_SKEW + DATA_SKEW) % PAGE_BYTES, "{what}");
                let mc = chunk_digits / 2;
                if mc.trailing_zeros() >= 8 {
                    let zc = zs + chunk_digits.next_multiple_of(8) * 8;
                    assert_eq!(zc % PAGE_BYTES, zs % PAGE_BYTES, "{what}: the chunk's spectrum");
                    seen_skewed_chunk = true;
                }
            } else {
                assert!(zs - start < 64 && zs % 64 == 0, "{what}");
            }
            let mut out = vec![0x5a5a_5a5a_5a5a_5a5a; la + lb - 1];
            let before = chunked_runs();
            chunk_mode(ChunkMode::Limbs(c));
            let top = p.mul(&a, &b, &mut out, &mut backing[page + off / 8..page + off / 8 + need]);
            chunk_mode(ChunkMode::Model);
            assert!(chunked_runs() > before, "{what}: ran whole");
            assert_eq!((out, top.unwrap()), want, "{what}");
        }
    }
    assert!(seen_skewed_chunk);
}

// The cost model chunks the very lopsided shapes it was measured on, and only where the table
// `Product` plans on has its chunk model on (the backend's, and forced on this thread, the M1's and
// the i7-8750H's tables on every target); it never chunks a near-balanced pair, a small one or a
// square. Every choice is guaranteed, fits the plan's scratch and takes at least two chunks.
#[test]
fn test_chunk_model_choices() {
    use crate::bound::{chunk_holds, chunk_plan, force_product_costs, product_costs, AVX2_FMA_COSTS, AVX512_COSTS, NEON_FCMA_COSTS};
    use crate::bound::{CHUNK_MIN_LIMBS, CHUNK_MIN_RATIO};
    use crate::size::size_parts;
    let t = Tuning::default();
    for forced in [None, Some(&NEON_FCMA_COSTS), Some(&AVX2_FMA_COSTS), Some(&AVX512_COSTS)] {
        force_product_costs(forced);
        let measured = product_costs().chunked();
        assert!(measured || forced.is_none());
        let plan = |la: usize, lb: usize| chunk_plan(la, lb, Product::new(la, lb, &t).unwrap().digits());
        for (la, lb) in [(100, 10_000), (256, 16_384), (1000, 15_000), (100, 800), (1, 100_000)] {
            assert_eq!(plan(la, lb).is_some(), measured, "{la} x {lb}");
        }
        for (la, lb) in [(1000, 2000), (3000, 5000), (4096, 4096), (10, 100), (1, 120), (500, 1999)] {
            assert_eq!(plan(la, lb), None, "{la} x {lb}");
        }
        for la in [1usize, 2, 7, 30, 64, 100, 333, 1000, 2048] {
            for ratio in [4usize, 5, 8, 13, 40, 300] {
                let lb = la * ratio + la / 3;
                let Ok(p) = Product::new(la, lb, &t) else { continue };
                let Some((chunk_digits, c)) = chunk_plan(la, lb, p.digits()) else { continue };
                assert!(measured && la + lb >= CHUNK_MIN_LIMBS && lb >= CHUNK_MIN_RATIO * la, "{la} x {lb}");
                let (part, twos) = size_parts(chunk_digits / 4).unwrap();
                assert!(c < lb && chunk_digits / 4 == la + c, "{la} x {lb}: {c} limbs on {chunk_digits} digits");
                assert!(chunk_holds(la, c, part, twos as u32, p.digits()), "{la} x {lb}: {c} on {chunk_digits}");
            }
        }
    }
    force_product_costs(None);
}

// The search walks only the cost frontier and stops early on its floors; it must pick what a walk
// over every measured size picks (least `cost (1 + 3 n)` below the margin, guaranteed and within the
// scratch), except where that walk's pick is a size some larger one costs no more than (left out of
// the frontier, which loses it only when the larger size does not hold). Shapes from 1 to 100,000
// limbs, near-Fibonacci ratios, on their own plans and on larger plans' digits; on the backend's
// table and, forced on this thread, the M1 table on every target.
#[test]
fn test_chunk_search_matches_a_full_walk() {
    use crate::bound::{chunk_holds, chunk_plan, force_product_costs, may_chunk, product_costs, AVX512_COSTS, NEON_FCMA_COSTS};
    use crate::bound::CHUNK_MARGIN_PCT;
    use crate::size::{size_parts, FFT_ODD_PARTS};
    let t = Tuning::default();
    for forced in [None, Some(&NEON_FCMA_COSTS), Some(&AVX512_COSTS)] {
        force_product_costs(forced);
        let costs = product_costs();
        let mut sizes: Vec<(usize, usize, u32, u128)> = (0..FFT_ODD_PARTS.len())
            .flat_map(|part| (0..32u32).map(move |twos| (part, twos)))
            .filter_map(|(part, twos)| {
                let cost = costs.cost(part, twos) as u128;
                (cost != 0).then(|| (FFT_ODD_PARTS[part] << twos, part, twos, cost))
            })
            .collect();
        sizes.sort();
        let dominated = |size: usize, cost: u128| sizes.iter().any(|&(s, _, _, c)| s > size && c <= cost);
        let full_walk = |short: usize, long: usize, digits: usize| -> Option<(usize, u128)> {
            let (part, twos) = size_parts(digits / 4)?;
            let whole = costs.cost(part, twos as u32) as u128;
            let mut best: Option<(usize, u128)> = None;
            for &(size, part, twos, cost) in &sizes {
                if size <= short || size >= short + long {
                    continue;
                }
                let c = size - short;
                let total = cost * (1 + 3 * long.div_ceil(c) as u128);
                let wins = 100 * total < 4 * whole * (100 - CHUNK_MARGIN_PCT) && best.is_none_or(|(_, b)| total < b);
                if wins && chunk_holds(short, c, part, twos, digits) {
                    best = Some((size, total));
                }
            }
            best
        };
        let mut lens = vec![1usize, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181, 6765];
        lens.extend([10_946, 17_711, 28_657, 46_368, 75_025, 100_000, 64, 100, 512, 800, 1000, 2048, 10_000, 16_384]);
        let (mut searched, mut chunked) = (0, 0);
        for &la in &lens {
            for &lb in lens.iter().filter(|&&lb| lb >= la) {
                let Ok(own) = Product::new(la, lb, &t) else { continue };
                let larger = Product::new(lb, lb, &t).map_or(own.digits(), |p| p.digits());
                for (short, long, digits) in [(la, lb, own.digits()), (la.div_ceil(2), lb, own.digits()), (la, lb, larger)] {
                    let got = chunk_plan(short, long, digits);
                    if !may_chunk(short, long, costs) {
                        assert_eq!(got, None, "{short} x {long}");
                        continue;
                    }
                    let want = full_walk(short, long, digits);
                    searched += 1;
                    chunked += usize::from(got.is_some());
                    match (got, want) {
                        (Some((d, c)), Some((size, _))) if d == 4 * size => assert_eq!(c, size - short),
                        (_, Some((size, total))) => {
                            let cost = sizes.iter().find(|e| e.0 == size).unwrap().3;
                            assert!(dominated(size, cost), "{short} x {long} on {digits}: {got:?}, not {size} ({total})");
                        }
                        (got, None) => assert_eq!(got, None, "{short} x {long} on {digits}"),
                    }
                }
            }
        }
        let measured = costs.chunked();
        assert!((searched > 500 && chunked > 100) == measured, "{chunked} of {searched} chunked");
    }
    force_product_costs(None);
}

// Chunk seams: chunk lengths from 1 to past the long operand (one chunk), short operands of 1 to 9
// limbs (shorter than, equal to and longer than a chunk), a partial last chunk, all-zero and
// trailing-zero chunks, trailing zeros on either operand, and balanced-digit extremes (`0x8000`,
// `0x7fff` runs and all ones, whose carries run through every overlap) on both sides of each seam;
// `out` of the least length (top limb returned) and longer (written, zeros after).
#[test]
fn test_chunk_seams_are_exact() {
    let t = Tuning::default();
    let patterns: [fn(usize, usize) -> u64; 6] = [
        |i, _| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        |_, _| u64::MAX,
        |_, _| 0x8000_8000_8000_8000,
        |_, _| 0x7fff_7fff_7fff_7fff,
        |i, c| if (i / c) % 2 == 1 { 0 } else { 0x8000_7fff_8000_7fff ^ i as u64 },
        |i, c| if i % c == c - 1 || i % c == 0 { 0x8000_0000_0000_0000 } else { 0x7fff_ffff_ffff_ffff },
    ];
    let mut runs = 0;
    for la in [1usize, 2, 3, 5, 9] {
        let lb = 41;
        let p = Product::new(la, lb, &t).unwrap();
        for c in [1usize, 2, 3, 4, 5, 8, 9, 10, 13, 20, 21, 40, 41, 50] {
            for (k, pattern) in patterns.iter().enumerate() {
                let a: Vec<u64> = (0..la).map(|i| patterns[(k + 1) % patterns.len()](i + 7, la)).collect();
                let mut b: Vec<u64> = (0..lb).map(|i| pattern(i, c)).collect();
                if k == 0 {
                    // A zero chunk, a chunk of trailing zeros and trailing zeros on the operand.
                    b[c.min(lb)..(2 * c).min(lb)].fill(0);
                    b[(3 * c).min(lb)..(4 * c - 1).min(lb)].fill(0);
                    b[lb - 2..].fill(0);
                }
                let mut a_padded = a.clone();
                a_padded.push(0);
                for (x, y) in [(&a, &b), (&b, &a), (&a_padded, &b)] {
                    if !p.takes(x.len(), y.len()) {
                        continue;
                    }
                    let least = x.len() + y.len() - 1;
                    for out_len in [least, least + 1, least + 3] {
                        let want = want_in(x, y, out_len);
                        let (got, top, chunked) = mul_in_mode(&p, x, y, out_len, ChunkMode::Limbs(c));
                        runs += usize::from(chunked);
                        assert_eq!((&got, top), (&want.0, want.1), "{la} x {lb}, c = {c}, pattern {k}, into {out_len}");
                    }
                }
            }
        }
    }
    assert!(runs > 1000, "only {runs} chunked runs");
    // All ones by all ones, chunked: every overlap carries through the chunk's limbs.
    let p = Product::new(3, 64, &t).unwrap();
    for c in [1, 2, 3, 7, 60] {
        let (got, top, chunked) = mul_in_mode(&p, &[u64::MAX; 3], &[u64::MAX; 64], 66, ChunkMode::Limbs(c));
        let mut want = ones_product(64, 3);
        assert!(chunked && top == want.pop().unwrap() && got == want, "all ones, c = {c}");
    }
}

// A plan chunks the pair it is given, not the one it was made for, and only on its own scratch: a
// plan for a balanced pair chunks a lopsided one it takes, one for a lopsided pair runs a square
// whole, and the exact `scratch_len` from any start holds the chunks.
#[test]
fn test_chunked_products_on_plans_for_other_pairs() {
    let t = Tuning::default();
    let (a, b) = (limbs(100, 9301), limbs(9000, 9302));
    let want = want_in(&a, &b, a.len() + b.len() - 1);
    for (pa, pb) in [(5000usize, 5000usize), (1000, 15_000), (100, 9000)] {
        let p = Product::new(pa, pb, &t).unwrap();
        for mode in [ChunkMode::Model, ChunkMode::Limbs(700), ChunkMode::Limbs(2900)] {
            for start in [0usize, 1, 3, 7] {
                let mut words = vec![0u64; p.scratch_len() + start];
                let mut out = vec![0u64; a.len() + b.len() - 1];
                let before = chunked_runs();
                chunk_mode(mode);
                let top = p.mul(&a, &b, &mut out, &mut words[start..]).unwrap();
                chunk_mode(ChunkMode::Model);
                assert!(mode == ChunkMode::Model || chunked_runs() > before, "{pa} x {pb} {mode:?}");
                assert_eq!((&out, top), (&want.0, want.1), "{pa} x {pb} {mode:?} from word {start}");
            }
        }
    }
    // Squares (`sqr`, and `mul` of a balanced pair) never chunk.
    let p = Product::new(1000, 15_000, &t).unwrap();
    let x = limbs(3000, 9303);
    let (mut out, mut scratch) = (vec![0u64; 6000], vec![0u64; p.scratch_len()]);
    let before = chunked_runs();
    chunk_mode(ChunkMode::Limbs(100));
    p.sqr(&x, &mut out, &mut scratch).unwrap();
    chunk_mode(ChunkMode::Model);
    assert_eq!(chunked_runs(), before);
    assert!(!mul_in_mode(&p, &x, &x, 5999, ChunkMode::Model).2);
}

// A forced chunk length past what the plan's scratch or the guarantee allows runs the whole product.
#[test]
fn test_unfit_chunks_run_whole() {
    let t = Tuning::default();
    let (a, b) = (limbs(500, 9401), limbs(1000, 9402));
    let p = Product::new(500, 1000, &t).unwrap();
    let want = want_in(&a, &b, 1499);
    // Chunks of 999 limbs take a transform as long as the plan's: their scratch does not fit.
    let (got, top, chunked) = mul_in_mode(&p, &a, &b, 1499, ChunkMode::Limbs(999));
    assert!(!chunked && (&got, top) == (&want.0, want.1));
    // `8000 x 8000` chunks of a checked `8000 x 15,000` plan are not guaranteed.
    let (x, y) = (limbs(8000, 9403), limbs(15_000, 9404));
    let p = Product::new(8000, 15_000, &t).unwrap();
    let (mut out, mut scratch) = (vec![0u64; 22_999], vec![0u64; p.scratch_len()]);
    let before = chunked_runs();
    chunk_mode(ChunkMode::Limbs(8000));
    let r = p.mul(&x, &y, &mut out, &mut scratch);
    chunk_mode(ChunkMode::Model);
    assert!(chunked_runs() == before && r.is_ok());
    assert_eq!(out[..], schoolbook(&x, &y)[..22_999]);
}

// Lent plans never chunk, fetch nothing and allocate nothing extra; a cached chunked call fetches
// one set of tables (the chunks'), and a zero operand none, chunked or not.
#[test]
fn test_chunked_products_and_tables() {
    let t = Tuning::default();
    let (a, b) = (limbs(100, 9501), limbs(10_000, 9502));
    let want = want_in(&a, &b, 10_099);
    let fetches = |f: &mut dyn FnMut()| {
        CACHE_FETCHES.with(|c| c.set(0));
        f();
        CACHE_FETCHES.with(|c| c.get())
    };
    let mut tables = vec![0u64; Product::table_len(100, 10_000, &t).unwrap()];
    let lent = Product::new_in(100, 10_000, &mut tables, &t).unwrap();
    for mode in [ChunkMode::Model, ChunkMode::Limbs(924)] {
        let mut r = None;
        assert_eq!(fetches(&mut || r = Some(mul_in_mode(&lent, &a, &b, 10_099, mode))), 0);
        let (got, top, chunked) = r.unwrap();
        assert!(!chunked && (&got, top) == (&want.0, want.1), "lent {mode:?}");
    }
    let p = Product::new(100, 10_000, &t).unwrap();
    let mut r = None;
    assert_eq!(fetches(&mut || r = Some(mul_in_mode(&p, &a, &b, 10_099, ChunkMode::Limbs(924)))), 1);
    let (got, top, chunked) = r.unwrap();
    assert!(chunked && (&got, top) == (&want.0, want.1));
    let zeros = vec![0u64; 10_000];
    let mut r = None;
    assert_eq!(fetches(&mut || r = Some(mul_in_mode(&p, &a, &zeros, 10_099, ChunkMode::Limbs(924)))), 0);
    let (got, top, chunked) = r.unwrap();
    assert!(!chunked && top == 0 && got.iter().all(|&w| w == 0));
}

// The chunked path on every backend this CPU runs, bit for bit the whole product.
#[test]
fn test_chunked_products_on_every_backend() {
    let t = Tuning::default();
    let (a, b) = (limbs(37, 9601), limbs(3001, 9602));
    let p = Product::new(37, 3001, &t).unwrap();
    let want = want_in(&a, &b, 3037);
    for &(cap, name) in &crate::simd::backends() {
        cap_lanes(cap);
        for c in [91, 219, 475, 1000] {
            let (got, top, chunked) = mul_in_mode(&p, &a, &b, 3037, ChunkMode::Limbs(c));
            assert!(chunked && (&got, top) == (&want.0, want.1), "{name}: c = {c}");
        }
    }
    cap_lanes(usize::MAX);
}

#[test]
fn test_topology_detection_and_target_presets() {
    use crate::par::{fast_cores, parse_cpu_list_count, parse_decimal_u32, should_steal_for};

    // Linux sysfs parsers (stack-only, zero-heap).
    assert_eq!(parse_decimal_u32(b"1024\n"), Some(1024));
    assert_eq!(parse_decimal_u32(b"  512 "), Some(512));
    assert_eq!(parse_decimal_u32(b""), None);
    assert_eq!(parse_decimal_u32(b"abc"), None);
    assert_eq!(parse_cpu_list_count(b"0-15\n"), 16);
    assert_eq!(parse_cpu_list_count(b"0-7,16-23\n"), 16);
    assert_eq!(parse_cpu_list_count(b"0,2,4,6"), 4);
    assert_eq!(parse_cpu_list_count(b""), 0);

    // Homogeneous CPUs never over-decompose; heterogeneous CPUs steal above `fast_cores` or > half pool.
    assert!(!should_steal_for(4, 8, usize::MAX));
    assert!(!should_steal_for(8, 8, usize::MAX));
    assert!(!should_steal_for(1, 8, 4));
    assert!(!should_steal_for(2, 4, 4));
    assert!(should_steal_for(4, 4, 4));
    assert!(should_steal_for(2, 8, 4));
    assert!(!should_steal_for(4, 8, 8));
    assert!(should_steal_for(4, 16, 8));

    // Host fast-core probe is positive and stable across repeated calls.
    let fast = fast_cores();
    assert!(fast >= 1 && fast == fast_cores());

    // Apple Silicon gets 128 B lines & 64 KiB leaves; all other targets (including Linux AArch64)
    // get 64 B lines & 16 KiB leaves.
    let t = Tuning::preset(1);
    if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        assert_eq!((t.line(), t.leaf_log), (128, 12));
    } else {
        assert_eq!((t.line(), t.leaf_log), (64, 10));
    }
}
