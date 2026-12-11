//! Public API verification under `--no-default-features` (`#![no_std]`, zero dependencies):
//! every plan on caller-lent tables, held to the build with `std` by an exact digest of every
//! integer limb written and tight ground-truth checks on complex outputs.

use bigbits_fft::{limb, Complex, Convolution, FftError, Product, Shape, Sign, SpectrumPlan, Tuning, Verification};

const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;

// Digest of all `Product` output words (exact integer limbs, bit-identical across std and no_std
// and across every target). Checked in both `--no-default-features` and default `std` builds.
const PRODUCT_DIGEST: u64 = 0xc227_aada_fdf1_4873;
// Digest of every limb spectrum output word (`limb`: carried limbs, their carries, and columns).
const LIMB_DIGEST: u64 = 0xd66c_3160_1c47_cd3b;

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            s ^ s >> 29
        })
        .collect()
}

fn cvec(len: usize, seed: u64) -> Vec<Complex> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            Complex::new(((s >> 48) as i16 as f64) * 0.01, (((s >> 32) & 0xFFFF) as i16 as f64) * 0.01)
        })
        .collect()
}

fn digest(acc: &mut u64, words: &[u64]) {
    for word in words {
        for byte in word.to_le_bytes() {
            *acc = (*acc ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn schoolbook(a: &[u64], b: &[u64]) -> Vec<u64> {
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

fn ones_product(l: usize, m: usize) -> Vec<u64> {
    let mut want = vec![u64::MAX; l + m];
    want[0] = 1;
    want[1..m].fill(0);
    want[l] = u64::MAX - 1;
    want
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

fn max_diff(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| ((x.re - y.re).powi(2) + (x.im - y.im).powi(2)).sqrt())
        .fold(0.0f64, f64::max)
}

fn max_norm(a: &[Complex]) -> f64 {
    a.iter()
        .map(|x| (x.re * x.re + x.im * x.im).sqrt())
        .fold(1.0f64, f64::max)
}

#[test]
fn a_build_without_std_matches_ground_truth_and_std_digest() {
    let build = if cfg!(feature = "std") { "with" } else { "without" };
    let t = Tuning::preset(1);
    let mut acc = 0xcbf2_9ce4_8422_2325u64;

    // 1. Products
    for &(la, lb) in &[(1usize, 1usize), (9, 40), (120, 95), (300, 700), (1024, 1024)] {
        let (a, b) = (limbs(la, 3), limbs(lb, 5));
        let mut tables = vec![DIRTY; Product::table_len(la, lb, &t).unwrap()];
        let prod = Product::new_in(la, lb, &mut tables, &t).unwrap();
        let mut scratch = vec![DIRTY; prod.scratch_len()];
        let (mut whole, mut least) = (vec![DIRTY; la + lb], vec![DIRTY; la + lb - 1]);
        assert_eq!(prod.mul(&a, &b, &mut whole, &mut scratch).unwrap(), 0);
        let top = prod.mul(&a, &b, &mut least, &mut scratch).unwrap();
        assert_eq!(&whole[..la + lb - 1], &least[..]);
        assert_eq!(whole[la + lb - 1], top);
        assert_eq!(whole, schoolbook(&a, &b));
        digest(&mut acc, &whole);

        // All ones
        let (l, m) = (la.max(lb), la.min(lb));
        prod.mul(&vec![u64::MAX; la], &vec![u64::MAX; lb], &mut whole, &mut scratch).unwrap();
        assert_eq!(whole, ones_product(l, m));

        // Shorter operands and square on the same plan
        let s = (la / 2).min(lb / 2).max(1);
        let mut sq = vec![DIRTY; 2 * s];
        prod.sqr(&a[..s], &mut sq, &mut scratch).unwrap();
        assert_eq!(sq, schoolbook(&a[..s], &a[..s]));
        digest(&mut acc, &sq);
    }

    // 2. Convolutions (linear & cyclic)
    for &(la, lb) in &[(1usize, 1usize), (9, 40), (120, 95)] {
        let (x, y) = (cvec(la, 7), cvec(lb, 11));
        let n = Convolution::cyclic_len(la.max(lb)).unwrap();
        for shape in [Shape::Linear { a: la, b: lb }, Shape::Cyclic { n }] {
            let mut tables = vec![Complex::ZERO; Convolution::table_len(shape).unwrap()];
            let conv = Convolution::new_in(shape, &mut tables, &t).unwrap();
            let mut out = vec![Complex::ZERO; conv.len()];
            let mut scratch = vec![Complex::ZERO; conv.scratch_len()];
            conv.mul(&x, &y, &mut out, &mut scratch);
            let cyc = matches!(shape, Shape::Cyclic { .. }).then_some(conv.len());
            let want = naive_conv(&x, &y, cyc);
            assert!(max_diff(&out, &want) / max_norm(&want) < 1e-11, "conv {shape:?}");

            let s = &y[..lb.min(la)];
            conv.sqr(s, &mut out, &mut scratch);
            let mut want_sq = naive_conv(s, s, cyc);
            want_sq.resize(conv.len(), Complex::ZERO);
            assert!(max_diff(&out, &want_sq) / max_norm(&want_sq) < 1e-11, "conv sqr {shape:?}");
        }
    }

    // 3. Spectra (batch shifted/scaled sum, mul_assign, square, invert_band)
    for &(la, lb) in &[(1usize, 1usize), (9, 40), (120, 95)] {
        let (x, y) = (cvec(la, 13), cvec(lb, 17));
        let len = (la + lb).max(2 * lb + 1);
        let shape = Shape::Span { len };
        let mut tables = vec![Complex::ZERO; SpectrumPlan::table_len(shape).unwrap()];
        let plan = SpectrumPlan::new_in(shape, &mut tables, &t).unwrap();
        let w = plan.spectrum_len();
        let mut store = vec![Complex::ZERO; 3 * w];
        let (xs, rest) = store.split_at_mut(w);
        let (ys, acc_s) = rest.split_at_mut(w);
        let (mut sx, mut sy) = (plan.forward(&x, xs), plan.forward(&y, ys));
        let mut sum = plan.zeroed(&mut *acc_s);
        sum.mul_add(&sx, &sy);
        sum.sqr_add_shifted(&sy, 1, 2.0, Sign::Minus);
        let bnd = sum.error_bound();
        let mut out = vec![Complex::ZERO; len];
        plan.invert(sum, &mut out);

        let mut want = vec![Complex::ZERO; len];
        for (k, c) in naive_conv(&x, &y, None).into_iter().enumerate() {
            want[k] += c;
        }
        for (k, c) in naive_conv(&y, &y, None).into_iter().enumerate() {
            want[k + 1] -= c.scale(2.0);
        }
        assert!(max_diff(&out, &want) <= bnd + 1e-10 * max_norm(&want) && max_diff(&out, &want) / max_norm(&want) < 1e-11, "spectrum {la}x{lb}");

        // Exact integer spectrum inversion in no_std (reloading existing spectra via `forward_i64_into`).
        let xi: Vec<i64> = (0..la).map(|i| (i as i64 * 13) - 100).collect();
        let yi: Vec<i64> = (0..lb).map(|i| (i as i64 * 7) - 50).collect();
        plan.forward_i64_into(&xi, &mut sx);
        plan.forward_i64_into(&yi, &mut sy);
        let mut isum = plan.zeroed(&mut *acc_s);
        isum.mul_add(&sx, &sy);
        isum.sqr_add_shifted(&sy, 1, 2.0, Sign::Minus);
        let mut iout = vec![0i64; len];
        plan.invert_i64(isum, &mut iout).unwrap();
        let mut iwant = vec![0i64; len];
        for (i, &a) in xi.iter().enumerate() {
            for (j, &b) in yi.iter().enumerate() {
                iwant[i + j] += a * b;
            }
        }
        for (i, &a) in yi.iter().enumerate() {
            for (j, &b) in yi.iter().enumerate() {
                iwant[i + j + 1] -= 2 * a * b;
            }
        }
        assert_eq!(iout, iwant, "exact spectrum i64 {la}x{lb}");

        plan.forward_into(&y, &mut sy);
        let mut prod = plan.forward(&x, &mut *acc_s);
        prod.mul_assign(&sy);
        let from = len / 3;
        let band = len - from;
        let mut bout = vec![Complex::ZERO; band];
        plan.invert_band(prod, from, &mut bout);
        let mut want_xy = naive_conv(&x, &y, None);
        want_xy.resize(len, Complex::ZERO);
        assert!(max_diff(&bout, &want_xy[from..]) / max_norm(&want_xy) < 1e-11);
    }

    assert_eq!(acc, PRODUCT_DIGEST, "std and no_std product digests differ (crate {build} `std`)");
}

// Limb spectra on lent tables: a shifted, signed sum of products carried into limbs and laid out
// as columns, against the schoolbook, and squares modulo `B^m - 1`, all into one digest.
#[test]
fn limb_spectra_without_std_match_ground_truth_and_std_digest() {
    let build = if cfg!(feature = "std") { "with" } else { "without" };
    let t = Tuning::preset(1);
    let mut acc = 0xcbf2_9ce4_8422_2325u64;
    for &(la, lb) in &[(1usize, 1usize), (9, 40), (120, 95), (700, 300)] {
        let (a, b) = (limbs(la, 23), limbs(lb, 29));
        // `a b + 2^(64 lb + 16) b^2 - a b 2^3`: shifted by whole limbs, digits and bits.
        let len = (la + lb).max(3 * lb + 1);
        let terms = 10 * limb::SpectrumPlan::term_weight(la.max(lb), la.max(lb));
        let mut tables = vec![DIRTY; limb::SpectrumPlan::table_len(len, terms).unwrap()];
        let plan = limb::SpectrumPlan::new_in(len, terms, &mut tables, &t).unwrap();
        let w = plan.spectrum_len();
        let mut store = vec![DIRTY; 3 * w];
        let (xs, rest) = store.split_at_mut(w);
        let (ys, sums) = rest.split_at_mut(w);
        let (sa, sb) = (plan.forward(&a, xs), plan.forward(&b, ys));
        let shift = 64 * lb as u64 + 16;
        let terms = [(&sa, &sb, 0, Sign::Plus), (&sb, &sb, shift, Sign::Plus), (&sa, &sb, 3, Sign::Minus)];
        // The sum may be negative: its limbs to `len + 1` and a sign limb, in two's complement.
        let mut want = vec![0u64; len + 2];
        add_shifted(&mut want, &schoolbook(&a, &b), 0, false);
        add_shifted(&mut want, &schoolbook(&b, &b), shift, false);
        add_shifted(&mut want, &schoolbook(&a, &b), 3, true);
        let mut out = vec![DIRTY; len + 1];
        let mut sum = plan.zeroed(&mut *sums);
        sum.mul_add_terms(&terms);
        assert_eq!(plan.invert_carried(sum, 0, &mut out), Ok(want[len + 1] as i64), "limb {la}x{lb}");
        assert_eq!(out, want[..len + 1], "limb {la}x{lb}");
        digest(&mut acc, &out);
        let (mut lo, mut mid, mut hi) = (vec![DIRTY; len], vec![DIRTY; len], vec![DIRTY; len]);
        let mut sum = plan.zeroed(&mut *sums);
        sum.mul_add_terms(&terms);
        plan.invert(sum, &mut lo, &mut mid, &mut hi).unwrap();
        assert_eq!((&lo[..len - 1], lo[len - 1], mid[len - 1], hi[len - 1]), (&want[..len - 1], want[len - 1], want[len], want[len + 1]));
        assert!(mid[..len - 1].iter().chain(&hi[..len - 1]).all(|&w| w == 0));
        for v in [&lo, &mid, &hi] {
            digest(&mut acc, v);
        }

        // A square modulo `B^m - 1`, its signed carry returned.
        let m = limb::SpectrumPlan::cyclic_len(la.max(2)).unwrap();
        let weight = limb::SpectrumPlan::term_weight(m, m);
        let mut tables = vec![DIRTY; limb::SpectrumPlan::cyclic_table_len(m, weight).unwrap()];
        let cyclic = limb::SpectrumPlan::cyclic_in(m, weight, &mut tables, &t).unwrap();
        let mut store = vec![DIRTY; cyclic.spectrum_len()];
        let x = limbs(m, 31);
        let mut s = cyclic.forward(&x, &mut store[..]);
        s.square();
        let mut out = vec![DIRTY; m];
        let carry = cyclic.invert_carried(s, 0, &mut out).unwrap();
        // `out + carry B^m` is `x^2` modulo `B^m - 1`: fold both, the carry end-around.
        let mut folded = out.clone();
        folded.push(carry as u64);
        folded.push(if carry < 0 { u64::MAX } else { 0 });
        assert_eq!(residue(&folded, m, carry < 0), residue(&schoolbook(&x, &x), m, false), "cyclic square of {m} limbs");
        digest(&mut acc, &out);
        digest(&mut acc, &[carry as u64]);
    }
    assert_eq!(acc, LIMB_DIGEST, "std and no_std limb digests differ (crate {build} `std`)");
}

// `v mod (B^m - 1)`, reduced; `negative`: `v` is in two's complement past its last limb (whose
// `B^len` is subtracted: `B^len = B^(len mod m)` modulo `B^m - 1`).
fn residue(v: &[u64], m: usize, negative: bool) -> Vec<u64> {
    let fold = |r: &mut Vec<u64>, chunk: &[u64], sub: bool| {
        let mut carry = 0i128;
        for (i, w) in r.iter_mut().enumerate() {
            let l = chunk.get(i).copied().unwrap_or(0) as i128;
            let s = *w as i128 + if sub { -l } else { l } + carry;
            *w = s as u64;
            carry = s >> 64;
        }
        carry
    };
    let mut r = vec![0u64; m];
    let mut over = 0i128;
    for chunk in v.chunks(m) {
        over += fold(&mut r, chunk, false);
    }
    if negative {
        let mut top = vec![0u64; m];
        top[v.len() % m] = 1;
        over += fold(&mut r, &top, true);
    }
    while over != 0 {
        let (mag, sub) = (over.unsigned_abs() as u64, over < 0);
        over = fold(&mut r, &[mag], sub);
    }
    if r.iter().all(|&w| w == u64::MAX) { vec![0; m] } else { r }
}

// `want += x 2^shift` (`neg`: `-=`), modulo `B^want.len()`.
fn add_shifted(want: &mut [u64], x: &[u64], shift: u64, neg: bool) {
    let (q, r) = ((shift / 64) as usize, (shift % 64) as u32);
    let mut moved = vec![0u64; want.len()];
    for (i, &l) in x.iter().enumerate() {
        if let Some(w) = moved.get_mut(i + q) {
            *w |= l << r;
        }
        if r != 0 {
            if let Some(w) = moved.get_mut(i + q + 1) {
                *w |= l >> (64 - r);
            }
        }
    }
    let mut carry = 0i128;
    for (w, &l) in want.iter_mut().zip(&moved) {
        let s = *w as i128 + if neg { -(l as i128) } else { l as i128 } + carry;
        *w = s as u64;
        carry = s >> 64;
    }
}

#[test]
fn errors_and_tuning_work_without_std() {
    let t = Tuning::default();
    let too_large = Product::table_len(usize::MAX / 2, usize::MAX / 2, &t).unwrap_err();
    assert!(matches!(too_large, FftError::TooLarge { .. }) && !too_large.to_string().is_empty());
    let mut tables = [Complex::ZERO; 64];
    assert!(matches!(Convolution::new_in(Shape::Cyclic { n: 11 }, &mut tables, &t), Err(FftError::NotASize { n: 11 })));
    assert!(matches!(SpectrumPlan::new_in(Shape::Cyclic { n: 11 }, &mut tables, &t), Err(FftError::NotASize { n: 11 })));
    let sp_err = FftError::UnprovenSpectrum { len: 16 };
    assert!(!sp_err.to_string().is_empty());
    let vf_err = FftError::VerificationFailed { len_a: 16_384, len_b: 16_384 };
    assert!(!vf_err.to_string().is_empty());
    assert_eq!(format!("{:?}", Tuning::preset(1)), "Tuning::preset(1)");
    assert_eq!(format!("{:?}", Tuning::preset(1).with_line(256)), "Tuning::preset(1).with_line(256)");

    // Probabilistic verification works in pure `no_std` (both auto-seeded PRNG and caller RNG).
    let n = 8192;
    let worst = vec![0x7FFF_7FFF_7FFF_7FFFu64; n];
    let mut p_tables = vec![DIRTY; Product::table_len(n, n, &t).unwrap()];
    let exact = Product::new_in(n, n, &mut p_tables, &t).unwrap();
    let mut scratch = vec![DIRTY; exact.scratch_len()];
    let (mut out1, mut out2) = (vec![DIRTY; 2 * n], vec![DIRTY; 2 * n]);
    assert_eq!(exact.sqr(&worst, &mut out1, &mut scratch), Err(FftError::Unproven { len_a: n, len_b: n }));
    let prob = exact.with_verification(Verification::Bits80);
    assert_eq!(prob.sqr(&worst, &mut out1, &mut scratch), Ok(0));
    let mut s = 0xfeed_face_0123_4567u64;
    assert_eq!(
        prob.mul_with_rng(&worst, &worst, &mut out2, &mut scratch, || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z ^ (z >> 31)
        }),
        Ok(0)
    );
    assert_eq!(out1, out2);
}
