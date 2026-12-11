//! Every public name `bigbits-fft` exports, exercised and verified against ground truth.
//!
//!     cargo run --example api_tour
//!
//! Two levels, mirroring `bigbits-ntt`:
//! 1. `Product`: big integers' `u64` limbs in, carried product limbs out.
//! 2. `Convolution`: linear or cyclic complex convolution over `Complex` (`f64`).
//!    `SpectrumPlan`: reusable complex spectra, sums of shifted/scaled products, and band inversion.
//!
//! And `limb`: `Product`'s packed transforms of `u64` limbs kept as spectra, as `bigbits-ntt`'s.

use bigbits_fft::{
    Complex, Convolution, FftError, Product, Shape, Sign, Spectrum, SpectrumPlan, SpectrumStorage,
    Tuning, Verification,
};

fn main() -> Result<(), FftError> {
    tunings();
    let (a, b) = (limbs(500, 1), limbs(350, 2));
    product(&a, &b)?;
    convolutions()?;
    batch()?;
    products_of_spectra()?;
    lent_tables(&a, &b)?;
    on_the_stack::<64>()?;
    on_the_stack::<512>()?;
    middle_product()?;
    limb_spectra()?;
    refusals();
    println!("every check passed");
    Ok(())
}

fn tunings() {
    assert_eq!(Tuning::default(), Tuning::preset(1));
    let mine = Tuning::default().with_line(256);
    assert_eq!(mine.line(), 256);
    let mine = mine.with_named("line", Some(128)).unwrap();
    assert_eq!(mine.named("line"), Some(Some(128)));
    assert!(mine.with_named("line", None).is_none() && mine.with_named("leaf_log", Some(11)).is_none());
    assert!(Tuning::NAMES.iter().all(|name| mine.named(name).is_some()));
    println!("Tuning: {mine:?}");
}

fn product(a: &[u64], b: &[u64]) -> Result<(), FftError> {
    let whole = schoolbook(a, b);
    let prod = Product::new(a.len(), b.len(), &Tuning::default())?;
    let mut scratch = vec![0u64; prod.scratch_len()];
    // Exact out_len: returns top limb.
    let mut out = vec![0u64; prod.out_len()];
    let top = prod.mul(a, b, &mut out, &mut scratch)?;
    assert!(out == whole[..prod.out_len()] && top == whole[prod.out_len()]);
    // Longer out: writes top limb + zeros, returns 0.
    let mut full = vec![u64::MAX; a.len() + b.len() + 2];
    assert_eq!(prod.mul(a, b, &mut full, &mut scratch)?, 0);
    assert!(full[..whole.len()] == whole && full[whole.len()..] == [0, 0]);
    // Square on one forward transform.
    let sq = Product::new(a.len(), a.len(), &Tuning::default())?;
    let mut sq_out = vec![0u64; 2 * a.len()];
    sq.sqr(a, &mut sq_out, &mut vec![0u64; sq.scratch_len()])?;
    assert_eq!(sq_out, schoolbook(a, a));
    // Shorter operands on the same plan (`takes`).
    let (sa, sb) = (&a[..a.len() / 2], &b[..b.len() - 1]);
    assert!(prod.takes(sa.len(), sb.len()) && !prod.takes(3 * a.len(), 3 * b.len()));
    let mut short_out = vec![0u64; sa.len() + sb.len()];
    prod.mul(sa, sb, &mut short_out, &mut scratch)?;
    assert_eq!(short_out, schoolbook(sa, sb));
    // Its tier, from lengths alone (also in `const`), and on the plan; the transform it runs.
    assert!(Product::is_guaranteed(a.len(), b.len()) && !Product::is_checked(a.len(), b.len()));
    assert!(prod.guarantees(a.len(), b.len()) && prod.guarantees(sa.len(), sb.len()));
    assert!(2 * prod.transform_len() >= 4 * (a.len() + b.len()));
    println!("Product: {} by {} limbs, square, and shorter operands", a.len(), b.len());
    Ok(())
}

fn convolutions() -> Result<(), FftError> {
    let t = Tuning::default();
    let (x, y) = (cvec(200, 3), cvec(150, 4));
    let shape = Shape::Linear { a: x.len(), b: y.len() };
    let conv = Convolution::new(shape, &t)?;
    let mut out = vec![Complex::ZERO; conv.len()];
    let mut scr = vec![Complex::ZERO; conv.scratch_len()];
    conv.mul(&x, &y, &mut out, &mut scr);
    assert!(rel_err(&out, &naive_conv(&x, &y, None)) < 1e-11);

    let n = Convolution::cyclic_len(200)?;
    let cyclic = Convolution::new(Shape::Cyclic { n }, &t)?;
    let mut cout = vec![Complex::ZERO; n];
    let mut cscr = vec![Complex::ZERO; cyclic.scratch_len()];
    cyclic.mul(&x, &y, &mut cout, &mut cscr);
    assert!(rel_err(&cout, &naive_conv(&x, &y, Some(n))) < 1e-11);
    println!("Convolution: linear ({} by {}) and cyclic at {n} points", x.len(), y.len());
    Ok(())
}

fn batch() -> Result<(), FftError> {
    let (x, y, z) = (cvec(120, 5), cvec(100, 6), cvec(80, 7));
    let len = 250;
    let plan = SpectrumPlan::new(Shape::Span { len }, &Tuning::default())?;
    let w = plan.spectrum_len();
    let mut store = vec![Complex::ZERO; 4 * w];
    let mut parts = store.chunks_exact_mut(w);
    let (sx, sy, sz) = (
        plan.forward(&x, parts.next().unwrap()),
        plan.forward(&y, parts.next().unwrap()),
        plan.forward(&z, parts.next().unwrap()),
    );
    let mut out_s = plan.zeroed(parts.next().unwrap());
    out_s.mul_add(&sx, &sy);
    out_s.sqr_add_shifted(&sz, 10, 2.5, Sign::Minus);
    out_s.mul_add(&sy, &sz);
    out_s.add_shifted(&sx, 3, 1.5, Sign::Plus);
    let bound = out_s.error_bound();
    let mut out = vec![Complex::ZERO; len];
    plan.invert(out_s, &mut out);

    let mut want = vec![Complex::ZERO; len];
    for (k, c) in naive_conv(&x, &y, None).into_iter().enumerate() {
        want[k] += c;
    }
    for (k, c) in naive_conv(&z, &z, None).into_iter().enumerate() {
        want[k + 10] -= c.scale(2.5);
    }
    for (k, c) in naive_conv(&y, &z, None).into_iter().enumerate() {
        want[k] += c;
    }
    for (k, &c) in x.iter().enumerate() {
        want[k + 3] += c.scale(1.5);
    }
    let max_diff = out
        .iter()
        .zip(&want)
        .map(|(a, b)| ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt())
        .fold(0.0f64, f64::max);
    assert!(rel_err(&out, &want) < 1e-11 && max_diff <= bound);

    // Exact integer spectrum inversion (`forward_i64` + `invert_i64`) on a cyclic plan.
    let cn = SpectrumPlan::cyclic_len(16)?;
    let cyc = SpectrumPlan::new(Shape::Cyclic { n: cn }, &Tuning::default())?;
    let cw = cyc.spectrum_len();
    let (mut c0, mut c1, mut c2) = (vec![Complex::ZERO; cw], vec![Complex::ZERO; cw], vec![Complex::ZERO; cw]);
    let xi = [1i64, -2, 3, 4];
    let yi = [5i64, 6, -7];
    let (sxi, syi) = (cyc.forward_i64(&xi, &mut c0), cyc.forward_i64(&yi, &mut c1));
    let mut csum = cyc.zeroed(&mut c2);
    csum.mul_add(&sxi, &syi);
    csum.sqr_add_shifted(&syi, 2, 2.0, Sign::Minus);
    assert!(csum.is_exact_int() && csum.is_exact_real() && csum.error_bound() < 0.5);
    let mut exact_out = vec![0i64; cn];
    cyc.invert_i64(csum, &mut exact_out)?;
    let mut exact_want = vec![0i64; cn];
    for (i, &a) in xi.iter().enumerate() {
        for (j, &b) in yi.iter().enumerate() {
            exact_want[(i + j) % cn] += a * b;
        }
    }
    for (i, &a) in yi.iter().enumerate() {
        for (j, &b) in yi.iter().enumerate() {
            exact_want[(i + j + 2) % cn] -= 2 * a * b;
        }
    }
    assert_eq!(exact_out, exact_want);
    println!("SpectrumPlan: batch of shifted/scaled terms + exact cyclic i64 spectrum");
    Ok(())
}

fn products_of_spectra() -> Result<(), FftError> {
    fn mul_via_storage<'a>(
        plan: &'a SpectrumPlan<'_>,
        x: &[Complex],
        y: &[Complex],
        [a, b]: [impl SpectrumStorage<'a>; 2],
        out: &mut [Complex],
    ) {
        let mut s: Spectrum<'a> = plan.forward(x, a);
        let sy = plan.forward(y, b);
        s.mul_assign(&sy);
        s.square();
        plan.invert(s, out);
    }
    let (x, y) = (cvec(30, 8), cvec(20, 9));
    let len = 2 * (x.len() + y.len() - 1) - 1;
    let plan = SpectrumPlan::new(Shape::Span { len }, &Tuning::default())?;
    let w = plan.spectrum_len();
    let (mut a, mut b) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let mut out = vec![Complex::ZERO; len];
    mul_via_storage(&plan, &x, &y, [&mut a, &mut b], &mut out);
    let xy = naive_conv(&x, &y, None);
    let want = naive_conv(&xy, &xy, None);
    assert!(rel_err(&out, &want) < 1e-11);
    println!("Spectrum: mul_assign and square in place");
    Ok(())
}

fn lent_tables(a: &[u64], b: &[u64]) -> Result<(), FftError> {
    let t = Tuning::preset(1);
    let mut tables = vec![0u64; Product::table_len(a.len(), b.len(), &t)?];
    let prod = Product::new_in(a.len(), b.len(), &mut tables, &t)?;
    let mut out = vec![0u64; a.len() + b.len()];
    prod.mul(a, b, &mut out, &mut vec![0u64; prod.scratch_len()])?;
    assert_eq!(out, schoolbook(a, b));

    let (cx, cy) = (cvec(64, 10), cvec(48, 11));
    let shape = Shape::Linear { a: cx.len(), b: cy.len() };
    let mut ctw = vec![Complex::ZERO; Convolution::table_len(shape)?];
    let conv = Convolution::new_in(shape, &mut ctw, &t)?;
    let mut cout = vec![Complex::ZERO; conv.len()];
    conv.mul(&cx, &cy, &mut cout, &mut vec![Complex::ZERO; conv.scratch_len()]);
    assert!(rel_err(&cout, &naive_conv(&cx, &cy, None)) < 1e-11);

    let s_shape = Shape::Linear { a: cx.len(), b: cy.len() };
    let mut stw = vec![Complex::ZERO; SpectrumPlan::table_len(s_shape)?];
    let plan = SpectrumPlan::new_in(s_shape, &mut stw, &t)?;
    let (mut sa, mut sb) = (vec![Complex::ZERO; plan.spectrum_len()], vec![Complex::ZERO; plan.spectrum_len()]);
    let mut sp = plan.forward(&cx, &mut sa);
    sp.mul_assign(&plan.forward(&cy, &mut sb));
    let mut sout = vec![Complex::ZERO; plan.len()];
    plan.invert(sp, &mut sout);
    assert!(rel_err(&sout, &cout) < 1e-13);
    println!("Lent tables: Product, Convolution, and SpectrumPlan");
    Ok(())
}

#[repr(C)]
struct Words<const N: usize, const K: usize, const E: usize> {
    rows: [[u64; N]; K],
    extra: [u64; E],
}

impl<const N: usize, const K: usize, const E: usize> Words<N, K, E> {
    const fn new() -> Self {
        Words { rows: [[0; N]; K], extra: [0; E] }
    }
    fn words(&mut self) -> &mut [u64] {
        unsafe { core::slice::from_raw_parts_mut((self as *mut Self).cast::<u64>(), K * N + E) }
    }
}

fn on_the_stack<const N: usize>() -> Result<(), FftError> {
    let a: [u64; N] = core::array::from_fn(|i| (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let b: [u64; N] = core::array::from_fn(|i| !(i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    // `14 N + 49` words of tables; `20 N + 511` of scratch: the digits, and room to start them half
    // a 4 KiB page from the tables on transforms of 1024 points and up (`N = 512` skews; `N = 64`,
    // a 256-point transform, only aligns).
    assert_eq!((Product::TABLE_SLOPE, Product::TABLE_EXTRA), (14, 49));
    assert_eq!((Product::SCRATCH_SLOPE, Product::SCRATCH_EXTRA), (20, 511));
    let mut tables = Words::<N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new();
    let mut scratch = Words::<N, { Product::SCRATCH_SLOPE }, { Product::SCRATCH_EXTRA }>::new();
    let mut out = [[0u64; N]; 2];
    let prod = Product::new_in(N, N, tables.words(), &Tuning::preset(1))?;
    prod.mul(&a, &b, out.as_flattened_mut(), scratch.words())?;
    assert_eq!(out.as_flattened(), schoolbook(&a, &b));
    println!("Product on the stack: {N} by {N} limbs");
    Ok(())
}

fn middle_product() -> Result<(), FftError> {
    let s = 100;
    let (long, short) = (cvec(2 * s - 1, 12), cvec(s, 13));
    let plan = SpectrumPlan::new(Shape::Span { len: 2 * s + 1 }, &Tuning::default())?;
    let w = plan.spectrum_len();
    let (mut a, mut b) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
    let mut p = plan.forward(&long, &mut a);
    p.mul_assign(&plan.forward(&short, &mut b));
    let (from, len) = (s - 2, s + 2);
    let mut band = vec![Complex::ZERO; len];
    plan.invert_band(p, from, &mut band);
    let full = naive_conv(&long, &short, None);
    assert!(rel_err(&band, &full[from..from + len]) < 1e-11);
    println!("SpectrumPlan: middle product band [{from}..{})", from + len);
    Ok(())
}

fn limb_spectra() -> Result<(), FftError> {
    use bigbits_fft::limb;
    let t = Tuning::default();
    // `a b + c d` on one plan: four forward transforms, two products summed in the spectrum, one
    // carried inversion of `len + 1` limbs (the carry past them is 0 here).
    let (a, b, c, d) = (limbs(700, 14), limbs(300, 15), limbs(500, 16), limbs(499, 17));
    let len = a.len() + b.len() - 1;
    let terms = limb::SpectrumPlan::term_weight(a.len(), b.len()) + limb::SpectrumPlan::term_weight(c.len(), d.len());
    let plan = limb::SpectrumPlan::new(len, terms, &t)?;
    // `transform_len` counts complex points, as `Product`'s does: two 16-bit digits each.
    assert!(plan.guaranteed() && plan.transform_len() >= 2 * (len + 1));
    let w = plan.spectrum_len();
    let mut store = vec![0u64; 5 * w];
    let mut parts = store.chunks_exact_mut(w);
    let mut next = || parts.next().unwrap();
    let (sa, sb) = (plan.forward(&a, next()), plan.forward(&b, next()));
    let (sc, sd) = (plan.forward(&c, next()), plan.forward(&d, next()));
    let mut sum: limb::Spectrum = plan.zeroed(next());
    sum.mul_add(&sa, &sb);
    sum.mul_add(&sc, &sd);
    assert!(sum.error_bound() < 0.5);
    let mut out = vec![0u64; len + 1];
    let carry = plan.invert_carried(sum, 0, &mut out)?;
    let mut want = schoolbook(&a, &b);
    let cd = schoolbook(&c, &d);
    let mut k = 0u128;
    for (i, wv) in want.iter_mut().enumerate() {
        let s = *wv as u128 + cd.get(i).copied().unwrap_or(0) as u128 + k;
        (*wv, k) = (s as u64, s >> 64);
    }
    assert_eq!((out, carry), (want, k as i64));

    // A square modulo `B^m - 1` on lent tables: `m` limbs and a signed carry to fold end-around.
    let m = limb::SpectrumPlan::cyclic_len(1000)?;
    let weight = limb::SpectrumPlan::term_weight(m, m);
    let mut tables = vec![0u64; limb::SpectrumPlan::cyclic_table_len(m, weight)?];
    let cyclic = limb::SpectrumPlan::cyclic_in(m, weight, &mut tables, &t)?;
    let x = limbs(m, 18);
    let mut sx = cyclic.forward(&x, &mut store[..cyclic.spectrum_len()]);
    sx.square();
    let mut low = vec![0u64; m];
    let carry = cyclic.invert_carried(sx, 0, &mut low)?;
    // `x^2 = hi B^m + lo = hi + lo` (mod `B^m - 1`): compare `low + carry` with `lo + hi` from the schoolbook square.
    let square = schoolbook(&x, &x);
    let fold = |v: &mut Vec<u64>, add: &[u64], extra: i128| {
        let mut k = extra;
        for (i, wv) in v.iter_mut().enumerate() {
            let s = *wv as i128 + add.get(i).copied().unwrap_or(0) as i128 + k;
            (*wv, k) = (s as u64, s >> 64);
        }
        k
    };
    let (mut lhs, mut rhs) = (low, square[..m].to_vec());
    let mut over = fold(&mut lhs, &[], carry as i128);
    while over != 0 {
        over = fold(&mut lhs, &[], over);
    }
    let mut over = fold(&mut rhs, &square[m..], 0);
    while over != 0 {
        over = fold(&mut rhs, &[], over);
    }
    let canonical = |v: Vec<u64>| if v.iter().all(|&l| l == u64::MAX) { vec![0; v.len()] } else { v };
    assert_eq!(canonical(lhs), canonical(rhs));

    // `bigbits-ntt`'s columns: `invert` (and `invert_band` from limb 3, where `x`'s three zero
    // limbs leave nothing below to spill) give limbs below a signed 192-bit top entry that holds the
    // rest, so that `sum_j (lo + mid B + hi B^2) B^j` is the band's value.
    let x: Vec<u64> = [0, 0, 0].into_iter().chain(limbs(47, 19)).collect();
    let y = limbs(40, 20);
    let len = x.len() + y.len() - 1;
    let plan = limb::SpectrumPlan::new(len, limb::SpectrumPlan::term_weight(x.len(), y.len()), &t)?;
    let want = schoolbook(&x, &y);
    for from in [0, 3] {
        let w = plan.spectrum_len();
        let (xs, ys) = store[..2 * w].split_at_mut(w);
        let mut sx = plan.forward(&x, xs);
        sx.mul_assign(&plan.forward(&y, ys));
        let n = len - from;
        let (mut lo, mut mid, mut hi) = (vec![0u64; n], vec![0u64; n], vec![0u64; n]);
        if from == 0 {
            plan.invert(sx, &mut lo, &mut mid, &mut hi)?;
        } else {
            plan.invert_band(sx, from, &mut lo, &mut mid, &mut hi)?;
        }
        assert_eq!(lo[..n - 1], want[from..len - 1]);
        assert!(mid[..n - 1].iter().chain(&hi[..n - 1]).all(|&l| l == 0));
        assert_eq!((lo[n - 1], mid[n - 1], hi[n - 1]), (want[len - 1], want[len], 0));
    }

    // Shifted, signed terms: `2^(64 * 5 + 16) a b - 4 c d` (`mul_add_terms`, or a `mul_add_shifted`
    // each). A shift of `16 j + rho` bits moves a term by `j` digits and scales it by `2^rho`, which
    // the budget weighs: `term_weight * 2^rho`.
    let (a, b, c, d) = (limbs(60, 21), limbs(50, 22), limbs(40, 23), limbs(30, 24));
    let len = a.len() + b.len() + 6;
    let terms = limb::SpectrumPlan::term_weight(a.len(), b.len()) + 4 * limb::SpectrumPlan::term_weight(c.len(), d.len());
    let plan = limb::SpectrumPlan::new(len, terms, &t)?;
    let w = plan.spectrum_len();
    let mut parts = store[..5 * w].chunks_exact_mut(w);
    let mut next = || parts.next().unwrap();
    let (sa, sb) = (plan.forward(&a, next()), plan.forward(&b, next()));
    let (sc, sd) = (plan.forward(&c, next()), plan.forward(&d, next()));
    let mut sum = plan.zeroed(next());
    sum.mul_add_terms(&[(&sa, &sb, 64 * 5 + 16, limb::Sign::Plus), (&sc, &sd, 2, limb::Sign::Minus)]);
    let mut out = vec![0u64; len + 1];
    assert_eq!(plan.invert_carried(sum, 0, &mut out)?, 0);
    // `a b` moved up 5 limbs and 16 bits, less `c d` moved up 2 bits.
    let (ab, cd) = (schoolbook(&a, &b), schoolbook(&c, &d));
    let mut want = vec![0u64; len + 1];
    for (i, &l) in ab.iter().enumerate() {
        want[i + 5] |= l << 16;
        want[i + 6] |= l >> 48;
    }
    let mut borrow = 0i128;
    for (i, wv) in want.iter_mut().enumerate() {
        let low = cd.get(i).map_or(0, |&l| l << 2) | i.checked_sub(1).and_then(|j| cd.get(j)).map_or(0, |&l| l >> 62);
        let s = *wv as i128 - low as i128 + borrow;
        (*wv, borrow) = (s as u64, s >> 64);
    }
    assert_eq!((out, borrow), (want, 0));

    // A middle product `long[2 s - 1] x short[s]` (`nr_rcp`'s): its plan of `2 s` limbs, one product
    // in the spectrum, and the band from limb `s - 1`, `s + 2` limbs, carried. The band leaves out
    // the digits below it, so it is the product's limbs less the spill from below: under `2^34`
    // units of its first limb. The plan guarantees every `s` to 2,990 (checks them to 10,642).
    let s = 300;
    let (long, short) = (limbs(2 * s - 1, 25), limbs(s, 26));
    let plan = limb::SpectrumPlan::new(2 * s, limb::SpectrumPlan::term_weight(2 * s - 1, s), &t)?;
    assert!(plan.guaranteed());
    let w = plan.spectrum_len();
    let (xs, ys) = store[..2 * w].split_at_mut(w);
    let mut x = plan.forward(&long, xs);
    x.mul_assign(&plan.forward(&short, ys));
    let bound = x.error_bound();
    let mut band = vec![0u64; s + 2];
    let carry = plan.invert_carried(x, s - 1, &mut band)?;
    let product = schoolbook(&long, &short);
    let mut borrow = 0i128;
    let spill: Vec<u64> = product[s - 1..2 * s + 1]
        .iter()
        .zip(&band)
        .map(|(&p, &l)| {
            let d = p as i128 - l as i128 + borrow;
            borrow = d >> 64;
            d as u64
        })
        .collect();
    let (low, rest) = (spill[0], &spill[1..]);
    assert!((rest.iter().all(|&l| l == 0) && low < 1 << 34) || (rest.iter().all(|&l| l == u64::MAX) && low > 0u64.wrapping_sub(1 << 34)));
    assert!(carry.unsigned_abs() < 1 << 35);
    println!("limb: a b + c d in one carried inversion; a square modulo B^{m} - 1; ntt-style columns; shifted terms; a middle product of {s} limbs (error bound {bound:.3e})");
    Ok(())
}

fn refusals() {
    let t = Tuning::default();
    assert_eq!(Convolution::new(Shape::Cyclic { n: 11 }, &t).unwrap_err(), FftError::NotASize { n: 11 });
    let past = Product::new(usize::MAX / 2, usize::MAX / 2, &t).unwrap_err();
    println!("Refusal example: {past}");
    // Past the 2^50 verifiable arithmetic range (squares above 262,143 limbs): multiply with an NTT.
    let inexact = Product::new(262_144, 262_144, &t).unwrap_err();
    assert_eq!(inexact, FftError::Imprecise { len_a: 262_144, len_b: 262_144 });
    assert!(Product::new(4096, 4096, &t).is_ok() && Product::new(15_809, 15_809, &t).is_ok());
    assert!(Product::new(16_384, 16_384, &t).is_ok() && Product::new(262_143, 262_143, &t).is_ok());
    assert!(Product::new(64, 2_000_000, &t).is_ok());
    // The same tiers without planning: guaranteed, checked, verifiable, or refused.
    const MAX_SQ: usize = Product::MAX_SQUARE_LIMBS;
    const MAX_CHECKED_SQ: usize = Product::MAX_CHECKED_SQUARE_LIMBS;
    const MAX_VERIFIABLE_SQ: usize = Product::MAX_VERIFIABLE_SQUARE_LIMBS;
    const _: () = assert!(
        Product::is_guaranteed(MAX_SQ, MAX_SQ)
            && Product::is_checked(MAX_SQ + 1, MAX_SQ + 1)
            && Product::is_verifiable(MAX_CHECKED_SQ + 1, MAX_CHECKED_SQ + 1)
    );
    assert!(Product::is_checked(MAX_CHECKED_SQ, MAX_CHECKED_SQ) && Product::is_checked(64, 2_000_000));
    assert!(Product::is_verifiable(MAX_VERIFIABLE_SQ, MAX_VERIFIABLE_SQ));
    assert!(!Product::is_verifiable(MAX_VERIFIABLE_SQ + 1, MAX_VERIFIABLE_SQ + 1));
    // A plan guarantees its own lengths, yet `takes` longer pairs that it checks or verifies.
    let lopsided = Product::new(1000, 15_000, &t).unwrap();
    assert!(lopsided.guarantees(1000, 15_000) && lopsided.takes(8192, 8192) && !lopsided.guarantees(8192, 8192));
    println!("Refusal example: {inexact}");
    // Past the guarantee (squares above 4096 limbs) each call proves its own product. Random
    // operands pass; every 16-bit digit at 0x7FFF is past what the formal check can prove, so
    // `Verification::Exact` returns `Unproven`, while opting into `Verification::Bits120` runs
    // probabilistic prime residue verification.
    let n = 10_000;
    let plan = Product::new(n, n, &t).unwrap();
    let (mut out, mut scratch) = (vec![0u64; 2 * n], vec![0u64; plan.scratch_len()]);
    let x = limbs(n, 5);
    plan.sqr(&x, &mut out, &mut scratch).unwrap();
    let mut by_mul = vec![0u64; 2 * n];
    plan.mul(&x, &x, &mut by_mul, &mut scratch).unwrap();
    assert_eq!(out, by_mul);
    let worst = [0x7FFF_7FFF_7FFF_7FFF; 10_000];
    let unproven = plan.sqr(&worst, &mut out, &mut scratch).unwrap_err();
    assert_eq!(unproven, FftError::Unproven { len_a: n, len_b: n });
    println!("Refusal example: {unproven}");
    let prob = plan.with_verification(Verification::Bits120);
    assert_eq!(prob.sqr(&worst, &mut out, &mut scratch), Ok(0));
    println!(
        "Probabilistic verification: {n}^2 worst-digit square verified with {:?} ({} primes)",
        prob.verification(),
        Verification::Bits120.prime_count(n, n).unwrap()
    );
}

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
        .collect()
}

fn cvec(len: usize, seed: u64) -> Vec<Complex> {
    limbs(len, seed)
        .into_iter()
        .map(|w| Complex::new(((w >> 48) as i16 as f64) * 0.01, (((w >> 32) & 0xFFFF) as i16 as f64) * 0.01))
        .collect()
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

fn rel_err(a: &[Complex], b: &[Complex]) -> f64 {
    let diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| ((x.re - y.re).powi(2) + (x.im - y.im).powi(2)).sqrt())
        .fold(0.0f64, f64::max);
    let norm = b
        .iter()
        .map(|x| (x.re * x.re + x.im * x.im).sqrt())
        .fold(1.0f64, f64::max);
    diff / norm
}
