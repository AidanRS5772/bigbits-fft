//! End to end, NaN and infinity never invert to `Ok`: a non-finite input (or one large enough to
//! risk overflow) through `forward*`, or a non-finite scale, followed by any chain of spectrum
//! operations, leaves `error_bound()` non-finite and makes `invert_exact` and `invert_i64` return
//! `Err`, on linear, span and cyclic plans of power-of-two and odd sizes, lent or cached.
//! Public API only, so it runs against the `std` and the `no_std` crate alike.

use bigbits_fft::{Complex, Shape, Sign, Spectrum, SpectrumPlan, Tuning};

const SHAPES: [Shape; 6] = [
    Shape::Span { len: 8 },
    Shape::Linear { a: 5, b: 6 },
    Shape::Span { len: 45 },
    Shape::Cyclic { n: 12 },
    Shape::Cyclic { n: 16 },
    Shape::Cyclic { n: 45 },
];
const BAD_INPUTS: [f64; 4] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX];
const BAD_SCALES: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
// Operands of 3 points: the longest term below, a square shifted by 2, reaches 7 coefficients.
const CLEAN: [f64; 3] = [3.0, -1.0, 2.0];
// The first coefficients of `CLEAN^2`, which the clean chains below invert to.
const CLEAN_SQ: [i64; 3] = [9, -6, 13];

type Chain = fn(&mut Spectrum<'_>, &Spectrum<'_>, &Spectrum<'_>);
type ScaledChain = fn(&mut Spectrum<'_>, &Spectrum<'_>, f64);
type Load<'p> = dyn Fn(&mut Spectrum<'_>) + 'p;

// Chains that carry a poisoned `p` into the accumulator, mixed with clean `c` before and after.
const POISONED_CHAINS: [(&str, Chain); 14] = [
    ("mul_add(p, c)", |acc, p, c| acc.mul_add(p, c)),
    ("mul_add(c, p)", |acc, p, c| acc.mul_add(c, p)),
    ("mul_sub(p, c), clean mul_add", |acc, p, c| {
        acc.mul_sub(p, c);
        acc.mul_add(c, c);
    }),
    ("clean mul_add, add_shifted(p, 1, 1, +)", |acc, p, c| {
        acc.mul_add(c, c);
        acc.add_shifted(p, 1, 1.0, Sign::Plus);
    }),
    ("add_shifted(p, 0, -3, -)", |acc, p, _| acc.add_shifted(p, 0, -3.0, Sign::Minus)),
    ("clean mul_add, add_shifted(p, 2, 0, +)", |acc, p, c| {
        acc.mul_add(c, c);
        acc.add_shifted(p, 2, 0.0, Sign::Plus);
    }),
    ("sqr_add(p)", |acc, p, _| acc.sqr_add(p)),
    ("clean sqr_add, sqr_add_shifted(p, 1, 2, -)", |acc, p, c| {
        acc.sqr_add(c);
        acc.sqr_add_shifted(p, 1, 2.0, Sign::Minus);
    }),
    ("mul_add_shifted(c, p, 1, 0.5, +)", |acc, p, c| acc.mul_add_shifted(c, p, 1, 0.5, Sign::Plus)),
    ("copy p, square", |acc, p, _| {
        acc.copy_from(p);
        acc.square();
    }),
    ("copy c, *= p", |acc, p, c| {
        acc.copy_from(c);
        *acc *= p;
    }),
    ("+= p, -= c, scale 2", |acc, p, c| {
        *acc += p;
        *acc -= c;
        acc.scale(2.0);
    }),
    ("copy p, scale 0", |acc, p, _| {
        acc.copy_from(p);
        acc.scale(0.0);
    }),
    ("copy p, shift 1, neg, scale_complex(i)", |acc, p, _| {
        acc.copy_from(p);
        acc.shift(1);
        acc.neg();
        acc.scale_complex(Complex::I);
    }),
];

// Chains that bring a non-finite scale `k` to the clean `c`.
const SCALED_CHAINS: [(&str, ScaledChain); 8] = [
    ("fresh add_shifted(c, 0, k, +)", |acc, c, k| acc.add_shifted(c, 0, k, Sign::Plus)),
    ("mul_add, add_shifted(c, 1, k, -)", |acc, c, k| {
        acc.mul_add(c, c);
        acc.add_shifted(c, 1, k, Sign::Minus);
    }),
    ("mul_add_shifted(c, c, 1, k, -)", |acc, c, k| acc.mul_add_shifted(c, c, 1, k, Sign::Minus)),
    ("sqr_add_shifted(c, 0, k, +), clean add", |acc, c, k| {
        acc.sqr_add_shifted(c, 0, k, Sign::Plus);
        acc.add_assign(c);
    }),
    ("copy c, scale(k)", |acc, c, k| {
        acc.copy_from(c);
        acc.scale(k);
    }),
    ("mul_add, scale(k)", |acc, c, k| {
        acc.mul_add(c, c);
        acc.scale(k);
    }),
    ("copy c, scale_complex(1 + k i)", |acc, c, k| {
        acc.copy_from(c);
        acc.scale_complex(Complex::new(1.0, k));
    }),
    ("copy c, scale_complex(k)", |acc, c, k| {
        acc.copy_from(c);
        acc.scale_complex(Complex::new(k, 0.0));
    }),
];

// Four zero spectra of `plan` in `store`.
fn spectra<'a>(plan: &'a SpectrumPlan<'a>, store: &'a mut [Complex]) -> [Spectrum<'a>; 4] {
    let mut parts = store.chunks_exact_mut(plan.spectrum_len().max(1));
    core::array::from_fn(|_| plan.zeroed(parts.next().unwrap()))
}

// `acc` reports a non-finite bound and inverts to `Err` both ways (`copy` takes it for the second).
fn assert_refused(plan: &SpectrumPlan<'_>, acc: Spectrum<'_>, mut copy: Spectrum<'_>, what: &str) {
    assert!(!acc.error_bound().is_finite(), "{what}: bound {}", acc.error_bound());
    assert!(!acc.is_zero(), "{what}: a poisoned spectrum reads as zero");
    copy.copy_from(&acc);
    let mut c_out = vec![Complex::ZERO; plan.len()];
    assert!(plan.invert_exact(acc, &mut c_out).is_err(), "{what}: invert_exact returned Ok");
    let mut i_out = vec![0i64; plan.len()];
    assert!(plan.invert_i64(copy, &mut i_out).is_err(), "{what}: invert_i64 returned Ok");
}

fn check_plan(plan: &SpectrumPlan<'_>, label: &str) {
    let mut store = vec![Complex::ZERO; 4 * plan.spectrum_len().max(1)];
    let clean: Vec<Complex> = CLEAN.iter().map(|&v| Complex::new(v, 0.0)).collect();

    // The clean chains invert exactly, so each refusal below is the poison's doing.
    {
        let [mut c, _, mut acc, _] = spectra(plan, &mut store);
        plan.forward_into(&clean, &mut c);
        acc.mul_add(&c, &c);
        acc.sqr_add_shifted(&c, 3, 2.0, Sign::Minus);
        assert!(acc.error_bound() < 0.5, "{label}: clean bound {}", acc.error_bound());
        let mut out = vec![0i64; plan.len()];
        plan.invert_i64(acc, &mut out).unwrap();
        assert_eq!(out[..3], CLEAN_SQ, "{label}");
    }

    for bad in BAD_INPUTS {
        for at in 0..CLEAN.len() {
            let mut real = CLEAN;
            real[at] = bad;
            let (mut re, mut im) = (clean.clone(), clean.clone());
            re[at].re = bad;
            im[at].im = bad;
            let loads: [(&str, &Load); 3] = [
                ("forward_real", &|s| plan.forward_real_into(&real, s)),
                ("forward, real part", &|s| plan.forward_into(&re, s)),
                ("forward, imaginary part", &|s| plan.forward_into(&im, s)),
            ];
            for (load, into) in loads {
                for (chain, run) in POISONED_CHAINS {
                    let [mut c, mut p, mut acc, copy] = spectra(plan, &mut store);
                    plan.forward_into(&clean, &mut c);
                    into(&mut p);
                    let what = format!("{label}: {load} {bad:e} at {at}, {chain}");
                    assert!(!p.error_bound().is_finite(), "{what}: the input's own bound");
                    run(&mut acc, &p, &c);
                    assert_refused(plan, acc, copy, &what);
                }
            }
        }
    }

    for bad in BAD_SCALES {
        for (chain, run) in SCALED_CHAINS {
            let [mut c, _, mut acc, copy] = spectra(plan, &mut store);
            plan.forward_into(&clean, &mut c);
            run(&mut acc, &c, bad);
            assert_refused(plan, acc, copy, &format!("{label}: scale {bad:e}, {chain}"));
        }
        // A zero term reaches no point, yet its non-finite scale poisons a fresh or a live sum,
        // and later clean terms keep it poisoned.
        for fresh in [true, false] {
            let [mut c, zero, mut acc, copy] = spectra(plan, &mut store);
            plan.forward_into(&clean, &mut c);
            if !fresh {
                acc.mul_add(&c, &c);
            }
            acc.add_shifted(&zero, 1, bad, Sign::Minus);
            acc.mul_add(&c, &c);
            assert_refused(plan, acc, copy, &format!("{label}: zero term, scale {bad:e}, fresh {fresh}"));
        }
    }

    // `clear` drops the poison: the accumulator inverts exactly again.
    let [mut c, mut p, mut acc, _] = spectra(plan, &mut store);
    plan.forward_into(&clean, &mut c);
    plan.forward_real_into(&[f64::NAN], &mut p);
    acc.mul_add(&p, &c);
    acc.clear();
    acc.mul_add(&c, &c);
    let mut out = vec![0i64; plan.len()];
    plan.invert_i64(acc, &mut out).unwrap();
    assert_eq!(out[..3], CLEAN_SQ, "{label}: after clear");
}

#[test]
fn non_finite_never_inverts_exactly() {
    let t = Tuning::default();
    for shape in SHAPES {
        let mut tables = vec![Complex::ZERO; SpectrumPlan::table_len(shape).unwrap()];
        let lent = SpectrumPlan::new_in(shape, &mut tables, &t).unwrap();
        check_plan(&lent, &format!("lent {shape:?}"));
        #[cfg(feature = "std")]
        check_plan(&SpectrumPlan::new(shape, &t).unwrap(), &format!("cached {shape:?}"));
    }
}
