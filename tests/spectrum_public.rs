//! The public `Spectrum` layer: poisoned zero spectra stay poisoned (COR-C1), inversion errors
//! report the band (API-H3), plans of different lengths never mix (COR2-1), `invert_real` and
//! `invert_band_real` match `invert`, and the `+=`/`-=`/`*=` operators and `Sign: Hash`.
#![cfg(feature = "std")]

use bigbits_fft::{Complex, FftError, Shape, Sign, SpectrumPlan, Tuning};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    let _ = ALLOCATIONS.try_with(|c| c.set(c.get() + 1));
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_in(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

fn buf(plan: &SpectrumPlan<'_>) -> Vec<Complex> {
    vec![Complex::ZERO; plan.spectrum_len()]
}

fn all_nan(out: &[Complex]) -> bool {
    out.iter().all(|c| c.re.is_nan() && c.im.is_nan())
}

// Build an accumulator with `$poison`, check it is poisoned (not zero, infinite bound), run
// `$then` on it, and check that `invert_i64` and `invert_exact` refuse it and `invert`,
// `invert_real` write NaN. Each inverse consumes the spectrum, so the recipe runs once per inverse.
macro_rules! assert_stays_poisoned {
    ($what:expr, $plan:expr, |$acc:ident| $poison:block, $then:block) => {{
        let plan: &SpectrumPlan<'_> = $plan;
        let len = plan.len();
        for inverse in 0..4 {
            let mut store = buf(plan);
            store.fill(Complex::ONE);
            let mut $acc = plan.zeroed(&mut store);
            $poison
            assert!(!$acc.is_zero(), "{}: a poisoned spectrum reported is_zero()", $what);
            assert!($acc.error_bound().is_infinite() && !$acc.is_exact_int(), "{}: not poisoned", $what);
            $then
            assert!(!$acc.is_zero(), "{}: poison lost by the next operation", $what);
            assert!($acc.error_bound().is_infinite(), "{}: bound {} after poison", $what, $acc.error_bound());
            assert!(!$acc.is_exact_int() && !$acc.is_exact_real(), "{}: exactness after poison", $what);
            match inverse {
                0 => {
                    let mut out = vec![7i64; len];
                    let got = plan.invert_i64($acc, &mut out);
                    assert_eq!(got, Err(FftError::UnprovenSpectrum { len }), "{}: invert_i64 gave {out:?}", $what);
                }
                1 => {
                    let mut out = vec![Complex::ONE; len];
                    let got = plan.invert_exact($acc, &mut out);
                    assert_eq!(got, Err(FftError::UnprovenSpectrum { len }), "{}: invert_exact gave {out:?}", $what);
                }
                2 => {
                    let mut out = vec![Complex::ONE; len];
                    plan.invert($acc, &mut out);
                    assert!(all_nan(&out), "{}: invert of a poisoned spectrum wrote {out:?}", $what);
                }
                _ => {
                    let mut out = vec![1.0f64; len];
                    plan.invert_real($acc, &mut out);
                    assert!(out.iter().all(|v| v.is_nan()), "{}: invert_real of a poisoned spectrum wrote {out:?}", $what);
                }
            }
        }
    }};
}

// COR-C1: every path that leaves a poisoned spectrum at reach 0, followed by every accumulation
// that used to treat it as fresh and erase the poison (`docs/analysis.md` §4 COR-C1, §6.6).
#[test]
fn test_poisoned_zero_spectrum_stays_poisoned() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &t).unwrap();
    let (mut bx, mut by, mut bz, mut bp) = (buf(&plan), buf(&plan), buf(&plan), buf(&plan));
    let sx = plan.forward_i64(&[1, 2], &mut bx);
    let sy = plan.forward_i64(&[3, 4], &mut by);
    let zero = plan.zeroed(&mut bz);
    let nan_x = plan.forward_real(&[f64::NAN], &mut bp);
    assert!(nan_x.error_bound().is_infinite());

    // Path 1: zeroed().scale(NaN / ±Inf).
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_stays_poisoned!("scale(non-finite) then add_assign", &plan, |acc| { acc.scale(bad); }, {
            acc.add_assign(&sx);
        });
        assert_stays_poisoned!("scale(non-finite) then scale(0)", &plan, |acc| { acc.scale(bad); }, {
            acc.scale(0.0);
        });
    }
    // Path 2: zeroed().scale_complex(NaN).
    assert_stays_poisoned!("scale_complex(NaN) then mul_add", &plan, |acc| {
        acc.scale_complex(Complex::new(f64::NAN, 0.0));
    }, {
        acc.mul_add(&sx, &sy);
    });
    assert_stays_poisoned!("scale_complex(i Inf) then mul_add_shifted", &plan, |acc| {
        acc.scale_complex(Complex::new(1.0, f64::INFINITY));
    }, {
        acc.mul_add_shifted(&sx, &sy, 1, 1.0, Sign::Plus);
    });
    // Path 3: forward_real(&[Inf]).mul_assign(&zero).
    assert_stays_poisoned!("poisoned.mul_assign(&zero) then add_assign", &plan, |acc| {
        plan.forward_real_into(&[f64::INFINITY], &mut acc);
        acc.mul_assign(&zero);
    }, {
        acc.add_assign(&sx);
    });
    assert_stays_poisoned!("zero.mul_assign(&poisoned) then sub_assign", &plan, |acc| {
        acc.mul_assign(&nan_x);
    }, {
        acc.sub_assign(&sx);
    });
    // Path 4: zeroed().add_shifted(&zero, 0, NaN, Plus).
    assert_stays_poisoned!("add_shifted(&zero, NaN) then sqr_add", &plan, |acc| {
        acc.add_shifted(&zero, 0, f64::NAN, Sign::Plus);
    }, {
        acc.sqr_add(&sx);
    });
    assert_stays_poisoned!("add_shifted(&zero, NaN) then add_shifted", &plan, |acc| {
        acc.add_shifted(&zero, 0, f64::NAN, Sign::Plus);
    }, {
        acc.add_shifted(&sx, 1, 2.0, Sign::Minus);
    });
    // Path 5: zeroed().mul_add_shifted(&poisoned, &sy, 0, 0.0, Plus).
    assert_stays_poisoned!("mul_add_shifted(&poisoned, scale 0) then add_assign", &plan, |acc| {
        acc.mul_add_shifted(&nan_x, &sy, 0, 0.0, Sign::Plus);
    }, {
        acc.add_assign(&sx);
    });
    assert_stays_poisoned!("sqr_add_shifted(&zero, NaN) then mul_add", &plan, |acc| {
        acc.sqr_add_shifted(&zero, 0, f64::NAN, Sign::Plus);
    }, {
        acc.mul_add(&sy, &sx);
    });
    // Operations that copy or transform in place keep a poisoned zero poisoned.
    assert_stays_poisoned!("scale(NaN) then neg/conj/shift/square/scale", &plan, |acc| { acc.scale(f64::NAN); }, {
        acc.neg();
        acc.conj();
        acc.shift(1);
        acc.square();
        acc.scale(2.0);
        acc.scale_complex(Complex::new(0.0, 1.0));
        acc.mul_assign(&sx);
    });
    let mut bc = buf(&plan);
    assert_stays_poisoned!("copy_from(poisoned zero) then add_assign", &plan, |acc| {
        let mut src = plan.zeroed(&mut bc);
        src.scale(f64::NAN);
        acc.copy_from(&src);
    }, {
        acc.add_assign(&sx);
    });
}

// COR-C1 follow-up: a non-zero spectrum whose poison came from a term that was skipped (a zero
// operand or a zero scale) holds stale finite points; it must become a poisoned zero, whose
// inverse is NaN, not the stale values.
#[test]
fn test_poison_from_skipped_term_drops_stale_points() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &t).unwrap();
    let (mut bz, mut bp, mut by) = (buf(&plan), buf(&plan), buf(&plan));
    let zero = plan.zeroed(&mut bz);
    let nan_x = plan.forward_real(&[f64::NAN], &mut bp);
    let sy = plan.forward_i64(&[3, 4], &mut by);
    assert_stays_poisoned!("forward then add_shifted(&zero, NaN)", &plan, |acc| {
        plan.forward_i64_into(&[5, 6], &mut acc);
        acc.add_shifted(&zero, 0, f64::NAN, Sign::Plus);
    }, {});
    assert_stays_poisoned!("forward then add_shifted(&poisoned, scale 0)", &plan, |acc| {
        plan.forward_i64_into(&[5, 6], &mut acc);
        acc.add_shifted(&nan_x, 0, 0.0, Sign::Minus);
    }, {});
    assert_stays_poisoned!("forward then mul_add_shifted(&poisoned, &y, scale 0)", &plan, |acc| {
        plan.forward_i64_into(&[5, 6], &mut acc);
        acc.mul_add_shifted(&nan_x, &sy, 2, 0.0, Sign::Plus);
    }, {});
    assert_stays_poisoned!("forward then mul_add_shifted(&y, &zero, Inf)", &plan, |acc| {
        plan.forward_i64_into(&[5, 6], &mut acc);
        acc.mul_add_shifted(&sy, &zero, 0, f64::INFINITY, Sign::Plus);
    }, {});
}

// A finite spectrum past the overflow ceiling has no proof (`error_bound() == Inf`) but its points
// are good: `invert` still gives the approximate inverse rather than NaN.
#[test]
fn test_finite_spectrum_past_the_ceiling_still_inverts_approximately() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 4 }, &t).unwrap();
    let huge = 2.0f64.powi(510);
    for real in [false, true] {
        let mut b = buf(&plan);
        let s = plan.forward_real(&[huge, -huge], &mut b);
        assert!(s.error_bound().is_infinite() && !s.is_zero());
        let mut out = [0.0f64; 4];
        if real {
            plan.invert_real(s, &mut out);
        } else {
            let mut c = [Complex::ZERO; 4];
            plan.invert(s, &mut c);
            for (o, c) in out.iter_mut().zip(&c) {
                *o = c.re;
            }
        }
        assert!((out[0] - huge).abs() <= huge * 1e-12 && (out[1] + huge).abs() <= huge * 1e-12, "{out:?}");
        assert!(out[2].abs() <= huge * 1e-12 && out[3].abs() <= huge * 1e-12, "{out:?}");
    }

    // Its poison still spreads with no non-finite value involved: a skipped term (scale 0) leaves
    // a finite spectrum a poisoned zero, as `is_zero` and `invert_band` document.
    let mut b = buf(&plan);
    let s = plan.forward_real(&[huge], &mut b);
    let mut acc_buf = buf(&plan);
    let mut acc = plan.forward_i64(&[5, 6], &mut acc_buf);
    acc.add_shifted(&s, 0, 0.0, Sign::Plus);
    assert!(!acc.is_zero() && acc.reach() == 0 && acc.error_bound().is_infinite());
    let mut out = [0.0f64; 4];
    plan.invert_real(acc, &mut out);
    assert!(out.iter().all(|v| v.is_nan()), "{out:?}");
}

// API-H3: `UnprovenSpectrum { len }` reports the band that was asked for, not the plan's length.
#[test]
fn test_unproven_spectrum_reports_the_band_length() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 2 }, &t).unwrap();
    let mut b = buf(&plan);
    let mut out = [0i64; 1];
    assert_eq!(plan.invert_i64(plan.forward_real(&[1.5], &mut b), &mut out), Err(FftError::UnprovenSpectrum { len: 1 }));
    let mut out = [Complex::ZERO; 1];
    assert_eq!(
        plan.invert_band_exact(plan.forward_real(&[1.5], &mut b), 1, &mut out),
        Err(FftError::UnprovenSpectrum { len: 1 })
    );

    // The check after the backward FFT: a bound just under 1 leaves almost no room for the measured
    // rounding distance, so the band is refused after the transform on every backend. Search the
    // magnitude whose square's bound is the largest under 1 (the bound grows with it).
    let n = 256usize;
    let plan = SpectrumPlan::new(Shape::Cyclic { n }, &t).unwrap();
    let mut b = buf(&plan);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let band = n - 3;
    let mut late = 0;
    for _ in 0..8 {
        let signs: Vec<i64> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state & 1 == 0 { 1 } else { -1 }
            })
            .collect();
        let bound_at = |mag: i64, b: &mut Vec<Complex>| {
            let x: Vec<i64> = signs.iter().map(|&s| s * mag).collect();
            let mut s = plan.forward_i64(&x, b);
            s.square();
            s.error_bound()
        };
        let (mut lo, mut hi) = (1i64, 4_000_000i64);
        assert!(bound_at(lo, &mut b) < 1.0 && bound_at(hi, &mut b) >= 1.0);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if bound_at(mid, &mut b) < 1.0 { lo = mid } else { hi = mid }
        }
        let x: Vec<i64> = signs.iter().map(|&s| s * lo).collect();
        let mut s = plan.forward_i64(&x, &mut b);
        s.square();
        assert!((0.5..1.0).contains(&s.error_bound()));
        let mut out = vec![0i64; band];
        if let Err(e) = plan.invert_band_i64(s, 2, &mut out) {
            assert_eq!(e, FftError::UnprovenSpectrum { len: band });
            late += 1;
        }
    }
    assert!(late > 0, "no magnitude reached the post-FFT check");
}

// COR2-1: `Span { len: 11 }` and `Span { len: 12 }` share transform size 12 but not their length,
// so neither may invert or combine with the other's spectra.
#[test]
#[should_panic(expected = "a spectrum of Span { len: 12 } used with a plan of Span { len: 11 }")]
fn test_invert_rejects_a_plan_of_another_length() {
    let t = Tuning::default();
    let p11 = SpectrumPlan::new(Shape::Span { len: 11 }, &t).unwrap();
    let p12 = SpectrumPlan::new(Shape::Span { len: 12 }, &t).unwrap();
    assert_eq!(p11.spectrum_len(), p12.spectrum_len());
    let mut b = buf(&p12);
    let mut s = p12.forward_i64(&[1, 2, 3], &mut b);
    s.shift(9);
    let mut out = [0i64; 11];
    let _ = p11.invert_i64(s, &mut out);
}

#[test]
#[should_panic(expected = "spectra of different plans combined: Span { len: 11 } and Span { len: 12 }")]
fn test_spectra_of_another_length_do_not_combine() {
    let t = Tuning::default();
    let p11 = SpectrumPlan::new(Shape::Span { len: 11 }, &t).unwrap();
    let p12 = SpectrumPlan::new(Shape::Span { len: 12 }, &t).unwrap();
    let (mut b11, mut b12) = (buf(&p11), buf(&p12));
    let mut s11 = p11.forward_i64(&[1, 2, 3], &mut b11);
    let s12 = p12.forward_i64(&[1, 2, 3], &mut b12);
    s11.add_assign(&s12);
}

#[test]
#[should_panic(expected = "a spectrum of Span { len: 12 } used with a plan of Span { len: 11 }")]
fn test_forward_into_rejects_a_spectrum_of_another_length() {
    let t = Tuning::default();
    let p11 = SpectrumPlan::new(Shape::Span { len: 11 }, &t).unwrap();
    let p12 = SpectrumPlan::new(Shape::Span { len: 12 }, &t).unwrap();
    let mut b = buf(&p12);
    let mut s = p12.zeroed(&mut b);
    p11.forward_i64_into(&[1], &mut s);
}

// Plans that differ only in how the same length was spelled still mix.
#[test]
fn test_plans_of_the_same_length_and_size_mix() {
    let t = Tuning::default();
    let span = SpectrumPlan::new(Shape::Span { len: 11 }, &t).unwrap();
    let lin = SpectrumPlan::new(Shape::Linear { a: 6, b: 6 }, &t).unwrap();
    let (mut b1, mut b2, mut b3) = (buf(&span), buf(&lin), buf(&lin));
    let x = lin.forward_i64(&[1, 2, 3, 4, 5, 6], &mut b2);
    let mut acc = span.zeroed(&mut b1);
    acc.sqr_add(&x);
    acc.add_assign(&lin.forward_i64(&[1], &mut b3));
    let mut out = [0i64; 11];
    lin.invert_i64(acc, &mut out).unwrap();
    assert_eq!(out, [2, 4, 10, 20, 35, 56, 70, 76, 73, 60, 36]);
}

// `invert_real`/`invert_band_real` write exactly the real parts `invert`/`invert_band` write, with
// the same panics, and allocate nothing on lent tables.
#[test]
fn test_invert_real_matches_invert() {
    let t = Tuning::default();
    let shapes = [
        Shape::Span { len: 1 },
        Shape::Span { len: 2 },
        Shape::Span { len: 7 },
        Shape::Linear { a: 20, b: 13 },
        Shape::Span { len: 100 },
        Shape::Cyclic { n: 1 },
        Shape::Cyclic { n: 45 },
        Shape::Cyclic { n: 64 },
        Shape::Cyclic { n: 3 * 128 },
    ];
    for shape in shapes {
        let plan = SpectrumPlan::new(shape, &t).unwrap();
        let len = plan.len();
        let xl = len.div_ceil(2).max(1);
        let x: Vec<Complex> = (0..xl).map(|i| Complex::new(i as f64 * 0.37 - 1.0, (i % 5) as f64 * 0.25)).collect();
        let y: Vec<f64> = (0..xl.min(len - xl + 1).max(1)).map(|i| 1.5 - i as f64 * 0.125).collect();
        let bands: Vec<(usize, usize)> = vec![(0, len), (0, 0), (len / 3, len - len / 3), (len - 1, 1), (0, len / 2)];
        for (from, blen) in bands {
            let build = |b: &mut Vec<Complex>, by: &mut Vec<Complex>, out: &mut dyn FnMut(bigbits_fft::Spectrum<'_>)| {
                let mut s = plan.forward(&x, b);
                s.mul_assign(&plan.forward_real(&y, by));
                out(s);
            };
            let (mut b1, mut b2) = (buf(&plan), buf(&plan));
            let mut want = vec![Complex::ONE; blen];
            build(&mut b1, &mut b2, &mut |s| plan.invert_band(s, from, &mut want));
            let mut got = vec![9.0f64; blen];
            build(&mut b1, &mut b2, &mut |s| plan.invert_band_real(s, from, &mut got));
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.to_bits(), w.re.to_bits(), "{shape:?} band {from}+{blen}");
            }
            if from == 0 && blen == len {
                let mut got_full = vec![9.0f64; len];
                build(&mut b1, &mut b2, &mut |s| plan.invert_real(s, &mut got_full));
                assert_eq!(got_full, got);
            }
        }
        // A zero spectrum writes zeros.
        let mut b = buf(&plan);
        let mut out = vec![9.0f64; len];
        plan.invert_real(plan.zeroed(&mut b), &mut out);
        assert!(out.iter().all(|&v| v == 0.0 && v.is_sign_positive()));
    }

    // Lent tables: no heap.
    let shape = Shape::Span { len: 50 };
    let mut tables = vec![Complex::ZERO; SpectrumPlan::table_len(shape).unwrap()];
    let plan = SpectrumPlan::new_in(shape, &mut tables, &t).unwrap();
    let mut b = buf(&plan);
    let mut out = vec![0.0f64; 50];
    let x: Vec<f64> = (0..25).map(|i| i as f64).collect();
    let allocs = allocations_in(|| {
        let mut s = plan.forward_real(&x, &mut b);
        s.square();
        plan.invert_band_real(s, 3, &mut out[..40]);
    });
    assert_eq!(allocs, 0);
    let want: Vec<f64> = (0..50)
        .map(|k: usize| (0..25).filter(|&i| k >= i && k - i < 25).map(|i| (i * (k - i)) as f64).sum())
        .collect();
    for (k, &v) in out[..40].iter().enumerate() {
        assert!((v - want[k + 3]).abs() < 1e-9, "coefficient {}: {v} vs {}", k + 3, want[k + 3]);
    }
}

#[test]
#[should_panic(expected = "what wraps")]
fn test_invert_real_panics_on_a_wrapped_band() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 8 }, &t).unwrap();
    let mut b = buf(&plan);
    let mut s = plan.forward_real(&[1.0, 2.0, 3.0, 4.0, 5.0], &mut b);
    s.square();
    let mut out = [0.0f64; 8];
    plan.invert_real(s, &mut out);
}

#[test]
#[should_panic(expected = "past the plan")]
fn test_invert_band_real_panics_past_the_plan() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Cyclic { n: 8 }, &t).unwrap();
    let mut b = buf(&plan);
    let s = plan.forward_real(&[1.0], &mut b);
    let mut out = [0.0f64; 4];
    plan.invert_band_real(s, 5, &mut out);
}

// `+=`, `-=` and `*=` are the inherent `add_assign`, `sub_assign` and `mul_assign`.
#[test]
fn test_spectrum_assign_operators() {
    let t = Tuning::default();
    let plan = SpectrumPlan::new(Shape::Span { len: 8 }, &t).unwrap();
    let (mut bx, mut by, mut bz, mut ba, mut bb) = (buf(&plan), buf(&plan), buf(&plan), buf(&plan), buf(&plan));
    let sx = plan.forward_i64(&[1, 2, 3], &mut bx);
    let sy = plan.forward_i64(&[4, -5], &mut by);
    let sz = plan.forward_i64(&[2, 1], &mut bz);
    let mut a = plan.zeroed(&mut ba);
    a += &sx;
    a -= &sy;
    a *= &sz;
    let mut b = plan.zeroed(&mut bb);
    b.add_assign(&sx);
    b.sub_assign(&sy);
    b.mul_assign(&sz);
    assert_eq!(a.error_bound().to_bits(), b.error_bound().to_bits());
    assert_eq!(a.reach(), b.reach());
    let (mut oa, mut ob) = ([0i64; 8], [0i64; 8]);
    plan.invert_i64(a, &mut oa).unwrap();
    plan.invert_i64(b, &mut ob).unwrap();
    assert_eq!(oa, ob);
    // (1 + 2z + 3z^2 - 4 + 5z) * (2 + z) = (-3 + 7z + 3z^2) * (2 + z)
    assert_eq!(oa, [-6, 11, 13, 3, 0, 0, 0, 0]);
}

#[test]
fn test_sign_hashes() {
    let set: std::collections::HashSet<Sign> = [Sign::Plus, Sign::Minus, Sign::Plus].into_iter().collect();
    assert_eq!(set.len(), 2);
}

// The transform error factors moved from `SpectrumPlan` to the hidden `dev` module.
#[test]
fn test_error_factors_are_in_dev() {
    let t = Tuning::default();
    for shape in [Shape::Span { len: 1 }, Shape::Span { len: 1000 }, Shape::Cyclic { n: 45 }] {
        let plan = SpectrumPlan::new(shape, &t).unwrap();
        let (f, b) = (bigbits_fft::dev::forward_error_factor(&plan), bigbits_fft::dev::backward_error_factor(&plan));
        assert!(f.is_finite() && b.is_finite() && f >= 0.0 && b >= 0.0, "{shape:?}: {f} {b}");
    }
    let big = SpectrumPlan::new(Shape::Span { len: 1 << 16 }, &t).unwrap();
    let small = SpectrumPlan::new(Shape::Span { len: 16 }, &t).unwrap();
    assert!(bigbits_fft::dev::forward_error_factor(&big) > bigbits_fft::dev::forward_error_factor(&small));
}
