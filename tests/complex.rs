//! `Complex` ergonomics (constants, conversions, `Display`, real-scalar operators) and `Hash` on
//! `Tuning`. Public API only, so it runs against the `std` and the `no_std` crate alike.

use bigbits_fft::{Complex, Tuning};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

fn bits(c: Complex) -> (u64, u64) {
    (c.re.to_bits(), c.im.to_bits())
}

#[test]
fn complex_i_squares_to_minus_one() {
    assert_eq!(Complex::I, Complex::new(0.0, 1.0));
    assert_eq!(Complex::I * Complex::I, -Complex::ONE);
    assert_eq!(Complex::I.conj(), -Complex::I);
}

#[test]
fn complex_converts_from_and_into_pairs() {
    // A real is the complex number with a zero imaginary part.
    assert_eq!(bits(Complex::from(-2.5)), bits(Complex::new(-2.5, 0.0)));
    let c: Complex = 3.0.into();
    assert_eq!(c, Complex::new(3.0, 0.0));
    // Tuples and arrays are `(re, im)` / `[re, im]`, bit for bit (signed zeros, NaN payloads).
    let nan = f64::from_bits(0x7FF8_0000_0000_1234);
    for (re, im) in [(1.5, -2.0), (-0.0, 0.0), (f64::INFINITY, nan), (f64::MIN_POSITIVE / 4.0, f64::MAX)] {
        let c = Complex::new(re, im);
        assert_eq!(bits(Complex::from((re, im))), bits(c));
        assert_eq!(bits(Complex::from([re, im])), bits(c));
        let a: [f64; 2] = c.into();
        assert_eq!((a[0].to_bits(), a[1].to_bits()), bits(c));
        let t: (f64, f64) = c.into();
        assert_eq!((t.0.to_bits(), t.1.to_bits()), bits(c));
    }
}

#[test]
fn complex_scalar_operators_match_componentwise_arithmetic() {
    let vals = [1.0, -3.25, 0.1, 1e-300, 7e300, -0.0, f64::INFINITY, f64::NAN, 3.0f64.sqrt()];
    for &re in &vals {
        for &im in &vals {
            let c = Complex::new(re, im);
            for &s in &[2.0, -0.5, 3.0, 0.1, 1e-310, 1e300, 0.0, -0.0, f64::INFINITY, f64::NAN] {
                let mul = Complex::new(re * s, im * s);
                let div = Complex::new(re / s, im / s);
                assert_eq!(bits(c * s), bits(mul), "{c:?} * {s}");
                assert_eq!(bits(s * c), bits(mul), "{s} * {c:?}");
                assert_eq!(bits(c * s), bits(c.scale(s)), "{c:?} * {s} vs scale");
                // Division divides each part (one rounding each), not multiplies by `1 / s`.
                assert_eq!(bits(c / s), bits(div), "{c:?} / {s}");
                let mut m = c;
                m *= s;
                assert_eq!(bits(m), bits(mul), "{c:?} *= {s}");
                let mut d = c;
                d /= s;
                assert_eq!(bits(d), bits(div), "{c:?} /= {s}");
            }
        }
    }
    // A literal scalar on either side needs no suffix.
    assert_eq!(2.0 * Complex::new(1.0, -1.0), Complex::new(2.0, -2.0));
    assert_eq!(Complex::new(1.0, -1.0) / 4.0, Complex::new(0.25, -0.25));
    // 0.1 * 3 != 0.3, and 0.3 / 3 rounds once: no reciprocal.
    assert_eq!((Complex::new(0.3, 0.3) / 3.0).re, 0.3 / 3.0);
}

#[test]
fn complex_displays_as_re_sign_im_i() {
    let show = |c: Complex| format!("{c}");
    assert_eq!(show(Complex::new(1.5, 2.0)), "1.5+2i");
    assert_eq!(show(Complex::new(1.5, -2.0)), "1.5-2i");
    assert_eq!(show(Complex::new(-1.5, -2.0)), "-1.5-2i");
    assert_eq!(show(Complex::ZERO), "0+0i");
    assert_eq!(show(Complex::new(0.0, -0.0)), "0-0i");
    assert_eq!(show(Complex::new(-0.0, 0.0)), "-0+0i");
    assert_eq!(show(Complex::I), "0+1i");
    assert_eq!(show(Complex::new(f64::INFINITY, f64::NEG_INFINITY)), "inf-infi");
    assert_eq!(show(Complex::new(f64::NAN, -f64::NAN)), "NaN+NaNi");
    assert_eq!(show(Complex::new(1e21, 1e-7)), "1000000000000000000000+0.0000001i");
    // Precision applies to both parts; `+` to the real part (the imaginary sign is always shown).
    assert_eq!(format!("{:.2}", Complex::new(1.0, -1.0 / 3.0)), "1.00-0.33i");
    assert_eq!(format!("{:.0}", Complex::new(2.5, 3.5)), "2+4i");
    assert_eq!(format!("{:+}", Complex::new(1.0, 2.0)), "+1+2i");
    assert_eq!(format!("{:+.1}", Complex::new(1.0, -2.0)), "+1.0-2.0i");
    // Display round-trips through `f64` parsing of each part.
    let c = Complex::new(0.1 + 0.2, -1.0 / 3.0);
    let s = show(c);
    let (re, im) = s.strip_suffix('i').unwrap().rsplit_once('-').unwrap();
    assert_eq!(bits(Complex::new(re.parse().unwrap(), -im.parse::<f64>().unwrap())), bits(c));
}

fn hash_of<T: Hash>(t: &T) -> u64 {
    let mut h = DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

#[test]
fn tuning_hashes_consistently_with_eq() {
    let base = Tuning::preset(1);
    assert_eq!(hash_of(&base), hash_of(&Tuning::default()));
    assert_eq!(hash_of(&base.with_line(256)), hash_of(&Tuning::default().with_line(256)));
    let set: HashSet<Tuning> = [base, Tuning::default(), base.with_line(256), base.with_line(256), base.with_line(32)]
        .into_iter()
        .collect();
    assert_eq!(set.len(), 3);
    assert!(set.contains(&base) && set.contains(&base.with_line(32)));
}
