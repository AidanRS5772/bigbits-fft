//! `Product`'s public surface beyond multiplying: its compact `Debug`, the exactness tiers by
//! lengths alone (`is_guaranteed`, `is_checked`, `MAX_SQUARE_LIMBS`, `MAX_CHECKED_SQUARE_LIMBS`),
//! per plan (`guarantees`, `takes`) and its transform length (`transform_len`).
#![cfg(feature = "std")]

use bigbits_fft::{Product, Tuning};

// API-M5: a lent plan's `Debug` names its tables, it does not print them.
#[test]
fn test_lent_product_debug_is_compact() {
    let t = Tuning::default();
    let mut tables = vec![0u64; Product::table_len(2000, 2000, &t).unwrap()];
    let lent = Product::new_in(2000, 2000, &mut tables, &t).unwrap();
    let shown = format!("{lent:?}");
    assert!(shown.len() < 512, "a lent Product's Debug printed {} bytes", shown.len());
    assert!(shown.contains("recombine") && shown.contains("points"), "{shown}");
    let cached = format!("{:?}", Product::new(2000, 2000, &t).unwrap());
    assert!(cached.len() < 512, "{cached}");
}

// INT2-3 / API-H1: the tiers are public, `const`, and agree with planning.
const _: () = {
    assert!(Product::is_guaranteed(Product::MAX_SQUARE_LIMBS, Product::MAX_SQUARE_LIMBS));
    assert!(Product::is_checked(Product::MAX_CHECKED_SQUARE_LIMBS, Product::MAX_CHECKED_SQUARE_LIMBS));
    assert!(Product::is_guaranteed(0, usize::MAX) && !Product::is_checked(usize::MAX, 0));
};

#[test]
fn test_square_limits_bound_the_tiers() {
    assert_eq!((Product::MAX_SQUARE_LIMBS, Product::MAX_CHECKED_SQUARE_LIMBS), (4096, 15_809));
    for n in 1..=Product::MAX_SQUARE_LIMBS {
        assert!(Product::is_guaranteed(n, n) && !Product::is_checked(n, n), "square of {n}");
    }
    for n in [4097, 6000, 8192, 12_288, Product::MAX_CHECKED_SQUARE_LIMBS] {
        assert!(Product::is_checked(n, n) && !Product::is_guaranteed(n, n), "square of {n}");
    }
    for n in [15_810, 16_384, 1 << 20, usize::MAX / 4, usize::MAX] {
        assert!(!Product::is_checked(n, n) && !Product::is_guaranteed(n, n), "square of {n}");
    }
}

// The tier queries are planning's own predicate: a plan exists exactly when one of them holds, and
// the plan made guarantees its own lengths exactly when `is_guaranteed` does. The huge lengths sit
// where planning refuses for size rather than precision.
#[test]
fn test_tiers_match_planning() {
    let t = Tuning::default();
    let mut pairs = vec![
        (0, 0),
        (0, 7),
        (1, 1),
        (1, 2),
        (3, 5),
        (1000, 15_000),
        (1000, 160_000),
        (1000, 162_000),
        (1000, 170_000),
        (64, 160_000),
        (64, 2_000_000),
        (64, 3_000_000),
        (1, 48_000_000),
        (1, 48_286_889),
        (1, 48_286_890),
        (1, 1 << 30),
        (1, 3 << 30),
        (1, 1 << 32),
        (1, 1 << 34),
        (1, 1 << 40),
        (1 << 62, 1 << 62),
        (usize::MAX / 2, usize::MAX / 2),
        (usize::MAX, 1),
        (4096, 4096),
        (4097, 4097),
        (15_809, 15_809),
        (15_810, 15_810),
    ];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |top: u64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        1 + (s % top) as usize
    };
    for _ in 0..2000 {
        let la = next(20_000);
        let lb = if la % 2 == 0 { next(20_000) } else { next(3_000_000) };
        pairs.push((la, lb));
    }
    for (la, lb) in pairs {
        let (g, c) = (Product::is_guaranteed(la, lb), Product::is_checked(la, lb));
        assert!(!(g && c), "{la} x {lb}");
        assert_eq!(Product::table_len(la, lb, &t).is_ok(), g || c, "{la} x {lb}");
        let Ok(plan) = Product::new(la, lb, &t) else {
            assert!(!g && !c, "{la} x {lb}");
            continue;
        };
        assert!(plan.takes(la, lb) && plan.guarantees(la, lb) == g, "{la} x {lb}");
        assert!(plan.guarantees(lb, la) == g && plan.guarantees(0, la) && plan.guarantees(lb, 0));
        let m = plan.transform_len();
        if la == 0 || lb == 0 {
            assert_eq!(m, 0);
            continue;
        }
        assert!(2 * m >= 4 * (la + lb) && (m >> m.trailing_zeros()) <= 45 && m % 2 == 0, "{la} x {lb}: {m}");
        // `m / 2` limbs never fit; `1 x (la + lb - 1)` always does (its norm `7 (4 (la + lb) - 1)`
        // is at most `(4 la + 3)(4 lb + 3)`), and so does `1 x (m / 2 - 1)` below the norm limit.
        assert!(!plan.takes(1, m / 2) && plan.takes(1, la + lb - 1), "{la} x {lb}: {m}");
        assert!(plan.takes(1, m / 2 - 1) || la + lb > 1_000_000, "{la} x {lb}: {m}");
    }
}

// API-H1 (analysis §6.3): a plan guaranteed for its own lengths takes longer squares it only checks.
#[test]
fn test_a_plan_guarantees_less_than_it_takes() {
    let t = Tuning::default();
    let plan = Product::new(1000, 15_000, &t).unwrap();
    assert!(Product::is_guaranteed(1000, 15_000) && plan.guarantees(1000, 15_000));
    assert!(plan.takes(8192, 8192) && !plan.guarantees(8192, 8192) && !plan.takes(8193, 8193));
    // Its transform is longer than a 4096-limb square's own, so its error bound guarantees a little
    // less: squares to 4043 limbs (at this writing), each also guaranteed on its own plan.
    let largest_square = (1..=8192).rev().find(|&n| plan.guarantees(n, n)).unwrap();
    assert!((4000..Product::MAX_SQUARE_LIMBS).contains(&largest_square), "{largest_square}");
    assert!(Product::is_guaranteed(largest_square + 1, largest_square + 1));
    assert!(plan.guarantees(1, 16_383) && !plan.takes(1, 16_384) && !plan.guarantees(1, 16_384));
    assert_eq!(plan.transform_len(), 32_768);
    let mut tables = vec![0u64; Product::table_len(1000, 15_000, &t).unwrap()];
    let lent = Product::new_in(1000, 15_000, &mut tables, &t).unwrap();
    assert_eq!(lent.transform_len(), plan.transform_len());
    assert!(lent.guarantees(1000, 15_000) && lent.takes(8192, 8192) && !lent.guarantees(8192, 8192));

    // A checked square the plan takes but cannot prove for every operand: all-`0x7FFF` digits.
    let n = 8192;
    let (mut out, mut scratch) = (vec![0u64; 2 * n], vec![0u64; plan.scratch_len()]);
    let worst = vec![0x7FFF_7FFF_7FFF_7FFFu64; n];
    assert_eq!(plan.sqr(&worst, &mut out, &mut scratch), Err(bigbits_fft::FftError::Unproven { len_a: n, len_b: n }));

    let empty = Product::new(0, 5, &t).unwrap();
    assert_eq!(empty.transform_len(), 0);
    assert!(empty.guarantees(0, 5) && empty.guarantees(5, 0) && !empty.guarantees(1, 1));
}
