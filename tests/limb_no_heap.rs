//! A limb spectrum plan on lent tables (`limb::SpectrumPlan::new_in`, `cyclic_in`) allocates nothing
//! from the heap: planning, forward transforms, products, sums of products (shifted and signed
//! among them) and carried inversions, in heap or stack storage, counted via a global allocator.
#![cfg(feature = "std")]

use bigbits_fft::limb::{Sign, SpectrumPlan};
use bigbits_fft::Tuning;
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
static COUNTING: Counting = Counting;

fn allocations(work: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    work();
    ALLOCATIONS.with(Cell::get) - before
}

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            s ^ s >> 29
        })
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

#[test]
fn the_count_sees_an_allocation() {
    assert!(allocations(|| drop(std::hint::black_box(Vec::<u64>::with_capacity(100)))) > 0);
}

#[test]
fn linear_limb_spectra_on_lent_tables_take_no_heap() {
    let t = Tuning::default();
    for (la, lb) in [(1, 1), (9, 40), (300, 700), (2500, 2503), (6000, 6000)] {
        let len = la + lb - 1;
        let terms = 2 * SpectrumPlan::term_weight(la, lb);
        let (a, b) = (limbs(la, 1), limbs(lb, 2));
        // `2 a b`, as a sum of two products: `len + 1` limbs and a carry.
        let mut want = schoolbook(&a, &b);
        let mut carry = 0u64;
        for w in want.iter_mut() {
            (*w, carry) = ((*w << 1) | carry, *w >> 63);
        }
        let mut tables = vec![0u64; SpectrumPlan::table_len(len, terms).unwrap()];
        let need = SpectrumPlan::new(len, terms, &t).unwrap().spectrum_len();
        let mut store = vec![0u64; 3 * need];
        let mut out = vec![0u64; len + 1];
        let got = allocations(|| {
            let plan = SpectrumPlan::new_in(len, terms, &mut tables, &t).unwrap();
            assert_eq!(plan.spectrum_len(), need);
            let (xs, rest) = store.split_at_mut(need);
            let (ys, rest) = rest.split_at_mut(need);
            let (x, y) = (plan.forward(&a, xs), plan.forward(&b, ys));
            let mut sum = plan.zeroed(&mut rest[..need]);
            sum.mul_add(&x, &y);
            sum.mul_add(&x, &y);
            assert_eq!(plan.invert_carried(sum, 0, &mut out), Ok(carry as i64));
        });
        assert_eq!(got, 0, "{la} x {lb}");
        assert_eq!(out, want, "{la} x {lb}");
    }
}

#[test]
fn cyclic_limb_spectra_on_lent_tables_take_no_heap() {
    let t = Tuning::default();
    for m in [1, 12, 45 << 2, 1 << 10] {
        let terms = SpectrumPlan::term_weight(m, m);
        let a = limbs(m, 3);
        let mut tables = vec![0u64; SpectrumPlan::cyclic_table_len(m, terms).unwrap()];
        let mut store = vec![0u64; 4 * m + 7];
        let mut out = vec![0u64; m];
        let mut carry = 0;
        let got = allocations(|| {
            let plan = SpectrumPlan::cyclic_in(m, terms, &mut tables, &t).unwrap();
            let mut x = plan.forward(&a, &mut store);
            x.square();
            carry = plan.invert_carried(x, 0, &mut out).unwrap();
        });
        assert_eq!(got, 0, "cyclic {m}");
        assert!(carry.unsigned_abs() < 1 << 35, "cyclic {m}");
    }
}

// `invert` and `invert_band` write their columns without the heap either.
#[test]
fn limb_columns_on_lent_tables_take_no_heap() {
    let t = Tuning::default();
    let (a, b) = (limbs(70, 6), limbs(90, 7));
    let len = a.len() + b.len() - 1;
    let terms = SpectrumPlan::term_weight(a.len(), b.len());
    let want = schoolbook(&a, &b);
    let mut tables = vec![0u64; SpectrumPlan::table_len(len, terms).unwrap()];
    let need = SpectrumPlan::new(len, terms, &t).unwrap().spectrum_len();
    let mut store = vec![0u64; 2 * need];
    let (mut lo, mut mid, mut hi) = (vec![0u64; len], vec![0u64; len], vec![0u64; len]);
    let got = allocations(|| {
        let plan = SpectrumPlan::new_in(len, terms, &mut tables, &t).unwrap();
        let (xs, ys) = store.split_at_mut(need);
        let mut x = plan.forward(&a, &mut *xs);
        x.mul_assign(&plan.forward(&b, &mut *ys));
        plan.invert(x, &mut lo, &mut mid, &mut hi).unwrap();
        let mut x = plan.forward(&a, xs);
        x.mul_assign(&plan.forward(&b, ys));
        let (mut l, mut m, mut h) = ([0u64; 4], [0u64; 4], [0u64; 4]);
        plan.invert_band(x, 0, &mut l, &mut m, &mut h).unwrap();
        assert!(l[..3] == want[..3] && m[..3] == [0; 3] && h[..3] == [0; 3]);
    });
    assert_eq!(got, 0);
    assert_eq!(lo[..len - 1], want[..len - 1]);
    assert_eq!((lo[len - 1], mid[len - 1], hi[len - 1]), (want[len - 1], want[len], 0));
}

// Stack storage sized by the published lines: `SPECTRUM_SLOPE * len / 2 + SPECTRUM_EXTRA` words.
#[test]
fn limb_spectra_on_the_stack_take_no_heap() {
    const LEN: usize = 63;
    const WORDS: usize = SpectrumPlan::SPECTRUM_SLOPE * LEN / 2 + SpectrumPlan::SPECTRUM_EXTRA;
    const TABLES: usize = SpectrumPlan::TABLE_SLOPE * LEN / 2 + SpectrumPlan::TABLE_EXTRA;
    let t = Tuning::default();
    let (a, b) = (limbs(32, 4), limbs(32, 5));
    let want = schoolbook(&a, &b);
    let mut out = [0u64; LEN + 1];
    let got = allocations(|| {
        let mut tables = [0u64; TABLES];
        let (mut xs, mut ys) = ([0u64; WORDS], [0u64; WORDS]);
        let plan = SpectrumPlan::new_in(LEN, SpectrumPlan::term_weight(32, 32), &mut tables, &t).unwrap();
        let mut x = plan.forward(&a, &mut xs);
        x.mul_assign(&plan.forward(&b, &mut ys));
        assert_eq!(plan.invert_carried(x, 0, &mut out), Ok(0));
    });
    assert_eq!(got, 0);
    assert_eq!(out[..], want[..]);
}

// `v 2^bits`, `extra` limbs longer.
fn shl(v: &[u64], bits: usize, extra: usize) -> Vec<u64> {
    let (q, r) = (bits / 64, bits % 64);
    let mut out = vec![0u64; v.len() + extra];
    for (i, &l) in v.iter().enumerate() {
        out[i + q] |= l << r;
        if r != 0 {
            out[i + q + 1] |= l >> (64 - r);
        }
    }
    out
}

// Shifted and signed terms (`mul_add_shifted`, `mul_add_terms`), twisted on the stack: no heap.
#[test]
fn shifted_limb_spectra_on_lent_tables_take_no_heap() {
    let t = Tuning::default();
    for (la, lb) in [(1, 1), (40, 90), (1500, 1300)] {
        // `2^(16 * 21 + 3) a b - a b` (an odd digit shift, twisted, and a scale) and `- 2^64 a b`.
        let shift = 16 * 21 + 3;
        let len = la + lb + 6;
        let terms = 8 * SpectrumPlan::term_weight(la, lb) + 2 * SpectrumPlan::term_weight(la, lb);
        let (a, b) = (limbs(la, 8), limbs(lb, 9));
        let ab = schoolbook(&a, &b);
        // `want = 2^shift ab - ab - 2^64 ab`, as `len + 1` limbs.
        let mut want = shl(&ab, shift, len + 1 - ab.len());
        for sub in [shl(&ab, 0, len + 1 - ab.len()), shl(&ab, 64, len + 1 - ab.len())] {
            let mut borrow = false;
            for (w, s) in want.iter_mut().zip(&sub) {
                let (d, b1) = w.overflowing_sub(*s);
                let (d, b2) = d.overflowing_sub(borrow as u64);
                (*w, borrow) = (d, b1 || b2);
            }
            assert!(!borrow);
        }
        let mut tables = vec![0u64; SpectrumPlan::table_len(len, terms).unwrap()];
        let need = SpectrumPlan::new(len, terms, &t).unwrap().spectrum_len();
        let mut store = vec![0u64; 3 * need];
        let mut out = vec![0u64; len + 1];
        let got = allocations(|| {
            let plan = SpectrumPlan::new_in(len, terms, &mut tables, &t).unwrap();
            let (xs, rest) = store.split_at_mut(need);
            let (ys, rest) = rest.split_at_mut(need);
            let (x, y) = (plan.forward(&a, xs), plan.forward(&b, ys));
            let mut sum = plan.zeroed(&mut rest[..need]);
            sum.mul_add_shifted(&x, &y, shift as u64, Sign::Plus);
            sum.mul_add_terms(&[(&x, &y, 0, Sign::Minus), (&x, &y, 64, Sign::Minus)]);
            assert_eq!(plan.invert_carried(sum, 0, &mut out), Ok(0));
        });
        assert_eq!(got, 0, "{la} x {lb}");
        assert_eq!(out, want, "{la} x {lb}");
    }
}
