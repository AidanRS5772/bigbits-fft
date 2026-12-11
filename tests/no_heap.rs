//! A plan on lent tables allocates nothing from the heap: every level (`Product`, `Convolution`,
//! `SpectrumPlan`) and stack-sized `Words<N, SLOPE, EXTRA>` callers, counted via a global
//! allocator.
#![cfg(feature = "std")]

use bigbits_fft::{Complex, Convolution, Product, Shape, Sign, SpectrumPlan, Tuning, Verification};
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

const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;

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
            let re = ((s >> 40) as i32 as f64) * 1e-4;
            let im = (((s >> 16) & 0xFF_FFFF) as i32 as f64) * 1e-4;
            Complex::new(re, im)
        })
        .collect()
}

const SHAPES: [(usize, usize); 6] = [(1, 1), (9, 40), (300, 700), (1000, 1100), (2500, 2503), (4096, 4096)];

#[test]
fn the_count_sees_an_allocation() {
    assert!(allocations(|| drop(std::hint::black_box(Vec::<u64>::with_capacity(100)))) > 0);
    assert_eq!(allocations(|| { std::hint::black_box([0u64; 100]); }), 0);
    // A cached plan builds its table on first sight of a size.
    let t = Tuning::preset(1);
    let a = limbs(3 << 8, 1);
    let mut out = vec![0u64; 3 << 9];
    let p = Product::new(a.len(), a.len(), &t).unwrap();
    let mut scr = vec![0u64; p.scratch_len()];
    let made = allocations(|| {
        p.sqr(&a, &mut out, &mut scr).unwrap();
    });
    assert!(made > 0);
}

#[test]
fn products_on_lent_tables_take_no_heap() {
    let t = Tuning::preset(1);
    for (la, lb) in SHAPES {
        let (a, b) = (limbs(la, 3), limbs(lb, 5));
        let cached = Product::new(la, lb, &t).unwrap();
        let cached_sq = Product::new(la, la, &t).unwrap();
        let mut scratch = vec![DIRTY; cached.scratch_len().max(cached_sq.scratch_len())];
        let (mut want, mut want_sq) = (vec![DIRTY; la + lb], vec![DIRTY; 2 * la]);
        cached.mul(&a, &b, &mut want, &mut scratch).unwrap();
        cached_sq.sqr(&a, &mut want_sq, &mut scratch).unwrap();
        let want_top = want_sq.pop().unwrap();

        let mut tables = vec![DIRTY; Product::table_len(la, lb, &t).unwrap().max(Product::table_len(la, la, &t).unwrap())];
        let (mut got, mut got_sq, mut got_top) = (vec![DIRTY; la + lb], vec![DIRTY; 2 * la - 1], DIRTY);
        let made = allocations(|| {
            let prod = Product::new_in(la, lb, &mut tables, &t).unwrap();
            prod.mul(&a, &b, &mut got, &mut scratch).unwrap();
            let sq = Product::new_in(la, la, &mut tables, &t).unwrap();
            got_top = sq.sqr(&a, &mut got_sq, &mut scratch).unwrap();
        });
        assert_eq!(made, 0, "Product {la}x{lb} on lent tables allocated");
        assert_eq!(got, want);
        assert_eq!((got_sq, got_top), (want_sq, want_top));
    }

    // Probabilistic verification on a lent plan (worst-digit operands past the formal bound)
    // allocates nothing either — both with the default PRNG and with caller-supplied RNG.
    let n = 8192;
    let worst = vec![0x7FFF_7FFF_7FFF_7FFFu64; n];
    let mut tables = vec![DIRTY; Product::table_len(n, n, &t).unwrap()];
    let prod = Product::new_in(n, n, &mut tables, &t).unwrap().with_verification(Verification::Bits120);
    let mut scratch = vec![DIRTY; prod.scratch_len()];
    let (mut out1, mut out2) = (vec![DIRTY; 2 * n], vec![DIRTY; 2 * n]);
    // Warm OnceLock process seed? No — even the very first `default_rng` init must not allocate!
    let made = allocations(|| {
        prod.sqr(&worst, &mut out1, &mut scratch).unwrap();
        let mut s = 0x1234_5678_9abc_def0u64;
        prod.mul_with_rng(&worst, &worst, &mut out2, &mut scratch, || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z ^ (z >> 31)
        })
        .unwrap();
    });
    assert_eq!(made, 0, "probabilistic verification on lent tables allocated");
    assert_eq!(out1, out2);
}

#[test]
fn convolutions_on_lent_tables_take_no_heap() {
    let t = Tuning::preset(1);
    for (la, lb) in SHAPES {
        let (x, y) = (cvec(la, 7), cvec(lb, 11));
        let cyc = Convolution::cyclic_len(la.max(lb)).unwrap();
        for shape in [Shape::Linear { a: la, b: la }, Shape::Cyclic { n: cyc }] {
            let y = if matches!(shape, Shape::Linear { .. }) { cvec(la, 11) } else { y.clone() };
            let cached = Convolution::new(shape, &t).unwrap();
            let (mut want_m, mut want_s) = (vec![Complex::ZERO; cached.len()], vec![Complex::ZERO; cached.len()]);
            let (mut got_m, mut got_s) = (vec![Complex::ZERO; cached.len()], vec![Complex::ZERO; cached.len()]);
            let mut scratch = vec![Complex::ZERO; cached.scratch_len()];
            cached.mul(&x, &y, &mut want_m, &mut scratch);
            cached.sqr(&x, &mut want_s, &mut scratch);

            let mut tables = vec![Complex::ZERO; Convolution::table_len(shape).unwrap()];
            let made = allocations(|| {
                let lent = Convolution::new_in(shape, &mut tables, &t).unwrap();
                lent.mul(&x, &y, &mut got_m, &mut scratch);
                lent.sqr(&x, &mut got_s, &mut scratch);
            });
            assert_eq!(made, 0, "Convolution {shape:?} on lent tables allocated");
            assert_eq!(got_m, want_m);
            assert_eq!(got_s, want_s);
        }
    }
}

#[test]
fn spectra_on_lent_tables_take_no_heap() {
    let t = Tuning::preset(1);
    for (la, lb) in SHAPES {
        let (x, y) = (cvec(la, 13), cvec(lb, 17));
        let len = (la + lb + 3).max(2 * la);
        let shape = Shape::Span { len };
        let cached = SpectrumPlan::new(shape, &t).unwrap();
        let w = cached.spectrum_len();
        let mut store = vec![Complex::ZERO; 3 * w];

        let run = |plan: &SpectrumPlan, store: &mut [Complex], out1: &mut [Complex], out2: &mut [Complex]| {
            let (s0, rest) = store.split_at_mut(plan.spectrum_len());
            let (s1, s2) = rest.split_at_mut(plan.spectrum_len());
            let (fx, fy) = (plan.forward(&x, s0), plan.forward(&y, s1));
            let mut sum = plan.zeroed(&mut *s2);
            sum.mul_add(&fx, &fy);
            sum.mul_add_shifted(&fx, &fy, 3, 2.0, Sign::Minus);
            sum.add_shifted(&fx, 1, 0.5, Sign::Plus);
            plan.invert(sum, out1);
            let mut sq = plan.forward(&x, &mut *s2);
            sq.square();
            plan.invert_band(sq, 1.min(len - 1), out2);
        };

        let band = len - 1.min(len - 1);
        let (mut w1, mut w2) = (vec![Complex::ZERO; len], vec![Complex::ZERO; band]);
        let (mut g1, mut g2) = (vec![Complex::ZERO; len], vec![Complex::ZERO; band]);
        run(&cached, &mut store, &mut w1, &mut w2);

        let mut tables = vec![Complex::ZERO; SpectrumPlan::table_len(shape).unwrap()];
        let made = allocations(|| {
            let lent = SpectrumPlan::new_in(shape, &mut tables, &t).unwrap();
            run(&lent, &mut store, &mut g1, &mut g2);
        });
        assert_eq!(made, 0, "SpectrumPlan {len} on lent tables allocated");
        assert_eq!(g1, w1);
        assert_eq!(g2, w2);
    }

    // Exact integer spectrum inversion + cyclic plan on lent tables also allocate nothing.
    let cyc_n = SpectrumPlan::cyclic_len(128).unwrap();
    let cyc_shape = Shape::Cyclic { n: cyc_n };
    let mut cyc_tables = vec![Complex::ZERO; SpectrumPlan::table_len(cyc_shape).unwrap()];
    let mut cyc_store = vec![Complex::ZERO; 3 * (cyc_n + 4)];
    let xi: Vec<i64> = (0..64).map(|i| (i as i64 * 17) - 500).collect();
    let mut out_i64 = vec![0i64; cyc_n];
    let made = allocations(|| {
        let plan = SpectrumPlan::new_in(cyc_shape, &mut cyc_tables, &t).unwrap();
        let w = plan.spectrum_len();
        let (s0, rest) = cyc_store.split_at_mut(w);
        let (s1, _) = rest.split_at_mut(w);
        let sx = plan.forward_i64(&xi, s0);
        let mut acc = plan.zeroed(s1);
        acc.sqr_add_shifted(&sx, 5, 3.0, Sign::Plus);
        acc.add_shifted(&sx, 2, 1.0, Sign::Minus);
        plan.invert_i64(acc, &mut out_i64).unwrap();
    });
    assert_eq!(made, 0, "exact cyclic SpectrumPlan on lent tables allocated");
}

#[repr(C)]
struct Words<T: Copy, const N: usize, const K: usize, const E: usize> {
    rows: [[T; N]; K],
    extra: [T; E],
}

impl<T: Copy, const N: usize, const K: usize, const E: usize> Words<T, N, K, E> {
    const fn new(fill: T) -> Self {
        Words { rows: [[fill; N]; K], extra: [fill; E] }
    }

    fn slice(&mut self) -> &mut [T] {
        // SAFETY: `#[repr(C)]` over homogeneous `T` with no padding.
        unsafe { std::slice::from_raw_parts_mut((self as *mut Self).cast::<T>(), K * N + E) }
    }
}

fn on_the_stack<const N: usize>() {
    let t = Tuning::preset(1);
    let (a, b): ([u64; N], [u64; N]) = (limbs(N, 19).try_into().unwrap(), limbs(N, 23).try_into().unwrap());
    let cached = Product::new(N, N, &t).unwrap();
    let mut want = vec![0u64; 2 * N];
    cached.mul(&a, &b, &mut want, &mut vec![0u64; cached.scratch_len()]).unwrap();

    let mut p_tw = Words::<u64, N, { Product::TABLE_SLOPE }, { Product::TABLE_EXTRA }>::new(DIRTY);
    let mut p_scr = Words::<u64, N, { Product::SCRATCH_SLOPE }, { Product::SCRATCH_EXTRA }>::new(DIRTY);
    let mut p_out = [[DIRTY; N]; 2];
    let made = allocations(|| {
        let prod = Product::new_in(N, N, p_tw.slice(), &t).unwrap();
        prod.mul(&a, &b, p_out.as_flattened_mut(), p_scr.slice()).unwrap();
    });
    assert_eq!(made, 0, "stack Product<{N}> allocated");
    assert_eq!(p_out.as_flattened(), want);

    let (cx, cy): ([Complex; N], [Complex; N]) = (cvec(N, 29).try_into().unwrap(), cvec(N, 31).try_into().unwrap());
    let mut c_tw = Words::<Complex, N, { Convolution::TABLE_SLOPE }, { Convolution::TABLE_EXTRA }>::new(Complex::ZERO);
    let mut c_scr = Words::<Complex, N, { Convolution::SCRATCH_SLOPE }, { Convolution::SCRATCH_EXTRA }>::new(Complex::ZERO);
    let mut c_out = [[Complex::ZERO; N]; 2];
    let made = allocations(|| {
        let conv = Convolution::new_in(Shape::Linear { a: N, b: N }, c_tw.slice(), &t).unwrap();
        let len = conv.len();
        conv.mul(&cx, &cy, &mut c_out.as_flattened_mut()[..len], c_scr.slice());
    });
    assert_eq!(made, 0, "stack Convolution<{N}> allocated");

    let mut s_tw = Words::<Complex, N, { SpectrumPlan::TABLE_SLOPE }, { SpectrumPlan::TABLE_EXTRA }>::new(Complex::ZERO);
    let mut sx = Words::<Complex, N, { SpectrumPlan::SPECTRUM_SLOPE }, { SpectrumPlan::SPECTRUM_EXTRA }>::new(Complex::ZERO);
    let mut sy = Words::<Complex, N, { SpectrumPlan::SPECTRUM_SLOPE }, { SpectrumPlan::SPECTRUM_EXTRA }>::new(Complex::ZERO);
    let mut s_out = [[Complex::ZERO; N]; 2];
    let made = allocations(|| {
        let plan = SpectrumPlan::new_in(Shape::Span { len: 2 * N }, s_tw.slice(), &t).unwrap();
        let fy = plan.forward(&cy, sy.slice());
        let mut prod = plan.forward(&cx, sx.slice());
        prod.mul_assign(&fy);
        plan.invert(prod, s_out.as_flattened_mut());
    });
    assert_eq!(made, 0, "stack SpectrumPlan<{N}> allocated");
    let diff = c_out
        .as_flattened()
        .iter()
        .zip(s_out.as_flattened())
        .take(2 * N - 1)
        .map(|(x, y)| ((x.re - y.re).powi(2) + (x.im - y.im).powi(2)).sqrt())
        .fold(0.0f64, f64::max);
    let norm = s_out
        .as_flattened()
        .iter()
        .take(2 * N - 1)
        .map(|x| (x.re * x.re + x.im * x.im).sqrt())
        .fold(1.0f64, f64::max);
    assert!(diff / norm < 1e-13, "stack Convolution<{N}> vs SpectrumPlan<{N}> rel diff {}", diff / norm);
}

#[test]
fn plans_sized_by_their_constants_run_on_the_stack() {
    on_the_stack::<1>();
    on_the_stack::<7>();
    on_the_stack::<64>();
    on_the_stack::<512>();
}
