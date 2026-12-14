//! Multithreading correctness, bit-identity, nested rayon composition, and warm-pool zero-heap
//! allocation tests.
#![cfg(all(feature = "rayon", not(target_arch = "wasm32")))]

use bigbits_fft::dev::{
    dyn_fft_table, fft, transform, verify_product_raw, verify_product_raw_tuned, FftBackward,
    FftForward, FFT_ODD_PARTS,
};
use bigbits_fft::{
    limb, Complex, Convolution, FftError, Product, Shape, Sign, SpectrumPlan, Tuning, Verification,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

struct PoolCounting;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

static POOL_ALLOCS: AtomicUsize = AtomicUsize::new(0);
// Held in read mode by all normal tests so they run concurrently; held in write mode by the
// warm-pool zero-heap test so only its own rayon work executes while `COUNTING_ACTIVE` is on.
static RAYON_LOCK: RwLock<()> = RwLock::new(());

fn record_alloc() {
    let _ = COUNTING_ACTIVE.try_with(|active| {
        if active.get() {
            POOL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
    });
}

unsafe impl GlobalAlloc for PoolCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: PoolCounting = PoolCounting;

const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;
const BAL_PROP: u64 = 0x7FFF_7FFF_7FFF_7FFF;
const THREAD_COUNTS: &[usize] = &[1, 2, 3, 4, 5, 7, 8, 12];

fn aggressive(threads: usize) -> Tuning {
    if threads <= 1 {
        return Tuning::preset(1);
    }
    Tuning::preset(threads)
        .with_par_pair_from(Some(64))
        .with_par_fft_from(Some(256))
        .with_par_fft_grain(256)
        .with_par_chunk_from(Some(64))
        .with_par_linear_from(Some(64))
}

fn make_limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            s ^ (s >> 29)
        })
        .collect()
}

fn make_complex(len: usize, seed: u64) -> Vec<Complex> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            let re = ((s >> 40) as i32 as f64) * 1e-4;
            let im = (((s >> 16) & 0xFF_FFFF) as i32 as f64) * 1e-4;
            Complex::new(re, im)
        })
        .collect()
}

fn assert_complex_bit_eq(got: &[Complex], want: &[Complex], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            (g.re.to_bits(), g.im.to_bits()),
            (w.re.to_bits(), w.im.to_bits()),
            "{ctx}: bit mismatch at index {i}: got {g:?}, want {w:?}"
        );
    }
}

fn det_rng(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        s = s.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        s ^ (s >> 31)
    }
}

#[test]
fn tuning_preset_invariants() {
    assert_eq!(Tuning::preset(0), Tuning::preset(1));
    assert_eq!(Tuning::default(), Tuning::preset(1));
    assert_eq!(Tuning::preset(1).par_pair_from(), None);
    assert_eq!(Tuning::preset(1).par_fft_from(), None);
    assert_eq!(Tuning::preset(1).par_chunk_from(), None);
    assert_eq!(Tuning::preset(1).par_linear_from(), None);

    let t4 = Tuning::preset(4);
    assert!(t4.par_pair_from().is_some());
    assert!(t4.par_fft_from().is_some());
    assert!(t4.par_chunk_from().is_some());
    assert!(t4.par_linear_from().is_some());
    assert_eq!(t4.with_par_fft_grain(1).par_fft_grain(), 256);

    for &name in &[
        "par_pair_from",
        "par_fft_from",
        "par_fft_grain",
        "par_chunk_from",
        "par_linear_from",
    ] {
        assert!(Tuning::NAMES.contains(&name), "missing Tuning::NAMES entry {name}");
        let mod_t = t4.with_named(name, Some(2048)).unwrap();
        assert_eq!(mod_t.named(name), Some(Some(2048)));
    }
    assert!(t4.with_named("par_fft_from", None).unwrap().par_fft_from().is_none());
    assert!(t4.with_named("par_fft_grain", None).is_none());
    assert!(t4.with_named("threads", Some(4)).is_none());
}

#[test]
fn fft_bit_identical_across_threads() {
    let _guard = RAYON_LOCK.read().unwrap();
    // Cover all 10 odd parts, both even and odd log2 powers, TopPass8, Pass9, Pass4, SingleLayer.
    let mut sizes: Vec<usize> = vec![
        256, 512, 1024, 2048, 4096, 8192, 16_384, 32_768,
        3 * 256, 3 * 512, 3 * 1024, 3 * 2048, 3 * 4096,
        9 * 128, 9 * 256, 9 * 512, 9 * 1024,
    ];
    for &odd in &FFT_ODD_PARTS {
        sizes.push(odd * 256);
        sizes.push(odd * 512);
    }
    sizes.sort_unstable();
    sizes.dedup();

    let t1 = Tuning::preset(1);
    for &n in &sizes {
        let tw = dyn_fft_table(n);
        let input = make_complex(n, n as u64 + 17);

        let mut want_tfwd = input.clone();
        transform::<FftForward>(&mut want_tfwd, &tw, &t1);
        let mut want_tbwd = want_tfwd.clone();
        transform::<FftBackward>(&mut want_tbwd, &tw, &t1);

        let mut want_ffwd = input.clone();
        fft::<FftForward>(&mut want_ffwd, &tw, &t1);
        let mut want_fbwd = want_ffwd.clone();
        fft::<FftBackward>(&mut want_fbwd, &tw, &t1);

        for &threads in THREAD_COUNTS {
            for tp in [Tuning::preset(threads), aggressive(threads)] {
                let mut got = input.clone();
                transform::<FftForward>(&mut got, &tw, &tp);
                assert_complex_bit_eq(&got, &want_tfwd, &format!("transform fwd n={n} t={threads}"));
                transform::<FftBackward>(&mut got, &tw, &tp);
                assert_complex_bit_eq(&got, &want_tbwd, &format!("transform bwd n={n} t={threads}"));

                let mut got_f = input.clone();
                fft::<FftForward>(&mut got_f, &tw, &tp);
                assert_complex_bit_eq(&got_f, &want_ffwd, &format!("fft fwd n={n} t={threads}"));
                fft::<FftBackward>(&mut got_f, &tw, &tp);
                assert_complex_bit_eq(&got_f, &want_fbwd, &format!("fft bwd n={n} t={threads}"));
            }
        }
    }
}

#[test]
fn product_bit_identical_and_adversarial() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);

    // 1. Standard random operands across shapes (including odd sizes and both cached and lent plans).
    for &(la, lb) in &[(64usize, 64usize), (257, 259), (512, 512), (1024, 1024), (1536, 1536), (2048, 2048), (4096, 4096)] {
        let a = make_limbs(la, 101 + la as u64);
        let b = make_limbs(lb, 202 + lb as u64);
        let p1 = Product::new(la, lb, &t1).unwrap();
        let sq1 = Product::new(la, la, &t1).unwrap();
        let mut scr1 = vec![DIRTY; p1.scratch_len().max(sq1.scratch_len())];
        let mut want_mul = vec![DIRTY; la + lb];
        let mut want_sqr = vec![DIRTY; 2 * la];
        p1.mul(&a, &b, &mut want_mul, &mut scr1).unwrap();
        sq1.sqr(&a, &mut want_sqr, &mut scr1).unwrap();

        for &threads in THREAD_COUNTS {
            let tp = aggressive(threads);
            let pp = Product::new(la, lb, &tp).unwrap();
            let sqp = Product::new(la, la, &tp).unwrap();
            let mut scr = vec![DIRTY; pp.scratch_len().max(sqp.scratch_len())];
            let mut got_mul = vec![DIRTY; la + lb];
            let mut got_sqr = vec![DIRTY; 2 * la];
            pp.mul(&a, &b, &mut got_mul, &mut scr).unwrap();
            sqp.sqr(&a, &mut got_sqr, &mut scr).unwrap();
            assert_eq!(got_mul, want_mul, "Product::mul {la}x{lb} t={threads}");
            assert_eq!(got_sqr, want_sqr, "Product::sqr {la} t={threads}");

            // Lent tables check on representative thread count.
            if threads == 5 {
                let mut tables = vec![DIRTY; Product::table_len(la, lb, &tp).unwrap()];
                let lent = Product::new_in(la, lb, &mut tables, &tp).unwrap();
                let mut got_lent = vec![DIRTY; la + lb - 1];
                let top = lent.mul(&a, &b, &mut got_lent, &mut scr).unwrap();
                assert_eq!(&got_lent[..], &want_mul[..la + lb - 1]);
                assert_eq!(top, want_mul[la + lb - 1]);
            }
        }
    }

    // 2. Adversarial limb patterns exercising balanced-digit carry lookback (`BAL_PROP`) and
    //    parallel two-pass signed seam carry ripples (`scale_limbs_par`).
    let n = 1024;
    let mut bal_with_low_trigger = vec![BAL_PROP; n];
    bal_with_low_trigger[0] = 0x8000_0000_0000_0000;
    let mut bal_with_mid_trigger = vec![BAL_PROP; n];
    bal_with_mid_trigger[n / 2 - 1] = u64::MAX;
    bal_with_mid_trigger[n / 2] = BAL_PROP;
    let alternating: Vec<u64> = (0..n).map(|i| if i % 2 == 0 { u64::MAX } else { 0 }).collect();

    let patterns: &[(&str, Vec<u64>, Vec<u64>)] = &[
        ("all_max", vec![u64::MAX; n], vec![u64::MAX; n]),
        ("all_zero", vec![0; n], vec![u64::MAX; n]),
        ("all_bal_prop", vec![BAL_PROP; n], vec![BAL_PROP; n]),
        ("bal_low_trigger", bal_with_low_trigger.clone(), vec![BAL_PROP; n]),
        ("bal_mid_trigger", bal_with_mid_trigger, bal_with_low_trigger),
        ("alternating", alternating.clone(), vec![u64::MAX; n]),
    ];
    let p1 = Product::new(n, n, &t1).unwrap();
    let mut scr1 = vec![DIRTY; p1.scratch_len()];
    for (name, a, b) in patterns {
        let mut want = vec![DIRTY; 2 * n];
        p1.mul(a, b, &mut want, &mut scr1).unwrap();
        for &threads in &[2usize, 3, 5, 7, 12] {
            let tp = aggressive(threads);
            let pp = Product::new(n, n, &tp).unwrap();
            let mut scr = vec![DIRTY; pp.scratch_len()];
            let mut got = vec![DIRTY; 2 * n];
            pp.mul(a, b, &mut got, &mut scr).unwrap();
            assert_eq!(got, want, "adversarial pattern {name} t={threads}");
        }
    }

    // 3. Probabilistic verification (`Bits40`..`Bits200`), deterministic RNG, and fault injection.
    let vn = 2048;
    let va = make_limbs(vn, 77);
    let vb = make_limbs(vn, 88);
    let vp1 = Product::new(vn, vn, &t1).unwrap();
    let mut vscr1 = vec![DIRTY; vp1.scratch_len()];
    let mut vwant = vec![DIRTY; 2 * vn];
    vp1.mul(&va, &vb, &mut vwant, &mut vscr1).unwrap();
    let (vlimbs, vtop) = (&vwant[..2 * vn - 1], vwant[2 * vn - 1]);

    for ver in [
        Verification::Bits40,
        Verification::Bits80,
        Verification::Bits120,
        Verification::Bits160,
        Verification::Bits200,
    ] {
        assert!(verify_product_raw(&va, Some(&vb), vlimbs, vtop, ver));
        for &threads in &[2usize, 3, 5, 8] {
            let tp = aggressive(threads);
            assert!(verify_product_raw_tuned(&va, Some(&vb), vlimbs, vtop, ver, &tp));

            // End-to-end mul_with_rng and sqr_with_rng.
            let pp = Product::new(vn, vn, &tp).unwrap().with_verification(ver);
            let mut scr = vec![DIRTY; pp.scratch_len()];
            let mut got = vec![DIRTY; 2 * vn];
            let mut rng = det_rng(999);
            pp.mul_with_rng(&va, &vb, &mut got, &mut scr, &mut rng).unwrap();
            assert_eq!(got, vwant, "verified mul {ver:?} t={threads}");

            let mut got_sq = vec![DIRTY; 2 * vn];
            let mut want_sq = vec![DIRTY; 2 * vn];
            vp1.sqr(&va, &mut want_sq, &mut vscr1).unwrap();
            pp.sqr_with_rng(&va, &mut got_sq, &mut scr, &mut rng).unwrap();
            assert_eq!(got_sq, want_sq, "verified sqr {ver:?} t={threads}");

            // Fault injection: flip 1 bit at start, middle, end, and top.
            for &pos in &[0usize, vn / 2, vn, 2 * vn - 2] {
                let mut bad = vlimbs.to_vec();
                bad[pos] ^= 1;
                assert!(
                    !verify_product_raw_tuned(&va, Some(&vb), &bad, vtop, ver, &tp),
                    "missed fault at limb {pos} for {ver:?} t={threads}"
                );
            }
            assert!(
                !verify_product_raw_tuned(&va, Some(&vb), vlimbs, vtop ^ 1, ver, &tp),
                "missed fault in top limb for {ver:?} t={threads}"
            );
        }
    }
}

#[test]
fn product_chunked_bit_identical_and_edge_cases() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);

    let shapes = [
        (64usize, 4096usize),
        (100, 10_000),
        (137, 9973),
        (256, 8192),
        (500, 10_000),
        (1000, 15_000),
        (1500, 20_000),
    ];

    for &(la, lb) in &shapes {
        let a = make_limbs(la, 300 + la as u64);
        let b = make_limbs(lb, 400 + lb as u64);
        let p1 = Product::new(la, lb, &t1).unwrap();
        let mut scr1 = vec![DIRTY; p1.scratch_len()];
        let mut want = vec![DIRTY; la + lb];
        p1.mul(&a, &b, &mut want, &mut scr1).unwrap();

        // Check both operand orders (la < lb and lb > la) and both full and (la+lb-1) out slices.
        for &threads in THREAD_COUNTS {
            for tp in [Tuning::preset(threads), aggressive(threads)] {
                let pp = Product::new(la, lb, &tp).unwrap();
                let slope_bound = Product::SCRATCH_SLOPE * (la + lb) + Product::SCRATCH_EXTRA;
                assert!(
                    pp.scratch_len() <= slope_bound,
                    "scratch_len {} exceeded compile-time bound {} for {la}x{lb} t={threads}",
                    pp.scratch_len(),
                    slope_bound
                );
                let mut scr = vec![DIRTY; pp.scratch_len()];
                let mut got = vec![DIRTY; la + lb];
                pp.mul(&a, &b, &mut got, &mut scr).unwrap();
                assert_eq!(got, want, "chunked {la}x{lb} t={threads}");

                // Swapped order + short output slice returning top limb.
                let pp_rev = Product::new(lb, la, &tp).unwrap();
                let mut scr_rev = vec![DIRTY; pp_rev.scratch_len()];
                let mut got_rev = vec![DIRTY; la + lb - 1];
                let top = pp_rev.mul(&b, &a, &mut got_rev, &mut scr_rev).unwrap();
                assert_eq!(&got_rev[..], &want[..la + lb - 1], "chunked rev {lb}x{la} t={threads}");
                assert_eq!(top, want[la + lb - 1], "chunked rev top {lb}x{la} t={threads}");
            }
        }
    }

    // Zero chunks in the middle/start/end + adversarial carry seams across chunk & band boundaries.
    let (la, lb) = (256usize, 12_288usize);
    let mut sparse_b = make_limbs(lb, 555);
    sparse_b[0..1024].fill(0);
    sparse_b[4096..6144].fill(0);
    sparse_b[10_240..lb].fill(0);
    let max_a = vec![u64::MAX; la];
    let max_b = vec![u64::MAX; lb];
    let bal_a = vec![BAL_PROP; la];
    let bal_b = vec![BAL_PROP; lb];

    let p1 = Product::new(la, lb, &t1).unwrap();
    let mut scr1 = vec![DIRTY; p1.scratch_len()];
    for (name, a, b) in [
        ("sparse_zeros", make_limbs(la, 554), sparse_b),
        ("all_max", max_a, max_b),
        ("all_bal", bal_a, bal_b),
    ] {
        let mut want = vec![DIRTY; la + lb];
        p1.mul(&a, &b, &mut want, &mut scr1).unwrap();
        for &threads in &[2usize, 3, 5, 7, 12] {
            let tp = aggressive(threads);
            let mut tables = vec![DIRTY; Product::table_len(la, lb, &tp).unwrap()];
            let lent = Product::new_in(la, lb, &mut tables, &tp).unwrap();
            let mut scr = vec![DIRTY; lent.scratch_len()];
            let mut got = vec![DIRTY; la + lb];
            lent.mul(&a, &b, &mut got, &mut scr).unwrap();
            assert_eq!(got, want, "chunked edge case {name} t={threads}");
        }
    }
}

#[test]
fn convolution_and_spectrum_bit_identical_and_nan() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);

    // 1. Convolution: Linear, Span, Cyclic; mul and sqr.
    let conv_shapes = [
        Shape::Linear { a: 500, b: 700 },
        Shape::Span { len: 1700 },
        Shape::Cyclic { n: 2048 },
        Shape::Cyclic { n: 3072 },
    ];
    for shape in conv_shapes {
        let (la, lb, lo) = match shape {
            Shape::Linear { a, b } => (a, b, a + b - 1),
            Shape::Span { len } => (800, 900, len),
            Shape::Cyclic { n } => (n, n, n),
        };
        let x = make_complex(la, 601);
        let y = make_complex(lb, 602);
        let c1 = Convolution::new(shape, &t1).unwrap();
        let mut scr1 = vec![Complex::ZERO; c1.scratch_len()];
        let mut want_mul = vec![Complex::ZERO; lo];
        c1.mul(&x, &y, &mut want_mul, &mut scr1);
        let mut want_sqr = if la == lb {
            let mut out = vec![Complex::ZERO; lo];
            c1.sqr(&x, &mut out, &mut scr1);
            Some(out)
        } else {
            None
        };

        for &threads in THREAD_COUNTS {
            let tp = aggressive(threads);
            let cp = Convolution::new(shape, &tp).unwrap();
            let mut scr = vec![Complex::ZERO; cp.scratch_len()];
            let mut got_mul = vec![Complex::ZERO; lo];
            cp.mul(&x, &y, &mut got_mul, &mut scr);
            assert_complex_bit_eq(&got_mul, &want_mul, &format!("conv mul {shape:?} t={threads}"));
            if let Some(ref mut wsq) = want_sqr {
                let mut got_sqr = vec![Complex::ZERO; lo];
                cp.sqr(&x, &mut got_sqr, &mut scr);
                assert_complex_bit_eq(&got_sqr, wsq, &format!("conv sqr {shape:?} t={threads}"));
            }
        }
    }

    // 2. SpectrumPlan: every forward/algebra/invert method across shapes.
    let spec_shapes = [
        Shape::Linear { a: 600, b: 600 },
        Shape::Span { len: 1200 },
        Shape::Cyclic { n: 2048 },
        Shape::Cyclic { n: 3072 },
    ];
    for shape in spec_shapes {
        let (la, lo) = match shape {
            Shape::Linear { a, b } => (a - 64, a + b - 1),
            Shape::Span { len } => (536, len),
            Shape::Cyclic { n } => (n, n),
        };
        let cx = make_complex(la, 701);
        let cy = make_complex(la, 702);
        let rx: Vec<f64> = cx.iter().map(|c| c.re).collect();
        let ry: Vec<f64> = cy.iter().map(|c| c.re).collect();
        let ix: Vec<i64> = (0..la).map(|i| ((i as i64 * 17) % 1000) - 500).collect();
        let iy: Vec<i64> = (0..la).map(|i| ((i as i64 * 31) % 1000) - 500).collect();

        let run_spec = |tuning: &Tuning| -> (Vec<Complex>, Vec<f64>, Vec<i64>, Vec<Complex>) {
            let plan = SpectrumPlan::new(shape, tuning).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut ba, mut bb) = (
                vec![Complex::ZERO; w],
                vec![Complex::ZERO; w],
                vec![Complex::ZERO; w],
                vec![Complex::ZERO; w],
            );

            // Complex pipeline: forward, neg, (conj for cyclic), scale, scale_complex, shift, add_shifted, mul_add_shifted, sqr_add_shifted, invert
            let mut sx = plan.forward(&cx, &mut bx);
            sx.neg();
            if matches!(shape, Shape::Cyclic { .. }) {
                sx.conj();
            }
            sx.scale(0.75);
            let mut sy = plan.forward(&cy, &mut by);
            sy.scale_complex(Complex::new(0.5, -0.25));
            sy.shift(13);
            let mut acc = plan.zeroed(&mut ba);
            acc.mul_add(&sx, &sy);
            acc.mul_add_shifted(&sx, &sy, 37, 0.5, Sign::Minus);
            acc.sqr_add_shifted(&sx, 19, 0.25, Sign::Plus);
            let mut aux = plan.zeroed(&mut bb);
            aux.mul_add(&sy, &sy);
            acc.add_shifted(&aux, 5, 0.5, Sign::Plus);
            let mut out_c = vec![Complex::ZERO; lo];
            plan.invert(acc, &mut out_c);

            // Real pipeline: forward_real, mul_assign, invert_real, and square
            let mut srx = plan.forward_real(&rx, &mut bx);
            let mut sry = plan.forward_real(&ry, &mut by);
            srx.mul_assign(&sry);
            let mut out_r = vec![0.0f64; lo];
            plan.invert_real(srx, &mut out_r);
            sry.square();
            let mut out_r2 = vec![0.0f64; lo];
            plan.invert_real(sry, &mut out_r2);
            for (a, b) in out_r.iter_mut().zip(out_r2.iter()) {
                *a += *b;
            }

            // Integer pipelines: forward_i64 -> invert_i64 and invert_exact
            let six = plan.forward_i64(&ix, &mut bx);
            let siy = plan.forward_i64(&iy, &mut by);
            let mut acc_i = plan.zeroed(&mut ba);
            acc_i.mul_add_shifted(&six, &siy, 11, 1.0, Sign::Plus);
            let mut out_i = vec![0i64; lo];
            plan.invert_i64(acc_i, &mut out_i).unwrap();

            let six2 = plan.forward_i64(&ix, &mut bx);
            let siy2 = plan.forward_i64(&iy, &mut by);
            let mut acc_e = plan.zeroed(&mut ba);
            acc_e.mul_add(&six2, &siy2);
            let mut out_e = vec![Complex::ZERO; lo];
            plan.invert_exact(acc_e, &mut out_e).unwrap();

            (out_c, out_r, out_i, out_e)
        };

        let (want_c, want_r, want_i, want_e) = run_spec(&t1);
        for &threads in THREAD_COUNTS {
            let tp = aggressive(threads);
            let (got_c, got_r, got_i, got_e) = run_spec(&tp);
            assert_complex_bit_eq(&got_c, &want_c, &format!("spec complex {shape:?} t={threads}"));
            let got_rb: Vec<u64> = got_r.iter().map(|v| v.to_bits()).collect();
            let want_rb: Vec<u64> = want_r.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_rb, want_rb, "spec real {shape:?} t={threads}");
            assert_eq!(got_i, want_i, "spec i64 {shape:?} t={threads}");
            assert_complex_bit_eq(&got_e, &want_e, &format!("spec exact {shape:?} t={threads}"));
        }
    }

    // 3. Deterministic NaN / Inf poisoning detection across parallel chunks.
    let n = 2048;
    let plan = SpectrumPlan::new(Shape::Cyclic { n }, &aggressive(6)).unwrap();
    let w = plan.spectrum_len();
    let (mut bx, mut by, mut ba) = (
        vec![Complex::ZERO; w],
        vec![Complex::ZERO; w],
        vec![Complex::ZERO; w],
    );
    let base_r = vec![1.0f64; n];
    let mut out_i = vec![0i64; n];
    for &poison in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for &pos in &[0usize, n / 3, n / 2, n - 1] {
            let mut bad = base_r.clone();
            bad[pos] = poison;
            let sx = plan.forward_real(&bad, &mut bx);
            let sy = plan.forward_real(&base_r, &mut by);
            let mut acc = plan.zeroed(&mut ba);
            acc.mul_add(&sx, &sy);
            let err = plan.invert_i64(acc, &mut out_i).unwrap_err();
            assert!(
                matches!(err, FftError::UnprovenSpectrum { .. }),
                "expected UnprovenSpectrum for poison {poison} at {pos}, got {err:?}"
            );
        }
    }
}

#[test]
fn limb_spectrum_bit_identical_across_threads() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);

    for &n in &[512usize, 1024, 2048] {
        let x = make_limbs(n, 801 + n as u64);
        let y = make_limbs(n, 802 + n as u64);
        let z = vec![BAL_PROP; n];
        let weight = 4 * limb::SpectrumPlan::term_weight(n, n);

        // Linear limb::SpectrumPlan
        type LimbCols = [Vec<u64>; 3];
        let run_linear = |tuning: &Tuning| -> (Vec<u64>, i64, LimbCols, LimbCols) {
            let plan = limb::SpectrumPlan::new(2 * n + 64, weight, tuning).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut bz, mut ba) =
                (vec![DIRTY; w], vec![DIRTY; w], vec![DIRTY; w], vec![DIRTY; w]);
            let sx = plan.forward(&x, &mut bx);
            let sy = plan.forward(&y, &mut by);
            let sz = plan.forward(&z, &mut bz);

            // mul_add + mul_add_shifted + mul_add_terms + invert_carried
            let mut acc = plan.zeroed(&mut ba);
            acc.mul_add(&sx, &sy);
            acc.mul_add_shifted(&sx, &sz, 32, Sign::Plus);
            acc.mul_add_terms(&[(&sy, &sz, 16, Sign::Plus)]);
            let mut out_carried = vec![DIRTY; 2 * n + 64];
            let top = plan.invert_carried(acc, 0, &mut out_carried).unwrap();

            // mul_assign + invert_band
            let mut sx2 = plan.forward(&x, &mut bx);
            sx2.mul_assign(&sy);
            let (mut blo, mut bmid, mut bhi) = (vec![DIRTY; n], vec![DIRTY; n], vec![DIRTY; n]);
            plan.invert_band(sx2, n / 2, &mut blo, &mut bmid, &mut bhi).unwrap();

            // square + invert
            let mut sy2 = plan.forward(&y, &mut by);
            sy2.square();
            let (mut ilo, mut imid, mut ihi) =
                (vec![DIRTY; 2 * n], vec![DIRTY; 2 * n], vec![DIRTY; 2 * n]);
            plan.invert(sy2, &mut ilo, &mut imid, &mut ihi).unwrap();

            (out_carried, top, [blo, bmid, bhi], [ilo, imid, ihi])
        };

        let want = run_linear(&t1);
        for &threads in THREAD_COUNTS {
            let tp = aggressive(threads);
            let got = run_linear(&tp);
            assert_eq!(got, want, "limb linear n={n} t={threads}");
        }

        // Cyclic limb::SpectrumPlan
        let run_cyclic = |tuning: &Tuning| -> Vec<u64> {
            let plan = limb::SpectrumPlan::cyclic(n, weight, tuning).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut ba) = (vec![DIRTY; w], vec![DIRTY; w], vec![DIRTY; w]);
            let sx = plan.forward(&x, &mut bx);
            let sy = plan.forward(&y, &mut by);
            let mut acc = plan.zeroed(&mut ba);
            acc.mul_add_shifted(&sx, &sy, 17, Sign::Plus);
            let mut out = vec![DIRTY; n];
            plan.invert_carried(acc, 0, &mut out).unwrap();
            out
        };
        let want_cyc = run_cyclic(&t1);
        for &threads in &[2usize, 3, 5, 8] {
            let got_cyc = run_cyclic(&aggressive(threads));
            assert_eq!(got_cyc, want_cyc, "limb cyclic n={n} t={threads}");
        }
    }
}

#[test]
fn nested_rayon_composition_no_deadlock() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);
    let tp = aggressive(4);

    let a = make_limbs(1024, 901);
    let b = make_limbs(1024, 902);
    let s = make_limbs(128, 903);
    let l = make_limbs(8192, 904);
    let cx = make_complex(1024, 905);
    let cy = make_complex(1024, 906);

    // Reference single-threaded results.
    let mut want_mul = vec![0u64; 2048];
    {
        let p = Product::new(1024, 1024, &t1).unwrap();
        let mut scr = vec![0u64; p.scratch_len()];
        p.mul(&a, &b, &mut want_mul, &mut scr).unwrap();
    }
    let mut want_chunk = vec![0u64; 128 + 8192];
    {
        let p = Product::new(128, 8192, &t1).unwrap();
        let mut scr = vec![0u64; p.scratch_len()];
        p.mul(&s, &l, &mut want_chunk, &mut scr).unwrap();
    }
    let mut want_conv = vec![Complex::ZERO; 1024];
    {
        let c = Convolution::new(Shape::Cyclic { n: 1024 }, &t1).unwrap();
        let mut scr = vec![Complex::ZERO; c.scratch_len()];
        c.mul(&cx, &cy, &mut want_conv, &mut scr);
    }

    // Run 4 nested parallel tasks simultaneously via `rayon::scope` + nested `rayon::join`.
    let mut got_mul = vec![0u64; 2048];
    let mut got_chunk = vec![0u64; 128 + 8192];
    let mut got_conv1 = vec![Complex::ZERO; 1024];
    let mut got_conv2 = vec![Complex::ZERO; 1024];

    rayon::scope(|scope| {
        scope.spawn(|_| {
            let p = Product::new(1024, 1024, &tp).unwrap();
            let mut scr = vec![0u64; p.scratch_len()];
            p.mul(&a, &b, &mut got_mul, &mut scr).unwrap();
        });
        scope.spawn(|_| {
            let p = Product::new(128, 8192, &tp).unwrap();
            let mut scr = vec![0u64; p.scratch_len()];
            p.mul(&s, &l, &mut got_chunk, &mut scr).unwrap();
        });
        scope.spawn(|_| {
            rayon::join(
                || {
                    let c = Convolution::new(Shape::Cyclic { n: 1024 }, &tp).unwrap();
                    let mut scr = vec![Complex::ZERO; c.scratch_len()];
                    c.mul(&cx, &cy, &mut got_conv1, &mut scr);
                },
                || {
                    let plan = SpectrumPlan::new(Shape::Cyclic { n: 1024 }, &tp).unwrap();
                    let w = plan.spectrum_len();
                    let (mut bx, mut by, mut ba) = (
                        vec![Complex::ZERO; w],
                        vec![Complex::ZERO; w],
                        vec![Complex::ZERO; w],
                    );
                    let sx = plan.forward(&cx, &mut bx);
                    let sy = plan.forward(&cy, &mut by);
                    let mut acc = plan.zeroed(&mut ba);
                    acc.mul_add(&sx, &sy);
                    plan.invert(acc, &mut got_conv2);
                },
            );
        });
    });

    assert_eq!(got_mul, want_mul);
    assert_eq!(got_chunk, want_chunk);
    assert_complex_bit_eq(&got_conv1, &want_conv, "nested conv1");
    assert_complex_bit_eq(&got_conv2, &want_conv, "nested conv2");
}

#[test]
fn warm_pool_lent_plan_takes_no_heap() {
    let _guard = RAYON_LOCK.write().unwrap();
    let tp = aggressive(4);

    // Prepare all caller-lent buffers before turning on allocation counting.
    let (n, la, lb) = (1024usize, 128usize, 4096usize);
    let a = make_limbs(n, 1001);
    let b = make_limbs(n, 1002);
    let sa = make_limbs(la, 1003);
    let sb = make_limbs(lb, 1004);
    let cx = make_complex(1024, 1005);
    let cy = make_complex(1024, 1006);

    let mut prod_tables = vec![
        DIRTY;
        Product::table_len(n, n, &tp)
            .unwrap()
            .max(Product::table_len(la, lb, &tp).unwrap())
    ];
    let prod_scr_len = {
        let p1 = Product::new_in(n, n, &mut prod_tables, &tp).unwrap();
        let s1 = p1.scratch_len();
        let p2 = Product::new_in(la, lb, &mut prod_tables, &tp).unwrap();
        s1.max(p2.scratch_len())
    };
    let mut prod_scr = vec![DIRTY; prod_scr_len];
    let mut prod_out = vec![DIRTY; 2 * n];
    let mut chunk_out = vec![DIRTY; la + lb];

    let conv_shape = Shape::Cyclic { n: 1024 };
    let mut conv_tables = vec![Complex::ZERO; Convolution::table_len(conv_shape).unwrap()];
    let conv_scr_len = Convolution::new_in(conv_shape, &mut conv_tables, &tp).unwrap().scratch_len();
    let mut conv_scr = vec![Complex::ZERO; conv_scr_len];
    let mut conv_out = vec![Complex::ZERO; 1024];

    let mut spec_tables = vec![Complex::ZERO; SpectrumPlan::table_len(conv_shape).unwrap()];
    let spec_w = SpectrumPlan::new_in(conv_shape, &mut spec_tables, &tp).unwrap().spectrum_len();
    let (mut sbx, mut sby, mut sba) = (
        vec![Complex::ZERO; spec_w],
        vec![Complex::ZERO; spec_w],
        vec![Complex::ZERO; spec_w],
    );
    let mut spec_out = vec![Complex::ZERO; 1024];

    let lweight = limb::SpectrumPlan::term_weight(n, n);
    let mut limb_tables = vec![DIRTY; limb::SpectrumPlan::table_len(2 * n, lweight).unwrap()];
    let limb_w = limb::SpectrumPlan::new_in(2 * n, lweight, &mut limb_tables, &tp)
        .unwrap()
        .spectrum_len();
    let (mut lbx, mut lby, mut lba) = (vec![DIRTY; limb_w], vec![DIRTY; limb_w], vec![DIRTY; limb_w]);
    let mut limb_out = vec![DIRTY; 2 * n];

    // Warm up the rayon global thread pool, every worker's deque, and the verifier's `OnceLock` seed.
    for _ in 0..4 {
        let p = Product::new_in(n, n, &mut prod_tables, &tp).unwrap();
        p.mul(&a, &b, &mut prod_out, &mut prod_scr).unwrap();
        assert!(verify_product_raw_tuned(
            &a,
            Some(&b),
            &prod_out[..2 * n - 1],
            prod_out[2 * n - 1],
            Verification::Bits120,
            &tp,
        ));
        let pc = Product::new_in(la, lb, &mut prod_tables, &tp).unwrap();
        pc.mul(&sa, &sb, &mut chunk_out, &mut prod_scr).unwrap();
    }

    // Enable allocation counting ONLY on the calling thread and every rayon pool worker.
    // Run inside a rayon worker so rayon's external `crossbeam_deque::Injector` segmented queue
    // (which allocates one block every 31 external injections) is bypassed, isolating our crate's
    // own parallel execution paths across every worker thread.
    POOL_ALLOCS.store(0, Ordering::SeqCst);
    rayon::broadcast(|_| COUNTING_ACTIVE.with(|f| f.set(true)));
    COUNTING_ACTIVE.with(|f| f.set(true));

    // Execute every lent-table parallel operation, checking allocation counts per stage.
    let (step_allocs, ()) = rayon::join(
        || {
            let p = Product::new_in(n, n, &mut prod_tables, &tp)
                .unwrap()
                .with_verification(Verification::Bits120);
            let mut rng = det_rng(42);
            let a0 = POOL_ALLOCS.load(Ordering::SeqCst);
            p.mul_with_rng(&a, &b, &mut prod_out, &mut prod_scr, &mut rng).unwrap();
            let a1 = POOL_ALLOCS.load(Ordering::SeqCst);
            p.sqr_with_rng(&a, &mut prod_out, &mut prod_scr, &mut rng).unwrap();
            let a2 = POOL_ALLOCS.load(Ordering::SeqCst);

            let pc = Product::new_in(la, lb, &mut prod_tables, &tp).unwrap();
            pc.mul(&sa, &sb, &mut chunk_out, &mut prod_scr).unwrap();
            let a3 = POOL_ALLOCS.load(Ordering::SeqCst);

            let c = Convolution::new_in(conv_shape, &mut conv_tables, &tp).unwrap();
            c.mul(&cx, &cy, &mut conv_out, &mut conv_scr);
            let a4 = POOL_ALLOCS.load(Ordering::SeqCst);

            let sp = SpectrumPlan::new_in(conv_shape, &mut spec_tables, &tp).unwrap();
            let sx = sp.forward(&cx, &mut sbx);
            let sy = sp.forward(&cy, &mut sby);
            let mut acc = sp.zeroed(&mut sba);
            acc.mul_add_shifted(&sx, &sy, 7, 1.0, Sign::Plus);
            sp.invert(acc, &mut spec_out);
            let a5 = POOL_ALLOCS.load(Ordering::SeqCst);

            let lp = limb::SpectrumPlan::new_in(2 * n, lweight, &mut limb_tables, &tp).unwrap();
            let lsx = lp.forward(&a, &mut lbx);
            let lsy = lp.forward(&b, &mut lby);
            let mut lacc = lp.zeroed(&mut lba);
            lacc.mul_add(&lsx, &lsy);
            lp.invert_carried(lacc, 0, &mut limb_out).unwrap();
            let a6 = POOL_ALLOCS.load(Ordering::SeqCst);
            assert!(verify_product_raw_tuned(
                &a,
                None,
                &prod_out[..2 * n - 1],
                prod_out[2 * n - 1],
                Verification::Bits120,
                &tp,
            ));
            let a7 = POOL_ALLOCS.load(Ordering::SeqCst);
            [a1 - a0, a2 - a1, a3 - a2, a4 - a3, a5 - a4, a6 - a5, a7 - a6]
        },
        || {},
    );

    let made = POOL_ALLOCS.load(Ordering::SeqCst);
    COUNTING_ACTIVE.with(|f| f.set(false));
    rayon::broadcast(|_| COUNTING_ACTIVE.with(|f| f.set(false)));

    assert_eq!(
        made, 0,
        "parallel lent-plan execution on a warm rayon pool allocated {made} times: steps={step_allocs:?}"
    );
}

#[test]
fn peeled_pass16_pass8_and_oop_convolution_bit_identical() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);

    // Explicitly cover peeled Pass16 (even log2), TopPass8 (131,072 on AArch64), and Pass8
    // (odd log2 above TopPass8 reach on AArch64 at 524,288) on realistic preset sizes.
    for &n in &[65_536usize, 131_072usize, 524_288usize] {
        let tw = dyn_fft_table(n);
        let input = make_complex(n, n as u64 + 91);
        let mut want_f = input.clone();
        transform::<FftForward>(&mut want_f, &tw, &t1);
        let mut want_b = want_f.clone();
        transform::<FftBackward>(&mut want_b, &tw, &t1);
        for &threads in &[2usize, 4, 6, 8] {
            let tp = Tuning::preset(threads);
            let mut got = input.clone();
            transform::<FftForward>(&mut got, &tw, &tp);
            assert_complex_bit_eq(&got, &want_f, &format!("peeled fwd n={n} t={threads}"));
            transform::<FftBackward>(&mut got, &tw, &tp);
            assert_complex_bit_eq(&got, &want_b, &format!("peeled bwd n={n} t={threads}"));
        }
    }

    // Explicitly cover out-of-place Stage 0 in Convolution (exact-cutoff ZP, non-ZP Pass16/Pass8,
    // TopPass8 on AArch64 at 32,768, and shorter-than-cutoff linear fallback + parallel linear output copy).
    let oop_cases = [
        (Shape::Linear { a: 4096, b: 4096 }, 4096usize, 4096usize),
        (Shape::Linear { a: 4096, b: 4096 }, 3000, 3000),
        (Shape::Cyclic { n: 4096 }, 4096, 4096),
        (Shape::Cyclic { n: 8192 }, 8192, 8192),
        (Shape::Cyclic { n: 32_768 }, 32_768, 32_768),
    ];
    for (shape, la, lb) in oop_cases {
        let x = make_complex(la, 1701 + la as u64);
        let y = make_complex(lb, 1702 + lb as u64);
        let c1 = Convolution::new(shape, &t1).unwrap();
        let mut scr1 = vec![Complex::ZERO; c1.scratch_len()];
        let mut want_mul = vec![Complex::ZERO; c1.len()];
        let mut want_sqr = vec![Complex::ZERO; c1.len()];
        c1.mul(&x, &y, &mut want_mul, &mut scr1);
        c1.sqr(&x, &mut want_sqr, &mut scr1);
        for &threads in &[2usize, 4, 6, 8] {
            let tp = aggressive(threads);
            let cp = Convolution::new(shape, &tp).unwrap();
            let mut scr = vec![Complex::ZERO; cp.scratch_len()];
            let mut got_mul = vec![Complex::ZERO; cp.len()];
            let mut got_sqr = vec![Complex::ZERO; cp.len()];
            cp.mul(&x, &y, &mut got_mul, &mut scr);
            cp.sqr(&x, &mut got_sqr, &mut scr);
            assert_complex_bit_eq(&got_mul, &want_mul, &format!("oop conv mul {shape:?} {la}x{lb} t={threads}"));
            assert_complex_bit_eq(&got_sqr, &want_sqr, &format!("oop conv sqr {shape:?} {la} t={threads}"));
        }
    }
}

#[test]
fn preset_pair_and_peel_slack_bit_identical() {
    let _guard = RAYON_LOCK.read().unwrap();
    let t1 = Tuning::preset(1);

    // Cover the pair-only regime (`par_pair_from = 16_384 < par_fft_from = 32_768`) and the
    // `m = 32,768` TopPass8 + Pass4 peel-slack regime under production `Tuning::preset(t)`.
    for &n in &[4096usize, 6000, 8192] {
        let a = make_limbs(n, 701 + n as u64);
        let b = make_limbs(n, 702 + n as u64);
        let p1 = Product::new(n, n, &t1).unwrap();
        let mut scr1 = vec![DIRTY; p1.scratch_len()];
        let mut want_mul = vec![DIRTY; 2 * n];
        let mut want_sqr = vec![DIRTY; 2 * n];
        p1.mul(&a, &b, &mut want_mul, &mut scr1).unwrap();
        p1.sqr(&a, &mut want_sqr, &mut scr1).unwrap();
        for &threads in &[2usize, 4, 6, 8] {
            for tp in [Tuning::preset(threads), Tuning::preset(threads).with_par_fft_grain(4096)] {
                let pp = Product::new(n, n, &tp).unwrap();
                let mut scr = vec![DIRTY; pp.scratch_len()];
                let mut got_mul = vec![DIRTY; 2 * n];
                let mut got_sqr = vec![DIRTY; 2 * n];
                pp.mul(&a, &b, &mut got_mul, &mut scr).unwrap();
                pp.sqr(&a, &mut got_sqr, &mut scr).unwrap();
                assert_eq!(got_mul, want_mul, "preset mul n={n} t={threads} grain={}", tp.par_fft_grain());
                assert_eq!(got_sqr, want_sqr, "preset sqr n={n} t={threads} grain={}", tp.par_fft_grain());
            }
        }
    }

    // Cover standalone 32,768-point FFT and 16,384/32,768 cyclic convolutions under presets.
    for &n in &[16_384usize, 32_768] {
        let x = make_complex(n, 901 + n as u64);
        let y = make_complex(n, 902 + n as u64);
        let c1 = Convolution::new(Shape::Cyclic { n }, &t1).unwrap();
        let mut scr1 = vec![Complex::ZERO; c1.scratch_len()];
        let mut want_mul = vec![Complex::ZERO; n];
        let mut want_sqr = vec![Complex::ZERO; n];
        c1.mul(&x, &y, &mut want_mul, &mut scr1);
        c1.sqr(&x, &mut want_sqr, &mut scr1);
        for &threads in &[2usize, 4, 6, 8] {
            let tp = Tuning::preset(threads);
            let cp = Convolution::new(Shape::Cyclic { n }, &tp).unwrap();
            let mut scr = vec![Complex::ZERO; cp.scratch_len()];
            let mut got_mul = vec![Complex::ZERO; n];
            let mut got_sqr = vec![Complex::ZERO; n];
            cp.mul(&x, &y, &mut got_mul, &mut scr);
            cp.sqr(&x, &mut got_sqr, &mut scr);
            assert_complex_bit_eq(&got_mul, &want_mul, &format!("preset conv mul n={n} t={threads}"));
            assert_complex_bit_eq(&got_sqr, &want_sqr, &format!("preset conv sqr n={n} t={threads}"));
        }
    }
}
