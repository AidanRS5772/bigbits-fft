//! Benchmarks comparing `bigbits-fft` against `rustfft` on complex transforms, complex
//! convolutions, big-integer products & squares, and limb spectra.

use bigbits_fft::dev::{dyn_fft_table, transform, verify_product_raw, FftBackward, FftForward};
#[cfg(feature = "rayon")]
use bigbits_fft::dev::verify_product_raw_tuned;
use bigbits_fft::{limb, Complex, Convolution, Product, Shape, Sign, SpectrumPlan, Tuning, Verification};
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustfft::num_complex::Complex as RustComplex;
use rustfft::FftPlanner;

fn make_complex(n: usize) -> Vec<Complex> {
    let mut rng = StdRng::seed_from_u64(42 + n as u64);
    (0..n).map(|_| Complex::new(rng.gen_range(-1.0..1.0), rng.gen_range(-1.0..1.0))).collect()
}

fn make_limbs(n: usize, seed: u64) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(seed + n as u64);
    (0..n).map(|_| rng.gen()).collect()
}

fn bench_complex_fft(c: &mut Criterion) {
    let mut group = c.benchmark_group("complex_fwd_bwd");
    let t = Tuning::default();
    let mut planner = FftPlanner::<f64>::new();

    // 4608, 9216, 27,648 and 36,864 points run the fused radix-9 pass (inner legs 512 to 4096) where
    // a backend fuses them (x86: `AVX2_PASS9`); 12,288 = 3 * 2^12 runs radix-3 passes only.
    for n in [256usize, 1024, 4096, 4608, 9216, 12_288, 20_480, 25_600, 27_648, 28_672, 36_864, 65_536, 262_144] {
        let input = make_complex(n);
        let tw = dyn_fft_table(n);
        let mut buf = input.clone();
        group.bench_with_input(BenchmarkId::new("bigbits-fft", n), &n, |b, _| {
            b.iter(|| {
                buf.copy_from_slice(&input);
                transform::<FftForward>(black_box(&mut buf), &tw, &t);
                transform::<FftBackward>(black_box(&mut buf), &tw, &t);
                black_box(&buf);
            });
        });

        let r_fwd = planner.plan_fft_forward(n);
        let r_bwd = planner.plan_fft_inverse(n);
        let r_input: Vec<RustComplex<f64>> = input.iter().map(|z| RustComplex::new(z.re, z.im)).collect();
        let mut r_buf = r_input.clone();
        let mut r_scr = vec![RustComplex::new(0.0, 0.0); r_fwd.get_inplace_scratch_len().max(r_bwd.get_inplace_scratch_len())];
        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| {
                r_buf.copy_from_slice(&r_input);
                r_fwd.process_with_scratch(black_box(&mut r_buf), &mut r_scr);
                r_bwd.process_with_scratch(black_box(&mut r_buf), &mut r_scr);
                black_box(&r_buf);
            });
        });
    }
    group.finish();
}

fn bench_convolution(c: &mut Criterion) {
    let mut group = c.benchmark_group("complex_convolution");
    let t = Tuning::default();
    let mut planner = FftPlanner::<f64>::new();

    for n in [1024usize, 4096, 16_384, 65_536] {
        let a = make_complex(n);
        let b_in = make_complex(n + 1);
        let conv = Convolution::new(Shape::Cyclic { n }, &t).unwrap();
        let mut out = vec![Complex::ZERO; n];
        let mut scr = vec![Complex::ZERO; conv.scratch_len()];
        group.bench_with_input(BenchmarkId::new("bigbits-fft", n), &n, |b, _| {
            b.iter(|| {
                conv.mul(black_box(&a), black_box(&b_in[..n]), black_box(&mut out), &mut scr);
            });
        });

        let r_fwd = planner.plan_fft_forward(n);
        let r_bwd = planner.plan_fft_inverse(n);
        let ra: Vec<RustComplex<f64>> = a.iter().map(|z| RustComplex::new(z.re, z.im)).collect();
        let rb: Vec<RustComplex<f64>> = b_in[..n].iter().map(|z| RustComplex::new(z.re, z.im)).collect();
        let (mut ba, mut bb) = (ra.clone(), rb.clone());
        let mut r_scr = vec![RustComplex::new(0.0, 0.0); r_fwd.get_inplace_scratch_len().max(r_bwd.get_inplace_scratch_len())];
        let inv = 1.0 / n as f64;
        group.bench_with_input(BenchmarkId::new("rustfft", n), &n, |b, _| {
            b.iter(|| {
                ba.copy_from_slice(&ra);
                bb.copy_from_slice(&rb);
                r_fwd.process_with_scratch(&mut ba, &mut r_scr);
                r_fwd.process_with_scratch(&mut bb, &mut r_scr);
                for (x, y) in ba.iter_mut().zip(&bb) {
                    *x *= *y;
                }
                r_bwd.process_with_scratch(&mut ba, &mut r_scr);
                for x in &mut ba {
                    *x = x.scale(inv);
                }
                black_box(&ba);
            });
        });
    }

    // Linear convolutions of two `n / 2`-point halves: each operand fits under the forward
    // transform's zero-padding cutoff.
    for n in [1024usize, 4096, 12_288, 65_536] {
        let (a, b_in) = (make_complex(n / 2), make_complex(n / 2 + 1));
        let conv = Convolution::new(Shape::Linear { a: n / 2, b: n / 2 }, &t).unwrap();
        let mut out = vec![Complex::ZERO; conv.len()];
        let mut scr = vec![Complex::ZERO; conv.scratch_len()];
        group.bench_with_input(BenchmarkId::new("bigbits-fft-linear", n), &n, |b, _| {
            b.iter(|| {
                conv.mul(black_box(&a), black_box(&b_in[..n / 2]), black_box(&mut out), &mut scr);
            });
        });
    }
    group.finish();
}

fn bench_product(c: &mut Criterion) {
    let mut group = c.benchmark_group("product_limbs");
    let t = Tuning::default();
    // Up to the largest square `Product` guarantees exact (4096 limbs), then checked squares (each
    // call proves its own product) up to 15,809 limbs; past them, use an NTT. 1025, 2049, 4097, 6401
    // and 10,753 limbs transform 4608 = 9 * 2^9, 9216 = 9 * 2^10, 18,432 = 9 * 2^11,
    // 27,648 = 27 * 2^10 and 46,080 = 45 * 2^10 points (the fused radix-9 pass, inner legs 512 to
    // 3072; on AArch64 with `fcma` the plan's cost table may move them, e.g. 6401 to the faster
    // 28,672 = 7 * 2^12); 128, 500, 1500 and 6000 limbs have odd-log2 power-of-two cores (512, 2048,
    // 2048, 8192: the top radix-8 pass).
    for n in [128usize, 256, 500, 1024, 1025, 1500, 2048, 2049, 4096, 4097, 6000, 6401, 8192, 10_753, 15_809] {
        let a = make_limbs(n, 1);
        let b_in = make_limbs(n, 2);
        let prod = Product::new(n, n, &t).unwrap();
        let mut out = vec![0u64; 2 * n];
        let mut scr = vec![0u64; prod.scratch_len()];
        group.bench_with_input(BenchmarkId::new("mul", n), &n, |b, _| {
            b.iter(|| {
                prod.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut scr).unwrap();
            });
        });
        group.bench_with_input(BenchmarkId::new("sqr", n), &n, |b, _| {
            b.iter(|| {
                prod.sqr(black_box(&a), black_box(&mut out), &mut scr).unwrap();
            });
        });
    }
    group.finish();
}

// Lopsided products on cached plans (`Product::new`), which may run in chunks of the longer
// operand where the target's cost table says that is faster; 1000 x 2000 and 3000 x 5000 are
// controls no target chunks. `2048 x 16,384` is checked whole. `mul_alternating` runs `22 x 139`
// then `40 x 300` (both chunked on the M1), so every call searches anew: against the two `mul`s'
// sum it measures the search a shape change costs.
fn bench_product_lopsided(c: &mut Criterion) {
    let mut group = c.benchmark_group("product_lopsided");
    let t = Tuning::default();
    let shapes = [
        (22usize, 139usize),
        (40, 300),
        (64, 512),
        (100, 800),
        (100, 10_000),
        (256, 2048),
        (256, 16_384),
        (1000, 8000),
        (1000, 15_000),
        (2048, 16_384),
        (1000, 2000),
        (3000, 5000),
    ];
    for (la, lb) in shapes {
        let (a, b_in) = (make_limbs(la, 3), make_limbs(lb, 4));
        let prod = Product::new(la, lb, &t).unwrap();
        let mut out = vec![0u64; la + lb];
        let mut scr = vec![0u64; prod.scratch_len()];
        group.bench_with_input(BenchmarkId::new("mul", format!("{la}x{lb}")), &(la, lb), |b, _| {
            b.iter(|| {
                prod.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut scr).unwrap();
            });
        });
    }
    let pairs: Vec<_> = [(22usize, 139usize), (40, 300)]
        .iter()
        .map(|&(la, lb)| (Product::new(la, lb, &t).unwrap(), make_limbs(la, 3), make_limbs(lb, 4)))
        .collect();
    let mut out = vec![0u64; 340];
    let mut scr = vec![0u64; pairs.iter().map(|p| p.0.scratch_len()).max().unwrap()];
    group.bench_function("mul_alternating/22x139+40x300", |b| {
        b.iter(|| {
            for (prod, a, b_in) in &pairs {
                let n = a.len() + b_in.len();
                prod.mul(black_box(a), black_box(b_in), black_box(&mut out[..n]), &mut scr).unwrap();
            }
        });
    });
    group.finish();
}

// Lent table builds (`new_in`): the one-time cost of the near-correctly-rounded twiddles.
fn bench_product_tables(c: &mut Criterion) {
    let mut group = c.benchmark_group("product_tables");
    let t = Tuning::default();
    for n in [256usize, 1024, 4096] {
        let mut tables = vec![0u64; Product::table_len(n, n, &t).unwrap()];
        group.bench_with_input(BenchmarkId::new("new_in", n), &n, |b, &n| {
            b.iter(|| {
                black_box(Product::new_in(n, n, black_box(&mut tables), &t).unwrap());
            });
        });
    }
    group.finish();
}

fn bench_spectrum(c: &mut Criterion) {
    let mut group = c.benchmark_group("spectrum");
    let t = Tuning::default();
    for n in [1024usize, 4096, 16_384] {
        let plan = SpectrumPlan::new(Shape::Span { len: n }, &t).unwrap();
        let w = plan.spectrum_len();
        let cx = make_complex(n / 2);
        let rx: Vec<f64> = cx.iter().map(|z| z.re).collect();
        let ix: Vec<i64> = (0..n / 2).map(|k| ((k as i64 * 13_337) % 65_536) - 32_768).collect();
        let iy: Vec<i64> = (0..n / 2).map(|k| ((k as i64 * 27_109) % 65_536) - 32_768).collect();
        let (mut bx, mut by, mut ba) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
        {
            let mut s_reuse = plan.zeroed(&mut bx);
            group.bench_with_input(BenchmarkId::new("fwd_complex", n), &n, |b, _| {
                b.iter(|| plan.forward_into(black_box(&cx), black_box(&mut s_reuse)));
            });
            group.bench_with_input(BenchmarkId::new("fwd_real", n), &n, |b, _| {
                b.iter(|| plan.forward_real_into(black_box(&rx), black_box(&mut s_reuse)));
            });
            group.bench_with_input(BenchmarkId::new("fwd_i64", n), &n, |b, _| {
                b.iter(|| plan.forward_i64_into(black_box(&ix), black_box(&mut s_reuse)));
            });
        }
        let sx = plan.forward_i64(&ix, &mut bx);
        let sy = plan.forward_i64(&iy, &mut by);
        {
            let mut acc = plan.zeroed(&mut ba);
            group.bench_with_input(BenchmarkId::new("mul_add", n), &n, |b, _| {
                b.iter(|| {
                    acc.clear();
                    acc.mul_add(black_box(&sx), black_box(&sy));
                    black_box(acc.error_bound());
                });
            });
            group.bench_with_input(BenchmarkId::new("mul_add_shifted", n), &n, |b, _| {
                b.iter(|| {
                    acc.clear();
                    acc.mul_add_shifted(black_box(&sx), black_box(&sy), 17, 2.0, Sign::Plus);
                    black_box(acc.error_bound());
                });
            });
        }
        let mut out = vec![0i64; n];
        group.bench_with_input(BenchmarkId::new("e2e_i64", n), &n, |b, _| {
            b.iter(|| {
                let mut acc = plan.zeroed(&mut ba);
                acc.mul_add(black_box(&sx), black_box(&sy));
                plan.invert_i64(acc, black_box(&mut out)).unwrap();
                black_box(&out);
            });
        });
    }
    group.finish();
}

// Limb spectra against `Product::mul` at the same limbs: a whole product (two forward transforms, a
// product in the spectrum, a carried inversion), a middle product `long[2n - 1] x short[n]` (its band
// of `n + 2` limbs from `n - 1`, against the whole product it replaces), and four shifted, signed
// terms accumulated into one spectrum (`mul_add_terms`, no inversion).
fn bench_limb(c: &mut Criterion) {
    let mut group = c.benchmark_group("limb");
    let t = Tuning::default();
    for n in [256usize, 1024, 4096] {
        let (a, b_in) = (make_limbs(n, 1), make_limbs(n, 2));
        let prod = Product::new(n, n, &t).unwrap();
        let mut out = vec![0u64; 2 * n];
        let mut scr = vec![0u64; prod.scratch_len()];
        group.bench_with_input(BenchmarkId::new("product_mul", n), &n, |b, _| {
            b.iter(|| prod.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut scr).unwrap());
        });
        let plan = limb::SpectrumPlan::new(2 * n - 1, limb::SpectrumPlan::term_weight(n, n), &t).unwrap();
        let w = plan.spectrum_len();
        let mut store = vec![0u64; 2 * w];
        group.bench_with_input(BenchmarkId::new("mul", n), &n, |b, _| {
            b.iter(|| {
                let (xs, ys) = store.split_at_mut(w);
                let mut x = plan.forward(black_box(&a), xs);
                x.mul_assign(&plan.forward(black_box(&b_in), ys));
                plan.invert_carried(x, 0, black_box(&mut out)).unwrap()
            });
        });

        let long = make_limbs(2 * n - 1, 3);
        let mid = Product::new(2 * n - 1, n, &t).unwrap();
        let mut whole = vec![0u64; 3 * n - 1];
        let mut mid_scr = vec![0u64; mid.scratch_len()];
        group.bench_with_input(BenchmarkId::new("product_middle", n), &n, |b, _| {
            b.iter(|| mid.mul(black_box(&long), black_box(&a), black_box(&mut whole), &mut mid_scr).unwrap());
        });
        let plan = limb::SpectrumPlan::new(2 * n, limb::SpectrumPlan::term_weight(2 * n - 1, n), &t).unwrap();
        let w = plan.spectrum_len();
        let mut store = vec![0u64; 2 * w];
        let mut band = vec![0u64; n + 2];
        group.bench_with_input(BenchmarkId::new("middle", n), &n, |b, _| {
            b.iter(|| {
                let (xs, ys) = store.split_at_mut(w);
                let mut x = plan.forward(black_box(&long), xs);
                x.mul_assign(&plan.forward(black_box(&a), ys));
                plan.invert_carried(x, n - 1, black_box(&mut band)).unwrap()
            });
        });

        let ops: Vec<Vec<u64>> = (0..8).map(|i| make_limbs(n, 10 + i)).collect();
        let shifts = [(0, Sign::Plus), (64, Sign::Minus), (16 * 7 + 3, Sign::Plus), (1, Sign::Minus)];
        let terms = shifts.iter().map(|&(shift, _)| limb::SpectrumPlan::term_weight(n, n) << (shift % 16)).sum();
        // Four shifted terms past ~2k limbs exceed the refusal line (`Imprecise`): skip those sizes.
        let Ok(plan) = limb::SpectrumPlan::new(2 * n + 2, terms, &t) else { continue };
        let w = plan.spectrum_len();
        let mut store = vec![0u64; 9 * w];
        let (acc_s, rest) = store.split_at_mut(w);
        let spectra: Vec<limb::Spectrum> = rest.chunks_exact_mut(w).zip(&ops).map(|(s, x)| plan.forward(x, s)).collect();
        let list: Vec<(&limb::Spectrum, &limb::Spectrum, u64, Sign)> =
            shifts.iter().enumerate().map(|(j, &(shift, sign))| (&spectra[2 * j], &spectra[2 * j + 1], shift, sign)).collect();
        group.bench_with_input(BenchmarkId::new("mul_add_4", n), &n, |b, _| {
            b.iter(|| {
                let mut acc = plan.zeroed(&mut *acc_s);
                acc.mul_add_terms(black_box(&list));
                black_box(acc.error_bound())
            });
        });
    }
    group.finish();
}

// A `len`-element window of `buf` that starts on a 4 KiB page boundary. Lent tables and buffers
// all placed so are co-aligned mod 4096: the 4K-aliasing worst case (PERF2-H1) for a plan that
// starts its data where the buffer starts.
fn page_window<T: Clone>(buf: &mut Vec<T>, len: usize, fill: T) -> &mut [T] {
    let size = std::mem::size_of::<T>();
    buf.clear();
    buf.resize(len + 4096 / size, fill);
    let at = (buf.as_ptr() as usize).wrapping_neg() % 4096;
    assert_eq!(at % size, 0, "a page boundary is not a whole number of elements in");
    &mut buf[at / size..at / size + len]
}

// `Product` on lent tables and scratch both on page boundaries (`product_lent`), against the
// cached plans of `product_limbs`. The sizes span power-of-two transforms from 1024 points (256
// limbs) up and odd ones (300 limbs: 5 * 2^8 points on AArch64; 3000: 3 * 2^12; 7680: 15 * 2^11),
// where `core_even` follows the outer stages' tables. Sizes are the planner's, so they may differ
// by backend (`Product::transform_len`).
fn bench_product_lent(c: &mut Criterion) {
    let mut group = c.benchmark_group("product_lent");
    let t = Tuning::default();
    let (mut tables, mut scratch) = (Vec::new(), Vec::new());
    for n in [256usize, 300, 1000, 3000, 4096, 7680, 8192, 15_809] {
        let (a, b_in) = (make_limbs(n, 1), make_limbs(n, 2));
        let tables = page_window(&mut tables, Product::table_len(n, n, &t).unwrap(), 0u64);
        let prod = Product::new_in(n, n, tables, &t).unwrap();
        let scr = page_window(&mut scratch, prod.scratch_len(), 0u64);
        let mut out = vec![0u64; 2 * n];
        group.bench_with_input(BenchmarkId::new("mul", n), &n, |b, _| {
            b.iter(|| {
                prod.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut *scr).unwrap();
            });
        });
        group.bench_with_input(BenchmarkId::new("sqr", n), &n, |b, _| {
            b.iter(|| {
                prod.sqr(black_box(&a), black_box(&mut out), &mut *scr).unwrap();
            });
        });
    }
    group.finish();
}

// `SpectrumPlan` and `Convolution` on lent tables, spectra, scratch and outputs all on page
// boundaries. `conv_cyclic`'s plan length is its transform size, so it transforms `x` in the
// caller's `out` itself, where it lies: a data layout choice can move only `y`'s transform there.
fn bench_spectrum_lent(c: &mut Criterion) {
    let mut group = c.benchmark_group("spectrum_lent");
    let t = Tuning::default();
    let (mut tables, mut bx, mut by, mut ba, mut scratch) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for n in [16_384usize, 65_536] {
        let shape = Shape::Span { len: n };
        let plan = SpectrumPlan::new_in(shape, page_window(&mut tables, SpectrumPlan::table_len(shape).unwrap(), Complex::ZERO), &t).unwrap();
        let w = plan.spectrum_len();
        let ix: Vec<i64> = (0..n / 2).map(|k| ((k as i64 * 13_337) % 65_536) - 32_768).collect();
        let iy: Vec<i64> = (0..n / 2).map(|k| ((k as i64 * 27_109) % 65_536) - 32_768).collect();
        let (bx, by, ba) = (page_window(&mut bx, w, Complex::ZERO), page_window(&mut by, w, Complex::ZERO), page_window(&mut ba, w, Complex::ZERO));
        {
            let mut s_reuse = plan.zeroed(&mut *bx);
            group.bench_with_input(BenchmarkId::new("fwd_i64", n), &n, |b, _| {
                b.iter(|| plan.forward_i64_into(black_box(&ix), black_box(&mut s_reuse)));
            });
        }
        let sx = plan.forward_i64(&ix, &mut *bx);
        let sy = plan.forward_i64(&iy, &mut *by);
        let mut out = vec![0i64; n];
        group.bench_with_input(BenchmarkId::new("e2e_i64", n), &n, |b, _| {
            b.iter(|| {
                let mut acc = plan.zeroed(&mut *ba);
                acc.mul_add(black_box(&sx), black_box(&sy));
                plan.invert_i64(acc, black_box(&mut out)).unwrap();
                black_box(&out);
            });
        });

        let (x, y) = (make_complex(n), make_complex(n + 1));
        let shape = Shape::Cyclic { n };
        let mut c_tables = Vec::new();
        let conv = Convolution::new_in(shape, page_window(&mut c_tables, Convolution::table_len(shape).unwrap(), Complex::ZERO), &t).unwrap();
        let scr = page_window(&mut scratch, conv.scratch_len(), Complex::ZERO);
        let mut c_out = Vec::new();
        let cout = page_window(&mut c_out, n, Complex::ZERO);
        group.bench_with_input(BenchmarkId::new("conv_cyclic", n), &n, |b, _| {
            b.iter(|| conv.mul(black_box(&x), black_box(&y[..n]), black_box(&mut *cout), &mut *scr));
        });
        let shape = Shape::Linear { a: n / 2, b: n / 2 };
        let mut l_tables = Vec::new();
        let mut l_scratch = Vec::new();
        let conv = Convolution::new_in(shape, page_window(&mut l_tables, Convolution::table_len(shape).unwrap(), Complex::ZERO), &t).unwrap();
        let scr = page_window(&mut l_scratch, conv.scratch_len(), Complex::ZERO);
        let mut l_out = Vec::new();
        let lout = page_window(&mut l_out, conv.len(), Complex::ZERO);
        group.bench_with_input(BenchmarkId::new("conv_linear", n), &n, |b, _| {
            b.iter(|| conv.mul(black_box(&x[..n / 2]), black_box(&y[..n / 2]), black_box(&mut *lout), &mut *scr));
        });
    }
    group.finish();
}

fn bench_mt_cached_product(c: &mut Criterion) {
    let mut group = c.benchmark_group("mt_cached_product_6t");
    let t = Tuning::default();
    let threads = 6usize;
    let iters_per_thread = 200usize;
    for n in [64usize, 128, 256] {
        let a = make_limbs(n, 11);
        let b_in = make_limbs(n, 22);
        let prod = Product::new(n, n, &t).unwrap();
        // Warm cache once before measuring steady-state contention.
        let mut warm_out = vec![0u64; 2 * n];
        let mut warm_scr = vec![0u64; prod.scratch_len()];
        prod.mul(&a, &b_in, &mut warm_out, &mut warm_scr).unwrap();
        group.bench_with_input(BenchmarkId::new("mul", n), &n, |b, _| {
            b.iter(|| {
                std::thread::scope(|s| {
                    for _ in 0..threads {
                        s.spawn(|| {
                            let mut out = vec![0u64; 2 * n];
                            let mut scr = vec![0u64; prod.scratch_len()];
                            for _ in 0..iters_per_thread {
                                black_box(prod.mul(black_box(&a), black_box(&b_in), &mut out, &mut scr).unwrap());
                            }
                        });
                    }
                });
            });
        });
    }
    group.finish();
}

fn bench_product_verify(c: &mut Criterion) {
    let mut group = c.benchmark_group("product_verify");
    let t = Tuning::default();
    let tiers = [
        ("bits40", Verification::Bits40),
        ("bits80", Verification::Bits80),
        ("bits120", Verification::Bits120),
        ("bits160", Verification::Bits160),
        ("bits200", Verification::Bits200),
    ];
    for n in [16_384usize, 32_768, 65_536] {
        let a = make_limbs(n, 31);
        let b_in = make_limbs(n, 37);
        let prod = Product::new(n, n, &t).unwrap().with_verification(Verification::Bits120);
        let mut out = vec![0u64; 2 * n];
        let mut sq_out = vec![0u64; 2 * n];
        let mut scr = vec![0u64; prod.scratch_len()];
        prod.mul(&a, &b_in, &mut out, &mut scr).unwrap();
        prod.sqr(&a, &mut sq_out, &mut scr).unwrap();
        let (limbs, top) = (&out[..2 * n - 1], out[2 * n - 1]);
        let (sq_limbs, sq_top) = (&sq_out[..2 * n - 1], sq_out[2 * n - 1]);
        // Isolated multi-prime residue verification throughput (mul and sqr).
        for &(label, tier) in &tiers {
            group.bench_with_input(BenchmarkId::new(format!("raw_mul_{label}"), n), &n, |b, _| {
                b.iter(|| {
                    assert!(verify_product_raw(black_box(&a), Some(black_box(&b_in)), black_box(limbs), black_box(top), tier));
                });
            });
            group.bench_with_input(BenchmarkId::new(format!("raw_sqr_{label}"), n), &n, |b, _| {
                b.iter(|| {
                    assert!(verify_product_raw(black_box(&a), None, black_box(sq_limbs), black_box(sq_top), tier));
                });
            });
        }
        // End-to-end extended Product::mul / sqr across tiers.
        for &(label, tier) in &[("bits40", Verification::Bits40), ("bits120", Verification::Bits120), ("bits200", Verification::Bits200)] {
            let p = prod.with_verification(tier);
            group.bench_with_input(BenchmarkId::new(format!("e2e_mul_{label}"), n), &n, |b, _| {
                b.iter(|| {
                    p.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut scr).unwrap();
                });
            });
            group.bench_with_input(BenchmarkId::new(format!("e2e_sqr_{label}"), n), &n, |b, _| {
                b.iter(|| {
                    p.sqr(black_box(&a), black_box(&mut out), &mut scr).unwrap();
                });
            });
        }
    }
    group.finish();
}

#[cfg(feature = "rayon")]
fn bench_parallel(c: &mut Criterion) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let t = Tuning::preset(threads);

    {
        let mut group = c.benchmark_group("complex_fft_par");
        for n in [8192usize, 65_536, 196_608, 262_144] {
            let input = make_complex(n);
            let tw = dyn_fft_table(n);
            let mut buf = input.clone();
            group.bench_with_input(BenchmarkId::new("fwd_bwd", n), &n, |b, _| {
                b.iter(|| {
                    buf.copy_from_slice(&input);
                    transform::<FftForward>(black_box(&mut buf), &tw, &t);
                    transform::<FftBackward>(black_box(&mut buf), &tw, &t);
                    black_box(&buf);
                });
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("product_par");
        for n in [2048usize, 4096, 8192, 16_384, 65_536] {
            let a = make_limbs(n, 1);
            let b_in = make_limbs(n, 2);
            let ver = if n > Product::MAX_CHECKED_SQUARE_LIMBS { Verification::Bits120 } else { Verification::Exact };
            let prod = Product::new(n, n, &t).unwrap().with_verification(ver);
            let mut out = vec![0u64; 2 * n];
            let mut scr = vec![0u64; prod.scratch_len()];
            group.bench_with_input(BenchmarkId::new("mul", n), &n, |b, _| {
                b.iter(|| {
                    black_box(prod.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut scr).unwrap());
                });
            });
            group.bench_with_input(BenchmarkId::new("sqr", n), &n, |b, _| {
                b.iter(|| {
                    black_box(prod.sqr(black_box(&a), black_box(&mut out), &mut scr).unwrap());
                });
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("product_lopsided_par");
        for (la, lb) in [(256usize, 16_384usize), (1000, 15_000), (2048, 30_720)] {
            let a = make_limbs(la, 5);
            let b_in = make_limbs(lb, 6);
            let prod = Product::new(la, lb, &t).unwrap();
            let mut out = vec![0u64; la + lb];
            let mut scr = vec![0u64; prod.scratch_len()];
            group.bench_with_input(BenchmarkId::new("mul", format!("{la}x{lb}")), &(la, lb), |b, _| {
                b.iter(|| {
                    black_box(prod.mul(black_box(&a), black_box(&b_in), black_box(&mut out), &mut scr).unwrap());
                });
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("product_verify_par");
        for n in [16_384usize, 65_536] {
            let a = make_limbs(n, 31);
            let b_in = make_limbs(n, 37);
            let prod = Product::new(n, n, &t).unwrap().with_verification(Verification::Bits120);
            let mut out = vec![0u64; 2 * n];
            let mut scr = vec![0u64; prod.scratch_len()];
            prod.mul(&a, &b_in, &mut out, &mut scr).unwrap();
            let (limbs, top) = (&out[..2 * n - 1], out[2 * n - 1]);
            group.bench_with_input(BenchmarkId::new("raw_mul_bits120", n), &n, |b, _| {
                b.iter(|| {
                    assert!(verify_product_raw_tuned(
                        black_box(&a),
                        Some(black_box(&b_in)),
                        black_box(limbs),
                        black_box(top),
                        Verification::Bits120,
                        &t,
                    ));
                });
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("spectrum_par");
        for n in [16_384usize, 65_536] {
            let x: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 1000) - 500).collect();
            let y: Vec<i64> = (0..n).map(|i| ((i as i64 * 31) % 1000) - 500).collect();
            let plan = SpectrumPlan::new(Shape::Cyclic { n }, &t).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut ba) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let mut out = vec![0i64; n];
            group.bench_with_input(BenchmarkId::new("e2e_i64_shifted", n), &n, |b, _| {
                b.iter(|| {
                    let sx = plan.forward_i64(black_box(&x), &mut bx);
                    let sy = plan.forward_i64(black_box(&y), &mut by);
                    let mut acc = plan.zeroed(&mut ba);
                    acc.mul_add_shifted(&sx, &sy, 7, 1.0, Sign::Plus);
                    plan.invert_i64(acc, black_box(&mut out)).unwrap();
                });
            });
        }
        group.finish();
    }

    {
        let mut group = c.benchmark_group("limb_par");
        for n in [2048usize, 4096, 8192] {
            let x = make_limbs(n, 41);
            let y = make_limbs(n, 43);
            let weight = limb::SpectrumPlan::term_weight(n, n);
            let plan = limb::SpectrumPlan::new(2 * n, weight, &t).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut ba) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            let mut out = vec![0u64; 2 * n];
            group.bench_with_input(BenchmarkId::new("e2e_shifted", n), &n, |b, _| {
                b.iter(|| {
                    let sx = plan.forward(black_box(&x), &mut bx);
                    let sy = plan.forward(black_box(&y), &mut by);
                    let mut acc = plan.zeroed(&mut ba);
                    acc.mul_add_shifted(&sx, &sy, 64, Sign::Plus);
                    black_box(plan.invert_carried(acc, 0, black_box(&mut out)).unwrap());
                });
            });
        }
        group.finish();
    }
}

#[cfg(not(feature = "rayon"))]
fn bench_parallel(_c: &mut Criterion) {}

criterion_group!(
    benches,
    bench_complex_fft,
    bench_convolution,
    bench_product,
    bench_product_lopsided,
    bench_product_tables,
    bench_product_lent,
    bench_product_verify,
    bench_spectrum,
    bench_spectrum_lent,
    bench_limb,
    bench_mt_cached_product,
    bench_parallel
);
criterion_main!(benches);
