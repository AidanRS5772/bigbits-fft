//! Benchmarks comparing `bigbits-fft` against `rustfft` on complex transforms, complex
//! convolutions, and big-integer products & squares.

use bigbits_fft::dev::{dyn_fft_table, transform, FftBackward, FftForward};
use bigbits_fft::{Complex, Convolution, Product, Shape, Tuning};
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

    for n in [256usize, 1024, 4096, 12_288, 20_480, 28_672, 36_864, 65_536, 262_144] {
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
    group.finish();
}

fn bench_product(c: &mut Criterion) {
    let mut group = c.benchmark_group("product_limbs");
    let t = Tuning::default();
    // Up to the largest square `Product` guarantees exact (4096 limbs), then checked squares (each
    // call proves its own product) up to 15,809 limbs; past them, use an NTT.
    for n in [256usize, 1024, 2048, 4096, 8192, 15_809] {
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

criterion_group!(benches, bench_complex_fft, bench_convolution, bench_product, bench_product_tables);
criterion_main!(benches);
