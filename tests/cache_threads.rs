//! The process's cached twiddle tables under contention: 8 threads start together on a cold cache
//! and each runs every plan of a mixed list (products, convolutions and spectra of many sizes, so
//! the shared even-core table grows while other threads read it) in its own order. Every result
//! must equal the same plan's result on lent tables, computed first on one thread. This file holds
//! one test, so the cache is cold when it starts.
#![cfg(feature = "std")]

use bigbits_fft::{Complex, Convolution, Product, Shape, SpectrumPlan, Tuning};
use std::sync::Barrier;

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
    limbs(2 * len, seed).chunks(2).map(|w| Complex::new((w[0] >> 11) as f64 / (1u64 << 50) as f64 - 4.0, (w[1] >> 11) as f64 / (1u64 << 50) as f64 - 4.0)).collect()
}

#[derive(Clone, Copy, Debug)]
enum Job {
    Mul(usize, usize),
    Sqr(usize),
    Conv(Shape),
    Spectrum(usize, usize),
}

#[derive(PartialEq, Debug)]
enum Out {
    Limbs(Vec<u64>),
    Points(Vec<Complex>),
}

fn spectrum_mul(plan: &SpectrumPlan<'_>, x: &[Complex], y: &[Complex]) -> Vec<Complex> {
    let w = plan.spectrum_len();
    let mut store = vec![Complex::ZERO; 2 * w];
    let (s0, s1) = store.split_at_mut(w);
    let mut sp = plan.forward(x, s0);
    sp.mul_assign(&plan.forward(y, s1));
    let mut out = vec![Complex::ZERO; plan.len()];
    plan.invert(sp, &mut out);
    out
}

// The job's result on the process's cache (`lent == false`) or on tables lent to the plan.
fn run(job: Job, lent: bool, seed: u64) -> Out {
    let t = Tuning::default();
    match job {
        Job::Mul(..) | Job::Sqr(_) => {
            let (la, lb) = match job {
                Job::Mul(la, lb) => (la, lb),
                Job::Sqr(l) => (l, l),
                _ => unreachable!(),
            };
            let (a, b) = (limbs(la, seed), limbs(lb, seed + 1));
            let mut tables = vec![0u64; if lent { Product::table_len(la, lb, &t).unwrap() } else { 0 }];
            let p = if lent { Product::new_in(la, lb, &mut tables, &t) } else { Product::new(la, lb, &t) }.unwrap();
            let (mut out, mut scratch) = (vec![0u64; la + lb], vec![0u64; p.scratch_len()]);
            match job {
                Job::Sqr(_) => p.sqr(&a, &mut out, &mut scratch),
                _ => p.mul(&a, &b, &mut out, &mut scratch),
            }
            .unwrap();
            Out::Limbs(out)
        }
        Job::Conv(shape) => {
            let (la, lb) = match shape {
                Shape::Linear { a, b } => (a, b),
                Shape::Cyclic { n } => (n, n),
                Shape::Span { len } => (len / 2, len - len / 2),
            };
            let (x, y) = (cvec(la, seed), cvec(lb, seed + 1));
            let mut tables = vec![Complex::ZERO; if lent { Convolution::table_len(shape).unwrap() } else { 0 }];
            let c = if lent { Convolution::new_in(shape, &mut tables, &t) } else { Convolution::new(shape, &t) }.unwrap();
            let (mut out, mut scratch) = (vec![Complex::ZERO; c.len()], vec![Complex::ZERO; c.scratch_len()]);
            c.mul(&x, &y, &mut out, &mut scratch);
            Out::Points(out)
        }
        Job::Spectrum(la, lb) => {
            let shape = Shape::Span { len: la + lb };
            let (x, y) = (cvec(la, seed), cvec(lb, seed + 1));
            let mut tables = vec![Complex::ZERO; if lent { SpectrumPlan::table_len(shape).unwrap() } else { 0 }];
            let plan = if lent { SpectrumPlan::new_in(shape, &mut tables, &t) } else { SpectrumPlan::new(shape, &t) }.unwrap();
            Out::Points(spectrum_mul(&plan, &x, &y))
        }
    }
}

#[test]
fn test_cached_tables_under_contention() {
    const THREADS: usize = 8;
    let mut jobs = vec![
        Job::Mul(1, 1),
        Job::Mul(5, 7),
        Job::Mul(120, 90),
        Job::Sqr(300),
        Job::Mul(1000, 7),
        Job::Mul(2048, 2048),
        Job::Sqr(4096),
        Job::Mul(3000, 2500),
        Job::Mul(700, 6000),
        Job::Conv(Shape::Linear { a: 90, b: 70 }),
        Job::Conv(Shape::Cyclic { n: 96 }),
        Job::Conv(Shape::Cyclic { n: 45 << 10 }),
        Job::Conv(Shape::Cyclic { n: 27 << 11 }),
        Job::Conv(Shape::Cyclic { n: 1 << 16 }),
        Job::Conv(Shape::Linear { a: 5000, b: 3000 }),
        Job::Spectrum(90, 70),
        Job::Spectrum(7000, 9000),
        Job::Spectrum(21 << 9, 1 << 12),
    ];
    if !cfg!(debug_assertions) {
        jobs.extend([Job::Sqr(15_000), Job::Mul(12_000, 9_000), Job::Conv(Shape::Cyclic { n: 1 << 19 }), Job::Spectrum(1 << 18, 1 << 17)]);
    }
    let want: Vec<Out> = jobs.iter().enumerate().map(|(i, &job)| run(job, true, i as u64)).collect();

    let start = Barrier::new(THREADS);
    std::thread::scope(|s| {
        for thread in 0..THREADS {
            let (jobs, want, start) = (&jobs, &want, &start);
            s.spawn(move || {
                start.wait();
                // Thread `k` starts `k * 5` jobs in and steps backward on odd threads, so different
                // threads build and grow different tables at once.
                for round in 0..2 {
                    for step in 0..jobs.len() {
                        let at = if thread % 2 == 0 { step } else { jobs.len() - 1 - step };
                        let i = (at + thread * 5 + round) % jobs.len();
                        assert!(run(jobs[i], false, i as u64) == want[i], "thread {thread} round {round}: {:?} on cached tables", jobs[i]);
                    }
                }
            });
        }
    });
}
