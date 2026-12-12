//! Tunes and validates `bigbits-fft`'s `rayon` multithreading thresholds (`src/preset.rs`).
//!
//! Build with the bench profile (thin LTO, single codegen unit) so measurements match production:
//!
//! ```text
//! CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
//!     cargo run --release --example tune_threads -- COMMAND [options]
//!
//! tune [--threads T] [--margin-pct M] [--rounds R] [--batch-ms MS] [--quick] [--out FILE]
//!     Sequential 5-stage 1D ABAB sweep (par_fft_grain -> par_fft_from -> par_pair_from ->
//!     par_linear_from -> par_chunk_from) with hysteresis margin (default 6%).
//!
//! scaling [--threads 1,2,4,6,...] [--rounds R] [--batch-ms MS] [--quick]
//!     End-to-end speedup table across Product, lopsided chunks, verification, Convolution,
//!     SpectrumPlan, limb::SpectrumPlan, and complex FFT.
//!
//! cold-check [--threads T] [--pause-ms MS]
//!     Checks crossover sizes around par_pair_from / par_fft_from with brief inter-call pauses
//!     to measure rayon worker wake-up sensitivity vs tight warm loops.
//! ```

use bigbits_fft::dev::{
    dyn_fft_table, fft_lanes, product_forced, transform, verify_product_raw_tuned, FftForward, ProductCostTable,
};
use bigbits_fft::{limb, Complex, Convolution, Product, Shape, Sign, SpectrumPlan, Tuning, Verification};
use std::hint::black_box;
use std::time::{Duration, Instant};

struct Opts {
    threads: usize,
    thread_list: Vec<usize>,
    margin_pct: f64,
    rounds: usize,
    batch_ns: f64,
    pause_ms: u64,
    quick: bool,
    out: Option<String>,
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

fn default_thread_list(max_t: usize) -> Vec<usize> {
    let mut list = vec![1];
    for &t in &[2, 3, 4, 6, 8, 12, 16, 24, 32] {
        if t <= max_t && !list.contains(&t) {
            list.push(t);
        }
    }
    if !list.contains(&max_t) {
        list.push(max_t);
    }
    list.sort_unstable();
    list
}

fn usage() -> ! {
    eprintln!("usage: tune_threads tune|scaling|cold-check [options] (see examples/tune_threads.rs)");
    std::process::exit(64);
}

fn parse_opts(args: &[String]) -> Opts {
    let max_t = default_threads();
    let mut o = Opts {
        threads: max_t,
        thread_list: default_thread_list(max_t),
        margin_pct: 6.0,
        rounds: 5,
        batch_ns: 15e6,
        pause_ms: 2,
        quick: false,
        out: None,
    };
    let mut i = 0;
    while i < args.len() {
        let val = |i: usize| args.get(i + 1).cloned().unwrap_or_else(|| usage());
        match args[i].as_str() {
            "--threads" => {
                let s = val(i);
                if s.contains(',') {
                    o.thread_list = s
                        .split(',')
                        .map(|p| p.trim().parse::<usize>().unwrap_or_else(|_| usage()).max(1))
                        .collect();
                    o.threads = *o.thread_list.iter().max().unwrap_or(&max_t);
                } else {
                    let t = s.parse::<usize>().unwrap_or_else(|_| usage()).max(1);
                    o.threads = t;
                    o.thread_list = default_thread_list(t);
                }
            }
            "--margin-pct" => o.margin_pct = val(i).parse::<f64>().unwrap_or_else(|_| usage()),
            "--rounds" => o.rounds = val(i).parse::<usize>().unwrap_or_else(|_| usage()).max(1),
            "--batch-ms" => o.batch_ns = val(i).parse::<f64>().unwrap_or_else(|_| usage()) * 1e6,
            "--pause-ms" => o.pause_ms = val(i).parse::<u64>().unwrap_or_else(|_| usage()),
            "--out" => o.out = Some(val(i)),
            "--quick" => {
                o.quick = true;
                o.rounds = o.rounds.min(3);
                o.batch_ns = o.batch_ns.min(6e6);
                i += 1;
                continue;
            }
            _ => usage(),
        }
        i += 2;
    }
    o
}

fn make_limbs(n: usize, seed: u64) -> Vec<u64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v: Vec<u64> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect();
    if let Some(top) = v.last_mut() {
        *top |= 1 << 63;
    }
    v
}

fn make_complex(n: usize, seed: u64) -> Vec<Complex> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let re = ((x & 0xFFFF) as f64) / 65536.0 - 0.5;
            let im = (((x >> 16) & 0xFFFF) as f64) / 65536.0 - 0.5;
            Complex::new(re, im)
        })
        .collect()
}

fn time_one(target_ns: f64, f: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    f();
    f();
    let one = start.elapsed().as_nanos() as f64 / 2.0;
    let reps = ((target_ns / one.max(1.0)).ceil() as usize).clamp(3, 50_000);
    let start = Instant::now();
    for _ in 0..reps {
        f();
    }
    start.elapsed().as_nanos() as f64 / reps as f64
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

// Interleaved ABBA comparison of `base` vs `cand`; returns `(base_med_ns, cand_med_ns)`.
fn abba(rounds: usize, batch_ns: f64, base: &mut impl FnMut(), cand: &mut impl FnMut()) -> (f64, f64) {
    let mut a = Vec::with_capacity(rounds);
    let mut b = Vec::with_capacity(rounds);
    for r in 0..rounds {
        if r % 2 == 0 {
            a.push(time_one(batch_ns, base));
            b.push(time_one(batch_ns, cand));
        } else {
            b.push(time_one(batch_ns, cand));
            a.push(time_one(batch_ns, base));
        }
    }
    (median(&mut a), median(&mut b))
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1e6 {
        format!("{:.2} ms", ns / 1e6)
    } else if ns >= 1e3 {
        format!("{:.1} us", ns / 1e3)
    } else {
        format!("{:.0} ns", ns)
    }
}

fn print_header(threads: usize) {
    let (_, table_name) = ProductCostTable::active();
    println!(
        "// bigbits-fft tune_threads: arch={}, lanes={}, cost_table={}, available_threads={}, target_threads={}",
        std::env::consts::ARCH,
        fft_lanes(),
        table_name.unwrap_or("none"),
        default_threads(),
        threads,
    );
}

// First size where `speedup >= 1 + margin` and every larger tested size stays `>= 1.0`.
fn pick_crossover(rows: &[(usize, f64)], margin: f64) -> Option<usize> {
    let thresh = 1.0 + margin;
    for (idx, &(size, ratio)) in rows.iter().enumerate() {
        if ratio >= thresh && rows[idx..].iter().all(|&(_, r)| r >= 1.0) {
            return Some(size);
        }
    }
    None
}

fn run_tune(o: &Opts) {
    print_header(o.threads);
    let margin = o.margin_pct / 100.0;
    let t_base_par = Tuning::preset(o.threads);

    // Stage 1: par_fft_grain
    println!("\n=== Stage 1: par_fft_grain (threads={}) ===", o.threads);
    let grains: &[usize] = if o.quick { &[1024, 2048, 4096, 8192, 16_384] } else { &[1024, 2048, 4096, 8192, 16_384, 32_768] };
    let grain_sizes: &[usize] = &[32_768, 65_536, 131_072, 196_608];
    let mut grain_scores = vec![0.0f64; grains.len()];
    for &n in grain_sizes {
        let tw = dyn_fft_table(n);
        let init = make_complex(n, 17);
        let mut buf = init.clone();
        let mut times = Vec::new();
        for &g in grains {
            let tg = t_base_par.with_par_fft_from(Some(256)).with_par_fft_grain(g);
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    buf.copy_from_slice(&init);
                    transform::<FftForward>(black_box(&mut buf), &tw, &tg);
                }));
            }
            times.push(median(&mut vals));
        }
        let best_t = times.iter().copied().fold(f64::INFINITY, f64::min);
        print!("  n={n:>7}:");
        for (idx, (&g, &t)) in grains.iter().zip(&times).enumerate() {
            let rel = t / best_t;
            grain_scores[idx] += rel;
            print!(" g={g}:{:.3}x", rel);
        }
        println!(" (best {})", fmt_ns(best_t));
    }
    let best_grain_idx = grain_scores
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or(2, |(i, _)| i);
    let par_fft_grain = grains[best_grain_idx];
    println!("  -> selected par_fft_grain = {par_fft_grain}");

    // Stage 2: par_fft_from
    println!("\n=== Stage 2: par_fft_from (grain={par_fft_grain}, margin={:.1}%) ===", o.margin_pct);
    let fft_sizes: &[usize] = if o.quick {
        &[2048, 4096, 8192, 16_384, 32_768, 65_536]
    } else {
        &[1024, 2048, 4096, 6144, 8192, 12_288, 16_384, 24_576, 32_768, 49_152, 65_536]
    };
    let mut fft_rows = Vec::new();
    let t_ser = Tuning::preset(1);
    let t_fft_on = t_base_par
        .with_par_fft_from(Some(256))
        .with_par_fft_grain(par_fft_grain)
        .with_par_pair_from(None)
        .with_par_linear_from(None);
    for &n in fft_sizes {
        let tw = dyn_fft_table(n);
        let init = make_complex(n, 23);
        let mut buf_a = init.clone();
        let mut buf_b = init.clone();
        let (ts, tp) = abba(
            o.rounds,
            o.batch_ns,
            &mut || {
                buf_a.copy_from_slice(&init);
                transform::<FftForward>(black_box(&mut buf_a), &tw, &t_ser);
            },
            &mut || {
                buf_b.copy_from_slice(&init);
                transform::<FftForward>(black_box(&mut buf_b), &tw, &t_fft_on);
            },
        );
        let ratio = ts / tp;
        fft_rows.push((n, ratio));
        println!("  fft n={n:>6}: 1t {:>9}, {}t {:>9}, speedup {ratio:.2}x", fmt_ns(ts), o.threads, fmt_ns(tp));
    }
    let par_fft_from = pick_crossover(&fft_rows, margin);
    println!("  -> selected par_fft_from = {par_fft_from:?}");

    // Stage 3: par_pair_from (Product::mul 2-way forward join on top of Stage 1/2 FFT settings)
    println!("\n=== Stage 3: par_pair_from (fft_from={par_fft_from:?}, grain={par_fft_grain}, margin={:.1}%) ===", o.margin_pct);
    let pair_limbs: &[usize] = if o.quick {
        &[512, 1024, 2048, 4096, 8192, 16_384]
    } else {
        &[256, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 16_384, 32_768]
    };
    let mut pair_rows = Vec::new();
    let t_pair_off = t_base_par
        .with_par_pair_from(None)
        .with_par_fft_from(par_fft_from)
        .with_par_fft_grain(par_fft_grain)
        .with_par_linear_from(None);
    let t_pair_on = t_pair_off.with_par_pair_from(Some(64));
    for &len in pair_limbs {
        let ver = if len > Product::MAX_CHECKED_SQUARE_LIMBS { Verification::Bits120 } else { Verification::Exact };
        let p_off = Product::new(len, len, &t_pair_off).unwrap().with_verification(ver);
        let p_on = Product::new(len, len, &t_pair_on).unwrap().with_verification(ver);
        let pts = p_off.transform_len();
        let a = make_limbs(len, 1);
        let b = make_limbs(len, 2);
        let mut out_a = vec![0u64; 2 * len];
        let mut out_b = vec![0u64; 2 * len];
        let mut scr_a = vec![0u64; p_off.scratch_len()];
        let mut scr_b = vec![0u64; p_on.scratch_len()];
        let (ts, tp) = abba(
            o.rounds,
            o.batch_ns,
            &mut || {
                black_box(p_off.mul(black_box(&a), black_box(&b), &mut out_a, &mut scr_a).unwrap());
            },
            &mut || {
                black_box(p_on.mul(black_box(&a), black_box(&b), &mut out_b, &mut scr_b).unwrap());
            },
        );
        let ratio = ts / tp;
        pair_rows.push((pts, ratio));
        println!("  mul len={len:>5} (m={pts:>6}): off {:>9}, on {:>9}, speedup {ratio:.2}x", fmt_ns(ts), fmt_ns(tp));
    }
    let par_pair_from = pick_crossover(&pair_rows, margin);
    println!("  -> selected par_pair_from = {par_pair_from:?}");

    // Stage 4: par_linear_from (Spectrum::mul_add + verify_product_raw_tuned)
    println!("\n=== Stage 4: par_linear_from (margin={:.1}%) ===", o.margin_pct);
    let lin_sizes: &[usize] = if o.quick {
        &[4096, 8192, 16_384, 32_768, 65_536, 131_072]
    } else {
        &[2048, 4096, 8192, 16_384, 32_768, 65_536, 131_072, 262_144]
    };
    let mut lin_rows = Vec::new();
    let t_lin_off = t_base_par.with_par_linear_from(None);
    let t_lin_on = t_base_par.with_par_linear_from(Some(256));
    for &n in lin_sizes {
        let plan_off = SpectrumPlan::new(Shape::Cyclic { n }, &t_lin_off).unwrap();
        let plan_on = SpectrumPlan::new(Shape::Cyclic { n }, &t_lin_on).unwrap();
        let w = plan_off.spectrum_len();
        let x_in = make_complex(n, 3);
        let y_in = make_complex(n, 4);
        let (mut bx0, mut by0, mut ba0) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
        let (mut bx1, mut by1, mut ba1) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
        let (sx0, sy0) = (plan_off.forward(&x_in, &mut bx0), plan_off.forward(&y_in, &mut by0));
        let (sx1, sy1) = (plan_on.forward(&x_in, &mut bx1), plan_on.forward(&y_in, &mut by1));
        let (ts, tp) = abba(
            o.rounds,
            o.batch_ns,
            &mut || {
                let mut acc = plan_off.zeroed(&mut ba0);
                acc.mul_add(black_box(&sx0), black_box(&sy0));
                black_box(acc.error_bound());
            },
            &mut || {
                let mut acc = plan_on.zeroed(&mut ba1);
                acc.mul_add(black_box(&sx1), black_box(&sy1));
                black_box(acc.error_bound());
            },
        );
        let ratio = ts / tp;
        lin_rows.push((n, ratio));
        println!("  spectrum mul_add n={n:>7}: off {:>9}, on {:>9}, speedup {ratio:.2}x", fmt_ns(ts), fmt_ns(tp));
    }
    let par_linear_from = pick_crossover(&lin_rows, margin);
    println!("  -> selected par_linear_from = {par_linear_from:?}");

    // Stage 5: par_chunk_from (band-parallel lopsided chunked Product::mul)
    println!("\n=== Stage 5: par_chunk_from (margin={:.1}%) ===", o.margin_pct);
    let chunk_shapes: &[(usize, usize)] = &[
        (64, 960),
        (100, 800),
        (100, 2000),
        (100, 10_000),
        (256, 16_384),
        (1000, 8000),
        (1000, 15_000),
        (2048, 30_720),
    ];
    let (table, _) = ProductCostTable::active();
    let planner = table.planner();
    let t_chunk_off = t_base_par
        .with_par_fft_grain(par_fft_grain)
        .with_par_fft_from(par_fft_from)
        .with_par_pair_from(par_pair_from)
        .with_par_linear_from(par_linear_from)
        .with_par_chunk_from(None);
    let t_chunk_on = t_chunk_off.with_par_chunk_from(Some(256));
    let mut chunk_rows = Vec::new();
    for &(la, lb) in chunk_shapes {
        let Some(digits) = planner.digits(la, lb) else { continue };
        let Some((chunk_digits, c)) = planner.chunks_with(la, lb, digits, &t_chunk_on) else { continue };
        let k = lb.div_ceil(c);
        let mc = chunk_digits / 2;
        let total_pts = k * mc;
        let p_off = product_forced(la, lb, digits, Some((chunk_digits, c)), &t_chunk_off).unwrap();
        let p_on = product_forced(la, lb, digits, Some((chunk_digits, c)), &t_chunk_on).unwrap();
        let (a, b) = (make_limbs(la, 7), make_limbs(lb, 8));
        let (mut out_a, mut out_b) = (vec![0u64; la + lb], vec![0u64; la + lb]);
        let (mut scr_a, mut scr_b) = (vec![0u64; p_off.scratch_len()], vec![0u64; p_on.scratch_len()]);
        let (ts, tp) = abba(
            o.rounds,
            o.batch_ns,
            &mut || {
                black_box(p_off.mul(black_box(&a), black_box(&b), &mut out_a, &mut scr_a).unwrap());
            },
            &mut || {
                black_box(p_on.mul(black_box(&a), black_box(&b), &mut out_b, &mut scr_b).unwrap());
            },
        );
        let ratio = ts / tp;
        chunk_rows.push((total_pts, ratio));
        println!(
            "  chunk {la:>4}x{lb:<6} ({k:>2}x m={mc:>5}, total={total_pts:>7}): off {:>9}, on {:>9}, speedup {ratio:.2}x",
            fmt_ns(ts),
            fmt_ns(tp)
        );
    }
    chunk_rows.sort_by_key(|&(pts, _)| pts);
    let par_chunk_from = pick_crossover(&chunk_rows, margin);
    println!("  -> selected par_chunk_from = {par_chunk_from:?}");

    let snippet = format!(
        "// Suggested preset thresholds ({}, {} lanes, {} threads, margin {:.1}%):\n\
         //   par_pair_from:   {par_pair_from:?}\n\
         //   par_fft_from:    {par_fft_from:?}\n\
         //   par_fft_grain:   {par_fft_grain}\n\
         //   par_chunk_from:  {par_chunk_from:?}\n\
         //   par_linear_from: {par_linear_from:?}\n",
        std::env::consts::ARCH,
        fft_lanes(),
        o.threads,
        o.margin_pct,
    );
    println!("\n{snippet}");
    if let Some(path) = &o.out {
        std::fs::write(path, snippet).unwrap_or_else(|e| panic!("{path}: {e}"));
        eprintln!("wrote {path}");
    }
}

fn run_scaling(o: &Opts) {
    print_header(o.threads);
    let ts = &o.thread_list;
    print!("\n{:<32}", "benchmark");
    for &t in ts {
        print!(" | {:>13}", format!("{t}t"));
    }
    println!();
    println!("{}", "-".repeat(32 + ts.len() * 16));

    fn report_row(ts: &[usize], label: &str, mut run_for: impl FnMut(&Tuning) -> f64) {
        let mut base = 0.0f64;
        print!("{:<32}", label);
        for (idx, &t) in ts.iter().enumerate() {
            let tuning = Tuning::preset(t);
            let ns = run_for(&tuning);
            if idx == 0 {
                base = ns;
                print!(" | {:>13}", fmt_ns(ns));
            } else {
                print!(" | {:>7} {:>4.2}x", fmt_ns(ns), base / ns);
            }
        }
        println!();
    }

    // Complex FFT forward
    let fft_ns: &[usize] = if o.quick { &[8192, 65_536, 262_144] } else { &[4096, 16_384, 65_536, 196_608, 262_144, 1_048_576] };
    for &n in fft_ns {
        let tw = dyn_fft_table(n);
        let init = make_complex(n, 11);
        let mut buf = init.clone();
        report_row(ts, &format!("fft_fwd {n}"), |tuning| {
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    buf.copy_from_slice(&init);
                    transform::<FftForward>(black_box(&mut buf), &tw, tuning);
                }));
            }
            median(&mut vals)
        });
    }

    // Product::mul and Product::sqr
    let prod_ns: &[usize] = if o.quick { &[2048, 4096, 16_384, 65_536] } else { &[1024, 4096, 8192, 16_384, 65_536, 131_072] };
    for &n in prod_ns {
        let a = make_limbs(n, 1);
        let b = make_limbs(n, 2);
        let ver = if n > Product::MAX_CHECKED_SQUARE_LIMBS { Verification::Bits120 } else { Verification::Exact };
        report_row(ts, &format!("product_mul {n}"), |tuning| {
            let prod = Product::new(n, n, tuning).unwrap().with_verification(ver);
            let mut out = vec![0u64; 2 * n];
            let mut scr = vec![0u64; prod.scratch_len()];
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    black_box(prod.mul(black_box(&a), black_box(&b), &mut out, &mut scr).unwrap());
                }));
            }
            median(&mut vals)
        });
        report_row(ts, &format!("product_sqr {n}"), |tuning| {
            let prod = Product::new(n, n, tuning).unwrap().with_verification(ver);
            let mut out = vec![0u64; 2 * n];
            let mut scr = vec![0u64; prod.scratch_len()];
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    black_box(prod.sqr(black_box(&a), &mut out, &mut scr).unwrap());
                }));
            }
            median(&mut vals)
        });
    }

    // Lopsided chunked Product::mul
    for &(la, lb) in &[(100usize, 10_000usize), (256, 16_384), (1000, 15_000), (2048, 30_720), (3000, 60_000)] {
        let a = make_limbs(la, 5);
        let b = make_limbs(lb, 6);
        report_row(ts, &format!("lopsided {la}x{lb}"), |tuning| {
            let prod = Product::new(la, lb, tuning).unwrap();
            let mut out = vec![0u64; la + lb];
            let mut scr = vec![0u64; prod.scratch_len()];
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    black_box(prod.mul(black_box(&a), black_box(&b), &mut out, &mut scr).unwrap());
                }));
            }
            median(&mut vals)
        });
    }

    // Isolated probabilistic verification
    for &n in &[16_384usize, 65_536] {
        let a = make_limbs(n, 31);
        let b = make_limbs(n, 37);
        let prod = Product::new(n, n, &Tuning::preset(1)).unwrap().with_verification(Verification::Bits120);
        let mut out = vec![0u64; 2 * n];
        let mut scr = vec![0u64; prod.scratch_len()];
        prod.mul(&a, &b, &mut out, &mut scr).unwrap();
        let (limbs, top) = (&out[..2 * n - 1], out[2 * n - 1]);
        report_row(ts, &format!("verify_bits120 {n}"), |tuning| {
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    assert!(verify_product_raw_tuned(black_box(&a), Some(black_box(&b)), black_box(limbs), black_box(top), Verification::Bits120, tuning));
                }));
            }
            median(&mut vals)
        });
    }

    // Convolution::mul
    for &n in &[16_384usize, 65_536, 262_144] {
        let x = make_complex(n, 13);
        let y = make_complex(n, 14);
        report_row(ts, &format!("conv_cyclic {n}"), |tuning| {
            let conv = Convolution::new(Shape::Cyclic { n }, tuning).unwrap();
            let mut out = vec![Complex::ZERO; n];
            let mut scr = vec![Complex::ZERO; conv.scratch_len()];
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    conv.mul(black_box(&x), black_box(&y), black_box(&mut out), &mut scr);
                }));
            }
            median(&mut vals)
        });
    }

    // SpectrumPlan e2e
    for &n in &[16_384usize, 65_536] {
        let x: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 1000) - 500).collect();
        let y: Vec<i64> = (0..n).map(|i| ((i as i64 * 31) % 1000) - 500).collect();
        report_row(ts, &format!("spectrum_e2e {n}"), |tuning| {
            let plan = SpectrumPlan::new(Shape::Cyclic { n }, tuning).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut ba) = (vec![Complex::ZERO; w], vec![Complex::ZERO; w], vec![Complex::ZERO; w]);
            let mut out = vec![0i64; n];
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    let sx = plan.forward_i64(black_box(&x), &mut bx);
                    let sy = plan.forward_i64(black_box(&y), &mut by);
                    let mut acc = plan.zeroed(&mut ba);
                    acc.mul_add_shifted(&sx, &sy, 7, 1.0, Sign::Plus);
                    plan.invert_i64(acc, black_box(&mut out)).unwrap();
                }));
            }
            median(&mut vals)
        });
    }

    // limb::SpectrumPlan e2e
    for &n in &[2048usize, 4096, 8192] {
        let x = make_limbs(n, 41);
        let y = make_limbs(n, 43);
        let weight = limb::SpectrumPlan::term_weight(n, n);
        report_row(ts, &format!("limb_e2e {n}"), |tuning| {
            let plan = limb::SpectrumPlan::new(2 * n, weight, tuning).unwrap();
            let w = plan.spectrum_len();
            let (mut bx, mut by, mut ba) = (vec![0u64; w], vec![0u64; w], vec![0u64; w]);
            let mut out = vec![0u64; 2 * n];
            let mut vals = Vec::with_capacity(o.rounds);
            for _ in 0..o.rounds {
                vals.push(time_one(o.batch_ns, &mut || {
                    let sx = plan.forward(black_box(&x), &mut bx);
                    let sy = plan.forward(black_box(&y), &mut by);
                    let mut acc = plan.zeroed(&mut ba);
                    acc.mul_add_shifted(&sx, &sy, 64, Sign::Plus);
                    black_box(plan.invert_carried(acc, 0, black_box(&mut out)).unwrap());
                }));
            }
            median(&mut vals)
        });
    }
}

fn run_cold_check(o: &Opts) {
    print_header(o.threads);
    println!("\n=== Cold wake-up sensitivity (pause={} ms between calls) ===", o.pause_ms);
    let t1 = Tuning::preset(1);
    let tp = Tuning::preset(o.threads);
    let pause = Duration::from_millis(o.pause_ms);
    for &len in &[512usize, 1024, 2048, 4096, 8192] {
        let p1 = Product::new(len, len, &t1).unwrap();
        let pp = Product::new(len, len, &tp).unwrap();
        let (a, b) = (make_limbs(len, 1), make_limbs(len, 2));
        let mut out1 = vec![0u64; 2 * len];
        let mut scr1 = vec![0u64; p1.scratch_len()];
        let mut outp = vec![0u64; 2 * len];
        let mut scrp = vec![0u64; pp.scratch_len()];
        // Warm pool once
        pp.mul(&a, &b, &mut outp, &mut scrp).unwrap();
        let (warm1, warmp) = abba(
            o.rounds,
            o.batch_ns,
            &mut || {
                black_box(p1.mul(black_box(&a), black_box(&b), &mut out1, &mut scr1).unwrap());
            },
            &mut || {
                black_box(pp.mul(black_box(&a), black_box(&b), &mut outp, &mut scrp).unwrap());
            },
        );
        let cold_iters = 9;
        let (mut c1, mut cp) = (Vec::with_capacity(cold_iters), Vec::with_capacity(cold_iters));
        for r in 0..cold_iters {
            std::thread::sleep(pause);
            let t0 = Instant::now();
            if r % 2 == 0 {
                black_box(p1.mul(black_box(&a), black_box(&b), &mut out1, &mut scr1).unwrap());
                c1.push(t0.elapsed().as_nanos() as f64);
                std::thread::sleep(pause);
                let t0 = Instant::now();
                black_box(pp.mul(black_box(&a), black_box(&b), &mut outp, &mut scrp).unwrap());
                cp.push(t0.elapsed().as_nanos() as f64);
            } else {
                black_box(pp.mul(black_box(&a), black_box(&b), &mut outp, &mut scrp).unwrap());
                cp.push(t0.elapsed().as_nanos() as f64);
                std::thread::sleep(pause);
                let t0 = Instant::now();
                black_box(p1.mul(black_box(&a), black_box(&b), &mut out1, &mut scr1).unwrap());
                c1.push(t0.elapsed().as_nanos() as f64);
            }
        }
        let (cold1, coldp) = (median(&mut c1), median(&mut cp));
        println!(
            "  mul len={len:>4} (m={:>5}): warm 1t {:>8} / {}t {:>8} ({:.2}x) | cold 1t {:>8} / {}t {:>8} ({:.2}x)",
            p1.transform_len(),
            fmt_ns(warm1),
            o.threads,
            fmt_ns(warmp),
            warm1 / warmp,
            fmt_ns(cold1),
            o.threads,
            fmt_ns(coldp),
            cold1 / coldp,
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { usage() };
    let o = parse_opts(&args[1..]);
    match cmd.as_str() {
        "tune" => run_tune(&o),
        "scaling" => run_scaling(&o),
        "cold-check" => run_cold_check(&o),
        _ => usage(),
    }
}
